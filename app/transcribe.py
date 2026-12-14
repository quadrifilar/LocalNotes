"""Распознавание речи: faster-whisper и GigaAM v4 (onnx-asr + Silero VAD).

Модели загружаются лениво один раз и живут в процессе. Распознавание идёт
строго по одной задаче за раз (под общей блокировкой GPU_LOCK).
"""

from __future__ import annotations

import gc
import importlib.util
import json
import logging
import threading
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from app import gpu, model_store
from app.config import settings

log = logging.getLogger(__name__)

VALID_ENGINES = ("whisper", "gigaam", "gigaam_ctc")

_model = None
_engine = None
_model_lock = threading.Lock()

_gigaam_model_name: str | None = None
_gigaam_raw_model = None
_gigaam_pipeline = None
_gigaam_profile: gpu.GigaAMProfile | None = None
_gigaam_lock = threading.Lock()

ProgressCallback = Callable[[float], None]


@dataclass
class Segment:
    id: int
    start: float
    end: float
    text: str


def gigaam_available() -> bool:
    """True, если в окружении установлен пакет onnx-asr."""
    return importlib.util.find_spec("onnx_asr") is not None


def resolve_engine(engine: str | None = None) -> str:
    """Возвращает нормализованное имя ASR-движка ('whisper' | 'gigaam' | 'gigaam_ctc')."""
    name = (engine or settings.asr_engine or "whisper").strip().lower()
    return name if name in VALID_ENGINES else "whisper"


def is_gigaam(engine: str | None = None) -> bool:
    return resolve_engine(engine) in ("gigaam", "gigaam_ctc")


def gigaam_model_for(engine: str | None = None) -> str:
    return settings.gigaam_ctc_model if resolve_engine(engine) == "gigaam_ctc" else settings.gigaam_model


# --- Whisper (faster-whisper) -----------------------------------------------


def load_model():
    """Ленивая загрузка модели Whisper.

    Скачивание вынесено в model_store, чтобы прогресс был виден в интерфейсе:
    первая загрузка large-v3 — это ~3 ГБ, и без индикации она неотличима от
    зависшего сервера.

    Возвращает пару (движок, профиль). Движок — это либо сама WhisperModel,
    либо обёртка BatchedInferencePipeline: у них совместимый transcribe().
    """
    global _model, _engine
    with _model_lock:
        if _engine is not None:
            return _engine, gpu.profile()

        gpu.prepare_cuda_libraries()
        local_path = model_store.ensure_model(settings.model_size)

        from faster_whisper import WhisperModel

        current = gpu.profile()
        log.info(
            "Загружаю модель %s в память (device=%s, compute_type=%s)",
            settings.model_size, current.device, current.compute_type,
        )
        _model = WhisperModel(
            local_path,
            device=current.device,
            compute_type=current.compute_type,
            # 0 — авто. На гибридных процессорах (P+E ядра) автоподбор считает
            # энергоэффективные ядра равноценными и иногда теряет на них скорость;
            # там имеет смысл выставить число производительных ядер вручную.
            cpu_threads=settings.cpu_threads,
        )

        if current.batch_size > 1:
            # Батчинг — главный рычаг скорости на видеокарте: несколько
            # тридцатисекундных фрагментов уходят в модель одной пачкой,
            # загружая GPU вместо простоя между кусками.
            try:
                from faster_whisper import BatchedInferencePipeline

                _engine = BatchedInferencePipeline(model=_model)
                log.info("Батчинг включён, batch_size=%d", current.batch_size)
            except ImportError:
                log.warning(
                    "BatchedInferencePipeline недоступен в этой версии "
                    "faster-whisper, работаю последовательно"
                )
                _engine = _model
        else:
            _engine = _model

        return _engine, current


# --- GigaAM v4 (onnx-asr + Silero VAD) --------------------------------------


def _build_ort_providers(prof: gpu.GigaAMProfile) -> list[Any]:
    """Собирает список провайдеров ONNX Runtime с оптимизациями под динамические длины аудио."""
    out: list[Any] = []
    for name in prof.providers:
        if name == "CUDAExecutionProvider":
            # HEURISTIC убирает паузы на бенчмарк свёрток cuDNN при каждой новой длине чанка.
            cuda_opts: dict[str, Any] = {"cudnn_conv_algo_search": "HEURISTIC"}
            if prof.conservative_arena:
                # На картах ≤ 6 ГБ не даём арене ONNX Runtime жадно удваивать аллокации.
                cuda_opts["arena_extend_strategy"] = "kSameAsRequested"
            out.append(("CUDAExecutionProvider", cuda_opts))
        else:
            out.append(name)
    return out


def _build_sess_options() -> Any:
    try:
        import onnxruntime as ort
    except ImportError:
        return None
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if settings.cpu_threads > 0:
        opts.intra_op_num_threads = settings.cpu_threads
    return opts


def _load_silero_vad(onnx_asr_mod: Any, providers: list[Any]):
    """Загружает Silero VAD из onnx-asr (учитывает различие имён между версиями)."""
    last_err: Exception | None = None
    for vad_name in ("silero", "silero-vad"):
        try:
            try:
                return onnx_asr_mod.load_vad(vad_name, providers=providers)
            except TypeError:
                return onnx_asr_mod.load_vad(vad_name)
        except Exception as exc:  # noqa: BLE001
            last_err = exc
    raise RuntimeError(f"Не удалось загрузить Silero VAD в onnx-asr: {last_err}") from last_err


def _attach_vad(model: Any, vad: Any, prof: gpu.GigaAMProfile) -> Any:
    """Подключает Silero VAD с подобранными batch_size и max_speech_duration_s."""
    vad_kwargs: dict[str, Any] = {
        "batch_size": prof.batch_size,
        "max_speech_duration_s": prof.max_speech_duration_s,
    }
    try:
        return model.with_vad(vad, **vad_kwargs)
    except TypeError:
        try:
            return model.with_vad(vad, batch_size=prof.batch_size)
        except TypeError:
            return model.with_vad(vad)


def load_gigaam(model_name: str | None = None) -> tuple[Any, Any, gpu.GigaAMProfile]:
    """Ленивая загрузка GigaAM v4 (RNN-T или CTC) + Silero VAD с автоподбором параметров под GPU/CPU.

    Возвращает (raw_model, vad_pipeline, profile). При смене модели освобождает предыдущую,
    чтобы не держать две копии весов в VRAM одновременно.
    """
    global _gigaam_model_name, _gigaam_raw_model, _gigaam_pipeline, _gigaam_profile
    target_name = model_name or settings.gigaam_model
    with _gigaam_lock:
        if (
            _gigaam_model_name == target_name
            and _gigaam_raw_model is not None
            and _gigaam_pipeline is not None
            and _gigaam_profile is not None
        ):
            return _gigaam_raw_model, _gigaam_pipeline, _gigaam_profile

        if not gigaam_available():
            raise RuntimeError(
                "Пакет onnx-asr не установлен. Обнови зависимости: "
                "run.bat --update (Windows) или ./run.sh --update (Linux/macOS)."
            )

        if _gigaam_raw_model is not None:
            _gigaam_raw_model = None
            _gigaam_pipeline = None
            _gigaam_model_name = None
            gc.collect()

        prof = gpu.gigaam_profile()
        import onnx_asr

        providers = _build_ort_providers(prof)
        sess_options = _build_sess_options()
        quant = prof.quantization

        def _try_load(q: str | None) -> Any:
            kwargs: dict[str, Any] = {"providers": providers}
            if q:
                kwargs["quantization"] = q
            if sess_options is not None:
                kwargs["sess_options"] = sess_options
            try:
                return onnx_asr.load_model(target_name, **kwargs)
            except TypeError:
                kwargs.pop("sess_options", None)
                return onnx_asr.load_model(target_name, **kwargs)

        log.info("Загружаю GigaAM %s (%s)", target_name, prof.description)
        try:
            model = _try_load(quant)
        except Exception as exc:  # noqa: BLE001
            if quant:
                log.warning("Квантизация %s недоступна для %s (%s), загружаю в полной точности", quant, target_name, exc)
                model = _try_load(None)
                prof = gpu.GigaAMProfile(
                    device=prof.device,
                    providers=prof.providers,
                    quantization=None,
                    batch_size=prof.batch_size,
                    max_speech_duration_s=prof.max_speech_duration_s,
                    conservative_arena=prof.conservative_arena,
                    gpu_name=prof.gpu_name,
                    vram_mb=prof.vram_mb,
                )
            else:
                raise RuntimeError(
                    f"Не удалось загрузить модель GigaAM '{target_name}': {exc}. "
                    f"Убедись, что установлен актуальный onnx-asr (run.bat --update)."
                ) from exc

        vad = _load_silero_vad(onnx_asr, ["CPUExecutionProvider"])
        _gigaam_raw_model = model
        _gigaam_pipeline = _attach_vad(model, vad, prof)
        _gigaam_profile = prof
        _gigaam_model_name = target_name
        log.info("GigaAM %s готов (%s)", target_name, prof.description)
        return _gigaam_raw_model, _gigaam_pipeline, _gigaam_profile


def prefetch_gigaam(engine: str | None = None) -> None:
    """Предзагрузка GigaAM при старте (если он выбран движком по умолчанию)."""
    target_name = gigaam_model_for(engine)
    model_store.STATUS.update(state="checking", model=target_name, error=None, downloaded=0, total=0)
    try:
        load_gigaam(target_name)
        model_store.STATUS.update(state="ready")
    except Exception as exc:  # noqa: BLE001
        model_store.STATUS.update(state="failed", error=str(exc))
        raise


# --- Чтение WAV и распознавание --------------------------------------------


def _read_wav(wav_path: Path):
    """Читает WAV, подготовленный media.extract_audio, в float32-массив.

    Путь к файлу faster-whisper открывает через PyAV с аргументом
    metadata_errors, которого в PyAV 19 больше нет: распознавание падает с
    «open() got an unexpected keyword argument 'metadata_errors'». WAV и так
    уже 16 kHz mono PCM, поэтому читаем его стандартным wave и отдаём модели
    готовый массив — PyAV в цепочке не участвует вовсе.
    """
    import wave

    import numpy as np

    with wave.open(str(wav_path), "rb") as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, settings.sample_rate):
            raise RuntimeError(
                f"Ожидался WAV {settings.sample_rate} Гц, моно, 16 бит, а получен "
                f"{wav.getframerate()} Гц, каналов {wav.getnchannels()}, "
                f"{wav.getsampwidth() * 8} бит"
            )
        frames = wav.readframes(wav.getnframes())
    return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0


def _transcribe_whisper(
    wav_path: Path,
    duration: float = 0.0,
    on_progress: ProgressCallback | None = None,
) -> dict:
    engine, current = load_model()
    if on_progress:
        on_progress(0.0)

    options = {
        "language": settings.language or None,
        "beam_size": settings.beam_size,
        # VAD обязателен: без него Whisper на тишине и музыкальных вставках
        # начинает выдавать зацикленные фразы вроде «Субтитры сделал DimaTorzok».
        # В батчевом режиме он ещё и нарезает запись на фрагменты для пачки.
        "vad_filter": True,
        "vad_parameters": {"min_silence_duration_ms": 500},
        # Не подмешиваем предыдущий текст в контекст: это главный источник
        # залипания в повторы на длинных записях.
        "condition_on_previous_text": False,
        "word_timestamps": False,
    }
    if current.batch_size > 1:
        options["batch_size"] = current.batch_size
        # Без этого батчевый режим отдаёт по одному сегменту на тридцатисекундный
        # фрагмент: субтитры превращаются в простыни, а таймкоды в конспекте
        # становятся бесполезно грубыми. Возвращает нарезку по фразам ценой
        # примерно полусекунды на минуту записи.
        options["without_timestamps"] = False

    segments_iter, info = engine.transcribe(_read_wav(wav_path), **options)

    total = duration or float(getattr(info, "duration", 0.0) or 0.0)
    segments: list[Segment] = []

    # segments_iter — генератор: распознавание идёт по мере итерации,
    # поэтому прогресс считаем прямо здесь.
    for index, seg in enumerate(segments_iter):
        text = seg.text.strip()
        if text:
            segments.append(Segment(id=index, start=seg.start, end=seg.end, text=text))
        if on_progress and total > 0:
            on_progress(min(seg.end / total, 1.0))

    if on_progress:
        on_progress(1.0)

    return {
        "version": 1,
        "source": wav_path.name,
        "duration": total,
        "language": getattr(info, "language", settings.language),
        "language_probability": round(
            float(getattr(info, "language_probability", 0.0) or 0.0), 4
        ),
        "engine": "whisper",
        "model": settings.model_size,
        "device": current.device,
        "compute_type": current.compute_type,
        "batch_size": current.batch_size,
        "segments": [asdict(s) for s in segments],
    }


def _extract_item_text(item: Any) -> str:
    if isinstance(item, str):
        return item.strip()
    if isinstance(item, dict):
        return str(item.get("text") or "").strip()
    return str(getattr(item, "text", "") or "").strip()


def _vad_chunks(audio: Any, sample_rate: int, max_speech_s: float) -> list[tuple[float, float, Any]] | None:
    """Нарезает 16 kHz float32 аудио через Silero VAD из faster_whisper для батчинга по длине."""
    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps
    except Exception:  # noqa: BLE001
        return None

    opts = VadOptions(
        max_speech_duration_s=max_speech_s,
        min_silence_duration_ms=500,
        min_speech_duration_ms=250,
    )
    stamps = get_speech_timestamps(audio, vad_options=opts, sampling_rate=sample_rate)
    chunks: list[tuple[float, float, Any]] = []
    for st in stamps:
        s, e = int(st["start"]), int(st["end"])
        if e > s:
            chunks.append((s / float(sample_rate), e / float(sample_rate), audio[s:e]))
    return chunks


def _is_oom_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(k in msg for k in ("out of memory", "oom", "bfcarena", "failed to allocate", "cuda error"))


def _recognize_batch(raw_model: Any, batch_audio: list[Any], sample_rate: int) -> list[str]:
    """Прогоняет один батч чанков через raw_model.recognize; при OOM делит батч пополам."""
    try:
        res = raw_model.recognize(batch_audio, sample_rate=sample_rate)
    except Exception as exc:  # noqa: BLE001
        if len(batch_audio) > 1 and _is_oom_error(exc):
            mid = len(batch_audio) // 2
            log.warning("Нехватка VRAM на батче %d — делю пополам (%d + %d)", len(batch_audio), mid, len(batch_audio) - mid)
            return (
                _recognize_batch(raw_model, batch_audio[:mid], sample_rate)
                + _recognize_batch(raw_model, batch_audio[mid:], sample_rate)
            )
        raise

    if isinstance(res, str):
        return [res.strip()]
    return [_extract_item_text(item) for item in res]


def _transcribe_gigaam_bucketed(
    raw_model: Any,
    chunks: list[tuple[float, float, Any]],
    sample_rate: int,
    batch_size: int,
    on_progress: ProgressCallback | None,
) -> list[Segment]:
    """Сортирует VAD-чанки по убыванию длины (минимум паддинга и одна пиковая аллокация VRAM),
    распознаёт батчами и возвращает сегменты в исходном хронологическом порядке.
    """
    if not chunks:
        return []

    ordered = sorted(chunks, key=lambda c: len(c[2]), reverse=True)
    recognized: list[tuple[float, float, str]] = []
    total_audio_s = sum(max(e - s, 0.1) for s, e, _ in ordered) or 1.0
    done_audio_s = 0.0

    for i in range(0, len(ordered), batch_size):
        batch = ordered[i:i + batch_size]
        texts = _recognize_batch(raw_model, [c[2] for c in batch], sample_rate)
        for (start, end, _wav), text in zip(batch, texts):
            if text:
                recognized.append((start, end, text))
            done_audio_s += max(end - start, 0.1)
        if on_progress:
            on_progress(min(done_audio_s / total_audio_s, 0.99))

    recognized.sort(key=lambda item: item[0])
    return [Segment(id=idx, start=s, end=e, text=t) for idx, (s, e, t) in enumerate(recognized)]


def _transcribe_gigaam(
    wav_path: Path,
    duration: float = 0.0,
    on_progress: ProgressCallback | None = None,
    engine: str = "gigaam",
) -> dict:
    model_name = gigaam_model_for(engine)
    raw_model, pipeline, prof = load_gigaam(model_name)
    audio = _read_wav(wav_path)
    total = duration or (len(audio) / float(settings.sample_rate))

    segments: list[Segment] | None = None
    # При batch_size > 1 используем батчинг с группировкой чанков по длине —
    # это резко снижает долю пустого паддинга и повышает загрузку GPU.
    if prof.batch_size > 1:
        chunks = _vad_chunks(audio, settings.sample_rate, prof.max_speech_duration_s)
        if chunks is not None:
            if on_progress:
                on_progress(0.0)
            try:
                segments = _transcribe_gigaam_bucketed(
                    raw_model, chunks, settings.sample_rate, prof.batch_size, on_progress
                )
            except TypeError as exc:
                log.debug("Батчевый recognize(list) не поддерживается (%s), использую with_vad", exc)
                segments = None

    if segments is None:
        if on_progress:
            on_progress(0.0)
        try:
            raw_iter = pipeline.recognize(audio, sample_rate=settings.sample_rate)
        except TypeError:
            raw_iter = pipeline.recognize(str(wav_path))

        segments = []
        if isinstance(raw_iter, str):
            text = raw_iter.strip()
            if text:
                segments.append(Segment(id=0, start=0.0, end=total, text=text))
        else:
            for _index, item in enumerate(raw_iter):
                text = _extract_item_text(item)
                if isinstance(item, str):
                    start, end = 0.0, total
                elif isinstance(item, dict):
                    start = float(item.get("start") or 0.0)
                    end = float(item.get("end") or start)
                else:
                    start = float(getattr(item, "start", 0.0) or 0.0)
                    end = float(getattr(item, "end", start) or start)
                if text:
                    segments.append(Segment(id=len(segments), start=start, end=end, text=text))
                if on_progress and total > 0 and end > 0:
                    on_progress(min(end / total, 1.0))

    if on_progress:
        on_progress(1.0)

    return {
        "version": 1,
        "source": wav_path.name,
        "duration": total,
        "language": settings.language or "ru",
        "language_probability": 1.0,
        "engine": engine,
        "model": model_name,
        "device": prof.device,
        "compute_type": prof.quantization or "full",
        "batch_size": prof.batch_size,
        "segments": [asdict(s) for s in segments],
    }


def transcribe(
    wav_path: Path,
    duration: float = 0.0,
    on_progress: ProgressCallback | None = None,
    engine: str | None = None,
) -> dict:
    """Распознаёт WAV выбранным движком (whisper, gigaam или gigaam_ctc) и возвращает транскрипт."""
    chosen = resolve_engine(engine)
    if is_gigaam(chosen):
        return _transcribe_gigaam(wav_path, duration, on_progress, engine=chosen)
    return _transcribe_whisper(wav_path, duration, on_progress)


# --- Форматы вывода ---------------------------------------------------------


def _srt_timestamp(seconds: float) -> str:
    ms = max(int(round(seconds * 1000)), 0)
    hours, ms = divmod(ms, 3_600_000)
    minutes, ms = divmod(ms, 60_000)
    secs, ms = divmod(ms, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def write_json(transcript: dict, path: Path) -> Path:
    path.write_text(
        json.dumps(transcript, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return path


def write_srt(transcript: dict, path: Path) -> Path:
    lines: list[str] = []
    for number, seg in enumerate(transcript["segments"], start=1):
        lines.append(str(number))
        lines.append(f"{_srt_timestamp(seg['start'])} --> {_srt_timestamp(seg['end'])}")
        lines.append(seg["text"])
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_txt(
    transcript: dict,
    path: Path,
    pause_threshold: float = 2.0,
    max_chars: int = 700,
) -> Path:
    """Сплошной текст, разбитый на абзацы по паузам в речи.

    Без этого получается неудобочитаемая простыня на 10 тысяч слов.
    """
    paragraphs: list[str] = []
    current: list[str] = []
    prev_end: float | None = None

    for seg in transcript["segments"]:
        gap = seg["start"] - prev_end if prev_end is not None else 0.0
        too_long = sum(len(t) for t in current) > max_chars
        if current and (gap > pause_threshold or too_long):
            paragraphs.append(" ".join(current))
            current = []
        current.append(seg["text"])
        prev_end = seg["end"]

    if current:
        paragraphs.append(" ".join(current))

    path.write_text("\n\n".join(paragraphs) + "\n", encoding="utf-8")
    return path
