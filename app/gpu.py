"""Детект железа, подбор параметров распознавания и починка путей к CUDA.

Самая частая ошибка faster-whisper на Windows:

    Could not locate cudnn_ops64_9.dll. Please make sure it is in your library path!

Возникает потому, что pip ставит cuDNN/cuBLAS внутрь site-packages/nvidia/*/bin,
а этот каталог не попадает в поиск DLL. Чиним до первого импорта ctranslate2.
"""

from __future__ import annotations

import ctypes
import importlib.util
import logging
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

_prepared = False
_profile: "Profile | None" = None
_gigaam_profile: "GigaAMProfile | None" = None


def reset_profiles() -> None:
    """Сбрасывает кеш профилей после доустановки Whisper / GigaAM по требованию."""
    global _prepared, _profile, _gigaam_profile
    _prepared = False
    _profile = None
    _gigaam_profile = None

_CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0


@dataclass(frozen=True)
class Profile:
    """Подобранные под железо параметры распознавания."""

    device: str          # cuda | cpu
    compute_type: str    # float16 | int8_float16 | int8
    batch_size: int      # 1 — последовательный режим, >1 — батчинг
    gpu_name: str = ""
    vram_mb: int = 0

    @property
    def description(self) -> str:
        if self.device != "cuda":
            return f"CPU, {self.compute_type} — распознавание будет медленным"
        card = self.gpu_name or "GPU"
        vram = f", {self.vram_mb / 1024:.0f} ГБ" if self.vram_mb else ""
        batch = f", батч {self.batch_size}" if self.batch_size > 1 else ""
        return f"{card}{vram} · {self.compute_type}{batch}"


# Профили под объём видеопамяти: (минимум МБ, compute_type, batch_size).
#
# large-v3 занимает ~3.1 ГБ в float16 и ~1.6 ГБ в int8_float16. Остальное
# уходит на активации, которые растут линейно с размером батча, плюс на
# рабочий стол Windows (0.5–1 ГБ). Пороги подняты относительно «чистой»
# арифметики именно на эту долю.
VRAM_PROFILES: list[tuple[int, str, int]] = [
    (10_000, "float16", 16),        # 12 ГБ и больше
    (7_200, "float16", 8),          # RTX 3050 8 ГБ, 3060 Ti, 4060
    (5_600, "int8_float16", 8),     # 6 ГБ
    (3_600, "int8_float16", 4),     # 4 ГБ
    (0, "int8_float16", 2),         # совсем мало — лишь бы влезло
]


@dataclass(frozen=True)
class GigaAMProfile:
    """Подобранные под железо параметры GigaAM v4 (onnx-asr + ONNX Runtime)."""

    device: str                     # cuda | dml | coreml | cpu
    providers: tuple[str, ...]      # порядок провайдеров ONNX Runtime
    quantization: str | None        # None (полная точность) | "int8" | "fp16"
    batch_size: int                 # число VAD-чанков в одном батче
    max_speech_duration_s: float    # максимальная длина чанка VAD (секунды)
    conservative_arena: bool = False  # не удваивать CUDA-арену на картах ≤ 6 ГБ
    gpu_name: str = ""
    vram_mb: int = 0
    note: str = ""                  # диагностическая подсказка (например, нет onnxruntime-gpu)

    @property
    def description(self) -> str:
        prec = self.quantization or "full"
        batch = f", батч {self.batch_size}" if self.batch_size > 1 else ""
        if self.device == "cuda":
            card = self.gpu_name or "GPU"
            vram = f", {self.vram_mb / 1024:.0f} ГБ" if self.vram_mb else ""
            return f"{card}{vram} · {prec}{batch}"
        if self.device in ("dml", "coreml"):
            label = "DirectML GPU" if self.device == "dml" else "CoreML"
            return f"{label} · {prec}{batch}"
        return f"CPU · {prec}" + (f" ({self.note})" if self.note else "")


# Профили GigaAM v4 под объём видеопамяти:
# (минимум МБ, quantization, batch_size, max_speech_duration_s, conservative_arena).
#
# GigaAM v4 (~238M параметров) весит ~950 МБ в FP32, ~488 МБ в FP16 и ~250 МБ в INT8.
# На NVIDIA ≥ 6 ГБ пробуем fp16 (Tensor Cores + вдвое меньше памяти активаций; если
# fp16-весов нет в репо модели, load_gigaam автоматически откатывается на full) и
# используем крупные батчи (16 на 8 ГБ, 24 на ≥12 ГБ) для полной загрузки GPU.
GIGAAM_VRAM_PROFILES: list[tuple[int, str | None, int, float, bool]] = [
    (10_000, "fp16", 24, 25.0, False),  # 12 ГБ и больше: макс. батч и скорость
    (7_200, "fp16", 16, 25.0, False),   # 8 ГБ: RTX 3050 8G, 3060 Ti, 4060
    (5_600, "fp16", 8, 22.0, True),     # 6 ГБ: RTX 2060, 3060 Laptop
    (3_600, "int8", 6, 20.0, True),     # 4 ГБ: RTX 3050 Laptop, GTX 1650
    (0, "int8", 2, 15.0, True),         # < 4 ГБ: минимальный пик VRAM
]


def prepare_cuda_libraries() -> list[Path]:
    """Подготавливает CUDA/cuDNN-библиотеки из пакетов nvidia-* для ctranslate2 и onnxruntime."""
    global _prepared
    if _prepared:
        return []
    _prepared = True

    added: list[Path] = []
    try:
        import nvidia  # namespace-пакет, создаётся установкой nvidia-cudnn-cu12 и др.
    except ImportError:
        log.debug("Пакеты nvidia-* не установлены — пропускаю настройку путей CUDA")
        return []

    if sys.platform == "win32":
        for root in nvidia.__path__:
            root_path = Path(root)
            if not root_path.is_dir():
                continue
            for sub in sorted(root_path.iterdir()):
                bin_dir = sub / "bin"
                if not bin_dir.is_dir():
                    continue
                os.add_dll_directory(str(bin_dir))
                os.environ["PATH"] = f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"
                added.append(bin_dir)
    elif sys.platform.startswith("linux"):
        # На Linux правка LD_LIBRARY_PATH внутри уже запущенного процесса не влияет на dlopen,
        # но предзагрузка .so с RTLD_GLOBAL делает их видимыми для ctranslate2 и onnxruntime.
        rtld_global = getattr(ctypes, "RTLD_GLOBAL", 0)
        preload_order = (
            ("cublas", "libcublasLt.so.12"),
            ("cublas", "libcublas.so.12"),
            ("cuda_runtime", "libcudart.so.12"),
            ("cudnn", "libcudnn.so.9"),
            ("cudnn", "libcudnn_ops.so.9"),
            ("cudnn", "libcudnn_cnn.so.9"),
        )
        for root in nvidia.__path__:
            root_path = Path(root)
            for pkg, so_name in preload_order:
                so_path = root_path / pkg / "lib" / so_name
                if not so_path.is_file():
                    continue
                try:
                    ctypes.CDLL(str(so_path), mode=rtld_global)
                    added.append(so_path)
                except OSError as exc:
                    log.debug("Не удалось предзагрузить %s: %s", so_path, exc)

    if added:
        log.info("CUDA-библиотеки: %s", ", ".join(str(p) for p in added))
    return added


def query_gpu() -> tuple[str, int]:
    """Модель видеокарты и объём памяти в МБ через nvidia-smi.

    Через nvidia-smi, а не через отдельную библиотеку: она уже стоит с
    драйвером, а тянуть pynvml или torch ради двух чисел незачем.
    """
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
            encoding="utf-8", errors="replace",
            creationflags=_CREATE_NO_WINDOW,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        log.debug("nvidia-smi недоступен: %s", exc)
        return "", 0

    if proc.returncode != 0 or not proc.stdout.strip():
        return "", 0

    first = proc.stdout.strip().splitlines()[0]
    name, _, memory = first.partition(",")
    try:
        return name.strip(), int(memory.strip())
    except ValueError:
        return name.strip(), 0


def _pick(vram_mb: int) -> tuple[str, int]:
    for minimum, compute_type, batch in VRAM_PROFILES:
        if vram_mb >= minimum:
            return compute_type, batch
    return "int8_float16", 1


def _pick_gigaam(vram_mb: int) -> tuple[str | None, int, float, bool]:
    for minimum, quant, batch, max_s, conservative in GIGAAM_VRAM_PROFILES:
        if vram_mb >= minimum:
            return quant, batch, max_s, conservative
    return "int8", 2, 15.0, True


def _onnx_available_providers() -> set[str]:
    try:
        import onnxruntime as ort

        # onnxruntime-gpu >= 1.20 подтягивает CUDA 12/cuDNN 9 DLL из pip-пакетов nvidia-*
        preload = getattr(ort, "preload_dlls", None)
        if callable(preload):
            try:
                preload()
            except Exception as exc:  # noqa: BLE001
                log.debug("onnxruntime.preload_dlls() завершился с предупреждением: %s", exc)
        return set(ort.get_available_providers())
    except Exception:  # noqa: BLE001
        return set()


def _resolve_gigaam_quant(auto_quant: str | None, override: str | None) -> str | None:
    if not override:
        return auto_quant
    low = override.strip().lower()
    if low in ("none", "full", "fp32", "off"):
        return None
    return override.strip()


def gigaam_profile() -> GigaAMProfile:
    """Параметры GigaAM v4 под доступное железо (считается один раз после установки onnx-asr)."""
    global _gigaam_profile
    if _gigaam_profile is not None:
        return _gigaam_profile

    from app.config import settings

    # Пока onnx-asr не установлен, не импортируем onnxruntime (чтобы не загрузить в память
    # CPU-версию до установки onnxruntime-gpu) — оцениваем ожидаемый профиль по железу.
    if importlib.util.find_spec("onnx_asr") is None:
        name, vram = query_gpu() if settings.device != "cpu" else ("", 0)
        if settings.device == "cuda" or (settings.device is None and name):
            auto_q, auto_batch, auto_max_s, conservative = _pick_gigaam(vram or 6_000)
            return GigaAMProfile(
                device="cuda",
                providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
                quantization=_resolve_gigaam_quant(auto_q, settings.gigaam_quantization),
                batch_size=settings.gigaam_batch_size or auto_batch,
                max_speech_duration_s=settings.gigaam_max_speech_s or auto_max_s,
                conservative_arena=conservative,
                gpu_name=name,
                vram_mb=vram,
            )
        if settings.device is None and sys.platform == "win32":
            return GigaAMProfile(
                device="dml",
                providers=("DmlExecutionProvider", "CPUExecutionProvider"),
                quantization=_resolve_gigaam_quant("int8", settings.gigaam_quantization),
                batch_size=settings.gigaam_batch_size or 4,
                max_speech_duration_s=settings.gigaam_max_speech_s or 20.0,
            )
        if settings.device is None and sys.platform == "darwin":
            return GigaAMProfile(
                device="coreml",
                providers=("CoreMLExecutionProvider", "CPUExecutionProvider"),
                quantization=_resolve_gigaam_quant("int8", settings.gigaam_quantization),
                batch_size=settings.gigaam_batch_size or 4,
                max_speech_duration_s=settings.gigaam_max_speech_s or 20.0,
            )
        return GigaAMProfile(
            device="cpu",
            providers=("CPUExecutionProvider",),
            quantization=_resolve_gigaam_quant("int8", settings.gigaam_quantization),
            batch_size=settings.gigaam_batch_size or 1,
            max_speech_duration_s=settings.gigaam_max_speech_s or 20.0,
        )

    prepare_cuda_libraries()
    avail = _onnx_available_providers()

    use_cuda = (
        settings.device == "cuda"
        or (settings.device is None and "CUDAExecutionProvider" in avail)
    )
    use_dml = settings.device is None and not use_cuda and "DmlExecutionProvider" in avail
    use_coreml = settings.device is None and not use_cuda and not use_dml and "CoreMLExecutionProvider" in avail

    if use_cuda:
        if "CUDAExecutionProvider" not in avail:
            log.warning(
                "Запрошен device=cuda для GigaAM, но CUDAExecutionProvider отсутствует в onnxruntime "
                "(доступно: %s) — установи onnxruntime-gpu (run.bat --update / ./run.sh --update)",
                sorted(avail),
            )
        name, vram = query_gpu()
        auto_q, auto_batch, auto_max_s, conservative = _pick_gigaam(vram or 6_000)
        _gigaam_profile = GigaAMProfile(
            device="cuda",
            providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
            quantization=_resolve_gigaam_quant(auto_q, settings.gigaam_quantization),
            batch_size=settings.gigaam_batch_size or auto_batch,
            max_speech_duration_s=settings.gigaam_max_speech_s or auto_max_s,
            conservative_arena=conservative,
            gpu_name=name,
            vram_mb=vram,
        )
    elif use_dml:
        _gigaam_profile = GigaAMProfile(
            device="dml",
            providers=("DmlExecutionProvider", "CPUExecutionProvider"),
            quantization=_resolve_gigaam_quant("int8", settings.gigaam_quantization),
            batch_size=settings.gigaam_batch_size or 4,
            max_speech_duration_s=settings.gigaam_max_speech_s or 20.0,
        )
    elif use_coreml:
        _gigaam_profile = GigaAMProfile(
            device="coreml",
            providers=("CoreMLExecutionProvider", "CPUExecutionProvider"),
            quantization=_resolve_gigaam_quant("int8", settings.gigaam_quantization),
            batch_size=settings.gigaam_batch_size or 4,
            max_speech_duration_s=settings.gigaam_max_speech_s or 20.0,
        )
    else:
        note = ""
        if settings.device != "cpu":
            gpu_name, _vram = query_gpu()
            if gpu_name:
                note = "нет onnxruntime-gpu — запусти --update"
                log.warning(
                    "Обнаружена %s, но установлен CPU-only onnxruntime (провайдеры: %s). "
                    "Для GPU в GigaAM обнови окружение: run.bat --update (Windows) или ./run.sh --update (Linux).",
                    gpu_name, sorted(avail),
                )
        # На CPU int8 ускоряет GigaAM в 2–3× почти без потери качества; батчинг не помогает.
        _gigaam_profile = GigaAMProfile(
            device="cpu",
            providers=("CPUExecutionProvider",),
            quantization=_resolve_gigaam_quant("int8", settings.gigaam_quantization),
            batch_size=settings.gigaam_batch_size or 1,
            max_speech_duration_s=settings.gigaam_max_speech_s or 20.0,
            note=note,
        )

    log.info(
        "Профиль GigaAM: device=%s, quant=%s, batch_size=%d, max_speech=%.0fs%s",
        _gigaam_profile.device,
        _gigaam_profile.quantization or "full",
        _gigaam_profile.batch_size,
        _gigaam_profile.max_speech_duration_s,
        f", {_gigaam_profile.gpu_name} {_gigaam_profile.vram_mb} МБ" if _gigaam_profile.gpu_name else "",
    )
    return _gigaam_profile


def profile() -> Profile:
    """Параметры распознавания под доступное железо (считается один раз после установки ctranslate2)."""
    global _profile
    if _profile is not None:
        return _profile

    from app.config import settings

    # Пока faster-whisper / ctranslate2 не установлены, оцениваем ожидаемый профиль по nvidia-smi
    # без кеширования, чтобы после установки по требованию сработала реальная проверка CUDA.
    if importlib.util.find_spec("ctranslate2") is None:
        name, vram = query_gpu() if settings.device != "cpu" else ("", 0)
        if settings.device == "cuda" or (settings.device is None and name):
            compute_type, batch = _pick(vram or 6_000)
            return Profile(
                device="cuda",
                compute_type=settings.compute_type or compute_type,
                batch_size=settings.batch_size or batch,
                gpu_name=name,
                vram_mb=vram,
            )
        return Profile(
            device="cpu",
            compute_type=settings.compute_type or "int8",
            batch_size=settings.batch_size or 1,
        )

    prepare_cuda_libraries()

    cuda_available = False
    if settings.device != "cpu":
        try:
            import ctranslate2

            cuda_available = ctranslate2.get_cuda_device_count() > 0
        except Exception as exc:  # noqa: BLE001 — любая проблема означает «CUDA недоступна»
            log.warning("CUDA недоступна (%s), переключаюсь на CPU", exc)

    if settings.device == "cuda" or (cuda_available and settings.device is None):
        name, vram = query_gpu()
        compute_type, batch = _pick(vram or 6_000)
        _profile = Profile(
            device="cuda",
            compute_type=settings.compute_type or compute_type,
            batch_size=settings.batch_size or batch,
            gpu_name=name,
            vram_mb=vram,
        )
    else:
        if settings.device != "cpu":
            gpu_name, _vram = query_gpu()
            if gpu_name:
                log.warning(
                    "Обнаружена %s, но ctranslate2 не видит CUDA — проверь драйвер NVIDIA (нужна поддержка CUDA 12) "
                    "и пакеты nvidia-cublas-cu12 / nvidia-cudnn-cu12 (run.bat --update / ./run.sh --update).",
                    gpu_name,
                )
        # На CPU батчинг не помогает: он упирается не в загрузку ядер,
        # а в саму скорость вычислений.
        _profile = Profile(
            device="cpu",
            compute_type=settings.compute_type or "int8",
            batch_size=settings.batch_size or 1,
        )

    log.info(
        "Профиль распознавания: device=%s, compute_type=%s, batch_size=%d%s",
        _profile.device, _profile.compute_type, _profile.batch_size,
        f", {_profile.gpu_name} {_profile.vram_mb} МБ" if _profile.gpu_name else "",
    )
    return _profile


def detect_device() -> tuple[str, str]:
    current = profile()
    return current.device, current.compute_type


def describe() -> str:
    return profile().description
