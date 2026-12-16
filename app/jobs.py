"""Очередь задач, фоновый воркер и рассылка прогресса подписчикам SSE.

Транскрипция часового видео занимает минуты, поэтому её нельзя делать в
HTTP-хендлере: браузер отвалится по таймауту. Хендлер только ставит задачу в
очередь и отдаёт job_id, а прогресс уезжает клиенту через SSE.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

import json
import re
import shutil
import zipfile
from urllib.parse import quote

from app import bootstrap, db, installer, media, model_store, notes, slides as slides_mod, summarize as summarize_mod, transcribe
from app.gpulock import GPU_LOCK
from app.config import ARTIFACT_KINDS, job_dir, settings

log = logging.getLogger(__name__)

# Доля общего прогресса на каждую стадию. Извлечение звука идёт на порядок
# быстрее распознавания, поэтому ему отведено 10%.
STAGE_WEIGHTS: list[tuple[str, float]] = [
    ("extracting", 0.10),
    ("transcribing", 0.90),
]

STAGE_WEIGHTS_SLIDES: list[tuple[str, float]] = [
    ("extracting", 0.08),
    ("slides", 0.22),
    ("transcribing", 0.70),
]

STAGE_WEIGHTS_SUMMARY: list[tuple[str, float]] = [
    ("extracting", 0.08),
    ("transcribing", 0.72),
    ("summarizing", 0.20),
]

STAGE_WEIGHTS_SLIDES_SUMMARY: list[tuple[str, float]] = [
    ("extracting", 0.07),
    ("slides", 0.18),
    ("transcribing", 0.55),
    ("summarizing", 0.20),
]

STAGE_LABELS = {
    "queued": "В очереди",
    "installing": "Устанавливаю компоненты",
    "extracting": "Извлекаю звук",
    "slides": "Ищу слайды",
    "transcribing": "Распознаю речь",
    "summarizing": "Собираю AI-конспект",
    "done": "Готово",
    "failed": "Ошибка",
    "cancelled": "Отменено",
}

_queue: asyncio.Queue[str] = asyncio.Queue()
_subscribers: dict[str, set[asyncio.Queue]] = {}
_live_timing: dict[str, dict[str, Any]] = {}
_worker_task: asyncio.Task | None = None


# --- Подписка на события ----------------------------------------------------


def subscribe(job_id: str) -> asyncio.Queue:
    queue: asyncio.Queue = asyncio.Queue(maxsize=256)
    _subscribers.setdefault(job_id, set()).add(queue)
    return queue


def unsubscribe(job_id: str, queue: asyncio.Queue) -> None:
    subs = _subscribers.get(job_id)
    if not subs:
        return
    subs.discard(queue)
    if not subs:
        _subscribers.pop(job_id, None)


def publish(job_id: str, event: dict[str, Any]) -> None:
    """Рассылает событие подписчикам. Вызывать только из потока event loop."""
    for queue in list(_subscribers.get(job_id, ())):
        try:
            queue.put_nowait(event)
        except asyncio.QueueFull:
            # Медленный клиент — пропускаем событие, а не блокируем воркер.
            log.debug("Очередь подписчика переполнена, событие пропущено")


def snapshot(job_id: str) -> dict[str, Any] | None:
    """Текущее состояние задачи в том же формате, что и события SSE."""
    job = db.get_job(job_id)
    if job is None:
        return None
    job["stage_label"] = STAGE_LABELS.get(job["stage"], job["stage"])
    job["files"] = list_artifacts(job)
    job["output_folder"] = str(output_dir(job))
    live = _live_timing.get(job_id)
    if live and job["status"] == "running":
        now = time.monotonic()
        eta = live.get("eta")
        if eta is not None and live.get("eta_at") is not None:
            eta = max(0.0, eta - (now - live["eta_at"]))
        job["timing"] = {
            "elapsed": round(max(0.0, now - live["job_started"]), 1),
            "stage_elapsed": round(max(0.0, now - live["stage_started"]), 1),
            "stage_progress": round(live.get("stage_fraction", 0.0), 4),
            "eta": round(eta, 1) if eta is not None else None,
        }
    return job


def output_dir(job: dict[str, Any]) -> Path:
    """Куда класть артефакты: рядом с исходником или в каталог задачи."""
    return Path(job["output_dir"]) if job.get("output_dir") else job_dir(job["id"])


def output_stem(job: dict[str, Any]) -> str:
    return job.get("output_stem") or "transcript"


def download_stem(job: dict[str, Any]) -> str:
    """Базовое имя для скачивания: исходное имя файла (без расширения), безопасное для ОС."""
    raw = job.get("output_stem") or Path(job.get("filename") or "").stem or "transcript"
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", raw).strip(" .")
    return cleaned or "transcript"


def download_filename(job: dict[str, Any], kind: str) -> str:
    stem = download_stem(job)
    return f"{stem}.zip" if kind == "bundle" else f"{stem}.{kind}"


def artifact_path(job: dict[str, Any], kind: str) -> Path:
    return output_dir(job) / f"{output_stem(job)}.{kind}"


def bundle(job: dict[str, Any]) -> Path | None:
    """Собирает все готовые результаты задачи в один ZIP с исходным именем файла.

    Архив кладётся во внутренний каталог задачи (job_dir), чтобы не мусорить рядом с
    видео пользователя в пакетном режиме.
    """
    dl_stem = download_stem(job)
    disk_stem = output_stem(job)
    target = output_dir(job)
    slides_dir = target / f"{disk_stem}_slides"
    slide_imgs = sorted(slides_dir.glob("slide_*.jpg")) if slides_dir.is_dir() else []

    existing: list[tuple[str, Path]] = []
    for kind in ARTIFACT_KINDS:
        if kind == "slides.zip" and slide_imgs:
            continue  # картинки слайдов и так попадут в <stem>_slides/ внутри архива
        p = artifact_path(job, kind)
        try:
            if p.is_file():
                existing.append((kind, p))
        except OSError:
            continue
    if not existing:
        return None

    jdir = job_dir(job["id"])
    jdir.mkdir(parents=True, exist_ok=True)
    out = jdir / "bundle.zip"
    tmp = jdir / "bundle.zip.tmp"
    old_rel = quote(slides_dir.name) + "/"
    new_rel = quote(f"{dl_stem}_slides") + "/"

    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
            for kind, p in existing:
                arcname = f"{dl_stem}.{kind}"
                if kind == "md" and slide_imgs and old_rel != new_rel:
                    text = p.read_text(encoding="utf-8").replace(old_rel, new_rel)
                    zf.writestr(arcname, text)
                elif kind in ("slides.pdf", "slides.zip"):
                    zf.write(p, arcname, compress_type=zipfile.ZIP_STORED)
                else:
                    zf.write(p, arcname)
            for im in slide_imgs:
                if im.is_file():
                    zf.write(im, f"{dl_stem}_slides/{im.name}", compress_type=zipfile.ZIP_STORED)
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)
    return out


def list_artifacts(job: dict[str, Any]) -> list[dict[str, Any]]:
    files = []
    for kind in ARTIFACT_KINDS:
        path = artifact_path(job, kind)
        try:
            if path.is_file():
                files.append({
                    "kind": kind,
                    "name": download_filename(job, kind),
                    "size": path.stat().st_size,
                })
        except OSError:
            continue  # внешний диск мог отвалиться — не роняем выдачу статуса
    if files:
        files.append({"kind": "bundle", "name": download_filename(job, "bundle"), "size": 0})
    return files


# --- Обновление состояния ---------------------------------------------------


class _Reporter:
    """Считает общий прогресс по стадиям, время/ETA и троттлит обновления."""

    def __init__(self, job_id: str, weights: list[tuple[str, float]] | None = None) -> None:
        self.job_id = job_id
        self.weights = weights or STAGE_WEIGHTS
        self.stage = "queued"
        self.base = 0.0
        self.weight = 0.0
        self._last_publish = 0.0
        self._last_value = -1.0
        now = time.monotonic()
        self._job_started = now
        self._stage_started = now
        self._work_started: float | None = None
        self._eta: float | None = None
        self._eta_at: float | None = None

    def _sync_timing(self, stage_fraction: float) -> None:
        _live_timing[self.job_id] = {
            "job_started": self._job_started,
            "stage_started": self._stage_started,
            "stage_fraction": stage_fraction,
            "eta": self._eta,
            "eta_at": self._eta_at,
        }

    def start_stage(self, stage: str, message: str = "") -> None:
        names = [n for n, _ in self.weights]
        if stage in names:
            idx = names.index(stage)
            self.base = sum(w for _n, w in self.weights[:idx])
            self.weight = dict(self.weights).get(stage, 0.0)
        else:
            self.weight = 0.0
        self.stage = stage
        self._stage_started = time.monotonic()
        self._work_started = None
        self._eta = None
        self._eta_at = None
        self._last_value = -1.0
        self._sync_timing(0.0)
        db.update_job(
            self.job_id, status="running", stage=stage, progress=self.base,
            message=message or STAGE_LABELS.get(stage, stage),
        )
        self._emit(self.base, message or STAGE_LABELS.get(stage, stage), force=True)

    def stage_progress(self, fraction: float) -> None:
        frac = max(0.0, min(fraction, 1.0))
        value = self.base + self.weight * frac
        now = time.monotonic()

        if frac == 0.0:
            # Сигнал от движка: модель загружена, начинается само распознавание.
            self._work_started = now
            self._eta = None
            self._eta_at = None
            self._sync_timing(0.0)
            label = STAGE_LABELS.get(self.stage, self.stage)
            db.update_job(self.job_id, progress=value, message=label)
            self._emit(value, label, force=True)
            return

        if self._work_started is None:
            self._work_started = self._stage_started

        work_elapsed = now - self._work_started
        if 0.015 <= frac < 1.0 and work_elapsed >= 1.0:
            raw_eta = work_elapsed * (1.0 - frac) / frac
            if self._eta is not None and self._eta_at is not None:
                decayed = max(0.0, self._eta - (now - self._eta_at))
                self._eta = 0.4 * raw_eta + 0.6 * decayed
            else:
                self._eta = raw_eta
            self._eta_at = now
        elif frac >= 1.0:
            self._eta = 0.0
            self._eta_at = now

        self._sync_timing(frac)
        if value - self._last_value < 0.005 and now - self._last_publish < 1.0:
            return
        self._last_value = value
        self._last_publish = now
        db.update_job(self.job_id, progress=value)
        self._emit(value, STAGE_LABELS.get(self.stage, self.stage))

    def set_message(self, message: str) -> None:
        """Меняет подпись стадии, не трогая прогресс."""
        db.update_job(self.job_id, message=message)
        self._emit(None, message, force=True)

    def finish(self, note: str = "", **fields: Any) -> None:
        elapsed = time.monotonic() - self._job_started
        _live_timing.pop(self.job_id, None)
        dur_note = f"за {notes.tc(elapsed)}" if elapsed >= 1.0 else ""
        parts = [p for p in (dur_note, note) if p]
        text = STAGE_LABELS["done"] + (f" · {' · '.join(parts)}" if parts else "")
        db.update_job(
            self.job_id, status="done", stage="done", progress=1.0,
            message=text, error=None, **fields,
        )
        self._emit(1.0, text, force=True)

    def fail(self, error: str) -> None:
        _live_timing.pop(self.job_id, None)
        db.update_job(
            self.job_id, status="failed", stage="failed",
            message=STAGE_LABELS["failed"], error=error,
        )
        self._emit(None, error, force=True)

    def _emit(self, progress: float | None, message: str, force: bool = False) -> None:
        event = snapshot(self.job_id) or {}
        if progress is not None:
            event["progress"] = progress
        event["message"] = message
        publish(self.job_id, event)


def _stage_index(stage: str) -> int:
    for index, (name, _weight) in enumerate(STAGE_WEIGHTS):
        if name == stage:
            return index
    return len(STAGE_WEIGHTS)


# --- Конвейер ---------------------------------------------------------------


def _find_source(job: dict[str, Any]) -> Path:
    """Исходник: внешний файл в пакетном режиме или копия в каталоге задачи."""
    if job.get("source_path"):
        path = Path(job["source_path"])
        if not path.is_file():
            raise FileNotFoundError(f"Файл не найден: {path}")
        return path

    directory = job_dir(job["id"])
    for candidate in sorted(directory.glob("source.*")):
        return candidate
    raise FileNotFoundError(f"Исходный файл задачи {job['id']} не найден в {directory}")


def _threadsafe(loop: asyncio.AbstractEventLoop, fn: Callable[[float], None]):
    """Оборачивает колбэк прогресса для вызова из рабочего потока."""
    def callback(value: float) -> None:
        loop.call_soon_threadsafe(fn, value)
    return callback


async def _report_model_download(reporter: "_Reporter") -> None:
    """Пока модель качается, показывает в карточке задачи, сколько скачано.

    Иначе первый запуск выглядит так, будто сервис завис на «Загружаю модель»:
    large-v3 — это ~3 ГБ, и качаются они молча.
    """
    shown = False
    while True:
        if model_store.STATUS["state"] == "downloading":
            reporter.set_message(
                f"Скачиваю модель {settings.model_size}: "
                f"{model_store.human_progress()} — это разовая операция"
            )
            shown = True
        elif shown:
            reporter.set_message("Распознаю речь")
            shown = False
        await asyncio.sleep(1.5)


async def process(job_id: str) -> None:
    loop = asyncio.get_running_loop()
    job = db.get_job(job_id)
    if job is None:
        raise FileNotFoundError(f"Задача {job_id} исчезла из базы")
    try:
        opts = json.loads(job.get("options") or "{}")
    except ValueError:
        opts = {}
    want_slides = bool(opts.get("slides"))
    want_summary = bool(opts.get("summarize"))
    asr_engine = transcribe.resolve_engine(opts.get("engine"))
    if want_slides and want_summary:
        weights = STAGE_WEIGHTS_SLIDES_SUMMARY
    elif want_slides:
        weights = STAGE_WEIGHTS_SLIDES
    elif want_summary:
        weights = STAGE_WEIGHTS_SUMMARY
    else:
        weights = STAGE_WEIGHTS
    reporter = _Reporter(job_id, weights)

    directory = job_dir(job_id)
    directory.mkdir(parents=True, exist_ok=True)
    source = _find_source(job)

    # 0. Ленивая загрузка ffmpeg/ffprobe при первом видео/аудио
    if not bootstrap.has_ffmpeg():
        reporter.start_stage("installing", "Скачиваю ffmpeg и ffprobe (разовая операция)…")
        await asyncio.to_thread(bootstrap.ensure_ffmpeg, verbose=False)

    # 1. Метаданные
    info = await asyncio.to_thread(media.probe, source)
    duration = float(info["duration"])
    db.update_job(job_id, duration=duration)

    # 2. Звук → WAV 16 kHz mono. Временный файл всегда в каталоге задачи,
    # чтобы не мусорить в папке пользователя.
    reporter.start_stage("extracting")
    wav_path = directory / "audio.wav"
    await asyncio.to_thread(
        media.extract_audio, source, wav_path, duration,
        _threadsafe(loop, reporter.stage_progress),
    )

    # 3. Слайды (по желанию). Ошибка здесь не должна терять расшифровку.
    target = output_dir(job)
    target.mkdir(parents=True, exist_ok=True)
    stem = output_stem(job)
    slides_dir = target / f"{stem}_slides"
    found_slides: list[dict] = []
    slides_note = ""
    if want_slides:
        has_video = source.suffix.lower() not in slides_mod.AUDIO_SUFFIXES and any(
            s.get("codec_type") == "video" for s in info.get("streams", []))
        if not has_video:
            slides_note = "в файле нет видео, слайды пропущены"
        else:
            reporter.start_stage("slides")
            try:
                found_slides = await asyncio.to_thread(
                    slides_mod.extract, source, duration, slides_dir,
                    _threadsafe(loop, reporter.stage_progress),
                    opts.get("sensitivity", "normal"), float(opts.get("min_seconds", 3.0)),
                )
                slides_note = f"слайдов: {len(found_slides)}" if found_slides else "слайды не найдены"
            except Exception as exc:  # noqa: BLE001
                log.warning("Слайды не извлечены: %s", exc)
                slides_note = f"слайды не извлечены ({str(exc)[:80]})"

    # 4. Распознавание (при первом запуске нужный движок доустанавливается автоматически)
    def _on_install_status(msg: str) -> None:
        loop.call_soon_threadsafe(reporter.set_message, msg)

    if transcribe.is_gigaam(asr_engine) and not installer.gigaam_ready():
        reporter.start_stage("installing", "Устанавливаю GigaAM v4 (разовая операция)…")
        await asyncio.to_thread(installer.ensure_gigaam, _on_install_status)
    elif not transcribe.is_gigaam(asr_engine) and not installer.whisper_ready():
        reporter.start_stage("installing", "Устанавливаю Whisper (разовая операция)…")
        await asyncio.to_thread(installer.ensure_whisper, _on_install_status)

    model_tag = (
        "GigaAM v4 CTC" if asr_engine == "gigaam_ctc"
        else ("GigaAM v4 RNN-T" if asr_engine == "gigaam" else settings.model_size)
    )
    engine_label = f"Готовлю модель ({model_tag})…"
    reporter.start_stage("transcribing", engine_label)
    watcher = asyncio.create_task(_report_model_download(reporter)) if asr_engine == "whisper" else None
    try:
        def _locked():
            with GPU_LOCK:  # Marker из раздела «Документы» не должен делить GPU с ASR
                return transcribe.transcribe(
                    wav_path, duration, _threadsafe(loop, reporter.stage_progress),
                    engine=asr_engine,
                )

        transcript = await asyncio.to_thread(_locked)
    finally:
        if watcher is not None:
            watcher.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await watcher

    # 5. Артефакты — рядом с видео в пакетном режиме, иначе в каталоге задачи
    transcribe.write_json(transcript, target / f"{stem}.json")
    transcribe.write_srt(transcript, target / f"{stem}.srt")
    transcribe.write_txt(transcript, target / f"{stem}.txt")

    title = download_stem(job)
    if want_slides:
        try:
            await asyncio.to_thread(
                notes.write_all, stem, transcript, found_slides, target, slides_dir, title=title
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("Конспект не собран: %s", exc)
            slides_note = f"конспект не собран ({str(exc)[:80]})"

    # 6. Умный AI-конспект (по желанию; ошибка не теряет расшифровку и слайды)
    notes_parts = [p for p in (slides_note,) if p]
    if want_summary:
        provider = str(opts.get("summary_provider") or "deepseek")
        preset = str(opts.get("summary_preset") or "lecture")
        reporter.start_stage("summarizing")
        try:
            res = await asyncio.to_thread(
                summarize_mod.write_summary,
                stem,
                transcript,
                target,
                provider=provider,
                preset=preset,
                slides=found_slides if found_slides else None,
                slides_dir=slides_dir if found_slides else None,
                title=title,
                on_progress=_threadsafe(loop, reporter.stage_progress),
            )
            notes_parts.append(f"AI-конспект ({summarize_mod.PRESETS[preset]['label']})")
            log.info("AI-конспект для %s готов (%s, токенов %d/%d)", job_id, res["model"], res["tokens_in"], res["tokens_out"])
        except Exception as exc:  # noqa: BLE001
            log.warning("AI-конспект не собран: %s", exc)
            notes_parts.append(f"AI-конспект не собран ({str(exc)[:100]})")

    # WAV занимает ~115 МБ на час и больше не нужен: транскрипт сохранён.
    with contextlib.suppress(OSError):
        wav_path.unlink()

    reporter.finish(
        note=" · ".join(notes_parts),
        language=transcript.get("language"),
        model=transcript.get("model"),
        duration=transcript.get("duration") or duration,
    )


async def summarize_existing(job_id: str, provider: str, preset: str) -> dict[str, Any]:
    """Собирает или пересобирает AI-конспект для уже расшифрованной задачи без повторного ASR."""
    job = db.get_job(job_id)
    if job is None:
        raise FileNotFoundError("Задача не найдена")
    json_path = artifact_path(job, "json")
    if not json_path.is_file():
        raise FileNotFoundError("Расшифровка (JSON) не найдена — сначала выполни распознавание")

    transcript = json.loads(json_path.read_text(encoding="utf-8"))
    target = output_dir(job)
    stem = output_stem(job)
    slides_dir = target / f"{stem}_slides"
    slides_json = artifact_path(job, "slides.json")
    found_slides: list[dict[str, Any]] | None = None
    if slides_json.is_file():
        try:
            loaded = json.loads(slides_json.read_text(encoding="utf-8"))
            if isinstance(loaded, list) and loaded:
                found_slides = loaded
        except ValueError:
            found_slides = None

    res = await asyncio.to_thread(
        summarize_mod.write_summary,
        stem,
        transcript,
        target,
        provider=provider,
        preset=preset,
        slides=found_slides,
        slides_dir=slides_dir if found_slides else None,
        title=download_stem(job),
    )
    return res


# --- Воркер -----------------------------------------------------------------


async def _worker_loop() -> None:
    log.info("Воркер запущен")
    while True:
        job_id = await _queue.get()
        try:
            # Пакет мог быть отменён, пока задача стояла в очереди.
            current = db.get_job(job_id)
            if current is None or current["status"] == "cancelled":
                log.info("Задача %s снята с очереди", job_id)
                continue

            log.info("Начинаю задачу %s", job_id)
            await process(job_id)
            log.info("Задача %s завершена", job_id)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 — любая ошибка должна дойти до UI
            log.error("Задача %s упала: %s", job_id, exc)
            log.debug("%s", traceback.format_exc())
            _Reporter(job_id).fail(str(exc))
        finally:
            _queue.task_done()


def enqueue(job_id: str) -> None:
    db.update_job(job_id, status="queued", stage="queued", progress=0.0,
                  message=STAGE_LABELS["queued"], error=None)
    _queue.put_nowait(job_id)
    publish(job_id, snapshot(job_id) or {})


def batch_summary(batch_id: str) -> dict[str, Any]:
    """Сводка по пакету: сколько сделано, сколько осталось, что сейчас в работе."""
    rows = db.list_batch_jobs(batch_id)
    counts = {"done": 0, "failed": 0, "cancelled": 0, "queued": 0, "running": 0}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1

    finished = counts["done"] + counts["failed"] + counts["cancelled"]
    current = next((r for r in rows if r["status"] == "running"), None)
    return {
        "batch_id": batch_id,
        "total": len(rows),
        "finished": finished,
        "progress": finished / len(rows) if rows else 0.0,
        "active": counts["queued"] + counts["running"] > 0,
        "current": current["filename"] if current else None,
        **counts,
    }


async def start_worker() -> None:
    global _worker_task
    if _worker_task is None or _worker_task.done():
        _worker_task = asyncio.create_task(_worker_loop())


async def stop_worker() -> None:
    global _worker_task
    if _worker_task is None:
        return
    _worker_task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await _worker_task
    _worker_task = None
