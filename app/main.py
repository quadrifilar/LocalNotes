"""HTTP-слой: загрузка файлов, статус задач, SSE-прогресс, выдача артефактов."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import os
import re
import shutil
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import bootstrap, config, db, docs, gpu, jobs, model_store, pdfplan, scan, summarize, transcribe
from app.config import (
    ARTIFACT_KINDS,
    PROXY_FILE,
    UPLOADS_DIR,
    VIDEO_SUFFIXES,
    WEB_DIR,
    ensure_dirs,
    job_dir,
    settings,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
# httpx на каждый файл модели пишет по строке — в логе это только шум.
logging.getLogger("httpx").setLevel(logging.WARNING)
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

log = logging.getLogger("localnotes")

LOOPBACK = {"127.0.0.1", "localhost", "::1", "[::1]"}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    ensure_dirs()
    db.init()
    if not bootstrap.has_ffmpeg():
        try:
            await asyncio.to_thread(bootstrap.ensure_ffmpeg, verbose=False)
            log.info("ffmpeg автоматически установлен в %s", config.BIN_DIR)
        except Exception as exc:  # noqa: BLE001 — не мешаем серверу стартовать (например, для раздела «Документы»)
            log.warning("ffmpeg не найден и не скачался автоматически: %s", exc)
    gpu.prepare_cuda_libraries()
    log.info("Железо (Whisper): %s", gpu.describe())
    log.info("Железо (GigaAM):  %s", gpu.gigaam_profile().description)
    log.info(
        "ASR по умолчанию: %s (Whisper: %s, GigaAM: %s), язык: %s",
        transcribe.resolve_engine(), settings.model_size, settings.gigaam_model, settings.language,
    )
    await jobs.start_worker()
    await docs.start_worker()
    log.info("Открой http://%s:%s", settings.host, settings.port)

    # Модель тянем сразу на старте, а не при первой задаче: так пользователь
    # видит прогресс скачивания, пока выбирает файл.
    warmup = asyncio.create_task(_prefetch_model())
    try:
        yield
    finally:
        warmup.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await warmup
        await docs.stop_worker()
        await jobs.stop_worker()


async def _prefetch_model() -> None:
    try:
        if transcribe.is_gigaam():
            await asyncio.to_thread(transcribe.prefetch_gigaam)
        else:
            await asyncio.to_thread(model_store.ensure_model, settings.model_size)
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 — не мешаем серверу стартовать
        log.warning("Модель не скачалась заранее (%s), попробую при первой задаче", exc)


app = FastAPI(title="LocalNotes", lifespan=lifespan)


@app.middleware("http")
async def block_foreign_origins(request: Request, call_next):
    """Отсекает запросы со сторонних сайтов и DNS-rebinding.

    Сервис читает и пишет файлы по произвольным путям на диске, а слушает
    localhost — значит, любая открытая в браузере страница могла бы дёрнуть его
    ручки от имени пользователя. Проверяем Origin и Host; когда сервер намеренно
    открыт наружу (LOCALNOTES_HOST), проверка Host не применяется.
    """
    origin = request.headers.get("origin")
    if origin:
        hostname = urlparse(origin).hostname or ""
        if hostname not in LOOPBACK and hostname != settings.host:
            return JSONResponse(
                {"detail": "Запрос со стороннего сайта отклонён"}, status_code=403
            )

    if settings.host in LOOPBACK:
        host = (request.headers.get("host") or "").rsplit(":", 1)[0]
        if host and host not in LOOPBACK:
            return JSONResponse({"detail": "Неизвестный Host"}, status_code=403)

    response = await call_next(request)
    if not request.url.path.startswith("/api/"):
        # интерфейс обновляется вместе с кодом: браузер не должен держать старые css/js
        response.headers["Cache-Control"] = "no-cache"
    return response


# --- Вспомогательное --------------------------------------------------------


def _safe_suffix(filename: str) -> str:
    suffix = Path(filename or "").suffix.lower()
    if suffix in VIDEO_SUFFIXES:
        return suffix
    return ".bin"


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _options_json(
    slides: bool,
    sensitivity: str,
    min_seconds: float,
    engine: str | None = None,
    summarize_enabled: bool = False,
    summary_provider: str = "deepseek",
    summary_preset: str = "lecture",
) -> str | None:
    data: dict = {}
    chosen = transcribe.resolve_engine(engine)
    if chosen != "whisper":
        data["engine"] = chosen
    if slides:
        data.update({"slides": True, "sensitivity": sensitivity, "min_seconds": min_seconds})
    if summarize_enabled:
        data.update({"summarize": True, "summary_provider": summary_provider, "summary_preset": summary_preset})
    return json.dumps(data, sort_keys=True) if data else None


def _require_job(job_id: str) -> dict:
    job = jobs.snapshot(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Задача не найдена")
    return job


# --- API --------------------------------------------------------------------


@app.get("/api/system")
async def system_info() -> dict:
    current = gpu.profile()
    gp = gpu.gigaam_profile()
    return {
        "device": current.device,
        "compute_type": current.compute_type,
        "batch_size": current.batch_size,
        "gpu_name": current.gpu_name,
        "vram_mb": current.vram_mb,
        "description": current.description,
        "asr_engine": transcribe.resolve_engine(),
        "model": settings.model_size,
        "gigaam_model": settings.gigaam_model,
        "gigaam_ctc_model": settings.gigaam_ctc_model,
        "gigaam_available": transcribe.gigaam_available(),
        "gigaam_profile": {
            "device": gp.device,
            "quantization": gp.quantization or "full",
            "batch_size": gp.batch_size,
            "max_speech_duration_s": gp.max_speech_duration_s,
            "description": gp.description,
        },
        "language": settings.language,
        "summary_providers": {
            "deepseek": bool(docs.get_key()),
            "deepseek_vl": bool(docs.get_key()),
            "qwen": bool(docs.get_or_key()),
            "custom": docs.get_custom_vlm()["configured"],
            "custom_name": docs.get_custom_vlm()["name"],
        },
        "model_status": {
            "state": model_store.STATUS["state"],
            "progress": model_store.human_progress(),
            "error": model_store.STATUS["error"],
        },
    }


@app.post("/api/jobs")
async def create_job(
    file: UploadFile,
    slides: bool = False,
    sensitivity: str = "normal",
    min_seconds: float = 3.0,
    engine: str | None = None,
    summarize_notes: bool = False,
    summary_provider: str = "deepseek",
    summary_preset: str = "lecture",
) -> JSONResponse:
    """Принимает файл, стримя его на диск, и ставит задачу в очередь.

    Тело запроса читается кусками: четырёхгигабайтный mp4 не должен уезжать в RAM.
    Идентификатор задачи — префикс SHA-256 файла, поэтому повторная загрузка
    того же видео просто вернёт готовый результат.
    """
    ensure_dirs()
    suffix = _safe_suffix(file.filename or "")
    temp_path = UPLOADS_DIR / f"upload-{uuid.uuid4().hex}{suffix}"

    digest = hashlib.sha256()
    size = 0
    try:
        with temp_path.open("wb") as fh:
            while chunk := await file.read(settings.upload_chunk):
                digest.update(chunk)
                fh.write(chunk)
                size += len(chunk)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise

    if size == 0:
        temp_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Пустой файл")

    job_id = digest.hexdigest()[:12]
    directory = job_dir(job_id)

    if engine is not None and engine not in transcribe.VALID_ENGINES:
        temp_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Неизвестный движок распознавания")
    if sensitivity not in ("low", "normal", "high") or not 1.0 <= min_seconds <= 60.0:
        temp_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Некорректные параметры слайдов")
    if summarize_notes:
        if summary_provider not in summarize.VALID_PROVIDERS or summary_preset not in summarize.PRESETS:
            temp_path.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="Некорректные параметры AI-конспекта")
        try:
            docs.check_provider_ready(summary_provider)
        except RuntimeError as exc:
            temp_path.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    options = _options_json(
        slides, sensitivity, min_seconds, engine=engine,
        summarize_enabled=summarize_notes, summary_provider=summary_provider, summary_preset=summary_preset,
    )
    existing = db.get_job(job_id)
    snap_files = {f["kind"] for f in (jobs.snapshot(job_id) or {}).get("files", [])}
    have_notes = "md" in snap_files
    have_summary = "summary.md" in snap_files
    if existing and existing["status"] == "done" and jobs.list_artifacts(existing) and (
            (existing.get("options") or None) == options
            and (not slides or have_notes)
            and (not summarize_notes or have_summary)):
        temp_path.unlink(missing_ok=True)
        log.info("Файл уже обработан, отдаю кеш: %s", job_id)
        return JSONResponse({"job": jobs.snapshot(job_id), "cached": True})

    directory.mkdir(parents=True, exist_ok=True)
    for stale in directory.glob("source.*"):
        stale.unlink(missing_ok=True)
    os.replace(temp_path, directory / f"source{suffix}")

    db.create_job(job_id, file.filename or f"file{suffix}", size, options=options)
    jobs.enqueue(job_id)
    log.info("Принят файл %s (%.1f МБ) → задача %s", file.filename, size / 1e6, job_id)
    return JSONResponse({"job": jobs.snapshot(job_id), "cached": False}, status_code=201)


class FolderRequest(BaseModel):
    path: str = Field(description="Абсолютный путь к папке с видео")
    recursive: bool = True
    overwrite: bool = False  # переобрабатывать файлы, у которых уже есть конспект
    slides: bool = False     # видео с презентацией: вытащить слайды и собрать конспект
    sensitivity: str = Field(default="normal", pattern="^(low|normal|high)$")
    min_seconds: float = Field(default=3.0, ge=1.0, le=60.0)
    engine: str | None = Field(default=None, pattern="^(whisper|gigaam|gigaam_ctc)$")
    summarize_notes: bool = False
    summary_provider: str = Field(default="deepseek", pattern="^(deepseek|deepseek_vl|qwen|custom)$")
    summary_preset: str = Field(default="lecture", pattern="^(lecture|brief|howto|quotes)$")


class SummarizeRequest(BaseModel):
    provider: str = Field(default="deepseek", pattern="^(deepseek|deepseek_vl|qwen|custom)$")
    preset: str = Field(default="lecture", pattern="^(lecture|brief|howto|quotes)$")


@app.post("/api/scan")
async def scan_folder(payload: FolderRequest) -> dict:
    """Показывает, что найдено в папке, ничего не запуская."""
    try:
        root = scan.resolve_root(payload.path)
        found = await asyncio.to_thread(scan.walk, root, payload.recursive, payload.slides)
    except scan.ScanError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=400, detail=f"Не удалось прочитать папку: {exc}") from exc

    pending = [f for f in found if payload.overwrite or not f.done]
    return {
        "root": str(root),
        "total": len(found),
        "already_done": sum(1 for f in found if f.done),
        "pending": len(pending),
        "total_size": sum(f.size for f in pending),
        "files": [f.as_dict(root) for f in found[:500]],
        "truncated": len(found) > 500,
    }


@app.post("/api/batches")
async def create_batch(payload: FolderRequest) -> dict:
    """Ставит в очередь все найденные видео. Конспекты лягут рядом с ними."""
    if payload.summarize_notes:
        try:
            docs.check_provider_ready(payload.summary_provider)
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    try:
        root = scan.resolve_root(payload.path)
        found = await asyncio.to_thread(scan.walk, root, payload.recursive, payload.slides)
    except scan.ScanError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    pending = [f for f in found if payload.overwrite or not f.done]
    if not pending:
        raise HTTPException(
            status_code=400,
            detail="Нечего обрабатывать: видео не найдены или уже все обработаны",
        )

    batch_id = f"b{int(time.time())}{uuid.uuid4().hex[:4]}"
    for item in pending:
        job_id = scan.job_id_for(item.path)
        db.create_job(
            job_id,
            item.path.name,
            item.size,
            source_path=str(item.path),
            output_dir=str(item.path.parent),
            output_stem=item.path.stem,
            batch_id=batch_id,
            options=_options_json(
                payload.slides, payload.sensitivity, payload.min_seconds,
                engine=payload.engine,
                summarize_enabled=payload.summarize_notes,
                summary_provider=payload.summary_provider,
                summary_preset=payload.summary_preset,
            ),
        )
        jobs.enqueue(job_id)

    log.info("Пакет %s: %d файлов из %s", batch_id, len(pending), root)
    return {"batch": jobs.batch_summary(batch_id), "root": str(root)}


@app.get("/api/batches/{batch_id}")
async def get_batch(batch_id: str) -> dict:
    summary = jobs.batch_summary(batch_id)
    if summary["total"] == 0:
        raise HTTPException(status_code=404, detail="Пакет не найден")
    return {
        "batch": summary,
        "jobs": [jobs.snapshot(j["id"]) for j in db.list_batch_jobs(batch_id)],
    }


@app.post("/api/batches/{batch_id}/cancel")
async def cancel_batch(batch_id: str) -> dict:
    summary = jobs.batch_summary(batch_id)
    if summary["total"] == 0:
        raise HTTPException(status_code=404, detail="Пакет не найден")
    removed = db.cancel_batch(batch_id)
    log.info("Пакет %s отменён, снято с очереди %d задач", batch_id, removed)
    return {"cancelled": removed, "batch": jobs.batch_summary(batch_id)}


@app.get("/api/jobs")
async def list_jobs() -> dict:
    return {"jobs": [jobs.snapshot(j["id"]) for j in db.list_jobs()]}


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str) -> dict:
    return {"job": _require_job(job_id)}


@app.post("/api/jobs/{job_id}/retry")
async def retry_job(job_id: str) -> dict:
    _require_job(job_id)
    jobs.enqueue(job_id)
    return {"job": jobs.snapshot(job_id)}


@app.post("/api/jobs/{job_id}/summarize")
async def summarize_job(job_id: str, payload: SummarizeRequest) -> dict:
    """Собирает или пересобирает AI-конспект для уже расшифрованной задачи без повторного ASR."""
    _require_job(job_id)
    try:
        docs.check_provider_ready(payload.provider)
        res = await jobs.summarize_existing(job_id, payload.provider, payload.preset)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "job": jobs.snapshot(job_id),
        "summary": {
            "provider": res["provider"],
            "model": res["model"],
            "preset": res["preset"],
            "used_slides": res["used_slides"],
            "tokens_in": res["tokens_in"],
            "tokens_out": res["tokens_out"],
        },
    }


@app.delete("/api/jobs/{job_id}")
async def delete_job(job_id: str) -> dict:
    """Убирает задачу из списка.

    Трогаем только рабочий каталог сервиса. Конспекты, положенные рядом с видео
    пользователя, остаются на месте: удалять чужие файлы по нажатию «Удалить»
    в списке задач — не то, чего от этой кнопки ждут.
    """
    _require_job(job_id)
    directory = job_dir(job_id)
    if directory.is_dir():
        shutil.rmtree(directory, ignore_errors=True)
    db.delete_job(job_id)
    return {"deleted": job_id}


@app.get("/api/jobs/{job_id}/events")
async def job_events(job_id: str) -> StreamingResponse:
    _require_job(job_id)

    async def stream():
        queue = jobs.subscribe(job_id)
        try:
            current = jobs.snapshot(job_id)
            if current:
                yield _sse(current)
                if current["status"] in ("done", "failed"):
                    return
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=15.0)
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"  # держим соединение живым
                    continue
                yield _sse(event)
                if event.get("status") in ("done", "failed"):
                    return
        finally:
            jobs.unsubscribe(job_id, queue)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/jobs/{job_id}/files/{kind}")
async def download(job_id: str, kind: str) -> FileResponse:
    """Отдаёт артефакт по типу (txt/srt/json/md/bundle и др.) с исходным именем файла.

    Путь собирается на сервере из записи задачи, поэтому склеить путь из ввода
    пользователя невозможно — обход каталогов исключён по построению.
    """
    job = _require_job(job_id)
    if kind == "bundle":
        path = await asyncio.to_thread(jobs.bundle, job)
        if path is None or not path.is_file():
            raise HTTPException(status_code=404, detail="Файлы ещё не готовы")
        return FileResponse(path, media_type="application/zip", filename=jobs.download_filename(job, "bundle"))

    media_type = ARTIFACT_KINDS.get(kind)
    if media_type is None:
        raise HTTPException(status_code=404, detail="Неизвестный формат")

    path = jobs.artifact_path(job, kind)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Файл ещё не готов")
    return FileResponse(path, media_type=media_type, filename=jobs.download_filename(job, kind))



# --- Документы (PDF → Marker → DeepSeek) ------------------------------------


class KeyPayload(BaseModel):
    key: str = Field(default="", max_length=300)
    provider: str = Field(default="deepseek", pattern="^(deepseek|openrouter)$")


class CustomVlmPayload(BaseModel):
    url: str = Field(default="", max_length=500)
    model: str = Field(default="", max_length=200)
    key: str | None = Field(default=None, max_length=300)
    name: str = Field(default="", max_length=80)


@app.get("/api/docs/status")
async def docs_status() -> dict:
    return {"marker_ready": docs.marker_ready(), "has_key": bool(docs.get_key()),
            "key_from_env": bool(os.environ.get("DEEPSEEK_API_KEY")), "model": docs.MODEL,
            "has_or_key": bool(docs.get_or_key()), "or_key_from_env": bool(os.environ.get("OPENROUTER_API_KEY")),
            "vlm_model": docs.VLM_MODEL, "vlm_name": docs.VLM_NAME, "key_sources": docs.key_sources(),
            "custom_vlm": docs.custom_vlm_public(),
            "proxy": {"file": str(PROXY_FILE), "exists": PROXY_FILE.is_file(), "active": config.proxy_label()}}


@app.post("/api/docs/key")
async def docs_set_key(payload: KeyPayload) -> dict:
    if payload.provider == "openrouter":
        docs.set_or_key(payload.key.strip())
    else:
        docs.set_key(payload.key.strip())
    return {"has_key": bool(docs.get_key()), "has_or_key": bool(docs.get_or_key())}


@app.post("/api/docs/custom-vlm")
async def docs_set_custom_vlm(payload: CustomVlmPayload) -> dict:
    try:
        docs.set_custom_vlm(payload.url, payload.model, payload.key, payload.name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"custom_vlm": docs.custom_vlm_public()}


@app.get("/api/docs")
async def docs_list() -> dict:
    return {"docs": docs.list_docs()}


@app.post("/api/docs")
async def docs_upload(file: UploadFile, plan_file: UploadFile | None = None, check: bool = False,
                      force_ocr: bool = False, brief: bool = True, langs: str = "",
                      auto_plan: bool = True, check_engine: str = "deepseek") -> JSONResponse:
    ensure_dirs()
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Нужен PDF")
    if check_engine not in ("deepseek", "qwen", "deepseek_vl", "custom"):
        raise HTTPException(status_code=400, detail="Неизвестный способ проверки")
    if check:
        try:
            docs.check_provider_ready(check_engine)
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not re.fullmatch(r"[A-Za-z,]{0,40}", langs):
        raise HTTPException(status_code=400, detail="Некорректный список языков")
    plan_text = ""
    if plan_file is not None and plan_file.filename:
        raw = await plan_file.read(200_001)
        if len(raw) > 200_000:
            raise HTTPException(status_code=400, detail="plan.json слишком большой")
        try:
            plan_text = raw.decode("utf-8-sig")
            pdfplan.validate_plan(json.loads(plan_text))
        except (ValueError, UnicodeDecodeError) as e:
            raise HTTPException(status_code=400, detail=f"plan.json: {e}")
    tmp = UPLOADS_DIR / f"doc-{uuid.uuid4().hex}.pdf"
    digest, size = hashlib.sha256(), 0
    try:
        with tmp.open("wb") as fh:
            while chunk := await file.read(settings.upload_chunk):
                digest.update(chunk); fh.write(chunk); size += len(chunk)
    except Exception:
        tmp.unlink(missing_ok=True); raise
    if size == 0:
        tmp.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Пустой файл")
    with tmp.open("rb") as fh:
        if fh.read(5) != b"%PDF-":
            tmp.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="Это не PDF")
    doc_id = digest.hexdigest()[:12]
    plan_mode = "custom" if plan_text else ("auto" if auto_plan else "off")
    opts = {"check": check, "force_ocr": force_ocr, "brief": brief, "langs": langs, "plan": plan_mode}
    if check and check_engine in docs.VISION_ENGINES:
        opts["check_engine"] = check_engine
    if plan_text:
        opts["plan_sha"] = hashlib.sha256(plan_text.encode()).hexdigest()[:10]
    old = docs.snapshot(doc_id)
    if old and old["status"] in ("queued", "running"):
        tmp.unlink(missing_ok=True)
        return JSONResponse({"doc": old, "cached": True})
    if old and old["status"] == "done" and old["opts"] == opts:
        tmp.unlink(missing_ok=True)
        return JSONResponse({"doc": old, "cached": True})
    d = docs.DOCS_DIR / doc_id
    d.mkdir(parents=True, exist_ok=True)
    os.replace(tmp, d / "source.pdf")
    if plan_text:
        (d / "plan.json").write_text(plan_text, encoding="utf-8")
    elif plan_mode == "off":
        (d / "plan.json").unlink(missing_ok=True)
    docs.create(doc_id, Path(file.filename).name, size, opts)
    docs.enqueue(doc_id)
    return JSONResponse({"doc": docs.snapshot(doc_id), "cached": False}, status_code=201)


@app.get("/api/docs/{doc_id}")
async def docs_get(doc_id: str) -> dict:
    snap = docs.snapshot(doc_id)
    if snap is None:
        raise HTTPException(status_code=404, detail="Документ не найден")
    return {"doc": snap}


@app.post("/api/docs/{doc_id}/retry")
async def docs_retry(doc_id: str) -> dict:
    if docs.snapshot(doc_id) is None:
        raise HTTPException(status_code=404, detail="Документ не найден")
    docs.enqueue(doc_id)
    return {"doc": docs.snapshot(doc_id)}


@app.delete("/api/docs/{doc_id}")
async def docs_delete(doc_id: str) -> dict:
    if docs.snapshot(doc_id) is None:
        raise HTTPException(status_code=404, detail="Документ не найден")
    docs.remove(doc_id)
    return {"deleted": doc_id}


@app.get("/api/docs/{doc_id}/files/{kind}")
async def docs_file(doc_id: str, kind: str) -> FileResponse:
    path = docs.artifact(doc_id, kind)
    if path is None or not path.is_file():
        raise HTTPException(status_code=404, detail="Файл не найден")
    snap = docs.snapshot(doc_id)
    stem = Path(snap["filename"]).stem if snap else doc_id
    if kind == "bundle":
        return FileResponse(path, filename=f"{stem}.zip", media_type="application/zip")
    ext = ".json" if path.suffix == ".json" else ".md"
    return FileResponse(path, filename=f"{stem}{'' if kind == 'md' else '.' + kind}{ext}",
                        media_type="application/json" if ext == ".json" else "text/markdown; charset=utf-8")


# Статика монтируется последней, чтобы не перехватывать /api/*.
app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")


def run() -> None:
    import uvicorn

    uvicorn.run(app, host=settings.host, port=settings.port, log_level="info")


if __name__ == "__main__":
    run()
