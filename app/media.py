"""Обёртки над ffmpeg/ffprobe.

Все вызовы идут списком аргументов и без shell=True: имена файлов приходят от
пользователя и содержат пробелы, кириллицу и что угодно ещё.
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from app.config import ffmpeg_binary, settings

log = logging.getLogger(__name__)

ProgressCallback = Callable[[float], None]

# На Windows не даём консольным окнам всплывать при каждом вызове.
_CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0


class MediaError(RuntimeError):
    pass


def probe(path: Path) -> dict:
    """Длительность и наличие звуковой дорожки."""
    cmd = [
        ffmpeg_binary("ffprobe"),
        "-v", "error",
        "-show_entries", "format=duration",
        "-show_entries", "stream=index,codec_type,codec_name",
        "-of", "json",
        str(path),
    ]
    proc = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
        creationflags=_CREATE_NO_WINDOW,
    )
    if proc.returncode != 0:
        raise MediaError(f"ffprobe не смог прочитать файл: {proc.stderr.strip()[:400]}")

    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise MediaError(f"Не разобрать вывод ffprobe: {exc}") from exc

    streams = data.get("streams", [])
    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    if not has_audio:
        raise MediaError("В файле нет звуковой дорожки — распознавать нечего")

    duration = float(data.get("format", {}).get("duration") or 0.0)
    return {"duration": duration, "has_audio": has_audio, "streams": streams}


def extract_audio(
    src: Path,
    dst: Path,
    duration: float = 0.0,
    on_progress: ProgressCallback | None = None,
) -> Path:
    """Извлекает дорожку в WAV 16 kHz mono PCM.

    Промежуточный mp3 здесь был бы вредом: Whisper всё равно ресемплит вход в
    16 kHz mono float, так что кодирование в lossy-формат — это потеря качества
    и лишнее время на кодек ради ничего.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_binary("ffmpeg"),
        "-nostdin",
        "-hide_banner",
        "-loglevel", "error",
        "-progress", "pipe:1",
        "-i", str(src),
        "-vn",
        "-ac", "1",
        "-ar", str(settings.sample_rate),
        "-c:a", "pcm_s16le",
        "-y", str(dst),
    ]

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=_CREATE_NO_WINDOW,
    )

    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.strip()
        if not line.startswith("out_time_us=") or duration <= 0 or on_progress is None:
            continue
        raw = line.partition("=")[2]
        if not raw.isdigit():
            continue  # ffmpeg пишет "N/A", пока не начал обработку
        done = int(raw) / 1_000_000
        on_progress(min(done / duration, 1.0))

    stderr = proc.stderr.read() if proc.stderr else ""
    if proc.wait() != 0:
        raise MediaError(f"ffmpeg не смог извлечь звук: {stderr.strip()[:400]}")

    if not dst.is_file() or dst.stat().st_size == 0:
        raise MediaError("ffmpeg отработал, но файл со звуком пустой")

    if on_progress is not None:
        on_progress(1.0)
    return dst
