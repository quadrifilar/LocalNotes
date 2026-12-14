"""Извлечение слайдов из видео с презентацией.

Алгоритм без нейросетей: ffmpeg отдаёт уменьшенные серые кадры раз в INTERVAL
секунд, соседние кадры сравниваются по долям изменившихся блоков. Новый слайд —
это кадр, заметно отличающийся от предыдущего. Короткие участки (затухания,
анимации, мелькания) отбрасываются, а для каждого устойчивого участка берётся
его ПОСЛЕДНИЙ кадр — после того, как на слайде появились все пункты. Полный
кадр достаётся из исходного видео отдельным вызовом ffmpeg.

Блоки, а не средняя разница по кадру: небольшая картинка докладчика в углу или
мигающий курсор меняют несколько блоков, но не должны считаться новым слайдом.
"""

from __future__ import annotations

import itertools
import logging
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

from app.config import ffmpeg_binary

log = logging.getLogger(__name__)

W, H = 320, 180               # размер кадров для сравнения
BLOCK = 20                    # блок 20×20 → сетка 16×9
PIXEL_THRESHOLD = 28          # на сколько должен измениться пиксель (из 255)
BLOCK_PIXELS = 0.04           # какая доля пикселей блока должна измениться (тонкий текст на белом занимает мало)
PRESETS = {"low": 0.08, "normal": 0.04, "high": 0.02}    # доля изменившихся блоков для «нового слайда»
LIVE_RATE = 0.3               # блок, меняющийся чаще — «живой» (камера, видео, часы): он не считается
LIVE_DECAY = 0.9
PREROLL = 8                   # кадров для начальной оценки живых блоков
AUDIO_SUFFIXES = {".mp3", ".m4a", ".wav", ".flac", ".ogg", ".opus", ".aac", ".wma"}
MAX_WIDTH = 1600
_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0

ProgressCallback = Callable[[float], None]


def changed_blocks(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Матрица 9×16: в каких блоках изменилась заметная часть пикселей."""
    diff = np.abs(a.astype(np.int16) - b.astype(np.int16)) > PIXEL_THRESHOLD
    return diff.reshape(H // BLOCK, BLOCK, W // BLOCK, BLOCK).mean(axis=(1, 3)) > BLOCK_PIXELS


def _frames(source: Path, interval: float):
    """Серые кадры 320×180 раз в interval секунд — потоком, без записи на диск."""
    cmd = [
        ffmpeg_binary("ffmpeg"), "-nostdin", "-hide_banner", "-loglevel", "error",
        "-i", str(source), "-an", "-sn",
        "-vf", f"fps=1/{interval},scale={W}:{H}:flags=area,format=gray",
        "-f", "rawvideo", "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=_NO_WINDOW)
    size = W * H
    assert proc.stdout is not None
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield np.frombuffer(buf, dtype=np.uint8).reshape(H, W)
    finally:
        proc.stdout.close()
        err = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        if proc.returncode not in (0, None, -9) and err.strip():
            log.warning("ffmpeg (кадры): %s", err.strip()[:300])


def detect(
    source: Path, duration: float, on_progress: ProgressCallback | None = None,
    sensitivity: str = "normal", min_seconds: float = 3.0,
) -> list[dict]:
    """Список слайдов: {start, end, grab} в секундах (grab — момент для полного кадра)."""
    tau = PRESETS.get(sensitivity, PRESETS["normal"])
    interval = 1.0 if duration <= 2 * 3600 else 2.0
    total = max(1, int(duration / interval))

    segs: list[dict] = []
    prev = None
    cur: dict | None = None
    # «живые» блоки (камера докладчика, видеовставка): если блок меняется почти
    # в каждом кадре, его изменения не считаются сменой слайда
    activity = np.zeros((H // BLOCK, W // BLOCK))
    stream = _frames(source, interval)
    head = []                                # предварительная оценка «живых» блоков по первым кадрам,
    for frame in stream:                     # иначе камера докладчика разобьёт начало видео
        head.append(frame)
        if len(head) >= PREROLL:
            break
    if len(head) > 1:
        activity = np.mean([changed_blocks(b, a) for a, b in zip(head, head[1:])], axis=0)
    for i, frame in enumerate(itertools.chain(head, stream)):
        if prev is None:
            cur = {"s": i, "e": i, "frame": frame}
        else:
            ch = changed_blocks(frame, prev)
            live = activity > LIVE_RATE
            activity = LIVE_DECAY * activity + (1 - LIVE_DECAY) * ch
            if (ch & ~live).mean() >= tau:
                segs.append(cur)
                cur = {"s": i, "e": i, "frame": frame}
            else:
                cur["e"], cur["frame"] = i, frame
        prev = frame
        if on_progress and i % 20 == 0:
            on_progress(min(i / total, 1.0) * 0.85)
    if cur is not None:
        segs.append(cur)

    # устойчивые участки; последний кадр участка — «слайд после всех анимаций»
    stable = [s for s in segs if (s["e"] - s["s"] + 1) * interval >= min_seconds]
    kept: list[dict] = []
    for s in stable:
        if kept and (changed_blocks(s["frame"], kept[-1]["frame"]) & ~(activity > LIVE_RATE)).mean() < tau / 2:
            kept[-1]["e"], kept[-1]["frame"] = s["e"], s["frame"]      # тот же слайд после паузы
        else:
            kept.append(dict(s))
    slides = []
    for k, s in enumerate(kept):
        start = 0.0 if k == 0 else s["s"] * interval
        slides.append({"start": start, "end": 0.0, "grab": max(0.0, min(s["e"] * interval, max(duration - 0.2, 0.0)))})
    for k, s in enumerate(slides):
        s["end"] = slides[k + 1]["start"] if k + 1 < len(slides) else duration
    return slides


def grab_frame(source: Path, t: float, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_binary("ffmpeg"), "-nostdin", "-hide_banner", "-loglevel", "error",
        "-ss", f"{t:.2f}", "-i", str(source), "-frames:v", "1",
        "-vf", f"scale=w=min({MAX_WIDTH}\\,iw):h=-2", "-q:v", "3", "-y", str(dst),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace", creationflags=_NO_WINDOW)
    if proc.returncode != 0 or not dst.is_file() or dst.stat().st_size == 0:
        raise RuntimeError(f"не удалось взять кадр на {t:.1f} с: {proc.stderr.strip()[:200]}")


def extract(
    source: Path, duration: float, out_dir: Path, on_progress: ProgressCallback | None = None,
    sensitivity: str = "normal", min_seconds: float = 3.0,
) -> list[dict]:
    """Находит слайды и сохраняет их как slide_001.jpg… Возвращает записи со ссылкой на файл."""
    found = detect(source, duration, on_progress, sensitivity, min_seconds)
    for old in out_dir.glob("slide_*.jpg"):
        old.unlink(missing_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    for n, s in enumerate(found, start=1):
        s["index"], s["file"] = n, f"slide_{n:03d}.jpg"
        grab_frame(source, s["grab"], out_dir / s["file"])
        if on_progress:
            on_progress(0.85 + 0.15 * n / len(found))
    return found
