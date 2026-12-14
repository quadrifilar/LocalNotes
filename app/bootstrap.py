"""Автоматическая подготовка бинарников ffmpeg и ffprobe в папке bin/.

Если ffmpeg и ffprobe уже есть в bin/ или системном PATH — ничего не скачивается.
Иначе при первом запуске загружается статическая сборка и в bin/ извлекаются
только ffmpeg и ffprobe (без установки в систему и прав администратора).

Запуск из лаунчера: python -m app.bootstrap
"""

from __future__ import annotations

import logging
import os
import platform
import shutil
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from app.config import BIN_DIR

log = logging.getLogger(__name__)

# Источники статических сборок (содержат оба бинарника: ffmpeg и ffprobe).
WINDOWS_URLS = (
    "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip",
    "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip",
)
LINUX_X64_URLS = (
    "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-linux64-gpl.tar.xz",
)
LINUX_ARM64_URLS = (
    "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-linuxarm64-gpl.tar.xz",
)


def _exe_names() -> tuple[str, str]:
    if sys.platform == "win32":
        return ("ffmpeg.exe", "ffprobe.exe")
    return ("ffmpeg", "ffprobe")


def _found(name: str) -> bool:
    exe = f"{name}.exe" if sys.platform == "win32" else name
    return (BIN_DIR / exe).is_file() or bool(shutil.which(name))


def has_ffmpeg() -> bool:
    """True, если оба бинарника (ffmpeg и ffprobe) уже доступны."""
    return _found("ffmpeg") and _found("ffprobe")


def _candidate_urls() -> tuple[str, ...]:
    if sys.platform == "win32":
        return WINDOWS_URLS
    if sys.platform.startswith("linux"):
        arch = platform.machine().lower()
        if arch in ("x86_64", "amd64"):
            return LINUX_X64_URLS
        if arch in ("aarch64", "arm64"):
            return LINUX_ARM64_URLS
    return ()


def _download(url: str, dst: Path, *, verbose: bool = True) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "LocalNotes/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, dst.open("wb") as fh:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        last_print = 0.0
        while True:
            chunk = resp.read(256 * 1024)
            if not chunk:
                break
            fh.write(chunk)
            done += len(chunk)
            now = time.monotonic()
            if verbose and (now - last_print >= 0.5 or (total and done >= total)):
                if total:
                    pct = min(int(done * 100 / total), 100)
                    msg = f"\rСкачиваю ffmpeg: {done / 1e6:.1f} / {total / 1e6:.1f} МБ ({pct}%)"
                else:
                    msg = f"\rСкачиваю ffmpeg: {done / 1e6:.1f} МБ"
                print(msg, end="", flush=True)
                last_print = now
    if verbose:
        print()


def _extract_binaries(archive: Path, url: str, target_dir: Path) -> list[Path]:
    """Достаёт из архива только ffmpeg и ffprobe, записывая их атомарно в target_dir."""
    wanted = set(_exe_names())
    target_dir.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []

    def _write_stream(name: str, src) -> None:
        out = target_dir / name
        tmp = target_dir / f".{name}.tmp"
        try:
            with tmp.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            if sys.platform != "win32":
                os.chmod(tmp, 0o755)
            os.replace(tmp, out)
            extracted.append(out)
        finally:
            tmp.unlink(missing_ok=True)

    lower = url.lower()
    if lower.endswith(".zip"):
        with zipfile.ZipFile(archive) as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                base = Path(info.filename).name
                if base in wanted:
                    with zf.open(info) as src:
                        _write_stream(base, src)
                    wanted.discard(base)
                    if not wanted:
                        break
    elif lower.endswith((".tar.xz", ".tar.gz", ".tgz")):
        with tarfile.open(archive, mode="r:*") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                base = Path(member.name).name
                if base in wanted:
                    src = tf.extractfile(member)
                    if src is not None:
                        with src:
                            _write_stream(base, src)
                        wanted.discard(base)
                        if not wanted:
                            break
    else:
        raise RuntimeError(f"Неподдерживаемый формат архива: {url}")

    if wanted:
        raise RuntimeError(f"В архиве не найдены файлы: {', '.join(sorted(wanted))}")
    return extracted


def ensure_ffmpeg(*, verbose: bool = True) -> bool:
    """Гарантирует наличие ffmpeg и ffprobe; при необходимости скачивает их в bin/."""
    if has_ffmpeg():
        return True
    if os.environ.get("LOCALNOTES_AUTO_FFMPEG", "1").strip().lower() in ("0", "false", "no"):
        raise RuntimeError(
            f"Не найден ffmpeg/ffprobe (автозагрузка отключена LOCALNOTES_AUTO_FFMPEG=0). "
            f"Положи бинарники в {BIN_DIR} или добавь их в PATH."
        )

    urls = _candidate_urls()
    if not urls:
        hint = "brew install ffmpeg" if sys.platform == "darwin" else "установи пакет ffmpeg"
        raise RuntimeError(f"Не найден ffmpeg/ffprobe. Установи его в систему ({hint}) или положи в {BIN_DIR}.")

    if verbose:
        print("=== ffmpeg не найден — скачиваю статическую сборку в папку bin/ (разовая операция) ===")

    BIN_DIR.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for url in urls:
        suffix = ".zip" if url.lower().endswith(".zip") else ".tar.xz"
        fd, tmp_name = tempfile.mkstemp(prefix="ffmpeg-dl-", suffix=suffix, dir=BIN_DIR)
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            _download(url, tmp_path, verbose=verbose)
            if verbose:
                print("Распаковываю ffmpeg и ffprobe в bin/…")
            _extract_binaries(tmp_path, url, BIN_DIR)
            if has_ffmpeg():
                if verbose:
                    print(f"Готово: ffmpeg установлен в {BIN_DIR}")
                return True
        except (OSError, urllib.error.URLError, zipfile.BadZipFile, tarfile.TarError, RuntimeError) as exc:
            last_err = exc
            log.warning("Не удалось скачать ffmpeg с %s: %s", url, exc)
            if verbose:
                print(f"Не удалось скачать с {url}: {exc}")
        finally:
            tmp_path.unlink(missing_ok=True)

    raise RuntimeError(
        f"Не удалось автоматически скачать ffmpeg ({last_err}). "
        f"Положи ffmpeg и ffprobe вручную в {BIN_DIR} или добавь их в PATH."
    )


def main() -> int:
    try:
        ensure_ffmpeg(verbose=True)
    except Exception as exc:  # noqa: BLE001
        print(f"Ошибка подготовки ffmpeg: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
