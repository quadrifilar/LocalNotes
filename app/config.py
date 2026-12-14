"""Пути, настройки и детект окружения."""

from __future__ import annotations

import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
ROOT_DIR = APP_DIR.parent
WEB_DIR = ROOT_DIR / "web"
BIN_DIR = ROOT_DIR / "bin"


def _default_home() -> Path:
    """Рабочий каталог для задач.

    На Windows держим его коротким и в корне диска: пути внутри job-каталога
    складываются из хеша и имени файла, и вместе с длинным путём до проекта
    легко упереться в лимит MAX_PATH = 260.
    """
    env = os.environ.get("LOCALNOTES_HOME")
    if env:
        return Path(env)
    if sys.platform == "win32":
        return Path(os.environ.get("SystemDrive", "C:") + "\\") / "localnotes"
    return ROOT_DIR / "data"


def _default_keys_file() -> Path:
    """Файл с API-ключами (KEY=value). Хранится вне папки проекта, чтобы не смешивать секреты с кодом."""
    env = os.environ.get("LOCALNOTES_KEYS")
    if env:
        return Path(env)
    if sys.platform == "win32":
        return Path(os.environ.get("USERPROFILE", str(Path.home()))) / ".localnotes" / "keys.env"
    return Path(os.environ.get("XDG_CONFIG_HOME", str(Path.home() / ".config"))) / "localnotes" / "keys.env"


def _default_proxy_file() -> Path:
    """Файл настроек прокси для обращений к OpenRouter (PROXY_HOST/PORT/USER/PASS)."""
    env = os.environ.get("LOCALNOTES_PROXY")
    if env:
        return Path(env)
    if sys.platform == "win32":
        primary = Path(os.environ.get("USERPROFILE", str(Path.home()))) / ".localnotes" / "proxy.env"
        legacy = Path("C:/bin/proxy.env")
        return legacy if not primary.is_file() and legacy.is_file() else primary
    return Path(os.environ.get("XDG_CONFIG_HOME", str(Path.home() / ".config"))) / "localnotes" / "proxy.env"


HOME_DIR = _default_home()
KEYS_FILE = _default_keys_file()
PROXY_FILE = _default_proxy_file()
JOBS_DIR = HOME_DIR / "jobs"
UPLOADS_DIR = HOME_DIR / "uploads"
DB_PATH = HOME_DIR / "localnotes.db"


def ffmpeg_binary(name: str = "ffmpeg") -> str:
    """Путь к ffmpeg/ffprobe: сначала бандл в bin/, потом системный PATH."""
    exe = f"{name}.exe" if sys.platform == "win32" else name
    bundled = BIN_DIR / exe
    if bundled.is_file():
        return str(bundled)
    found = shutil.which(name)
    if found:
        return found
    raise RuntimeError(
        f"Не найден {name}. Положи статическую сборку в {BIN_DIR} "
        f"или добавь ffmpeg в PATH."
    )


@dataclass(frozen=True)
class Settings:
    # ASR
    asr_engine: str = os.environ.get("LOCALNOTES_ASR_ENGINE", "whisper").strip().lower() or "whisper"
    model_size: str = os.environ.get("LOCALNOTES_MODEL", "large-v3")
    gigaam_model: str = os.environ.get("LOCALNOTES_GIGAAM_MODEL", "gigaam-v4-e2e-rnnt")
    gigaam_ctc_model: str = os.environ.get("LOCALNOTES_GIGAAM_CTC_MODEL", "gigaam-v4-e2e-ctc")
    gigaam_quantization: str | None = os.environ.get("LOCALNOTES_GIGAAM_QUANT") or None
    gigaam_batch_size: int = int(os.environ.get("LOCALNOTES_GIGAAM_BATCH_SIZE", "0"))  # 0 = авто по VRAM
    gigaam_max_speech_s: float = float(os.environ.get("LOCALNOTES_GIGAAM_MAX_SPEECH", "0"))  # 0 = авто по VRAM
    language: str = os.environ.get("LOCALNOTES_LANGUAGE", "ru")
    beam_size: int = int(os.environ.get("LOCALNOTES_BEAM_SIZE", "5"))
    # device/compute_type/batch_size подбираются в gpu.profile() под объём
    # видеопамяти, но каждый можно форсировать переменной окружения.
    device: str | None = os.environ.get("LOCALNOTES_DEVICE") or None
    compute_type: str | None = os.environ.get("LOCALNOTES_COMPUTE_TYPE") or None
    batch_size: int = int(os.environ.get("LOCALNOTES_BATCH_SIZE", "0"))  # 0 = авто
    cpu_threads: int = int(os.environ.get("LOCALNOTES_CPU_THREADS", "0"))  # 0 = авто

    # Аудио для распознавания: Whisper всё равно ресемплит в 16 kHz mono float,
    # поэтому кодируем без потерь и без лишнего кодека.
    sample_rate: int = 16000

    # HTTP
    host: str = os.environ.get("LOCALNOTES_HOST", "127.0.0.1")
    port: int = int(os.environ.get("LOCALNOTES_PORT", "8420"))
    upload_chunk: int = 1 << 20  # 1 МБ — стримим тело запроса на диск


settings = Settings()

VIDEO_SUFFIXES = {
    ".mp4", ".mkv", ".avi", ".mov", ".webm", ".m4v", ".wmv", ".flv", ".ts", ".mpg", ".mpeg",
    ".mp3", ".m4a", ".wav", ".flac", ".ogg", ".opus", ".aac", ".wma",
}

# Что кладём рядом с видео: расширение → mime для отдачи по HTTP.
ARTIFACT_KINDS: dict[str, str] = {
    "txt": "text/plain; charset=utf-8",
    "srt": "application/x-subrip; charset=utf-8",
    "json": "application/json; charset=utf-8",
    "md": "text/markdown; charset=utf-8",
    "html": "text/html; charset=utf-8",
    "summary.md": "text/markdown; charset=utf-8",
    "summary.html": "text/html; charset=utf-8",
    "slides.pdf": "application/pdf",
    "slides.zip": "application/zip",
    "slides.json": "application/json; charset=utf-8",
}

# Формат считается обязательным, если без него задача не считается выполненной.
# notes.md появится в Фазе 2 и пока в набор не входит.
REQUIRED_KINDS = ("txt", "srt", "json")

# Каталоги, в которые при обходе папки лезть бессмысленно.
SKIP_DIRS = {
    ".git", ".svn", ".hg", "node_modules", "__pycache__", ".venv", "venv",
    "$RECYCLE.BIN", "System Volume Information", ".Trash-1000",
}


def ensure_dirs() -> None:
    for d in (HOME_DIR, JOBS_DIR, UPLOADS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def job_dir(job_id: str) -> Path:
    return JOBS_DIR / job_id


def load_proxy() -> str | None:
    """URL прокси из proxy.env (http://user:pass@host:port) или None, если файла нет.

    Файл есть, но настроен неверно — ошибка (запрос не должен тихо уйти в обход прокси).
    Формат: PROXY_HOST=, PROXY_PORT=, PROXY_USER=, PROXY_PASS= (логин и пароль необязательны).
    """
    from urllib.parse import quote

    try:
        text = PROXY_FILE.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return None
    except OSError as e:
        raise RuntimeError(f"не читается файл прокси {PROXY_FILE}: {e}") from e
    cfg: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        v = v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
            v = v[1:-1]
        cfg[k.strip().removeprefix("export ").strip()] = v
    host, port = cfg.get("PROXY_HOST", ""), cfg.get("PROXY_PORT", "")
    if not host or not port.isdigit():
        raise RuntimeError(f"в {PROXY_FILE} нужны PROXY_HOST и числовой PROXY_PORT")
    user, pw = cfg.get("PROXY_USER", ""), cfg.get("PROXY_PASS", "")
    auth = f"{quote(user, safe='')}:{quote(pw, safe='')}@" if user else ""
    return f"http://{auth}{host}:{port}"


def proxy_label() -> str:
    """host:port для интерфейса (без логина и пароля); пусто, если прокси не настроен или файл неверен."""
    try:
        url = load_proxy()
    except RuntimeError:
        return ""
    return url.rsplit("@", 1)[-1].removeprefix("http://") if url else ""
