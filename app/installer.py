"""Ленивая (по требованию) установка зависимостей инструментов LocalNotes.

Вместо скачивания гигабайт пакетов при первом запуске каждый инструмент
устанавливается ровно в момент первого использования:
  - whisper: faster-whisper (+ nvidia-cublas/cudnn-cu12 при наличии NVIDIA)
  - gigaam:  onnx-asr + onnxruntime-gpu (NVIDIA) / onnxruntime-directml (Win) / onnxruntime
  - marker:  изолированное окружение envs/marker (Python 3.10–3.12 + torch + marker-pdf + pymupdf)
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import urllib.request
import zipfile
from collections.abc import Callable
from pathlib import Path

from app import gpu
from app.config import BIN_DIR, ROOT_DIR

log = logging.getLogger(__name__)

StatusCallback = Callable[[str], None]

_CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0

_pip_lock = threading.Lock()
_marker_lock = threading.Lock()

MARKER_ENV = ROOT_DIR / "envs" / "marker"
MARKER_PY = MARKER_ENV / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
MARKER_READY_FILE = MARKER_ENV / ".ready"
UV_EXE = BIN_DIR / ("uv.exe" if sys.platform == "win32" else "uv")
UV_PYTHON_DIR = ROOT_DIR / "envs" / "python"


# --- Проверки готовности ----------------------------------------------------


def whisper_ready() -> bool:
    return importlib.util.find_spec("faster_whisper") is not None


def gigaam_ready() -> bool:
    return importlib.util.find_spec("onnx_asr") is not None


def marker_ready() -> bool:
    if not MARKER_PY.is_file():
        return False
    if MARKER_READY_FILE.is_file():
        return True
    # Совместимость с ранее созданными окружениями envs/marker без файла .ready
    site = MARKER_ENV / ("Lib/site-packages" if sys.platform == "win32" else "")
    if sys.platform == "win32":
        return (site / "marker").is_dir()
    return any((MARKER_ENV / "lib").glob("python*/site-packages/marker"))


def _has_nvidia() -> bool:
    name, _vram = gpu.query_gpu()
    return bool(name)


def _is_x86_64() -> bool:
    return platform.machine().lower() in ("x86_64", "amd64")


# --- Вспомогательный запуск pip ---------------------------------------------


def _run(cmd: list[str], *, env: dict[str, str] | None = None, timeout: int = 1800) -> None:
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=timeout,
        creationflags=_CREATE_NO_WINDOW,
    )
    if proc.returncode != 0:
        tail = "\n".join((proc.stderr or proc.stdout or "").strip().splitlines()[-12:])
        raise RuntimeError(f"Команда завершилась с кодом {proc.returncode}:\n{tail}")


def _pip(args: list[str], py: str | Path = sys.executable, timeout: int = 1800) -> None:
    env = {**os.environ, "PYTHONUTF8": "1", "PIP_DISABLE_PIP_VERSION_CHECK": "1"}
    _run([str(py), "-m", "pip", *args], env=env, timeout=timeout)


def _installed_dist(name: str) -> bool:
    import importlib.metadata

    try:
        importlib.metadata.distribution(name)
        return True
    except importlib.metadata.PackageNotFoundError:
        return False


def _ensure_onnx_runtime_pkg(on_status: StatusCallback | None = None) -> None:
    """Ставит оптимальный пакет onnxruntime (CUDA / DirectML / CPU) без конфликта с CPU-пакетом."""
    has_nv = _has_nvidia()
    if has_nv and (sys.platform == "win32" or (sys.platform.startswith("linux") and _is_x86_64())):
        if _installed_dist("onnxruntime-gpu") and not _installed_dist("onnxruntime"):
            return
        if on_status:
            on_status("Устанавливаю ONNX Runtime CUDA для видеокарты NVIDIA…")
        log.info("Устанавливаю onnxruntime-gpu[cuda,cudnn] для NVIDIA GPU")
        subprocess.run(
            [sys.executable, "-m", "pip", "uninstall", "-y", "onnxruntime", "onnxruntime-directml"],
            capture_output=True, creationflags=_CREATE_NO_WINDOW,
        )
        try:
            _pip(["install", "--upgrade", "onnxruntime-gpu[cuda,cudnn]>=1.19,<2"])
            return
        except RuntimeError:
            try:
                _pip(["install", "--upgrade", "onnxruntime-gpu>=1.19,<2", "nvidia-cuda-runtime-cu12", "nvidia-cufft-cu12"])
                return
            except RuntimeError as exc:
                log.warning("Не удалось поставить onnxruntime-gpu (%s), ставлю CPU onnxruntime", exc)
                _pip(["install", "onnxruntime>=1.19,<2"])
                return

    if sys.platform == "win32" and not has_nv:
        if _installed_dist("onnxruntime-directml") and not _installed_dist("onnxruntime"):
            return
        if on_status:
            on_status("Устанавливаю ONNX Runtime DirectML для GPU…")
        log.info("Устанавливаю onnxruntime-directml для Windows без NVIDIA")
        subprocess.run(
            [sys.executable, "-m", "pip", "uninstall", "-y", "onnxruntime", "onnxruntime-gpu"],
            capture_output=True, creationflags=_CREATE_NO_WINDOW,
        )
        try:
            _pip(["install", "--upgrade", "onnxruntime-directml>=1.19,<2"])
            return
        except RuntimeError as exc:
            log.warning("Не удалось поставить onnxruntime-directml (%s), ставлю CPU onnxruntime", exc)
            _pip(["install", "onnxruntime>=1.19,<2"])
            return

    if not _installed_dist("onnxruntime"):
        _pip(["install", "onnxruntime>=1.19,<2"])


# --- Whisper (по требованию) ------------------------------------------------


def ensure_whisper(on_status: StatusCallback | None = None, *, upgrade: bool = False) -> None:
    """Устанавливает faster-whisper (+ CUDA-рантайм при наличии NVIDIA) перед первым запуском."""
    with _pip_lock:
        if whisper_ready() and not upgrade:
            return
        had_ort_gpu = _installed_dist("onnxruntime-gpu")
        had_ort_dml = _installed_dist("onnxruntime-directml")

        pkgs = ["faster-whisper>=1.1.0"]
        if _has_nvidia() and (sys.platform == "win32" or (sys.platform.startswith("linux") and _is_x86_64())):
            pkgs += ["nvidia-cublas-cu12", "nvidia-cudnn-cu12"]
            msg = "Устанавливаю faster-whisper и CUDA-рантайм (~1 ГБ, разовая операция)…"
        else:
            msg = "Устанавливаю faster-whisper (разовая операция)…"

        if on_status:
            on_status(msg)
        log.info("Устанавливаю пакеты Whisper: %s", ", ".join(pkgs))
        args = ["install", *(["--upgrade"] if upgrade else []), *pkgs]
        _pip(args)

        # faster-whisper тянет CPU-only onnxruntime — если до этого стоял GPU-провайдер для GigaAM, восстановим его.
        if had_ort_gpu or had_ort_dml:
            _ensure_onnx_runtime_pkg(on_status)

        importlib.invalidate_caches()
        gpu.reset_profiles()


# --- GigaAM v4 (по требованию) ----------------------------------------------


def ensure_gigaam(on_status: StatusCallback | None = None, *, upgrade: bool = False) -> None:
    """Устанавливает onnx-asr и оптимальный onnxruntime (CUDA/DirectML/CPU) перед первым запуском."""
    with _pip_lock:
        if gigaam_ready() and not upgrade:
            return
        if on_status:
            on_status("Устанавливаю GigaAM v4 (onnx-asr, разовая операция)…")
        log.info("Устанавливаю пакеты GigaAM (onnx-asr[hub])")
        args = ["install", *(["--upgrade"] if upgrade else []), "onnx-asr[hub]>=0.10.0"]
        _pip(args)
        _ensure_onnx_runtime_pkg(on_status)

        importlib.invalidate_caches()
        gpu.reset_profiles()


# --- Портативный uv (для создания envs/marker на Python 3.11) ---------------


def _uv_download_url() -> str:
    arch = platform.machine().lower()
    if sys.platform == "win32":
        a = "aarch64" if arch in ("arm64", "aarch64") else "x86_64"
        return f"https://github.com/astral-sh/uv/releases/latest/download/uv-{a}-pc-windows-msvc.zip"
    if sys.platform.startswith("linux"):
        a = "aarch64" if arch in ("arm64", "aarch64") else "x86_64"
        return f"https://github.com/astral-sh/uv/releases/latest/download/uv-{a}-unknown-linux-musl.tar.gz"
    if sys.platform == "darwin":
        a = "aarch64" if arch in ("arm64", "aarch64") else "x86_64"
        return f"https://github.com/astral-sh/uv/releases/latest/download/uv-{a}-apple-darwin.tar.gz"
    raise RuntimeError(f"Автозагрузка uv не поддерживается для {sys.platform}/{arch}")


def ensure_uv() -> Path:
    """Возвращает путь к bin/uv(.exe), при необходимости скачивает его."""
    if UV_EXE.is_file():
        return UV_EXE
    found = shutil.which("uv")
    if found:
        return Path(found)

    url = _uv_download_url()
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    suffix = ".zip" if url.endswith(".zip") else ".tar.gz"
    fd, tmp_name = tempfile.mkstemp(prefix="uv-dl-", suffix=suffix, dir=BIN_DIR)
    os.close(fd)
    tmp_path = Path(tmp_name)
    target_name = "uv.exe" if sys.platform == "win32" else "uv"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "LocalNotes/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, tmp_path.open("wb") as fh:
            shutil.copyfileobj(resp, fh)
        out_tmp = UV_EXE.with_suffix(UV_EXE.suffix + ".tmp")
        extracted = False
        try:
            if suffix == ".zip":
                with zipfile.ZipFile(tmp_path) as zf:
                    for info in zf.infolist():
                        if not info.is_dir() and Path(info.filename).name == target_name:
                            with zf.open(info) as src, out_tmp.open("wb") as dst:
                                shutil.copyfileobj(src, dst)
                            extracted = True
                            break
            else:
                with tarfile.open(tmp_path, mode="r:*") as tf:
                    for m in tf.getmembers():
                        if m.isfile() and Path(m.name).name == target_name:
                            src = tf.extractfile(m)
                            if src is not None:
                                with src, out_tmp.open("wb") as dst:
                                    shutil.copyfileobj(src, dst)
                                extracted = True
                                break
            if not extracted:
                raise RuntimeError("В архиве uv не найден исполняемый файл")
            if sys.platform != "win32":
                os.chmod(out_tmp, 0o755)
            os.replace(out_tmp, UV_EXE)
        finally:
            out_tmp.unlink(missing_ok=True)
    finally:
        tmp_path.unlink(missing_ok=True)
    return UV_EXE


# --- Marker (изолированное окружение envs/marker, по требованию) ------------


def ensure_marker(on_status: StatusCallback | None = None, *, upgrade: bool = False) -> Path:
    """Создаёт envs/marker и ставит torch + marker-pdf 1.x + pymupdf перед первым PDF."""
    with _marker_lock:
        if marker_ready() and not upgrade:
            return MARKER_PY

        MARKER_ENV.parent.mkdir(parents=True, exist_ok=True)
        if not MARKER_PY.is_file():
            if on_status:
                on_status("Устанавливаю Marker: создаю изолированное окружение Python…")
            log.info("Создаю окружение Marker в %s", MARKER_ENV)
            if (3, 10) <= sys.version_info < (3, 13):
                try:
                    _run([sys.executable, "-m", "venv", str(MARKER_ENV)], timeout=300)
                except RuntimeError:
                    shutil.rmtree(MARKER_ENV, ignore_errors=True)
            if not MARKER_PY.is_file():
                uv = ensure_uv()
                env = {**os.environ, "UV_PYTHON_INSTALL_DIR": str(UV_PYTHON_DIR)}
                _run([str(uv), "venv", "--python", "3.11", "--seed", str(MARKER_ENV)], env=env, timeout=600)

        if not MARKER_PY.is_file():
            raise RuntimeError("Не удалось создать виртуальное окружение для Marker (нужен Python 3.10–3.12)")

        if on_status:
            on_status("Устанавливаю Marker (1/3): обновляю pip и setuptools…")
        _pip(["install", "--upgrade", "pip", "setuptools", "wheel"], py=MARKER_PY, timeout=600)

        has_nv = _has_nvidia()
        if on_status:
            on_status(
                "Устанавливаю Marker (2/3): скачиваю PyTorch "
                + ("с CUDA 12.6 (~2.5 ГБ, разовая операция)…" if has_nv else "(~1 ГБ, разовая операция)…")
            )
        torch_args = ["install", *(["--upgrade"] if upgrade else []), "torch", "torchvision"]
        if has_nv and (sys.platform == "win32" or (sys.platform.startswith("linux") and _is_x86_64())):
            torch_args += ["--index-url", "https://download.pytorch.org/whl/cu126"]
        log.info("Устанавливаю PyTorch в envs/marker (NVIDIA=%s)", has_nv)
        _pip(torch_args, py=MARKER_PY, timeout=2400)

        if on_status:
            on_status("Устанавливаю Marker (3/3): ставлю marker-pdf и pymupdf…")
        log.info("Устанавливаю marker-pdf и pymupdf в envs/marker")
        _pip(["install", *(["--upgrade"] if upgrade else []), "marker-pdf>=1.8,<2", "pymupdf"], py=MARKER_PY, timeout=1800)

        MARKER_READY_FILE.write_text("ok\n", encoding="utf-8")
        log.info("Окружение Marker готово: %s", MARKER_PY)
        return MARKER_PY


def update_installed() -> None:
    """Обновляет только те опциональные инструменты, которые уже установлены (для --update)."""
    if whisper_ready():
        print("=== Обновляю Whisper ===")
        ensure_whisper(upgrade=True)
    if gigaam_ready():
        print("=== Обновляю GigaAM v4 ===")
        ensure_gigaam(upgrade=True)
    if marker_ready():
        print("=== Обновляю Marker ===")
        ensure_marker(upgrade=True)


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--update-installed":
        update_installed()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
