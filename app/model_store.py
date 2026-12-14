"""Скачивание модели Whisper с видимым прогрессом.

Модель large-v3 весит ~3 ГБ, и faster-whisper тянет её молча: в
`faster_whisper.utils.download_model` жёстко прописано `tqdm_class=disabled_tqdm`.
Без этого модуля первый запуск выглядит как зависший сервер.

Поэтому качаем сами через `huggingface_hub.snapshot_download` с теми же
`allow_patterns`, но со своим tqdm-классом, который складывает байты в STATUS.
Если по какой-то причине байтовых баров не будет (меняется бэкенд загрузки —
например hf_xet), подстрахованы замером размера каталога blobs.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

# Отдаётся в /api/system, поэтому только примитивы.
STATUS: dict[str, Any] = {
    "state": "unknown",   # unknown | checking | downloading | ready | failed
    "model": "",
    "downloaded": 0,
    "total": 0,
    "error": None,
}

_lock = threading.Lock()          # один скачивающий одновременно
_progress_lock = threading.Lock()  # STATUS обновляется из потоков tqdm
_local_path: str | None = None

# Те же шаблоны, что и в faster_whisper.utils.download_model.
ALLOW_PATTERNS = [
    "config.json",
    "preprocessor_config.json",
    "model.bin",
    "tokenizer.json",
    "vocabulary.*",
]


def is_ready() -> bool:
    return STATUS["state"] == "ready"


def _format_bytes(value: int) -> str:
    if value >= 2**30:
        return f"{value / 2**30:.1f} ГБ"
    return f"{value / 2**20:.0f} МБ"


def human_progress() -> str:
    """Строка вида «1.4 ГБ из 3.1 ГБ (45%)» для интерфейса."""
    total = STATUS["total"]
    # Счётчик байтов приблизительный, а знаменатель точный: не даём показать >100%.
    done = min(STATUS["downloaded"], total) if total > 0 else STATUS["downloaded"]
    if total > 0:
        percent = min(int(done / total * 100), 100)
        return f"{_format_bytes(done)} из {_format_bytes(total)} ({percent}%)"
    if done > 0:
        return _format_bytes(done)
    return "подготовка…"


def _repo_id(size: str) -> str:
    """`large-v3` → repo на HuggingFace. Готовый repo id (`org/name`) проходит как есть."""
    if "/" in size:
        return size
    try:
        from faster_whisper.utils import _MODELS

        return _MODELS.get(size, size)
    except Exception:  # noqa: BLE001 — приватный атрибут, версии меняются
        return size


def _cache_folder(repo_id: str) -> Path:
    from huggingface_hub.constants import HF_HUB_CACHE

    return Path(HF_HUB_CACHE) / f"models--{repo_id.replace('/', '--')}"


def _blobs_size(folder: Path) -> int:
    """Размер скачанных блобов.

    Считаем только `blobs/` и не идём по симлинкам: в `snapshots/` лежат ссылки
    на те же файлы, и обход всего каталога даёт двойной счёт.
    """
    blobs = folder / "blobs"
    if not blobs.is_dir():
        return 0
    total = 0
    for item in blobs.iterdir():
        try:
            stat = item.stat(follow_symlinks=False)
        except OSError:
            continue  # файл мог исчезнуть между обходом и stat
        total += stat.st_size
    return total


def _remote_size(repo_id: str) -> int:
    """Ожидаемый размер модели по метаданным repo — для знаменателя в процентах."""
    try:
        from huggingface_hub import HfApi

        info = HfApi().model_info(repo_id, files_metadata=True)
    except Exception as exc:  # noqa: BLE001 — без ответа покажем прогресс без процентов
        log.debug("Не удалось узнать размер модели: %s", exc)
        return 0

    import fnmatch

    total = 0
    for sibling in info.siblings or []:
        name = getattr(sibling, "rfilename", "")
        if any(fnmatch.fnmatch(name, pattern) for pattern in ALLOW_PATTERNS):
            total += getattr(sibling, "size", 0) or 0
    return total


def _make_tqdm_class():
    """tqdm, который складывает скачанные байты в STATUS.

    Какие бары создаёт huggingface_hub, зависит от бэкенда загрузки:

    * классический — по одному бару на файл, `unit="B"`, `total` = размер файла;
    * hf_xet — два сводных бара («Downloading bytes» и «Reconstructing»),
      оба с `total=0` и оба прогоняют одну и ту же полезную нагрузку.

    Поэтому: бары с известным размером суммируем, а среди безразмерных
    учитываем только первый — иначе на xet прогресс удваивается.
    """
    from tqdm.auto import tqdm as base_tqdm

    state = {"sized_total": 0, "unsized_owner": None}

    class ProgressTqdm(base_tqdm):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            # unit читаем из kwargs, а не из self: при disable=True tqdm выходит
            # из __init__ досрочно и атрибут unit не создаёт.
            is_bytes = kwargs.get("unit") == "B"
            total = kwargs.get("total") or 0
            self._counts_bytes = False

            if is_bytes:
                with _progress_lock:
                    if total:
                        self._counts_bytes = True
                        state["sized_total"] += total
                        STATUS["total"] = max(STATUS["total"], state["sized_total"])
                    elif state["unsized_owner"] is None:
                        state["unsized_owner"] = id(self)
                        self._counts_bytes = True

            kwargs["disable"] = True  # рисовать бар в консоли не нужно
            super().__init__(*args, **kwargs)

        def update(self, n: float | None = 1) -> Any:
            result = super().update(n)
            if self._counts_bytes and n:
                with _progress_lock:
                    STATUS["downloaded"] += int(n)
            return result

    return ProgressTqdm


def _monitor(folder: Path, baseline: int, stop: threading.Event) -> None:
    """Страховка: если tqdm не отдал ни байта, считаем прогресс по диску."""
    while not stop.wait(1.0):
        if STATUS["downloaded"] > baseline:
            continue  # tqdm работает, вмешиваться не нужно
        with _progress_lock:
            STATUS["downloaded"] = max(STATUS["downloaded"], _blobs_size(folder))


def ensure_model(size: str) -> str:
    """Возвращает локальный путь к модели, при необходимости скачав её.

    Блокирующая функция — вызывать из потока, а не из event loop.
    Повторные вызовы бесплатны.
    """
    global _local_path

    with _lock:
        if _local_path is not None:
            return _local_path

        # Ставим статус до импорта: faster_whisper тянет за собой ctranslate2,
        # onnxruntime и av — это несколько секунд, в течение которых интерфейс
        # не должен выглядеть пустым.
        STATUS.update(state="checking", model=size, error=None, downloaded=0, total=0)

        from faster_whisper.utils import download_model

        # Уже в кеше?
        try:
            _local_path = download_model(size, local_files_only=True)
            STATUS.update(state="ready")
            log.info("Модель %s уже в кеше", size)
            return _local_path
        except Exception:  # noqa: BLE001 — «нет в кеше» приходит разными типами
            pass

        repo = _repo_id(size)
        folder = _cache_folder(repo)
        baseline = _blobs_size(folder)
        # Флаг ставим до запроса метаданных: он ходит в сеть и может занять
        # несколько секунд, а баннер в интерфейсе должен появиться сразу.
        STATUS.update(state="downloading", downloaded=baseline, total=0)
        expected = _remote_size(repo)
        STATUS["total"] = expected
        log.info(
            "Скачиваю модель %s (%s), это разовая операция",
            size, _format_bytes(expected) if expected else "размер неизвестен",
        )

        stop = threading.Event()
        watcher = threading.Thread(
            target=_monitor, args=(folder, baseline, stop), daemon=True
        )
        watcher.start()
        started = time.monotonic()
        try:
            _local_path = _download(repo, size)
        except Exception as exc:
            STATUS.update(state="failed", error=str(exc))
            log.error("Не удалось скачать модель %s: %s", size, exc)
            raise
        finally:
            stop.set()
            watcher.join(timeout=2.0)

        with _progress_lock:
            if STATUS["total"] > 0:
                STATUS["downloaded"] = STATUS["total"]
            else:
                STATUS["total"] = STATUS["downloaded"]
        STATUS.update(state="ready")
        log.info("Модель %s скачана за %.0f с", size, time.monotonic() - started)
        return _local_path


def _download(repo_id: str, size: str) -> str:
    """snapshot_download со своим tqdm; при неудаче — штатный путь faster-whisper.

    Хук в tqdm завязан на детали huggingface_hub, а скачивание модели ломаться
    не должно: любая несовместимость деградирует до загрузки без прогресса,
    а не до отказа сервиса.
    """
    try:
        from huggingface_hub import snapshot_download

        return snapshot_download(
            repo_id,
            allow_patterns=ALLOW_PATTERNS,
            tqdm_class=_make_tqdm_class(),
        )
    except Exception as exc:  # noqa: BLE001
        log.warning("Скачивание с прогрессом не удалось (%s), пробую штатным путём", exc)
        from faster_whisper.utils import download_model

        return download_model(size)
