"""Обход папки в поисках видео для пакетной обработки.

Файлы не копируются: задача ссылается на исходник по месту, а артефакты
кладутся рядом с ним. Копировать сотню гигабайтных видео в рабочий каталог
было бы бессмысленной тратой диска и времени.
"""

from __future__ import annotations

import hashlib
import logging
import os
from dataclasses import dataclass
from pathlib import Path

from app.config import REQUIRED_KINDS, SKIP_DIRS, VIDEO_SUFFIXES

log = logging.getLogger(__name__)


class ScanError(RuntimeError):
    pass


@dataclass
class Found:
    path: Path
    size: int
    done: bool  # рядом уже лежат все артефакты

    def as_dict(self, root: Path) -> dict:
        try:
            relative = str(self.path.relative_to(root))
        except ValueError:
            relative = self.path.name
        return {
            "path": str(self.path),
            "relative": relative,
            "name": self.path.name,
            "size": self.size,
            "done": self.done,
        }


def job_id_for(path: Path) -> str:
    """Идентификатор задачи для файла на диске.

    В отличие от загрузки через браузер, тут считать SHA-256 содержимого дорого:
    для сотни файлов это чтение сотен гигабайт ради одного лишь идентификатора.
    Поэтому берём хеш от пути — для файла, лежащего на месте, это естественная
    идентичность, а повторную обработку и так отсекает проверка артефактов.
    """
    key = str(path).replace("\\", "/").lower()
    return "d" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:11]


def artifact_paths(video: Path, kinds: tuple[str, ...] = REQUIRED_KINDS) -> list[Path]:
    return [video.with_suffix(f".{kind}") for kind in kinds]


def is_done(video: Path, slides: bool = False) -> bool:
    kinds = REQUIRED_KINDS + (("md",) if slides else ())
    return all(p.is_file() for p in artifact_paths(video, kinds))


def resolve_root(raw: str) -> Path:
    """Проверяет путь к папке, присланный из интерфейса."""
    text = (raw or "").strip().strip('"')
    if not text:
        raise ScanError("Укажи путь к папке")

    root = Path(text).expanduser()
    if not root.is_absolute():
        raise ScanError("Нужен абсолютный путь, например D:\\Лекции")
    try:
        root = root.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ScanError(f"Папка недоступна: {exc}") from exc
    if not root.is_dir():
        raise ScanError("Это не папка")
    return root


def walk(root: Path, recursive: bool = True, slides: bool = False) -> list[Found]:
    """Собирает видео- и аудиофайлы в папке."""
    found: list[Found] = []

    for current, dirnames, filenames in os.walk(root, followlinks=False):
        # Пропускаем служебные каталоги и не спускаемся глубже, если не просили.
        dirnames[:] = [] if not recursive else [
            d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")
        ]

        for name in sorted(filenames):
            path = Path(current) / name
            if path.suffix.lower() not in VIDEO_SUFFIXES:
                continue
            try:
                size = path.stat().st_size
            except OSError as exc:
                log.warning("Пропускаю %s: %s", path, exc)
                continue
            if size == 0:
                continue
            found.append(Found(path=path, size=size, done=is_done(path, slides)))

    found.sort(key=lambda item: str(item.path).lower())
    return found
