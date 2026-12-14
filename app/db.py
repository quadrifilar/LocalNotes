"""SQLite-хранилище задач. Для локального инструмента этого достаточно."""

from __future__ import annotations

import sqlite3
import threading
import time
from typing import Any

from app.config import DB_PATH, ensure_dirs

_lock = threading.Lock()
_conn: sqlite3.Connection | None = None

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id             TEXT PRIMARY KEY,
    filename       TEXT NOT NULL,
    size_bytes     INTEGER NOT NULL DEFAULT 0,
    status         TEXT NOT NULL DEFAULT 'queued',
    stage          TEXT NOT NULL DEFAULT 'queued',
    progress       REAL NOT NULL DEFAULT 0.0,
    message        TEXT NOT NULL DEFAULT '',
    error          TEXT,
    duration       REAL,
    language       TEXT,
    model          TEXT,
    created_at     REAL NOT NULL,
    updated_at     REAL NOT NULL
);
"""

# Колонки, добавленные после первой версии схемы. NULL означает поведение
# по умолчанию: файл лежит в каталоге задачи, артефакты называются transcript.*
MIGRATIONS: list[tuple[str, str]] = [
    ("source_path", "TEXT"),   # внешний исходник (пакетный режим) вместо копии
    ("output_dir", "TEXT"),    # куда писать артефакты
    ("output_stem", "TEXT"),   # базовое имя артефактов
    ("batch_id", "TEXT"),      # к какой пакетной обработке относится задача
    ("options", "TEXT"),       # JSON с параметрами обработки (слайды и др.)
]


def connect() -> sqlite3.Connection:
    global _conn
    if _conn is None:
        ensure_dirs()
        _conn = sqlite3.connect(DB_PATH, check_same_thread=False)
        _conn.row_factory = sqlite3.Row
        _conn.execute("PRAGMA journal_mode=WAL")
        _conn.executescript(SCHEMA)
        _apply_migrations(_conn)
        _conn.commit()
    return _conn


def _apply_migrations(conn: sqlite3.Connection) -> None:
    """Досоздаёт колонки, появившиеся после первой версии схемы.

    Нужно, чтобы уже существующая база пережила обновление сервиса —
    иначе после апдейта пришлось бы удалять историю задач.
    """
    existing = {row["name"] for row in conn.execute("PRAGMA table_info(jobs)")}
    for name, ddl in MIGRATIONS:
        if name not in existing:
            conn.execute(f"ALTER TABLE jobs ADD COLUMN {name} {ddl}")
    conn.execute("CREATE INDEX IF NOT EXISTS jobs_batch ON jobs (batch_id)")


def init() -> None:
    connect()
    # После нештатного завершения сервера задачи остаются "висеть" in-progress.
    with _lock:
        conn = connect()
        conn.execute(
            "UPDATE jobs SET status='failed', error=? "
            "WHERE status NOT IN ('done', 'failed')",
            ("Сервер был перезапущен во время обработки",),
        )
        conn.commit()


def create_job(
    job_id: str,
    filename: str,
    size_bytes: int,
    *,
    source_path: str | None = None,
    output_dir: str | None = None,
    output_stem: str | None = None,
    batch_id: str | None = None,
    options: str | None = None,
) -> None:
    now = time.time()
    with _lock:
        conn = connect()
        conn.execute(
            "INSERT OR REPLACE INTO jobs "
            "(id, filename, size_bytes, status, stage, progress, message, error,"
            " source_path, output_dir, output_stem, batch_id, options, created_at, updated_at) "
            "VALUES (?, ?, ?, 'queued', 'queued', 0.0, '', NULL, ?, ?, ?, ?, ?, ?, ?)",
            (job_id, filename, size_bytes, source_path, output_dir, output_stem,
             batch_id, options, now, now),
        )
        conn.commit()


def list_batch_jobs(batch_id: str) -> list[dict[str, Any]]:
    with _lock:
        conn = connect()
        rows = conn.execute(
            "SELECT * FROM jobs WHERE batch_id = ? ORDER BY created_at", (batch_id,)
        ).fetchall()
    return [dict(r) for r in rows]


def cancel_batch(batch_id: str) -> int:
    """Снимает с очереди ещё не начатые задачи пакета. Текущая доработает."""
    with _lock:
        conn = connect()
        cursor = conn.execute(
            "UPDATE jobs SET status='cancelled', stage='cancelled', "
            "message='Отменено', updated_at=? "
            "WHERE batch_id = ? AND status = 'queued'",
            (time.time(), batch_id),
        )
        conn.commit()
        return cursor.rowcount


def update_job(job_id: str, **fields: Any) -> None:
    if not fields:
        return
    fields["updated_at"] = time.time()
    columns = ", ".join(f"{k} = ?" for k in fields)
    with _lock:
        conn = connect()
        conn.execute(
            f"UPDATE jobs SET {columns} WHERE id = ?",
            (*fields.values(), job_id),
        )
        conn.commit()


def get_job(job_id: str) -> dict[str, Any] | None:
    with _lock:
        conn = connect()
        row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    return dict(row) if row else None


def list_jobs(limit: int = 50) -> list[dict[str, Any]]:
    with _lock:
        conn = connect()
        rows = conn.execute(
            "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


def delete_job(job_id: str) -> None:
    with _lock:
        conn = connect()
        conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
        conn.commit()
