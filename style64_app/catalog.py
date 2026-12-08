# -*- coding: utf-8 -*-
"""SQLite-журнал обработок Style64 Studio.

Журнал хранит только служебные метаданные: имена файлов, объёмы,
число фрагментов, режим, длительность. Исходные тексты, векторы и
фрагменты в базу не пишутся (NFR-05, NFR-06). Схема применяется
нумерованными миграциями из каталога migrations; применённые версии
фиксируются в таблице schema_migrations, повторное применение
пропускается, пропуск номера запрещён.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd

from style64_app.settings import DB_PATH, PROJECT_ROOT

MIGRATIONS_DIR = PROJECT_ROOT / "migrations"


def connect(db_path=None) -> sqlite3.Connection:
    """Открыть соединение с журналом и включить внешние ключи."""
    path = Path(db_path) if db_path else DB_PATH
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def applied_migrations(conn) -> list[str]:
    rows = conn.execute(
        "SELECT name FROM schema_migrations ORDER BY number").fetchall()
    return [r["name"] for r in rows]


def apply_migrations(conn, migrations_dir=None) -> list[str]:
    """Последовательно применить SQL-файлы миграций (пропущенные - ошибка)."""
    mdir = Path(migrations_dir) if migrations_dir else MIGRATIONS_DIR
    if not mdir.is_dir():
        return []
    files = sorted(p for p in mdir.glob("*.sql"))
    numbers = []
    for f in files:
        digits = "".join(ch for ch in f.stem if ch.isdigit())
        if not digits:
            continue
        numbers.append((int(digits), f.name))
    numbers.sort()
    conn.execute(
        "CREATE TABLE IF NOT EXISTS schema_migrations ("
        " number INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE,"
        " applied_at TEXT NOT NULL)")
    done = applied_migrations(conn)
    applied = []
    prev = 0
    for num, name in numbers:
        if name in done:
            prev = num
            continue
        if num > prev + 1:
            raise RuntimeError(f"Пропуск миграции: {prev} -> {num}")
        sql = (Path(mdir) / name).read_text(encoding="utf-8")
        with conn:
            conn.executescript(sql)
            conn.execute(
                "INSERT INTO schema_migrations (number, name, applied_at)"
                " VALUES (?, ?, ?)",
                (num, name, datetime.now().isoformat(timespec="seconds")))
        applied.append(name)
        prev = num
    return applied


def log_text(conn, name: str, sha256: str, n_chars: int, n_fragments: int,
             kind: str = "human_book") -> int:
    """Зарегистрировать текст (уникальность - по хешу содержимого)."""
    with conn:
        conn.execute(
            "INSERT INTO texts (name, sha256, n_chars, n_fragments, kind)"
            " VALUES (?, ?, ?, ?, ?)"
            " ON CONFLICT(sha256) DO UPDATE SET"
            " n_fragments = excluded.n_fragments,"
            " n_chars = excluded.n_chars,"
            " name = excluded.name",
            (name, sha256, int(n_chars), int(n_fragments), kind))
        row = conn.execute(
            "SELECT text_id FROM texts WHERE sha256 = ?", (sha256,)).fetchone()
        return int(row["text_id"])


def log_run(conn, text_id: int, mode: str, overlap: float, device: str,
            n_fragments: int, duration_s: float, status: str = "completed",
            error: str | None = None) -> int:
    """Добавить запись о прогоне обработки в журнал."""
    with conn:
        cur = conn.execute(
            "INSERT INTO runs (text_id, mode, overlap, device, n_fragments,"
            " duration_s, status, error)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (int(text_id), str(mode), float(overlap), str(device),
             int(n_fragments), float(duration_s), str(status), error))
        return int(cur.lastrowid)


def log_artifact(conn, run_id: int, kind: str, path: str, bytes_size: int,
                 sha256: str | None = None) -> int:
    """Добавить запись о выгруженном артефакте (npy, png, csv, проект)."""
    with conn:
        cur = conn.execute(
            "INSERT INTO artifacts (run_id, kind, path, bytes, sha256)"
            " VALUES (?, ?, ?, ?, ?)",
            (int(run_id), str(kind), str(path), int(bytes_size), sha256))
        return int(cur.lastrowid)


def recent_runs(conn, limit: int = 50) -> pd.DataFrame:
    """Последние прогоны журнала в виде таблицы для интерфейса."""
    rows = conn.execute(
        "SELECT r.run_id, t.name, r.mode, r.overlap, r.device,"
        " r.n_fragments, ROUND(r.duration_s, 3) AS duration_s,"
        " r.status, r.started_at"
        " FROM runs r JOIN texts t USING (text_id)"
        " ORDER BY r.run_id DESC LIMIT ?", (int(limit),)).fetchall()
    return pd.DataFrame([dict(r) for r in rows],
                        columns=["run_id", "name", "mode", "overlap", "device",
                                 "n_fragments", "duration_s", "status",
                                 "started_at"])


def journal_stats(conn) -> dict:
    """Сводные числа журнала: тексты, прогоны, артефакты."""
    def _count(table: str) -> int:
        return int(conn.execute(f"SELECT COUNT(*) AS c FROM {table}").fetchone()["c"])
    return {
        "texts": _count("texts"),
        "runs": _count("runs"),
        "artifacts": _count("artifacts"),
    }
