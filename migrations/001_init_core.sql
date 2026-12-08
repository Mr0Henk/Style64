-- Миграция 001: базовая схема журнала Style64 Studio.
-- Тексты и прогоны; артефакты и индексы добавляются миграцией 002.

CREATE TABLE IF NOT EXISTS texts (
    text_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    name         TEXT    NOT NULL,
    kind         TEXT    NOT NULL DEFAULT 'human_book'
                 CHECK (kind IN ('human_book', 'human_prose', 'machine', 'npy_vectors', 'other')),
    sha256       TEXT    NOT NULL UNIQUE,
    n_chars      INTEGER NOT NULL CHECK (n_chars >= 0),
    n_fragments  INTEGER NOT NULL CHECK (n_fragments >= 0),
    added_at     TEXT    NOT NULL DEFAULT (datetime('now', 'localtime'))
);

CREATE TABLE IF NOT EXISTS runs (
    run_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    text_id      INTEGER NOT NULL REFERENCES texts(text_id) ON DELETE CASCADE,
    mode         TEXT    NOT NULL CHECK (mode IN ('style64', 'mock', 'npy')),
    overlap      REAL    NOT NULL CHECK (overlap >= 0 AND overlap < 1),
    device       TEXT    NOT NULL DEFAULT 'cpu',
    n_fragments  INTEGER NOT NULL CHECK (n_fragments >= 0),
    duration_s   REAL,
    status       TEXT    NOT NULL DEFAULT 'completed'
                 CHECK (status IN ('completed', 'error')),
    error        TEXT,
    started_at   TEXT    NOT NULL DEFAULT (datetime('now', 'localtime'))
);
