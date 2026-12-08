-- Миграция 002: артефакты прогонов и индексы журнала.

CREATE TABLE IF NOT EXISTS artifacts (
    artifact_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id       INTEGER NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    kind         TEXT    NOT NULL
                 CHECK (kind IN ('vectors_npy', 'centroid', 'plot_png',
                                 'table_csv', 'project')),
    path         TEXT    NOT NULL,
    bytes        INTEGER NOT NULL CHECK (bytes > 0),
    sha256       TEXT,
    created_at   TEXT    NOT NULL DEFAULT (datetime('now', 'localtime'))
);

CREATE INDEX IF NOT EXISTS idx_runs_text    ON runs(text_id);
CREATE INDEX IF NOT EXISTS idx_runs_started ON runs(started_at);
CREATE INDEX IF NOT EXISTS idx_artifacts_run ON artifacts(run_id);
