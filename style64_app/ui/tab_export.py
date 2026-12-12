# -*- coding: utf-8 -*-
"""Вкладка «Экспорт»: выгрузка артефактов, сохранение проекта, журнал."""
from __future__ import annotations

import hashlib
from pathlib import Path

import streamlit as st

from style64_app import analysis, catalog, plotting, project_io, state
from style64_app.export import export_csv, export_npy, export_png
from style64_app.settings import DB_PATH, EXPORT_DIR, PROJECT_ROOT


def _log_artifact(kind: str, path: Path) -> None:
    """Зафиксировать артефакт в журнале SQLite (служебные метаданные)."""
    try:
        conn = catalog.connect()
        catalog.apply_migrations(conn)
        last = conn.execute(
            "SELECT run_id FROM runs ORDER BY run_id DESC LIMIT 1").fetchone()
        catalog.log_artifact(conn, kind, str(path), path.stat().st_size,
                             sha256=None)
        conn.close()
    except Exception:                          # noqa: BLE001 - журнал не критичен
        pass


def _export_matrix(entries, theme) -> None:
    matrix = analysis.similarity_matrix_files(entries)
    if matrix.empty:
        st.info("Нечего выгружать: нет обработанных файлов.")
        return
    out = EXPORT_DIR / "similarity_matrix.csv"
    export_csv(matrix.round(4), out, index=True)
    fig = plotting.similarity_heatmap(matrix, theme)
    if fig is not None:
        export_png(fig, EXPORT_DIR / "similarity_heatmap.png")
    _log_artifact("table_csv", out)
    st.success(f"Выгружено: {out}")


def _export_vectors(entries) -> None:
    for e in entries:
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_"
                       for ch in e.display_name)[:40]
        out = EXPORT_DIR / f"vectors_{safe}.npy"
        export_npy(e.vectors, out)
        _log_artifact("vectors_npy", out)
    st.success(f"Выгружено векторов: {len(entries)} → {EXPORT_DIR}")


def _save_project(entries, name: str, settings: dict) -> None:
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_"
                   for ch in name.strip()) or "проект"
    out_dir = EXPORT_DIR / f"project_{safe}"
    project_io.save_project(entries, settings, out_dir)
    # артефакты проекта фиксируются в журнале одним прогоном
    try:
        conn = catalog.connect()
        catalog.apply_migrations(conn)
        text_id = catalog.log_text(conn, f"проект: {safe}",
                                   hashlib.sha256(safe.encode()).hexdigest(),
                                   0, len(entries), kind="other")
        run_id = catalog.log_run(conn, text_id, "npy", 0.0, "cpu",
                                 len(entries), 0.0)
        for i in range(len(entries)):
            catalog.log_artifact(conn, "project",
                                 str(out_dir / f"vectors_{i:02d}.npy"),
                                 (out_dir / f"vectors_{i:02d}.npy").stat().st_size)
        conn.close()
    except Exception:                          # noqa: BLE001
        pass
    st.success(f"Проект сохранён: {out_dir} "
               "(project.json + векторы .npy)")


def _load_project(path_text: str) -> None:
    src = Path(path_text.strip().strip('"'))
    if not src.is_dir() or not (src / "project.json").is_file():
        st.error("Укажите каталог проекта с файлом project.json.")
        return
    entries, settings = project_io.load_project(src)
    for e in entries:
        state.add_entry(e)
    if "overlap" in settings:
        st.session_state["overlap"] = settings["overlap"]
    if "theme" in settings:
        st.session_state["theme"] = settings["theme"]
    st.success(f"Загружено файлов из проекта: {len(entries)}")
    st.rerun()


def _journal_block() -> None:
    st.subheader("Журнал обработок (SQLite)")
    try:
        conn = catalog.connect()
        catalog.apply_migrations(conn)
        st.caption(f"База: {DB_PATH} - только служебные метаданные, без "
                   "текстов и векторов (NFR-05, NFR-06).")
        stats = catalog.journal_stats(conn)
        c1, c2, c3 = st.columns(3)
        c1.metric("Текстов", stats["texts"])
        c2.metric("Прогонов", stats["runs"])
        c3.metric("Артефактов", stats["artifacts"])
        st.dataframe(catalog.recent_runs(conn, limit=25),
                     use_container_width=True, hide_index=True)
        conn.close()
    except Exception as exc:                   # noqa: BLE001
        st.warning(f"Журнал недоступен: {exc}")


def render() -> None:
    st.subheader("Экспорт")
    entries = [e for e in state.get_entries() if e.done]
    theme = st.session_state.get("theme", "light")
    overlap = st.session_state.get("overlap", 0.5)

    if not entries:
        st.info("Нет обработанных файлов для выгрузки.")
    else:
        b1, b2 = st.columns(2)
        if b1.button("Выгрузить матрицу сходств (CSV + PNG)",
                     use_container_width=True):
            _export_matrix(entries, theme)
        if b2.button("Выгрузить векторы всех файлов (.npy)",
                     use_container_width=True):
            _export_vectors(entries)

        st.divider()
        st.markdown("**Проект сессии** (project.json + векторы, открывается "
                    "на другом компьютере)")
        name = st.text_input("Имя проекта", "книги и генерации")
        if st.button("Сохранить проект", type="primary",
                     use_container_width=True):
            _save_project(entries, name, {"overlap": overlap,
                                          "theme": theme, "device": "cpu"})

    st.divider()
    load_path = st.text_input(
        "Загрузить проект из каталога",
        str(EXPORT_DIR / "project_книги и генерации"),
        help="Полный путь к каталогу с project.json.")
    if st.button("Загрузить проект", use_container_width=True):
        _load_project(load_path)

    st.divider()
    _journal_block()
