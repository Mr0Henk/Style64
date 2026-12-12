# -*- coding: utf-8 -*-
"""Вкладка «Файлы»: загрузка текстов и векторов, обработка, статусы."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import streamlit as st

from style64_app import analysis, catalog, state
from style64_app.model_loader import ModelHolder, model_available, model_status
from style64_app.processing import FileEntry, TextReadError, entry_from_npy, process_file
from style64_app.settings import (DEFAULT_OVERLAP, DEMO_DIR, MAX_UPLOAD_MB,
                                  THEMES)


def _holder() -> ModelHolder:
    if "model_holder" not in st.session_state:
        st.session_state["model_holder"] = ModelHolder()
    return st.session_state["model_holder"]


def _load_demo() -> None:
    """Загрузить демонстрационный набор готовых векторов (.npy)."""
    if not DEMO_DIR.is_dir() or not list(DEMO_DIR.glob("*.npy")):
        st.warning("Демо-набор не найден (каталог demo_books пуст).")
        return
    titles = {}
    names_file = DEMO_DIR / "names.json"
    if names_file.is_file():
        try:
            meta = json.loads(names_file.read_text(encoding="utf-8"))
            titles = {k: v.get("title", k) for k, v in meta.items()
                      if isinstance(v, dict)}
        except Exception:                      # noqa: BLE001
            titles = {}
    added = 0
    for path in sorted(DEMO_DIR.glob("*.npy")):
        try:
            entry = entry_from_npy(path)
            entry.display_name = titles.get(path.stem, path.stem)
            state.add_entry(entry)
            added += 1
        except Exception as exc:               # noqa: BLE001
            st.warning(f"{path.name}: {exc}")
    if added:
        st.success(f"Демо-набор загружен: {added} файлов с векторами.")
        st.rerun()


def _process_uploads(uploads, overlap: float, device: str) -> None:
    """Обработать загруженные файлы: TXT - конвейером, NPY - как векторы."""
    model = _holder().load(device)
    ok, failed = 0, 0
    for up in uploads:
        suffix = Path(up.name).suffix.lower()
        with tempfile.NamedTemporaryFile(delete=False,
                                         suffix=suffix,
                                         prefix="style64_") as tmp:
            tmp.write(up.getbuffer())
            tmp_path = Path(tmp.name)
        try:
            if suffix == ".npy":
                entry = entry_from_npy(tmp_path)
                entry.display_name = Path(up.name).stem
            else:
                if not model_available():
                    raise TextReadError(
                        "Модель Style64 не найдена: кодирование текста недоступно. "
                        "Загрузите готовые векторы (.npy) или демо-набор - "
                        "без векторов анализ невозможен.")
                if up.size > MAX_UPLOAD_MB * 1024 * 1024:
                    raise TextReadError(
                        f"Файл больше лимита {MAX_UPLOAD_MB} МБ.")
                entry = FileEntry(path=str(tmp_path),
                                  display_name=Path(up.name).stem,
                                  size_bytes=up.size)
                logs: list[str] = []
                process_file(entry, model, overlap, log=logs.append)
                for line in logs:
                    st.caption(line)
            if entry.done:
                state.add_entry(entry)
                ok += 1
            else:
                failed += 1
                st.error(f"«{entry.display_name}»: {entry.error}")
        except Exception as exc:               # noqa: BLE001
            failed += 1
            st.error(f"«{up.name}»: {exc}")
    if ok:
        st.success(f"Обработано файлов: {ok}" +
                   (f", с ошибками: {failed}" if failed else ""))
        st.rerun()


def _entries_table() -> None:
    entries = state.get_entries()
    if not entries:
        st.info("Список пуст: загрузите TXT или .npy либо нажмите "
                "«Загрузить демо-набор».")
        return
    rows = []
    for i, e in enumerate(entries):
        rows.append({
            "№": i + 1,
            "Файл": e.display_name,
            "Статус": ("готово" if e.done else
                       ("ошибка" if e.status == "error" else "в ожидании")),
            "Фрагменты": e.n_fragments,
            "Символов": e.n_chars,
            "Режим": e.mode or "—",
            "Время, с": (round(e.duration_s, 2) if e.duration_s else None),
        })
    st.dataframe(rows, use_container_width=True, hide_index=True)

    for i, e in enumerate(entries):
        col1, col2 = st.columns([7, 1])
        with col1:
            label = f"{i + 1}. {e.display_name}"
            if e.status == "error":
                with st.expander(f"{label} - ошибка"):
                    st.error(e.error or "неизвестная ошибка")
            elif e.fragments:
                with st.expander(label):
                    frag = e.fragments[0]
                    st.caption(f"Фрагмент 0: символы {frag.start_char}–"
                               f"{frag.end_char}, токенов {frag.tokens}")
                    st.text(frag.text[:600])
            elif e.done:
                with st.expander(label):
                    c = e.centroid()
                    if c is not None:
                        st.caption(f"Векторы: {e.vectors.shape[0]} × 64, "
                                   f"норма центроида {np.linalg.norm(c):.4f}")
        with col2:
            if st.button("Убрать", key=f"rm{i}", use_container_width=True):
                state.remove_entry(i)
                st.rerun()


def _summary_metrics() -> None:
    entries = state.get_entries()
    done = [e for e in entries if e.done]
    frags = sum(e.n_fragments for e in done)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Файлов в сессии", len(entries))
    m2.metric("Обработано", len(done))
    m3.metric("Фрагментов", frags)
    m4.metric("Ошибок", len([e for e in entries if e.status == "error"]))


def render() -> None:
    st.subheader("Файлы")

    status = model_status()
    if status["available"]:
        st.success("Модель Style64 найдена: доступно кодирование текстов (TXT).")
    else:
        st.warning("Модель Style64 не найдена (style64.safetensors, encoder/). "
                   "Работа возможна только с готовыми векторами: загрузите "
                   "файлы .npy или демо-набор - без векторов анализ невозможен.")

    left, right = st.columns([3, 2])
    with left:
        uploads = st.file_uploader(
            "Загрузка файлов",
            type=["txt", "npy"],
            accept_multiple_files=True,
            help=f"Тексты в UTF-8 или готовые векторы .npy (N × 64); "
                 f"лимит {MAX_UPLOAD_MB} МБ на файл.")
        overlap = st.slider("Перекрытие фрагментов", 0.0, 0.9, DEFAULT_OVERLAP,
                            0.05, help="Доля перекрытия соседних фрагментов "
                            "при сегментации (0 - без перекрытия).")
        device = st.selectbox("Устройство", ["cpu", "cuda"],
                              index=0, disabled=not model_available())
        b1, b2 = st.columns(2)
        if b1.button("Обработать", type="primary",
                     disabled=not uploads, use_container_width=True):
            _process_uploads(uploads, float(overlap), str(device))
        if b2.button("Загрузить демо-набор", use_container_width=True):
            _load_demo()
    with right:
        if _holder().loaded:
            mode = _holder().mode
            st.markdown(f"**Режим модели:** `{mode}`")
        st.markdown("**Принятые форматы**")
        st.caption("TXT - UTF-8, сегментация до 512 токенов с перекрытием; "
                   "NPY - массив векторов формы (N, 64), строки нормированы.")
        st.caption("Тексты и векторы хранятся только в памяти сессии и в "
                   "выгруженных вами файлах; журнал SQLite хранит лишь "
                   "служебные метаданные.")
        if not state.get_entries():
            st.info("Начните с демо-набора: он содержит готовые векторы "
                    "четырёх книг и шести машинных текстов.")

    st.divider()
    _summary_metrics()
    _entries_table()
