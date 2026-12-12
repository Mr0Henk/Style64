# -*- coding: utf-8 -*-
"""Сессионное состояние Style64 Studio (обёртка над session_state Streamlit).

Модуль импортируется без запущенного сервера (проверяется в selftest),
поэтому Streamlit подгружается лениво - внутри функций.
"""
from __future__ import annotations

from typing import Any

from style64_app.processing import FileEntry


def _st():
    import streamlit  # локальный импорт: вне сервера не вызывается
    return streamlit


def get_entries() -> list[FileEntry]:
    """Список загруженных файлов текущей сессии."""
    st = _st()
    if "entries" not in st.session_state:
        st.session_state["entries"] = []
    return st.session_state["entries"]


def add_entry(entry: FileEntry) -> None:
    """Добавить файл в конец списка сессии."""
    get_entries().append(entry)


def remove_entry(index: int) -> None:
    """Удалить файл из списка сессии по индексу."""
    entries = get_entries()
    if 0 <= index < len(entries):
        entries.pop(index)


def clear_entries() -> None:
    """Очистить список файлов сессии."""
    st = _st()
    st.session_state["entries"] = []


def get_state(key: str, default: Any = None) -> Any:
    """Прочитать значение состояния сессии."""
    st = _st()
    if key not in st.session_state:
        return default
    return st.session_state[key]


def set_state(key: str, value: Any) -> None:
    """Записать значение состояния сессии."""
    st = _st()
    st.session_state[key] = value
