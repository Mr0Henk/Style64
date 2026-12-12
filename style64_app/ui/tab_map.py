# -*- coding: utf-8 -*-
"""Вкладка «Карта»: PCA-проекция фрагментов и центроидов."""
from __future__ import annotations

import streamlit as st

from style64_app import analysis, plotting, state


def render() -> None:
    st.subheader("Карта фрагментов")
    entries = [e for e in state.get_entries() if e.done]
    if not entries:
        st.info("Нет обработанных файлов. Загрузите тексты или векторы "
                "на вкладке «Файлы».")
        return
    theme = st.session_state.get("theme", "light")
    points = analysis._project_points(entries)
    fig = plotting.fragments_map(points, theme)
    if fig is not None:
        st.pyplot(fig)
    left, right = st.columns(2)
    with left:
        st.caption("Проекция построена методом главных компонент (SVD по "
                   "центрированной матрице векторов). Расстояния на плоскости "
                   "- приближение: форму облаков задаёт вся 64-мерная "
                   "структура, а не только две компоненты.")
    with right:
        st.caption("Звёзды - центроиды файлов. Перекрывающиеся облака "
                   "говорят о близости усреднённых стилей; хвосты и выбросы "
                   "указывают на неоднородность внутри файла (см. «Детали»).")
    st.dataframe(points.head(50).round(4), use_container_width=True,
                 hide_index=True)
