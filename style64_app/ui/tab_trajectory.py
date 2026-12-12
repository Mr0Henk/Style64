# -*- coding: utf-8 -*-
"""Вкладка «Траектория»: сходство фрагментов с центроидом по ходу файла."""
from __future__ import annotations

import numpy as np
import streamlit as st

from style64_app import analysis, plotting, state


def render() -> None:
    st.subheader("Траектория стиля")
    entries = [e for e in state.get_entries() if e.done]
    if not entries:
        st.info("Нет обработанных файлов. Загрузите тексты или векторы "
                "на вкладке «Файлы».")
        return
    names = [e.display_name for e in entries]
    index = st.selectbox("Файл", names)
    entry = entries[names.index(index)]
    theme = st.session_state.get("theme", "light")

    fig = plotting.trajectory_plot(entry, theme)
    if fig is not None:
        st.pyplot(fig)

    sims = analysis.trajectory_to_centroid(entry)
    if sims.size:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Фрагментов", int(sims.size))
        c2.metric("Среднее", f"{float(np.mean(sims)):.4f}")
        c3.metric("Минимум", f"{float(np.min(sims)):.4f}")
        c4.metric("Доля ниже 0,75", f"{float(np.mean(sims < 0.75)) * 100:.1f} %")
    st.caption("Тонкая линия - сходство отдельного фрагмента с центроидом "
               "своего файла, толстая - скользящее среднее по девяти "
               "фрагментам. Провалы и спады - кандидаты на проверку: смена "
               "жанра, вставки, аномальный конец текста. Из-за перекрытия "
               "соседние точки статистически зависимы.")
