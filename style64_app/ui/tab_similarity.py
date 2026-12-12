# -*- coding: utf-8 -*-
"""Вкладка «Сходство»: матрица центроидов, тепловая карта, топ-пар."""
from __future__ import annotations

import streamlit as st

from style64_app import analysis, plotting, state


def render() -> None:
    st.subheader("Сходство")
    entries = [e for e in state.get_entries() if e.done]
    if len(entries) < 2:
        st.info("Для сравнения нужно не менее двух обработанных файлов "
                "(вкладка «Файлы»).")
        return

    theme = st.session_state.get("theme", "light")
    matrix = analysis.similarity_matrix_files(entries)

    tab1, tab2 = st.tabs(["Тепловая карта", "Топ пар фрагментов"])
    with tab1:
        fig = plotting.similarity_heatmap(matrix, theme)
        if fig is not None:
            st.pyplot(fig)
        st.caption("Косинусное сходство центроидов файлов: усреднённые профили "
                   "сравниваются напрямую; значения диагонали равны единице. "
                   "Сходство центроидов может завышать близость стилей - "
                   "дополнительно смотрите распределения фрагментов.")
        st.dataframe(matrix.round(4), use_container_width=True)

    with tab2:
        mode = st.radio("Какие пары показать",
                        ["Наиболее похожие", "Наименее похожие"],
                        horizontal=True)
        top = st.slider("Число пар", 3, 20, 5)
        df = analysis.top_pairs(entries,
                                mode=("most" if mode.startswith("Наиболее")
                                      else "least"),
                                top=int(top))
        st.dataframe(df.round(4), use_container_width=True, hide_index=True)
        st.caption("Пары фрагментов разных файлов с экстремальным косинусным "
                   "сходством: кандидаты на ручную проверку граничных случаев.")

    st.caption("Интерпретация: косинусное сходство - не вероятность авторства "
               "и не метка «машинный текст»; для выводов нужны эталоны и "
               "проверка гипотез (см. README).")
