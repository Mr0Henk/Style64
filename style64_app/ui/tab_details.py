# -*- coding: utf-8 -*-
"""Вкладка «Детали»: таблица фрагментов, выбросы, профили, сравнение."""
from __future__ import annotations

import streamlit as st

from style64_app import analysis, plotting, state


def render() -> None:
    st.subheader("Детали")
    entries = [e for e in state.get_entries() if e.done]
    if not entries:
        st.info("Нет обработанных файлов. Загрузите тексты или векторы "
                "на вкладке «Файлы».")
        return
    theme = st.session_state.get("theme", "light")
    names = [e.display_name for e in entries]

    tab_frags, tab_out, tab_prof, tab_cmp = st.tabs(
        ["Фрагменты", "Выбросы", "Профиль", "Сравнение файлов"])

    with tab_frags:
        name = st.selectbox("Файл", names, key="frag_file")
        entry = entries[names.index(name)]
        table = analysis.fragments_table([entry])
        if table.empty:
            st.info("Для готовых векторов .npy метаданные фрагментов "
                    "недоступны - загрузите TXT или проект.")
        else:
            st.caption(f"Всего фрагментов: {len(table)}")
            st.dataframe(table.round(4), use_container_width=True,
                         hide_index=True, height=420)

    with tab_out:
        name = st.selectbox("Файл", names, key="out_file")
        entry = entries[names.index(name)]
        top = st.slider("Сколько выбросов", 3, 20, 5, key="out_top")
        out = analysis.outliers(entry, top=top)
        if out.empty:
            st.info("Выбросы не найдены.")
        else:
            st.dataframe(out.round(4), use_container_width=True, hide_index=True)
            st.caption("Фрагменты с наименьшим сходством с центроидом своего "
                       "файла: чаще всего это стыки глав, смены темы или "
                       "нехарактерные вставки.")

    with tab_prof:
        name = st.selectbox("Файл", names, key="prof_file")
        entry = entries[names.index(name)]
        fig = plotting.style_profile(entry, theme)
        if fig is not None:
            st.pyplot(fig)
        st.caption("Профиль - все 64 компоненты центроида. Компоненты не имеют "
                   "человеческих названий: это направления, выделенные "
                   "обученной проекционной головой, поэтому профиль "
                   "интерпретируется только относительно другого профиля.")

    with tab_cmp:
        c1, c2 = st.columns(2)
        with c1:
            n1 = st.selectbox("Файл A", names, key="cmp_a")
        with c2:
            n2 = st.selectbox("Файл B", names,
                              key="cmp_b",
                              index=min(1, len(names) - 1))
        ea = entries[names.index(n1)]
        eb = entries[names.index(n2)]
        pc = analysis.profile_compare(ea, eb)
        f1, f2, f3 = st.tabs(["Распределения", "Компоненты", "Разность"])
        with f1:
            fig = plotting.compare_two_files(ea, eb, theme)
            if fig is not None:
                st.pyplot(fig)
        with f2:
            fig = plotting.profile_comparison(pc, theme)
            if fig is not None:
                st.pyplot(fig)
        with f3:
            fig = plotting.profile_diff(pc, theme)
            if fig is not None:
                st.pyplot(fig)
