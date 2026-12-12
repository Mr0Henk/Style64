# -*- coding: utf-8 -*-
"""Style64 Studio - локальный стенд анализа стилевых векторов.

Запуск:  streamlit run app.py
Тесты:   python selftest.py

Приложение работает в двух режимах:
- полный: рядом лежит комплект модели Style64 (style64.safetensors, encoder/)
  - TXT-файлы сегментируются и кодируются в 64-мерные векторы;
- векторы: модель недоступна (веса не публикуются) - загружаются готовые
  векторы .npy или демо-набор; без векторов анализ невозможен.
"""
import streamlit as st

from style64_app import state
from style64_app.model_loader import model_status
from style64_app.settings import APP_REPO, APP_TITLE, THEMES
from style64_app.ui import (tab_details, tab_export, tab_files, tab_map,
                            tab_similarity, tab_trajectory)

st.set_page_config(page_title=f"{APP_TITLE} - стилевые векторы",
                   page_icon="🧭",
                   layout="wide",
                   initial_sidebar_state="expanded")

# --------------------------------------------------------------- сайдбар
with st.sidebar:
    st.markdown(f"## 🧭 {APP_TITLE}")
    st.caption("Локальный стенд анализа стилевых векторов: сегментация, "
               "кодирование, сходства, PCA, траектории. Полностью офлайн.")

    st.markdown("**Режим работы**")
    status = model_status()
    if status["available"]:
        st.success("Модель Style64 найдена - доступно кодирование TXT.")
    else:
        st.warning("Модель Style64 не найдена.\n\nРабота с готовыми "
                   "векторами (.npy); без векторов анализ невозможен.")
    if "theme" not in st.session_state:
        st.session_state["theme"] = "light"
    theme = st.radio("Тема графиков",
                     list(THEMES.keys()),
                     format_func=lambda t: THEMES[t]["name"],
                     horizontal=True)
    st.session_state["theme"] = theme

    st.divider()
    st.markdown("**О проекте**")
    st.caption("Энкодер IBM Granite Embedding 311M Multilingual с "
               "проекционной головой в 64 измерения; фрагменты до 512 "
               "токенов, перекрытие 50 %; векторы нормированы.")
    st.markdown(f"[Репозиторий]({APP_REPO})")
    st.caption("Курсовой проект: детекция ИИ-текстов на стилевых векторах.")

# ------------------------------------------------------------------ вкладки
tabs = st.tabs(["Файлы", "Сходство", "Карта", "Траектория",
                "Детали", "Экспорт"])
with tabs[0]:
    tab_files.render()
with tabs[1]:
    tab_similarity.render()
with tabs[2]:
    tab_map.render()
with tabs[3]:
    tab_trajectory.render()
with tabs[4]:
    tab_details.render()
with tabs[5]:
    tab_export.render()
