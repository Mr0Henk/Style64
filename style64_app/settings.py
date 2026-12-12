# -*- coding: utf-8 -*-
"""Общие настройки Style64 Studio.

Единственный источник констант: корень проекта, перекрытие по умолчанию,
лимит загружаемых файлов и цветовые темы графиков (светлая и тёмная).
Параметры могут переопределяться переменными окружения (.env.example).
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Каталог комплекта модели Style64 (веса энкодера + токенизатор).
# По умолчанию - корень репозитория; переопределяется STYLE64_MODEL_DIR.
MODEL_DIR = Path(os.environ.get("STYLE64_MODEL_DIR", "") or PROJECT_ROOT)

# Перекрытие соседних фрагментов при сегментации (0 <= overlap < 1).
DEFAULT_OVERLAP = 0.5

# Максимальный размер загружаемого файла, МБ.
MAX_UPLOAD_MB = int(os.environ.get("STYLE64_MAX_UPLOAD_MB", "20"))

# Устройство по умолчанию: cpu; cuda используется только при наличии GPU.
DEFAULT_DEVICE = os.environ.get("STYLE64_DEVICE", "cpu")

# Файл SQLite-журнала обработок.
DB_PATH = Path(os.environ.get("STYLE64_DB", "") or (PROJECT_ROOT / "style64_studio.db"))

# Каталог для выгрузок (CSV, PNG, npy) и демо-набор векторов.
EXPORT_DIR = PROJECT_ROOT / "exports"
DEMO_DIR = PROJECT_ROOT / "demo_books"

APP_TITLE = "Style64 Studio"
APP_REPO = "https://github.com/Mr0Henk/Style64"

# Цветовые темы графиков. Каждая тема - словарь параметров matplotlib.
THEMES: dict[str, dict] = {
    "light": {
        "name": "светлая",
        "figure": "#ffffff",
        "axes": "#f4f6f8",
        "text": "#1f2933",
        "grid": "#d9e0e6",
        "palette": ["#2563eb", "#f59e0b", "#059669", "#dc2626", "#7c3aed",
                    "#0891b2", "#65a30d", "#db2777", "#475569", "#ca8a04"],
        "cmap": "Blues",
    },
    "dark": {
        "name": "тёмная",
        "figure": "#111826",
        "axes": "#1b2433",
        "text": "#e5e9ef",
        "grid": "#2c3a4d",
        "palette": ["#60a5fa", "#fbbf24", "#34d399", "#f87171", "#a78bfa",
                    "#22d3ee", "#a3e635", "#f472b6", "#94a3b8", "#facc15"],
        "cmap": "viridis",
    },
}
