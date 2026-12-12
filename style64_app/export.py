# -*- coding: utf-8 -*-
"""Выгрузка результатов: CSV, PNG, npy. Все функции создают каталоги."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _prepare(path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def export_csv(df: pd.DataFrame, path, index: bool = False) -> Path:
    """Сохранить таблицу в CSV (UTF-8 с BOM - открывается в Excel)."""
    p = _prepare(path)
    df.to_csv(p, index=index, encoding="utf-8-sig")
    return p


def export_png(fig, path, dpi: int = 160) -> Path:
    """Сохранить график в PNG с указанной плотностью точек."""
    p = _prepare(path)
    fig.savefig(p, dpi=int(dpi))
    return p


def export_npy(array: np.ndarray, path) -> Path:
    """Сохранить массив NumPy в бинарный формат .npy."""
    p = _prepare(path)
    np.save(p, np.asarray(array))
    return p
