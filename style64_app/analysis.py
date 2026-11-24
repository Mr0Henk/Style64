# -*- coding: utf-8 -*-
"""Вычислительное ядро: центроиды, косинусные сходства, PCA, таблицы.

Все функции работают с готовыми объектами FileEntry и не зависят от
интерфейса. Вычисления выполняются в float64 для устойчивости сумм.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# --------------------------------------------------------------------- core
def centroid_of(vectors) -> np.ndarray:
    """Центроид: нормированное среднее векторов формы (N, 64)."""
    v = np.asarray(vectors, dtype=np.float64)
    if v.ndim != 2 or v.shape[1] != 64 or len(v) == 0 or not np.isfinite(v).all():
        raise ValueError("Ожидается непустой массив конечных векторов формы (N, 64)")
    center = v.mean(axis=0)
    norm = np.linalg.norm(center)
    if norm == 0:
        raise ValueError("Нулевая норма центроида")
    return (center / norm).astype(np.float32)


def cosine_matrix(vectors) -> np.ndarray:
    """Матрица косинусных сходств строк (N, 64) -> (N, N)."""
    v = np.asarray(vectors, dtype=np.float64)
    if v.ndim != 2 or len(v) == 0:
        raise ValueError("Ожидается непустой массив векторов")
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    s = (v / norms) @ (v / norms).T
    s = np.clip(s, -1.0, 1.0)
    np.fill_diagonal(s, 1.0)
    return s


def pair_sims_within(entry) -> np.ndarray:
    """Все попарные сходства фрагментов внутри одного файла."""
    v = np.asarray(entry.vectors, dtype=np.float64)
    n = len(v)
    if n < 2:
        return np.empty(0, dtype=np.float64)
    s = cosine_matrix(v)
    iu = np.triu_indices(n, k=1)
    return s[iu]


def pair_sims_between(e1, e2) -> np.ndarray:
    """Сходства каждого фрагмента первого файла с каждым второго."""
    a = np.asarray(e1.vectors, dtype=np.float64)
    b = np.asarray(e2.vectors, dtype=np.float64)
    na = np.linalg.norm(a, axis=1, keepdims=True); na[na == 0] = 1.0
    nb = np.linalg.norm(b, axis=1, keepdims=True); nb[nb == 0] = 1.0
    return ((a / na) @ (b / nb).T).ravel()


def trajectory_to_centroid(entry) -> np.ndarray:
    """Сходство фрагментов с центроидом своего файла (форма (N,))."""
    v = np.asarray(entry.vectors, dtype=np.float64)
    c = np.asarray(entry.centroid(), dtype=np.float64)
    return v @ c


def similarity_matrix_files(entries) -> pd.DataFrame:
    """Матрица сходств центроидов файлов (DataFrame с именами)."""
    es = [e for e in entries if e.vectors is not None and len(e.vectors) > 0]
    if not es:
        return pd.DataFrame()
    C = np.stack([np.asarray(e.centroid(), dtype=np.float64) for e in es])
    s = C @ C.T
    s = np.clip(s, -1.0, 1.0)
    np.fill_diagonal(s, 1.0)
    names = [e.display_name for e in es]
    return pd.DataFrame(s, index=names, columns=names)


# ------------------------------------------------------------------- tables
def fragments_table(entries) -> pd.DataFrame:
    """Таблица всех фрагментов с метаданными и сходством с центроидом."""
    rows = []
    for e in entries:
        if e.vectors is None or e.fragments is None:
            continue
        sims = trajectory_to_centroid(e)
        for meta, sim in zip(e.fragments, sims):
            rows.append({
                "Файл": e.display_name,
                "№ фрагмента": meta.index,
                "Начало, симв.": meta.start_char,
                "Конец, симв.": meta.end_char,
                "Токены": meta.tokens,
                "Сходство с центроидом": float(sim),
                "Текст": meta.text[:120].replace("\n", " "),
            })
    return pd.DataFrame(rows)


def outliers(entry, top: int = 5) -> pd.DataFrame:
    """Самые непохожие на центр фрагменты (сходствие по возрастанию)."""
    if entry.vectors is None or len(entry.vectors) == 0:
        return pd.DataFrame()
    sims = trajectory_to_centroid(entry)
    order = np.argsort(sims)[:max(1, int(top))]
    rows = []
    metas = entry.fragments or [None] * len(sims)
    for i in order:
        text = metas[i].text[:120].replace("\n", " ") if metas[i] is not None else "—"
        rows.append({
            "Файл": entry.display_name,
            "№ фрагмента": int(i),
            "Сходство с центроидом": float(sims[i]),
            "Текст": text,
        })
    return pd.DataFrame(rows)


def top_pairs(entries, mode: str = "most", top: int = 5) -> pd.DataFrame:
    """Топ пар фрагментов разных файлов по косинусному сходству."""
    if mode not in ("most", "least"):
        raise ValueError("mode должен быть 'most' или 'least'")
    es = [e for e in entries if e.vectors is not None and len(e.vectors) > 0]
    rows = []
    for i in range(len(es)):
        for j in range(i + 1, len(es)):
            s = pair_sims_between(es[i], es[j])
            if s.size == 0:
                continue
            k = min(int(top), s.size)
            if mode == "most":
                idx = np.argpartition(-s, k - 1)[:k]
            else:
                idx = np.argpartition(s, k - 1)[:k]
            n_j = len(es[j].vectors)
            for a in idx:
                rows.append({
                    "Файл 1": es[i].display_name,
                    "№ 1": int(a // n_j),
                    "Файл 2": es[j].display_name,
                    "№ 2": int(a % n_j),
                    "Сходство": float(s[a]),
                })
    if not rows:
        return pd.DataFrame(columns=["Файл 1", "№ 1", "Файл 2", "№ 2", "Сходство"])
    df = pd.DataFrame(rows)
    df = (df.sort_values("Сходство", ascending=(mode == "least"))
            .head(int(top)).reset_index(drop=True))
    return df


def distribution_frames(entries) -> list[pd.DataFrame]:
    """Наборы значений для гистограмм: внутри файлов и между парами."""
    frames = []
    for e in entries:
        w = pair_sims_within(e)
        if w.size:
            frames.append(pd.DataFrame({"Группа": f"внутри: {e.display_name}",
                                        "x": w}))
    es = [e for e in entries if e.vectors is not None and len(e.vectors) > 0]
    for i in range(len(es)):
        for j in range(i + 1, len(es)):
            b = pair_sims_between(es[i], es[j])
            if b.size:
                frames.append(pd.DataFrame({
                    "Группа": f"{es[i].display_name} ↔ {es[j].display_name}",
                    "x": b}))
    return frames


# ----------------------------------------------------------------- projection
def _project_points(entries) -> pd.DataFrame:
    """PCA-проекция (SVD) всех фрагментов и центроидов на плоскость."""
    es = [e for e in entries if e.vectors is not None and len(e.vectors) > 0]
    if not es:
        return pd.DataFrame(columns=["Файл", "№ фрагмента", "x", "y",
                                     "Тип", "is_centroid"])
    X = np.vstack([np.asarray(e.vectors, dtype=np.float64) for e in es])
    mean = X.mean(axis=0)
    Xc = X - mean
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    if vt.shape[0] < 2:                       # мало строк - дополняем нулями
        vt = np.vstack([vt, np.zeros((2 - vt.shape[0], vt.shape[1]))])
    P = vt[:2].T                               # (64, 2)
    coords = Xc @ P
    rows = []
    offset = 0
    for e in es:
        n = len(e.vectors)
        for j in range(n):
            rows.append({
                "Файл": e.display_name,
                "№ фрагмента": j,
                "x": float(coords[offset + j, 0]),
                "y": float(coords[offset + j, 1]),
                "Тип": "фрагмент",
                "is_centroid": False,
            })
        c = np.asarray(e.centroid(), dtype=np.float64)
        cc = (c - mean) @ P
        rows.append({
            "Файл": e.display_name,
            "№ фрагмента": None,
            "x": float(cc[0]),
            "y": float(cc[1]),
            "Тип": "центроид",
            "is_centroid": True,
        })
        offset += n
    return pd.DataFrame(rows)


def profile_compare(e1, e2) -> dict:
    """Данные для сопоставления профилей двух файлов (центроиды 64D)."""
    c1 = np.asarray(e1.centroid(), dtype=np.float64)
    c2 = np.asarray(e2.centroid(), dtype=np.float64)
    return {
        "name1": e1.display_name,
        "name2": e2.display_name,
        "v1": c1,
        "v2": c2,
        "diff": c1 - c2,
    }
