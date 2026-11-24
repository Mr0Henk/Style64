# -*- coding: utf-8 -*-
"""Построение графиков: тепловая карта, гистограммы, PCA-карта, траектории.

Каждая функция принимает тему ("light" или "dark") и возвращает объект
matplotlib Figure либо None, если данных недостаточно. Используется
бэкенд Agg: приложение работает без дисплея, в том числе в тестах.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from style64_app.analysis import (pair_sims_between, pair_sims_within,
                                  trajectory_to_centroid)
from style64_app.settings import THEMES


def _th(theme: str) -> dict:
    return THEMES.get(str(theme), THEMES["light"])


def _fig(width: float, height: float, theme: dict) -> Figure:
    fig = Figure(figsize=(width, height), constrained_layout=True)
    fig.patch.set_facecolor(theme["figure"])
    return fig


def _style_axes(ax, theme: dict) -> None:
    ax.set_facecolor(theme["axes"])
    ax.tick_params(colors=theme["text"], labelsize=9)
    for side in ax.spines.values():
        side.set_color(theme["grid"])
    ax.xaxis.label.set_color(theme["text"])
    ax.yaxis.label.set_color(theme["text"])
    ax.title.set_color(theme["text"])
    ax.grid(True, color=theme["grid"], linewidth=0.6, alpha=0.7)


def _legend(fig_or_ax, theme: dict) -> None:
    leg = fig_or_ax.get_legend()
    if leg is not None:
        for text in leg.get_texts():
            text.set_color(theme["text"])


def _moving_avg(x: np.ndarray, w: int = 9) -> np.ndarray:
    if len(x) < w:
        return x
    return np.convolve(x, np.ones(w) / w, mode="valid")


# ------------------------------------------------------------------- plots
def similarity_heatmap(df: pd.DataFrame, theme: str = "light"):
    """Тепловая карта матрицы сходств центроидов файлов."""
    th = _th(theme)
    if df is None or df.empty or df.shape[0] < 2:
        return None
    n = df.shape[0]
    fmt = "%.4f" if n <= 12 else "%.2f"
    fs = 8 if n <= 8 else (7 if n <= 12 else 5)
    fig = _fig(min(10.0, 3.5 + 0.55 * n), min(9.0, 3.2 + 0.55 * n), th)
    ax = fig.subplots()
    im = ax.imshow(df.values, vmin=0, vmax=1, cmap=th["cmap"], aspect="auto")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(df.columns, rotation=45, ha="right", fontsize=fs)
    ax.set_yticklabels(df.index, fontsize=fs)
    for i in range(n):
        for j in range(n):
            val = df.values[i, j]
            color = "white" if val > 0.62 else th["text"]
            ax.text(j, i, fmt % val, ha="center", va="center",
                    fontsize=fs - 1, color=color)
    ax.set_title("Косинусное сходство центроидов", fontsize=12)
    cb = fig.colorbar(im, ax=ax, shrink=0.85)
    cb.set_label("сходство", color=th["text"], fontsize=9)
    cb.ax.tick_params(colors=th["text"], labelsize=8)
    cb.outline.set_edgecolor(th["grid"])
    fig.patch.set_facecolor(th["figure"])
    return fig


def distributions_overlay(data: dict, theme: str = "light", title: str = ""):
    """Наложенные гистограммы распределений {"имя": {"x": значения}}."""
    th = _th(theme)
    if not data:
        return None
    fig = _fig(9.5, 5.2, th)
    ax = fig.subplots()
    plotted = False
    for k, (name, payload) in enumerate(data.items()):
        if isinstance(payload, dict):
            values = np.asarray(payload.get("x", []), dtype=np.float64).ravel()
            vline = payload.get("vline")
        else:
            values = np.asarray(payload, dtype=np.float64).ravel()
            vline = None
        if values.size == 0:
            continue
        label = str(payload.get("label", name)) if isinstance(payload, dict) else str(name)
        ax.hist(values, bins=60, alpha=0.55, density=True, histtype="stepfilled",
                color=th["palette"][k % len(th["palette"])], label=label)
        plotted = True
        if vline is not None:
            ax.axvline(float(vline), color=th["palette"][k % len(th["palette"])],
                       ls="--", lw=1.4)
    if not plotted:
        return None
    ax.set_xlabel("Косинусное сходство фрагментов")
    ax.set_ylabel("Плотность")
    ax.set_title(title or "Распределения сходства фрагментов", fontsize=12)
    ax.legend(fontsize=8, loc="upper left")
    _style_axes(ax, th)
    _legend(ax, th)
    return fig


def fragments_map(df: pd.DataFrame, theme: str = "light"):
    """PCA-карта фрагментов и центроидов (проекция на две компоненты)."""
    th = _th(theme)
    if df is None or df.empty:
        return None
    fig = _fig(10.2, 6.0, th)
    ax = fig.subplots()
    names = list(dict.fromkeys(df["Файл"].tolist()))
    for k, name in enumerate(names):
        sub = df[(df["Файл"] == name) & (~df["is_centroid"])]
        color = th["palette"][k % len(th["palette"])]
        ax.scatter(sub["x"], sub["y"], s=12, alpha=0.45, color=color, label=name)
    cents = df[df["is_centroid"]]
    for k, (_, row) in enumerate(cents.iterrows()):
        color = th["palette"][names.index(row["Файл"]) % len(th["palette"])]
        ax.scatter(row["x"], row["y"], s=260, marker="*", color=color,
                   edgecolors=th["text"], linewidths=0.8, zorder=5)
    if len(cents):
        ax.scatter([], [], s=200, marker="*", color=th["text"],
                   label="центроиды")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("Карта фрагментов (PCA)", fontsize=12)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1.0),
              borderaxespad=0)
    _style_axes(ax, th)
    _legend(ax, th)
    return fig


def trajectory_plot(entry, theme: str = "light"):
    """Траектория стиля: сходство фрагментов с центроидом по ходу файла."""
    th = _th(theme)
    if entry is None or entry.vectors is None or len(entry.vectors) == 0:
        return None
    sims = trajectory_to_centroid(entry)
    fig = _fig(10.0, 4.6, th)
    ax = fig.subplots()
    ax.plot(sims, alpha=0.25, color=th["palette"][0], lw=0.9)
    ax.plot(_moving_avg(sims), color=th["palette"][0], lw=2.2,
            label=entry.display_name)
    ax.axhline(float(np.mean(sims)), color=th["palette"][3], ls=":", lw=1.2,
               label=f"среднее {np.mean(sims):.3f}")
    ax.set_xlabel("Номер фрагмента")
    ax.set_ylabel("Сходство с центроидом")
    ax.set_ylim(min(-0.05, float(sims.min()) - 0.05), 1.02)
    ax.set_title(f"Траектория стиля: {entry.display_name}", fontsize=12)
    ax.legend(fontsize=8)
    _style_axes(ax, th)
    _legend(ax, th)
    return fig


def style_profile(entry, theme: str = "light"):
    """Профиль стиля: столбики 64 компонент центроида."""
    th = _th(theme)
    if entry is None or entry.vectors is None or len(entry.vectors) == 0:
        return None
    c = np.asarray(entry.centroid(), dtype=np.float64)
    fig = _fig(10.0, 3.8, th)
    ax = fig.subplots()
    colors = [th["palette"][0] if v >= 0 else th["palette"][3] for v in c]
    ax.bar(range(64), c, color=colors, width=0.85)
    ax.set_xlabel("Компонента вектора")
    ax.set_ylabel("Значение")
    ax.set_title(f"Профиль стиля: {entry.display_name}", fontsize=12)
    _style_axes(ax, th)
    return fig


def profile_comparison(pc: dict, theme: str = "light"):
    """Сопоставление профилей двух файлов по компонентам с наибольшей разницей."""
    th = _th(theme)
    if not pc:
        return None
    diff = np.abs(np.asarray(pc["diff"], dtype=np.float64))
    top = np.argsort(-diff)[:16]
    fig = _fig(9.5, 4.8, th)
    ax = fig.subplots()
    pos = np.arange(len(top))
    ax.bar(pos - 0.21, np.asarray(pc["v1"])[top], width=0.42,
           color=th["palette"][0], label=pc["name1"])
    ax.bar(pos + 0.21, np.asarray(pc["v2"])[top], width=0.42,
           color=th["palette"][1], label=pc["name2"])
    ax.set_xticks(pos)
    ax.set_xticklabels([str(int(t)) for t in top], fontsize=8)
    ax.set_xlabel("Компонента вектора")
    ax.set_ylabel("Значение центроида")
    ax.set_title("Компоненты с наибольшим различием профилей", fontsize=12)
    ax.legend(fontsize=8)
    _style_axes(ax, th)
    _legend(ax, th)
    return fig


def profile_diff(pc: dict, theme: str = "light"):
    """Разность профилей двух файлов (компоненты с наибольшей разницей)."""
    th = _th(theme)
    if not pc:
        return None
    diff = np.asarray(pc["diff"], dtype=np.float64)
    top = np.argsort(-np.abs(diff))[:16]
    top = top[np.argsort(np.abs(diff)[top])]          # по возрастанию |разности|
    fig = _fig(9.5, 4.8, th)
    ax = fig.subplots()
    colors = [th["palette"][0] if diff[t] >= 0 else th["palette"][3] for t in top]
    ax.barh([str(int(t)) for t in top], diff[top], color=colors, height=0.7)
    ax.axvline(0.0, color=th["text"], lw=0.8)
    ax.set_xlabel(f"Разность: {pc['name1']} - {pc['name2']}")
    ax.set_ylabel("Компонента вектора")
    ax.set_title("Разность профилей стиля", fontsize=12)
    _style_axes(ax, th)
    return fig


def compare_two_files(e1, e2, theme: str = "light"):
    """Диаграмма сравнения двух файлов: внутренние и межфайловые распределения."""
    th = _th(theme)
    if e1 is None or e2 is None or e1.vectors is None or e2.vectors is None:
        return None
    w1 = pair_sims_within(e1)
    w2 = pair_sims_within(e2)
    cross = pair_sims_between(e1, e2)
    fig = _fig(9.5, 5.2, th)
    ax = fig.subplots()
    if w1.size:
        ax.hist(w1, bins=60, alpha=0.55, density=True, histtype="stepfilled",
                 color=th["palette"][0], label=f"внутри: {e1.display_name}")
    if w2.size:
        ax.hist(w2, bins=60, alpha=0.55, density=True, histtype="stepfilled",
                 color=th["palette"][1], label=f"внутри: {e2.display_name}")
    if cross.size:
        ax.hist(cross, bins=60, alpha=0.55, density=True, histtype="stepfilled",
                 color=th["palette"][2],
                 label=f"{e1.display_name} ↔ {e2.display_name}")
    c1 = np.asarray(e1.centroid(), dtype=np.float64)
    c2 = np.asarray(e2.centroid(), dtype=np.float64)
    sim = float(np.clip(c1 @ c2, -1, 1))
    ax.axvline(sim, color=th["text"], ls="--", lw=1.6,
               label=f"центроиды: {sim:.4f}")
    ax.set_xlabel("Косинусное сходство фрагментов")
    ax.set_ylabel("Плотность")
    ax.set_title(f"Сравнение: {e1.display_name} и {e2.display_name}", fontsize=12)
    ax.legend(fontsize=8)
    _style_axes(ax, th)
    _legend(ax, th)
    return fig


def histogram_distribution(values, theme: str = "light", title: str = "",
                           xlabel: str = "Значение"):
    """Одиночная гистограмма массива значений или DataFrame со столбцом x."""
    th = _th(theme)
    if values is None:
        return None
    if isinstance(values, pd.DataFrame):
        if "x" not in values.columns:
            return None
        data = np.asarray(values["x"], dtype=np.float64)
    else:
        data = np.asarray(values, dtype=np.float64).ravel()
    if data.size == 0:
        return None
    fig = _fig(9.0, 4.8, th)
    ax = fig.subplots()
    ax.hist(data, bins=60, color=th["palette"][0], alpha=0.85)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Число пар")
    ax.set_title(title or "Распределение значений", fontsize=12)
    _style_axes(ax, th)
    return fig
