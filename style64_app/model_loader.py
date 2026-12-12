# -*- coding: utf-8 -*-
"""Загрузчик модели Style64: реальный комплект или мок-режим.

Реальный режим требует комплекта весов рядом с репозиторием
(style64.safetensors, encoder/, model_config.json) и установленных
зависимостей из requirements-model.txt. Без комплекта включается
мок-модель: та же сегментация и форма выходных данных (N, 64),
но векторы вычисляются по статистикам текста. Мок-режим позволяет
проверить интерфейс и тесты без закрытых весов.
"""
from __future__ import annotations

import hashlib
import re

import numpy as np

from style64_app.settings import DEFAULT_DEVICE, MODEL_DIR

WORD_RE = re.compile(r"\S+")
PIECE_CHARS = 3          # мок-токен: кусок слова из 3 символов
MAX_TOKENS = 512          # лимит энкодера
SPECIAL_TOKENS = 2        # резерв на служебные токены
CAPACITY = MAX_TOKENS - SPECIAL_TOKENS          # 510
SAFE_CAPACITY = max(1, CAPACITY - 2)            # 508: запас на префикс

_REQUIRED_FILES = ("style64.safetensors", "model_config.json", "style64.py")


def _torch_available() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def model_available() -> bool:
    """True, если комплект весов Style64 и зависимости на месте."""
    for name in _REQUIRED_FILES:
        if not (MODEL_DIR / name).is_file():
            return False
    if not (MODEL_DIR / "encoder").is_dir():
        return False
    return _torch_available()


def _token_offsets(text: str) -> list[tuple[int, int]]:
    """Границы мок-токенов: слова, нарезанные кусками по 3 символа."""
    offsets: list[tuple[int, int]] = []
    for m in WORD_RE.finditer(text):
        s, e = m.start(), m.end()
        pos = s
        while pos < e:
            nxt = min(pos + PIECE_CHARS, e)
            offsets.append((pos, nxt))
            pos = nxt
    return offsets


def _text_features(text: str) -> np.ndarray:
    """12 числовых характеристик текста (для мок-вектора)."""
    words = [w for w in re.split(r"\s+", text.strip()) if w]
    nw = max(1, len(words))
    letters = [c for c in text if c.isalpha()]
    digits = [c for c in text if c.isdigit()]
    spaces = [c for c in text if c.isspace()]
    sentences = [s for s in re.split(r"[.!?…]+", text) if s.strip()]
    uniq = len({w.lower().strip(".,!?;:«»()—") for w in words})
    avg_len = sum(len(w) for w in words) / nw
    feats = [
        len(text) / 5000.0,
        avg_len / 10.0,
        len(sentences) / max(1.0, nw / 12.0),
        uniq / nw,
        text.count(",") / nw,
        text.count(".") / nw,
        (text.count("!") + text.count("?")) / nw,
        (text.count("—") + text.count("–") + text.count("-")) / nw,
        text.count(":") / nw,
        text.count(";") / nw,
        len(digits) / nw,
        len(spaces) / max(1, len(text)),
    ]
    v = np.asarray(feats, dtype=np.float64)
    v[~np.isfinite(v)] = 0.0
    norm = np.linalg.norm(v)
    return v / norm if norm > 0 else v


# фиксированная проекция 12 признаков в 64 измерения (детерминизм между запусками)
_PROJ = np.random.default_rng(20241224).standard_normal((12, 64)) / np.sqrt(12.0)


class MockStyle64:
    """Мок-модель: та же схема сегментации и форма векторов, без весов."""

    mode = "mock"

    def __init__(self, device: str = "cpu"):
        self.device = str(device)

    # ------------------------------------------------------------- segments
    def segments(self, text: str, overlap: float = 0.0) -> list[dict]:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Текст пуст")
        if not 0 <= overlap < 1:
            raise ValueError("Перекрытие должно быть в диапазоне [0, 1)")
        offsets = _token_offsets(text)
        if not offsets:
            raise ValueError("Текст пуст")
        stride = max(1, round(SAFE_CAPACITY * (1 - overlap)))
        result: list[dict] = []
        start = 0
        while start < len(offsets):
            end = min(start + SAFE_CAPACITY, len(offsets))
            # не режем слово посередине
            while end < len(offsets) and end > start + 2:
                pos = offsets[end][0]
                if pos == 0 or not (text[pos - 1].isalnum() and text[pos].isalnum()):
                    break
                end -= 1
            # контроль лимита вместе со служебными токенами
            while end > start + 1 and (end - start) + SPECIAL_TOKENS > MAX_TOKENS:
                end -= 1
            a, b = offsets[start][0], offsets[end - 1][1]
            result.append({
                "start_char": a,
                "end_char": b,
                "tokens": end - start,
                "text": text[a:b],
            })
            if end == len(offsets):
                break
            previous = start
            next_start = min(start + stride, end)
            while next_start > previous + 1 and next_start < end:
                pos = offsets[next_start][0]
                if pos == 0 or not (text[pos - 1].isalnum() and text[pos].isalnum()):
                    break
                next_start -= 1
            start = next_start
        return result

    # -------------------------------------------------------------- encode
    def encode(self, texts, batch_size: int = 8) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        texts = list(texts)
        if not texts or any(not isinstance(x, str) or not x.strip() for x in texts):
            raise ValueError("Передайте непустые текстовые фрагменты")
        if batch_size < 1:
            raise ValueError("batch_size должен быть положительным")
        for x in texts:
            if len(_token_offsets(x)) + SPECIAL_TOKENS > MAX_TOKENS:
                raise ValueError("Фрагмент превышает 512 токенов. Используйте segments().")
        out = np.empty((len(texts), 64), dtype=np.float32)
        for i, x in enumerate(texts):
            digest = hashlib.md5(x.encode("utf-8")).hexdigest()
            rng = np.random.default_rng(int(digest[:12], 16))
            base = rng.standard_normal(64)
            style = _text_features(x) @ _PROJ
            v = 0.35 * base + 1.6 * style
            v = v / np.linalg.norm(v)
            out[i] = v.astype(np.float32)
        return out

    # ------------------------------------------------------------ centroid
    @staticmethod
    def centroid(vectors) -> np.ndarray:
        v = np.asarray(vectors, dtype=np.float32)
        if v.ndim != 2 or v.shape[1] != 64 or len(v) == 0 or not np.isfinite(v).all():
            raise ValueError("Ожидается непустой массив конечных векторов формы (N, 64)")
        center = v.mean(axis=0)
        norm = np.linalg.norm(center)
        if norm == 0:
            raise ValueError("Нулевая норма центроида")
        return center / norm


class ModelHolder:
    """Ленивая загрузка модели: реальный Style64 либо мок."""

    def __init__(self) -> None:
        self.loaded: bool = False
        self.mode: str | None = None
        self.warning: str | None = None
        self._model = None

    def load(self, device: str = DEFAULT_DEVICE):
        """Вернуть модель, загружая её при первом вызове."""
        if self.loaded:
            return self._model
        if model_available():
            try:
                from style64 import Style64  # комплект весов рядом с репозиторием
                self._model = Style64(device=device)
                self.mode = "style64"
            except Exception as exc:            # noqa: BLE001 - любой сбой загрузки
                self.warning = f"Модель Style64 не загрузилась: {exc}"
                self._model = MockStyle64(device)
                self.mode = "mock"
        else:
            self.warning = ("Комплект весов Style64 не найден "
                            "(style64.safetensors, encoder/). Включён мок-режим.")
            self._model = MockStyle64(device)
            self.mode = "mock"
        self.loaded = True
        return self._model


def model_status() -> dict:
    """Сводка о режиме модели для интерфейса."""
    return {
        "available": model_available(),
        "model_dir": str(MODEL_DIR),
        "mode_hint": ("Style64 найден: доступно кодирование TXT"
                      if model_available() else
                      "Style64 не найден: загрузите готовые векторы (.npy) "
                      "или демо-набор - без векторов анализ невозможен"),
    }
