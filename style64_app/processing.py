# -*- coding: utf-8 -*-
"""Конвейер обработки файлов: чтение UTF-8, сегментация, кодирование.

Слой не зависит от интерфейса: FileEntry - обычный объект данных,
process_file выполняет полный конвейер и фиксирует понятные ошибки.
Тексты и векторы хранятся только в памяти сессии и в выгруженных файлах.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from style64_app.analysis import centroid_of


class TextReadError(Exception):
    """Ошибка чтения файла: кодировка, пустое содержимое, доступ."""


@dataclass
class FragmentMeta:
    """Метаданные фрагмента (границы в исходном тексте, токены)."""
    index: int
    start_char: int
    end_char: int
    tokens: int
    text: str


class FileEntry:
    """Один загруженный файл и результат его обработки."""

    def __init__(self, path: str, display_name: str, size_bytes: int,
                 n_chars: int = 0):
        self.path = str(path)
        self.display_name = str(display_name)
        self.size_bytes = int(size_bytes)
        self.n_chars = int(n_chars)
        self.fragments: list[FragmentMeta] | None = None
        self.vectors: np.ndarray | None = None
        self.status: str = "queued"      # queued | processing | completed | error
        self.error: str | None = None
        self.mode: str | None = None     # style64 | mock | npy
        self.duration_s: float | None = None
        self._overlap: float | None = None
        self._cache_id: str | None = None
        self._centroid: np.ndarray | None = None

    # ---------------------------------------------------------------- props
    @property
    def done(self) -> bool:
        return self.status == "completed"

    @property
    def n_fragments(self) -> int:
        if self.fragments:
            return len(self.fragments)
        if self.vectors is not None:
            return int(self.vectors.shape[0])
        return 0

    @property
    def cache_id(self) -> str | None:
        """Идентификатор кэша: содержимое файла + параметры обработки."""
        return self._cache_id

    @property
    def overlap(self) -> float | None:
        return self._overlap

    def centroid(self) -> np.ndarray | None:
        """Центроид векторов файла (нормированное среднее), с кэшем."""
        if self._centroid is None and self.vectors is not None:
            self._centroid = centroid_of(self.vectors)
        return self._centroid


def read_text_file(path) -> str:
    """Прочитать текстовый файл в UTF-8 (допустим BOM).

    CP1251 и другие однобайтовые кодировки отклоняются с понятной причиной.
    """
    p = Path(path)
    try:
        raw = p.read_bytes()
    except OSError as exc:
        raise TextReadError(f"Не удалось прочитать файл: {exc}") from exc
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise TextReadError(
            "Файл не в кодировке UTF-8: декодирование невозможно. "
            "Пересохраните текст в UTF-8 и повторите загрузку."
        ) from exc
    if not text.strip():
        raise TextReadError("Файл пуст или содержит только пробелы.")
    return text


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def process_file(entry: FileEntry, model, overlap: float,
                 progress=None, log=None) -> FileEntry:
    """Полный конвейер: чтение -> сегментация -> кодирование -> центроид.

    progress(frac, сообщение) вызывается по мере этапов; log(строка)
    получает человекочитаемые записи. Ошибки фиксируются в entry.error
    и не маскируются пустыми результатами.
    """
    started = time.perf_counter()

    def _log(message: str) -> None:
        if log is not None:
            log(message)

    def _progress(frac: float, message: str = "") -> None:
        if progress is not None:
            try:
                progress(frac, message)
            except Exception:            # noqa: BLE001 - индикатор не критичен
                pass

    entry.status = "processing"
    entry.error = None
    _log(f"Читаю файл «{entry.display_name}»…")
    _progress(0.1, "чтение файла")
    try:
        text = read_text_file(entry.path)
    except TextReadError as exc:
        entry.status = "error"
        entry.error = str(exc)
        entry.duration_s = time.perf_counter() - started
        _log(f"Ошибка: {exc}")
        return entry
    entry.n_chars = len(text)
    raw = Path(entry.path).read_bytes()
    entry._cache_id = _sha256_bytes(raw) + f"|{overlap}"
    entry._overlap = float(overlap)

    _log(f"Сегментирую ({len(text)} символов, перекрытие {overlap:g})…")
    _progress(0.3, "сегментация")
    frags = model.segments(text, overlap=overlap)
    metas = [FragmentMeta(index=i, start_char=f["start_char"],
                          end_char=f["end_char"], tokens=f["tokens"],
                          text=f["text"]) for i, f in enumerate(frags)]

    _log(f"Кодирую {len(metas)} фрагментов…")
    _progress(0.5, "кодирование фрагментов")
    vectors = model.encode([f.text for f in metas])

    entry.fragments = metas
    entry.vectors = vectors
    entry.mode = str(getattr(model, "mode", "style64"))
    entry._centroid = None
    entry.centroid()
    entry.status = "completed"
    entry.duration_s = time.perf_counter() - started
    _log(f"Готово: {len(metas)} фрагментов, {vectors.shape} векторов")
    _progress(1.0, "готово")
    return entry


def entry_from_npy(path, vectors: np.ndarray | None = None) -> FileEntry:
    """Файл готовых векторов (.npy): форма (N, 64), нормировка проверяется."""
    p = Path(path)
    if vectors is None:
        vectors = np.load(p, allow_pickle=False)
    v = np.asarray(vectors)
    if v.ndim != 2 or v.shape[1] != 64 or v.shape[0] == 0:
        raise TextReadError(
            f"Ожидался массив формы (N, 64), получен {v.shape}. "
            "Без корректных векторов анализ невозможен."
        )
    if not np.isfinite(v).all():
        raise TextReadError("Векторы содержат нечисловые значения (NaN/Inf).")
    entry = FileEntry(path=str(p), display_name=p.stem,
                      size_bytes=p.stat().st_size if p.exists() else 0)
    entry.vectors = v.astype(np.float32)
    entry.mode = "npy"
    entry.status = "completed"
    try:
        entry._cache_id = _sha256_bytes(p.read_bytes()) + "|npy"
    except OSError:
        entry._cache_id = None
    entry.centroid()
    return entry
