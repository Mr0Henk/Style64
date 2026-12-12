# -*- coding: utf-8 -*-
"""Сохранение и загрузка проекта: project.json + векторы .npy.

Формат проекта файловый: метаданные и фрагменты - в JSON (UTF-8 без
экранирования кириллицы), векторы - отдельными файлами NumPy. Текст
фрагментов сохраняется только для возможности повторного анализа; это
явное действие пользователя, а не скрытая телеметрия.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np

from style64_app.processing import FileEntry, FragmentMeta

FORMAT_NAME = "style64-studio-project"
FORMAT_VERSION = 1


def save_project(entries, settings: dict, out_dir) -> Path:
    """Сохранить список файлов и настройки сессии в каталог out_dir."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files_meta = []
    for i, e in enumerate(entries):
        vec_name = f"vectors_{i:02d}.npy"
        if e.vectors is not None:
            np.save(out / vec_name, e.vectors)
        metas = []
        if e.fragments:
            metas = [{
                "index": m.index,
                "start_char": m.start_char,
                "end_char": m.end_char,
                "tokens": m.tokens,
                "text": m.text,
            } for m in e.fragments]
        files_meta.append({
            "name": e.display_name,
            "path": e.path,
            "size_bytes": e.size_bytes,
            "n_chars": e.n_chars,
            "n_fragments": e.n_fragments,
            "mode": e.mode,
            "overlap": e.overlap,
            "vectors_file": vec_name,
            "fragments": metas,
        })
    payload = {
        "format": FORMAT_NAME,
        "version": FORMAT_VERSION,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "settings": dict(settings),
        "files": files_meta,
    }
    (out / "project.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def load_project(in_dir) -> tuple[list[FileEntry], dict]:
    """Загрузить проект: возвращает список FileEntry и настройки."""
    src = Path(in_dir)
    payload = json.loads((src / "project.json").read_text(encoding="utf-8"))
    if payload.get("format") != FORMAT_NAME:
        raise ValueError(f"Неизвестный формат проекта: {payload.get('format')!r}")
    entries: list[FileEntry] = []
    for meta in payload.get("files", []):
        vectors = None
        vec_file = meta.get("vectors_file")
        if vec_file and (src / vec_file).is_file():
            vectors = np.load(src / vec_file, allow_pickle=False)
        e = FileEntry(path=str(meta.get("path", "")),
                      display_name=str(meta.get("name", "файл")),
                      size_bytes=int(meta.get("size_bytes", 0)),
                      n_chars=int(meta.get("n_chars", 0)))
        e.mode = meta.get("mode")
        e._overlap = meta.get("overlap")
        if vectors is not None:
            e.vectors = np.asarray(vectors, dtype=np.float32)
        frags = meta.get("fragments") or []
        e.fragments = [FragmentMeta(
            index=int(f["index"]), start_char=int(f["start_char"]),
            end_char=int(f["end_char"]), tokens=int(f["tokens"]),
            text=str(f["text"])) for f in frags]
        e.status = "completed" if e.vectors is not None else "queued"
        e._centroid = None
        entries.append(e)
    return entries, dict(payload.get("settings", {}))
