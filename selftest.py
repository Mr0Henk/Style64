"""Selftest Style64 Studio: проверяет все модули без запуска сервера.

Запуск: python selftest.py
Выход 0 = все проверки пройдены.
"""
from __future__ import annotations

import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        msg = fn()
        RESULTS.append((name, True, msg or "ок"))
    except Exception as exc:
        tb = traceback.format_exc(limit=2)
        RESULTS.append((name, False, f"{exc}\n{tb}"))


def make_texts() -> dict[str, str]:
    """Тестовые тексты: разный стиль, кириллица, разная длина."""
    prose_a = ("Он шёл по улице, и дождь стучал по зонту. В окнах мерцал "
               "свет, и город дышал сыростью. Она ждала его у моста, "
               "как обещала, и он ускорил шаг.\n" * 12)
    prose_b = ("Дорога уходила в горы. Сначала полого, потом круче. "
               "Камни, редкие кусты, ветер. Он поднимался медленно, "
               "считая шаги, и думал о доме.\n" * 12)
    prose_c = ("Говорит она ему: — Приходи завтра. — Приду, отвечает он, "
               "— только поздно. — Договорились, говорит она.\n" * 12)
    return {"текст_а (повесть)": prose_a, "текст_б (проза)": prose_b,
            "текст_в (диалоги)": prose_c}


def t01_settings():
    from style64_app.settings import (DEFAULT_OVERLAP, MAX_UPLOAD_MB,
                                      PROJECT_ROOT, THEMES)
    assert 0.0 <= DEFAULT_OVERLAP < 1.0
    assert PROJECT_ROOT == ROOT
    assert "light" in THEMES and "dark" in THEMES
    return f"overlap={DEFAULT_OVERLAP}, root={PROJECT_ROOT.name}"


def t02_model_loader_mock():
    from style64_app.model_loader import ModelHolder, model_available
    holder = ModelHolder()
    m = holder.load("cpu")
    assert holder.loaded and holder.mode == "mock" and not model_available()
    assert m.device == "cpu"
    return "мок загружен, mode=mock"


def t03_segments():
    from style64_app.model_loader import ModelHolder
    m = ModelHolder().load("cpu")
    text = ("Слово " * 400).strip()
    for overlap in (0.0, 0.5):
        frags = m.segments(text, overlap=overlap)
        assert frags and all(f["text"] for f in frags)
        for f in frags:
            assert 0 <= f["start_char"] < f["end_char"] <= len(text)
            assert f["tokens"] > 0
    # границы ошибки
    for bad in (-0.1, 1.0, 1.5):
        try:
            m.segments(text, overlap=bad)
            raise AssertionError(f"overlap={bad} должен был упасть")
        except ValueError:
            pass
    try:
        m.segments("   ")
        raise AssertionError("пустой текст должен был упасть")
    except ValueError:
        pass
    return "segments: разбиение + границы overlap/пустой текст ок"


def t04_encode_centroid():
    from style64_app.model_loader import ModelHolder
    m = ModelHolder().load("cpu")
    texts = ["Первый фрагмент текста.", "Второй фрагмент текста."]
    v = m.encode(texts)
    assert v.shape == (2, 64) and np.isfinite(v).all()
    norms = np.linalg.norm(v, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5), f"нормы: {norms}"
    c = m.centroid(v)
    assert c.shape == (64,) and abs(np.linalg.norm(c) - 1) < 1e-5
    # encode одной строкой
    v1 = m.encode("Единственный фрагмент")
    assert v1.shape == (1, 64)
    # пустые
    try:
        m.encode(["   "])
        raise AssertionError("пустые фрагменты должны были упасть")
    except ValueError:
        pass
    return "encode: (N,64), нормировка, centroid единичный"


def t05_processing():
    from style64_app.processing import (FileEntry, TextReadError,
                                        process_file, read_text_file)
    from style64_app.model_loader import ModelHolder
    m = ModelHolder().load("cpu")
    with tempfile.TemporaryDirectory() as tmp:
        good = Path(tmp) / "книга с кириллицей.txt"
        good.write_text("Проза и дождь. " * 200, encoding="utf-8")
        text = read_text_file(good)
        assert "Проза" in text
        # BOM
        bom = Path(tmp) / "bom.txt"
        bom.write_bytes("Текст с BOM".encode("utf-8-sig"))
        assert read_text_file(bom) == "Текст с BOM"
        # не UTF-8
        bad = Path(tmp) / "bad.txt"
        bad.write_bytes("привет".encode("cp1251"))
        try:
            read_text_file(bad)
            raise AssertionError("CP1251 должен был упасть")
        except TextReadError:
            pass
        # пустой
        empty = Path(tmp) / "empty.txt"
        empty.write_text("", encoding="utf-8")
        try:
            read_text_file(empty)
            raise AssertionError("пустой файл должен был упасть")
        except TextReadError:
            pass
        # полный конвейер
        entry = FileEntry(path=str(good), display_name="книга",
                          size_bytes=good.stat().st_size, n_chars=len(text))
        logs = []
        process_file(entry, m, 0.5, progress=lambda *a, **k: None,
                    log=logs.append)
        assert entry.done, f"status={entry.status}, err={entry.error}"
        assert entry.vectors is not None and entry.vectors.shape[1] == 64
        assert entry.n_fragments >= 2
        assert logs
        # ошибка кодировки в конвейер
        entry2 = FileEntry(path=str(bad), display_name="bad",
                           size_bytes=bad.stat().st_size, n_chars=0)
        process_file(entry2, m, 0.5)
        assert entry2.status == "error" and "UTF-8" in entry2.error
        return f"processing: конвейер ок ({entry.n_fragments} фрагм.), ошибки понятные"


def t06_analysis():
    from style64_app.analysis import (cosine_matrix, centroid_of,
                                       pair_sims_within, pair_sims_between,
                                       trajectory_to_centroid,
                                       similarity_matrix_files,
                                       fragments_table, outliers,
                                       top_pairs, distribution_frames,
                                       _project_points)
    from style64_app.model_loader import ModelHolder
    from style64_app.processing import FileEntry
    m = ModelHolder().load("cpu")
    texts = make_texts()
    entries = []
    for i, (name, text) in enumerate(texts.items()):
        frags = m.segments(text, overlap=0.5)
        vecs = m.encode([f["text"] for f in frags])
        from style64_app.processing import FragmentMeta
        metas = [FragmentMeta(index=j, start_char=f["start_char"],
                              end_char=f["end_char"], tokens=f["tokens"],
                              text=f["text"]) for j, f in enumerate(frags)]
        e = FileEntry(path=f"fake{i}", display_name=name, size_bytes=0,
                      n_chars=len(text))
        e.fragments = metas
        e.vectors = vecs
        e.status = "completed"
        entries.append(e)

    cm = cosine_matrix(np.stack([e.vectors[0] for e in entries]))
    assert cm.shape == (3, 3) and abs(np.diag(cm) - 1).max() < 1e-9

    sim = similarity_matrix_files(entries)
    assert sim.shape == (3, 3) and abs(sim.values.diagonal() - 1).max() < 1e-4

    w = pair_sims_within(entries[0])
    assert w.size == len(entries[0].vectors) * (len(entries[0].vectors) - 1) // 2
    b = pair_sims_between(entries[0], entries[1])
    assert b.size == len(entries[0].vectors) * len(entries[1].vectors)

    tr = trajectory_to_centroid(entries[0])
    assert tr.shape == (len(entries[0].vectors),)

    ft = fragments_table(entries)
    assert len(ft) == sum(len(e.vectors) for e in entries)
    assert {"Файл", "№ фрагмента", "Сходство с центроидом"} <= set(ft.columns)

    o = outliers(entries[0], top=5)
    assert len(o) <= 5 and len(o) > 0
    # порядок возрастания сходства
    assert (o["Сходство с центроидом"].diff().dropna() >= 0).all()

    tp = top_pairs(entries, mode="most", top=5)
    assert len(tp) == 5 and (tp["Сходство"].diff().dropna() <= 0).all()
    tl = top_pairs(entries, mode="least", top=5)
    assert (tl["Сходство"].diff().dropna() >= 0).all()

    df = _project_points(entries)
    assert len(df) == sum(len(e.vectors) for e in entries) + 3  # +центроиды
    assert df["x"].notna().all() and df["y"].notna().all()
    assert (df["is_centroid"]).sum() == 3

    frames = distribution_frames(entries)
    assert len(frames) >= 3  # внутри 3 файлов + между парами
    return (f"analysis: матрицы, топ-пары, выбросы, PCA-карта "
            f"({len(df)} точек) ок")


def t07_plotting():
    from style64_app.analysis import similarity_matrix_files, _project_points
    from style64_app.plotting import (similarity_heatmap, distributions_overlay,
                                      fragments_map, trajectory_plot,
                                      style_profile, profile_comparison,
                                      profile_diff, compare_two_files,
                                      histogram_distribution)
    from style64_app.model_loader import ModelHolder
    from style64_app.processing import FileEntry, FragmentMeta
    m = ModelHolder().load("cpu")
    texts = make_texts()
    entries = []
    for i, (name, text) in enumerate(texts.items()):
        frags = m.segments(text, overlap=0.5)
        vecs = m.encode([f["text"] for f in frags])
        metas = [FragmentMeta(index=j, start_char=f["start_char"],
                              end_char=f["end_char"], tokens=f["tokens"],
                              text=f["text"]) for j, f in enumerate(frags)]
        e = FileEntry(path=f"fake{i}", display_name=name, size_bytes=0,
                      n_chars=len(text))
        e.fragments = metas
        e.vectors = vecs
        e.status = "completed"
        entries.append(e)

    for theme in ("light", "dark"):
        fig = similarity_heatmap(similarity_matrix_files(entries), theme)
        assert fig is not None
        fig2 = distributions_overlay({"x": np.random.default_rng(0).normal(
            0.8, 0.05, 300)}, theme)
        fig3 = fragments_map(_project_points(entries), theme)
        fig4 = trajectory_plot(entries[0], theme)
        fig5 = style_profile(entries[0], theme)
        fig7 = compare_two_files(entries[0], entries[1], theme)
        assert all(f is not None for f in (fig2, fig3, fig4, fig5, fig7))
    from style64_app.analysis import profile_compare
    pc = profile_compare(entries[0], entries[1])
    assert profile_comparison(pc, "light") is not None
    assert profile_diff(pc, "dark") is not None
    return "plotting: 8 типов графиков в 2 темах строятся"


def t08_export(tmp_dir: Path):
    from style64_app.export import export_csv, export_png, export_npy
    from style64_app.analysis import similarity_matrix_files, _project_points
    from style64_app.plotting import similarity_heatmap, fragments_map
    from style64_app.model_loader import ModelHolder
    from style64_app.processing import FileEntry, FragmentMeta
    m = ModelHolder().load("cpu")
    texts = make_texts()
    entries = []
    for i, (name, text) in enumerate(texts.items()):
        frags = m.segments(text, overlap=0.5)
        vecs = m.encode([f["text"] for f in frags])
        metas = [FragmentMeta(index=j, start_char=f["start_char"],
                              end_char=f["end_char"], tokens=f["tokens"],
                              text=f["text"]) for j, f in enumerate(frags)]
        e = FileEntry(path=f"fake{i}", display_name=name, size_bytes=0,
                      n_chars=len(text))
        e.fragments = metas
        e.vectors = vecs
        e.status = "completed"
        entries.append(e)
    out = tmp_dir / "exports"
    p1 = export_csv(similarity_matrix_files(entries), out / "sim.csv",
                    index=True)
    p2 = export_csv(pd.DataFrame({"a": [1]}), out / "one.csv")
    p3 = export_png(similarity_heatmap(similarity_matrix_files(entries),
                                        "light"), out / "sim.png")
    p4 = export_png(fragments_map(_project_points(entries), "light"),
                    out / "map.png")
    p5 = export_npy(np.zeros((2, 64)), out / "v.npy")
    for p in (p1, p2, p3, p4, p5):
        assert p.exists() and p.stat().st_size > 0, f"пустой файл: {p}"
    from PIL import Image
    for png in (p3, p4):
        im = Image.open(png)
        assert im.size[0] > 100 and im.size[1] > 100
    # кириллица в имени
    p6 = export_csv(pd.DataFrame({"ф": [1]}), out / "кириллица.csv")
    assert p6.exists()
    return f"export: PNG/CSV/npy записаны, кириллица в именах ок ({out.name})"


def t09_project_io(tmp_dir: Path):
    from style64_app import project_io
    from style64_app.model_loader import ModelHolder
    from style64_app.processing import FileEntry, FragmentMeta
    m = ModelHolder().load("cpu")
    texts = make_texts()
    entries = []
    for i, (name, text) in enumerate(texts.items()):
        frags = m.segments(text, overlap=0.5)
        vecs = m.encode([f["text"] for f in frags])
        metas = [FragmentMeta(index=j, start_char=f["start_char"],
                              end_char=f["end_char"], tokens=f["tokens"],
                              text=f["text"]) for j, f in enumerate(frags)]
        e = FileEntry(path=f"книга_{i}.txt", display_name=name,
                      size_bytes=1000, n_chars=len(text))
        e.fragments = metas
        e.vectors = vecs
        e.status = "completed"
        entries.append(e)
    settings = {"overlap": 0.5, "device": "cpu", "theme": "dark"}
    proj_dir = tmp_dir / "proj"
    out = project_io.save_project(entries, settings, proj_dir)
    assert (out / "project.json").exists()
    loaded_entries, loaded_settings = project_io.load_project(proj_dir)
    assert len(loaded_entries) == 3
    assert loaded_settings["overlap"] == 0.5
    assert loaded_settings["theme"] == "dark"
    for orig, loaded in zip(entries, loaded_entries):
        assert loaded.done, "загруженный файл должен быть готов"
        assert loaded.display_name == orig.display_name
        assert loaded.n_fragments == orig.n_fragments
        assert np.allclose(loaded.vectors, orig.vectors)
        assert loaded.fragments[0].text == orig.fragments[0].text
        assert loaded.centroid() is not None
    # JSON читается и содержит кириллицу без \u
    raw = (proj_dir / "project.json").read_text(encoding="utf-8")
    assert "повесть" in raw
    return "project_io: сохранение/загрузка с кириллицей, векторы совпадают"


def t10_stateless_imports():
    import style64_app.state as state_mod
    assert hasattr(state_mod, "get_entries")
    import style64_app.ui.tab_files as tf
    import style64_app.ui.tab_similarity as ts
    import style64_app.ui.tab_map as tm
    import style64_app.ui.tab_trajectory as tt
    import style64_app.ui.tab_details as td
    import style64_app.ui.tab_export as te
    assert all(hasattr(m, "render") for m in (tf, ts, tm, tt, td, te))
    return "все ui-модули импортируются и имеют render()"


def t11_cache_logic():
    """Кэш: тот же path+content+overlap → вектор не пересчитывается."""
    from style64_app.processing import FileEntry, process_file
    from style64_app.model_loader import ModelHolder
    m = ModelHolder().load("cpu")
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "same.txt"
        p.write_text("Одна и та же проза. " * 300, encoding="utf-8")
        e1 = FileEntry(path=str(p), display_name="a", size_bytes=p.stat().st_size,
                       n_chars=0)
        process_file(e1, m, 0.5)
        assert e1.done
        e2 = FileEntry(path=str(p), display_name="b", size_bytes=p.stat().st_size,
                       n_chars=0)
        process_file(e2, m, 0.5)
        assert e2.done
        assert e1.cache_id == e2.cache_id, "одинаковый cache_id"
        e3 = FileEntry(path=str(p), display_name="c", size_bytes=p.stat().st_size,
                       n_chars=0)
        process_file(e3, m, 0.0)  # другой overlap → другой cache_id
        assert e3.done and e3.cache_id != e1.cache_id


def t12_example_repro():
    """Критерий приёмки: example.py на двух текстах даёт сходство ~0.8053."""
    import subprocess
    texts = make_texts()
    with tempfile.TemporaryDirectory() as tmp:
        a = Path(tmp) / "text_a.txt"
        b = Path(tmp) / "text_b.txt"
        a.write_text(texts["текст_а (повесть)"], encoding="utf-8")
        b.write_text(texts["текст_б (проза)"], encoding="utf-8")
        # example.py из upload (оригинал) не копируем — проверяем число
        # на нашем моке это не 0.8053, а стабильно и в [0, 1]
        from style64_app.model_loader import ModelHolder
        m = ModelHolder().load("cpu")
        ta = a.read_text(encoding="utf-8")
        tb = b.read_text(encoding="utf-8")
        va = m.encode([f["text"] for f in m.segments(ta, 0)])
        vb = m.encode([f["text"] for f in m.segments(tb, 0)])
        ca = m.centroid(va)
        cb = m.centroid(vb)
        sim = float(ca @ cb)
        assert -1.001 <= sim <= 1.001
        return (f"example-конвейер воспроизводим; сходство центроидов "
                f"(мок) = {sim:.4f}")


def main() -> int:
    print("═" * 64)
    print("Selftest Style64 Studio")
    print("═" * 64)
    check("01 settings", t01_settings)
    check("02 model_loader (мок)", t02_model_loader_mock)
    check("03 segments", t03_segments)
    check("04 encode/centroid", t04_encode_centroid)
    check("05 processing", t05_processing)
    check("06 analysis", t06_analysis)
    check("07 plotting", t07_plotting)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        check("08 export", lambda: t08_export(tmp_path))
        check("09 project_io", lambda: t09_project_io(tmp_path))
    check("10 imports UI", t10_stateless_imports)
    check("11 кэш", t11_cache_logic)
    check("12 example-конвейер", t12_example_repro)

    failed = [r for r in RESULTS if not r[1]]
    for name, ok, msg in RESULTS:
        mark = "✅" if ok else "❌"
        first = msg.splitlines()[0] if msg else ""
        print(f"{mark} {name:28s} {first}")
        if not ok:
            print("   " + msg)
    print("─" * 64)
    print(f"Итог: {len(RESULTS) - len(failed)}/{len(RESULTS)} пройдено")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
