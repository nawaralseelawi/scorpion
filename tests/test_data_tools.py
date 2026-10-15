import csv
import json

import numpy as np
import pytest

from scorpion.classifier.evaluation import bootstrap_ci, macro_f1_present, required_n, weighted_kappa
from scorpion.data import ingest, label
from scorpion.synth import LEVELS

LV = LEVELS


# ---------------------------------------------------------------- stripping / chunking
def test_strip_markings_removes_stamps_but_keeps_prose():
    t = ("SIPDIS\nC O N F I D E N T I A L SECTION 01 OF 02 BAGHDAD 000123\nClassified By: X. Reason: 1.4 (b)\n"
         "1. (C) The minister said the budget would be cut by 20 percent.\nسري للغاية\nاجتماع الوزير بخصوص الميزانية.\n"
         "They kept it secret for years, which angered the public and the press in the region.")
    out = ingest.strip_markings(t)
    assert "SIPDIS" not in out and "C O N F" not in out and "Classified" not in out and "(C)" not in out and "سري للغاية" not in out
    assert "budget would be cut" in out and "اجتماع الوزير" in out and "kept it secret for years" in out


def test_chunk_text_respects_limits_and_keeps_all_content():
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 60 for i in range(20))
    chunks = ingest.chunk_text(text, min_chars=200, max_chars=800)
    assert all(len(c) <= 800 for c in chunks) and len(chunks) > 3
    assert sum(c.count("Paragraph") for c in chunks) == 20
    assert ingest.chunk_text("short") == []


def test_ingest_folder_groups_and_wrap(tmp_path):
    d = tmp_path / "docs"
    (d / "sub").mkdir(parents=True)
    (d / "a.txt").write_text(("نص عربي طويل عن الإجراءات الإدارية. " * 40), encoding="utf-8")
    (d / "sub" / "b.md").write_text(("English paragraph about budgets. " * 40), encoding="utf-8")
    (d / "skip.bin").write_bytes(b"\x00\x01")
    out = tmp_path / "u.jsonl"
    n = ingest.ingest_folder(d, out, wrap=True)
    rows = label.load_jsonl(out)
    assert n == len(rows) >= 2
    assert {r["group"] for r in rows} == {"a.txt", "sub/b.md"}
    assert len({r["id"] for r in rows}) == len(rows)


def test_import_csv_maps_labels_strips_stamps_and_caps(tmp_path):
    p = tmp_path / "x.csv"
    with open(p, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "body", "cls"])
        for i in range(30):
            w.writerow([f"d{i}", "CONFIDENTIAL\n" + f"The delegation discussed item {i} at length with the ministry staff. " * 4, "confidential"])
        for i in range(30):
            w.writerow([f"p{i}", f"Public note {i} about the open training course for everyone. " * 4, "unclassified"])
        w.writerow(["z", "ignored label row " * 10, "weird"])
    out = tmp_path / "o.jsonl"
    counts = ingest.import_csv(p, out, "body", "cls", ingest.parse_mapping("UNCLASSIFIED=public,CONFIDENTIAL=confidential"),
                               group_col="id", per_class=10)
    assert counts["public"] == 10 and counts["confidential"] == 10 and counts["_skipped_unmapped"] == 1
    rows = label.load_jsonl(out)
    assert all("CONFIDENTIAL" not in r["text"] for r in rows) and all(r["order"] == "random" for r in rows)
    with pytest.raises(ValueError):
        ingest.parse_mapping("X=notalevel")


# ---------------------------------------------------------------- labeling session
def _inputs(seq):
    it = iter(seq)
    return lambda prompt="": next(it)


def test_label_session_resume_skip_undo(tmp_path):
    inp, out = tmp_path / "u.jsonl", tmp_path / "l.jsonl"
    rows = [{"id": f"id{i}", "text": f"text {i}", "group": f"g{i}"} for i in range(6)]
    inp.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    silent = lambda *_: None
    # label first as 2, skip second, label third as 0, undo it, label again as 3, quit
    n = label.label_session(str(inp), str(out), "ali", order="random", seed=1, input_fn=_inputs(["2", "s", "0", "u", "3", "q"]), print_fn=silent)
    got = label.load_jsonl(out)
    assert n == len(got) == 2 and {r["annotator"] for r in got} == {"ali"} and all(r["order"] == "random" for r in got)
    # resume: already-labeled ids are not offered again
    seen = []
    label.label_session(str(inp), str(out), "ali", seed=1, input_fn=lambda p="": (seen.append(p), "q")[1], print_fn=silent)
    done_ids = {r["id"] for r in got}
    todo_left = [r for r in rows if r["id"] not in done_ids]
    assert len(todo_left) == 4
    # a second annotator starts from scratch
    n2 = label.label_session(str(inp), str(out), "sara", seed=1, input_fn=_inputs(["1", "q"]), print_fn=silent)
    assert n2 == 1


def test_uncertain_order_uses_scorer_and_tags_rows(tmp_path):
    inp, out = tmp_path / "u.jsonl", tmp_path / "l.jsonl"
    rows = [{"id": f"id{i}", "text": f"t{i}", "group": "g"} for i in range(4)]
    inp.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    scores = {"t0": 0.4, "t1": 0.01, "t2": 0.3, "t3": 0.2}
    label.label_session(str(inp), str(out), "ali", order="uncertain", scorer=scores.get, input_fn=_inputs(["0", "0", "q"]), print_fn=lambda *_: None)
    got = label.load_jsonl(out)
    assert [r["id"] for r in got] == ["id1", "id3"] and all(r["order"] == "uncertain" for r in got)
    with pytest.raises(ValueError):
        label.label_session(str(inp), str(out), "x", order="uncertain", scorer=None)


def test_agreement_and_merge(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    la = ["public", "internal", "confidential", "top_secret", "public"]
    lb = ["public", "internal", "top_secret", "top_secret", "public"]
    for f, name, labs in ((a, "ali", la), (b, "sara", lb)):
        f.write_text("\n".join(json.dumps({"id": f"i{k}", "text": f"t{k}", "group": f"g{k}", "level": l, "annotator": name}) for k, l in enumerate(labs)), encoding="utf-8")
    ag = label.agreement(str(a), str(b))
    assert ag["shared"] == 5 and ag["raw_agreement"] == 0.8 and ag["disagreements"] == ["i2"]
    assert 0 < ag["weighted_kappa"] < 1
    m = label.merge(str(a), str(b), str(tmp_path / "c.jsonl"), str(tmp_path / "d.jsonl"))
    assert m == {"agreed": 4, "disputed": 1}
    assert {r["annotator"] for r in label.load_jsonl(tmp_path / "c.jsonl")} == {"consensus"}
    s = label.stats(str(a))
    assert s["rows"] == 5 and s["by_level"]["public"] == 2


# ---------------------------------------------------------------- statistics
def test_weighted_kappa_known_values():
    y = [0, 1, 2, 3] * 10
    assert weighted_kappa(y, y, 4) == pytest.approx(1.0)
    assert weighted_kappa(y, [3, 2, 1, 0] * 10, 4) < 0           # systematically opposite
    near = [min(v + 1, 3) if i % 5 == 0 else v for i, v in enumerate(y)]
    far = [3 - v if i % 5 == 0 else v for i, v in enumerate(y)]
    assert weighted_kappa(y, near, 4) > weighted_kappa(y, far, 4)  # adjacent-level disagreement hurts less


def test_required_n():
    assert required_n(0.5, 0.05) == 385 and required_n(0.8, 0.05) == 246


def test_bootstrap_ci_shrinks_with_more_groups_and_brackets_the_point():
    rng = np.random.default_rng(0)

    def make(n_groups):
        groups = np.repeat(np.arange(n_groups), 5)
        correct = (rng.random(len(groups)) < 0.8).astype(float)
        return groups, correct

    widths = []
    for ng in (20, 200):
        g, c = make(ng)
        point, lo, hi = bootstrap_ci(lambda idx: c[idx].mean(), g, n_boot=300, seed=1)
        assert lo <= point <= hi
        widths.append(hi - lo)
    assert widths[1] < widths[0]


def test_bootstrap_ci_is_wider_when_rows_are_clustered():
    """Resampling groups (not rows) must not understate uncertainty when chunks of a document are alike."""
    rng = np.random.default_rng(1)
    g = np.repeat(np.arange(30), 10)
    per_group = rng.random(30) < 0.5
    c = per_group[g].astype(float)                 # every chunk of a document has the same outcome
    _, lo_g, hi_g = bootstrap_ci(lambda idx: c[idx].mean(), g, n_boot=400, seed=2)
    _, lo_r, hi_r = bootstrap_ci(lambda idx: c[idx].mean(), np.arange(len(c)), n_boot=400, seed=2)
    assert (hi_g - lo_g) > (hi_r - lo_r)


def test_macro_f1_present_ignores_absent_classes():
    y = np.array([0, 0, 2, 2]); pred = np.array([0, 0, 2, 2])
    assert macro_f1_present(LV, y, pred) == 1.0


# ---------------------------------------------------------------- docx tables (real institutional documents are mostly tables)
def _make_docx(path):
    docx = pytest.importorskip("docx")
    d = docx.Document()
    d.add_paragraph("Intro paragraph before the table.")
    t = d.add_table(rows=3, cols=3)
    t.cell(0, 0).text, t.cell(0, 1).text, t.cell(0, 2).text = "No.", "Risk", "Action"
    t.cell(1, 0).text, t.cell(1, 1).text, t.cell(1, 2).text = "1", "weak digital adoption", "build a portal"
    merged = t.cell(2, 0).merge(t.cell(2, 2))
    merged.text = "merged summary row"
    d.add_paragraph("Closing paragraph after the table.")
    d.save(str(path))


def test_docx_reader_keeps_order_reads_tables_and_dedupes_merged_cells(tmp_path):
    p = tmp_path / "t.docx"
    _make_docx(p)
    text, stats = ingest._docx_text(p)
    parts = text.split("\n\n")
    assert parts[0] == "Intro paragraph before the table."
    assert parts[1] == "No. | Risk | Action" and parts[2] == "1 | weak digital adoption | build a portal"
    assert parts[3] == "merged summary row"            # merged cell appears once, not three times
    assert parts[-1] == "Closing paragraph after the table."
    assert stats["tables"] == 1 and stats["table_rows"] == 3 and stats["paragraphs"] == 2


def test_table_only_document_is_not_empty_after_ingest(tmp_path):
    docx = pytest.importorskip("docx")
    d = docx.Document()
    t = d.add_table(rows=40, cols=2)
    for i in range(40):
        t.cell(i, 0).text = f"risk {i}"
        t.cell(i, 1).text = "action plan with several words about governance and transparency " * 3
    d.save(str(tmp_path / "docs.docx"))
    out = tmp_path / "u.jsonl"
    n = ingest.ingest_folder(tmp_path, out)
    assert n >= 2
    man = json.loads((tmp_path / "u.jsonl.manifest.json").read_text(encoding="utf-8"))
    assert man["files"]["docs.docx"]["docx"]["table_rows"] == 40 and man["total_chunks"] == n
    assert "risk 39" in "".join(r["text"] for r in label.load_jsonl(out))


def test_chunk_text_hard_splits_a_long_block_without_punctuation():
    block = " ".join(["كلمة"] * 900)  # one huge table row, no sentence punctuation
    chunks = ingest.chunk_text(block, min_chars=200, max_chars=1000)
    assert len(chunks) >= 4 and all(len(c) <= 1000 for c in chunks)


def test_strip_keeps_original_for_annotators_but_trains_on_stripped(tmp_path):
    (tmp_path / "a.txt").write_text("C O N F I D E N T I A L\n\n" + "The delegation discussed the budget at length with ministry staff. " * 8, encoding="utf-8")
    out = tmp_path / "u.jsonl"
    ingest.ingest_folder(tmp_path, out, strip=True)
    rows = label.load_jsonl(out)
    assert rows and "C O N F" not in rows[0]["text"] and "C O N F" in rows[0]["display_text"]
    seen = []
    label.label_session(str(out), str(tmp_path / "l.jsonl"), "ali", input_fn=lambda p="": "q", print_fn=seen.append)
    assert any("C O N F" in str(x) for x in seen)        # the annotator was shown the stamp
    label.label_session(str(out), str(tmp_path / "l.jsonl"), "ali", input_fn=_inputs(["2", "q"]), print_fn=lambda *_: None)
    saved = label.load_jsonl(tmp_path / "l.jsonl")
    assert "C O N F" not in saved[0]["text"] and "display_text" not in saved[0]


def test_include_patterns_and_max_per_file(tmp_path):
    for name in ("big.txt", "small.txt", "other.txt"):
        (tmp_path / name).write_text("\n\n".join(f"Paragraph {i}. " + "word " * 60 for i in range(40 if name == "big.txt" else 3)), encoding="utf-8")
    out = tmp_path / "u.jsonl"
    n = ingest.ingest_folder(tmp_path, out, include=["big.txt", "small.txt"], max_per_file=5, max_chars=600)
    rows = label.load_jsonl(out)
    assert {r["group"] for r in rows} == {"big.txt", "small.txt"}            # other.txt never read
    assert sum(1 for r in rows if r["group"] == "big.txt") == 5 and n == len(rows)
    man = json.loads((tmp_path / "u.jsonl.manifest.json").read_text(encoding="utf-8"))
    assert man["files"]["big.txt"]["chunks_available"] > 5
    out2 = tmp_path / "u2.jsonl"
    ingest.ingest_folder(tmp_path, out2, include=["big.txt"], max_per_file=5, max_chars=600)
    assert [r["id"] for r in label.load_jsonl(out2) if r["group"] == "big.txt"] == [r["id"] for r in rows if r["group"] == "big.txt"]  # reproducible


def test_stats_works_on_unlabeled_pool(tmp_path):
    p = tmp_path / "u.jsonl"
    p.write_text("\n".join(json.dumps({"id": f"i{k}", "text": "t", "group": f"g{k % 2}"}) for k in range(4)), encoding="utf-8")
    s = label.stats(str(p))
    assert s["rows"] == 4 and s["unlabeled"] == 4 and s["groups"] == 2 and sum(s["by_level"].values()) == 0


# ---------------------------------------------------------------- document-level labels
def _pool(tmp_path):
    rows = [{"id": f"{g}{i}", "text": f"text {g} {i}", "group": g} for g in ("a.docx", "b.docx", "c.docx") for i in range(3)]
    p = tmp_path / "u.jsonl"
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    return p


def test_doc_sheet_and_apply_roundtrip_with_arabic_and_english_levels(tmp_path):
    from scorpion.data import docsheet
    pool = _pool(tmp_path)
    assert docsheet.doc_sheet(str(pool), str(tmp_path / "s.csv")) == 3
    raw = (tmp_path / "s.csv").read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")                       # BOM so Excel shows Arabic correctly
    rows = list(csv.DictReader(open(tmp_path / "s.csv", encoding="utf-8-sig", newline="")))
    assert [r["group"] for r in rows] == ["a.docx", "b.docx", "c.docx"] and rows[0]["chunks"] == "3"
    for r, lvl in zip(rows, ["سري للغاية", "Internal", ""]):  # c.docx left blank
        r["level"] = lvl
    with open(tmp_path / "s.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    res = docsheet.apply_doc_labels(str(pool), str(tmp_path / "s.csv"), str(tmp_path / "l.jsonl"))
    assert res["chunks_labeled"] == 6 and res["documents_unlabeled"] == 1
    assert res["documents_by_level"]["top_secret"] == 1 and res["documents_by_level"]["internal"] == 1
    out = label.load_jsonl(tmp_path / "l.jsonl")
    assert {r["group"] for r in out} == {"a.docx", "b.docx"} and all(r["label_source"] == "document" and r["order"] == "random" for r in out)


def test_parse_level_aliases_and_rejects_unknown(tmp_path):
    from scorpion.data import docsheet
    assert [docsheet.parse_level(v) for v in ("عام", "داخلي", "سري", "سرية", "سري للغاية", "سري جدا", "TOP SECRET", " Public ")] == \
        ["public", "internal", "confidential", "confidential", "top_secret", "top_secret", "top_secret", "public"]
    assert docsheet.parse_level("restricted") is None and docsheet.parse_level("") is None
    pool = _pool(tmp_path)
    (tmp_path / "bad.csv").write_text("group,chunks,chars,level,note\na.docx,3,10,restricted,\n", encoding="utf-8")
    with pytest.raises(ValueError):
        docsheet.apply_doc_labels(str(pool), str(tmp_path / "bad.csv"), str(tmp_path / "o.jsonl"))
    (tmp_path / "bad2.csv").write_text("group,chunks,chars,level,note\nzzz.docx,3,10,public,\n", encoding="utf-8")
    with pytest.raises(ValueError):
        docsheet.apply_doc_labels(str(pool), str(tmp_path / "bad2.csv"), str(tmp_path / "o.jsonl"))


def test_csv_field_limit_is_raised_without_overflow(monkeypatch):
    """Regression for the Windows failure: field_size_limit(sys.maxsize) raises OverflowError when the
    limit is a 32-bit C long. The helper must back off instead of failing, and still lift the default."""
    import csv
    from scorpion.data import ingest

    calls = []
    real = csv.field_size_limit

    def fake_limit(value=None):
        # Simulate a platform whose C long is 32-bit.
        if value is not None and value > 2**31 - 1:
            raise OverflowError("Python int too large to convert to C long")
        calls.append(value)
        return real()

    monkeypatch.setattr(csv, "field_size_limit", fake_limit)
    chosen = ingest._raise_csv_field_limit()
    assert chosen <= 2**31 - 1 and chosen > 131072 and calls == [chosen]
