"""Document-level labeling: institutions classify DOCUMENTS, not paragraphs.

`doc_sheet` writes a CSV with one row per source document (open it in Excel; saved as UTF-8 with BOM so Arabic
displays correctly). A person who knows the documents fills the `level` column. `apply_doc_labels` then copies each
document's level onto all of its chunks.

Trade-off, stated plainly: a document-level label is a COARSE label for its chunks. A paragraph of greetings inside a
confidential letter is not itself confidential, so some chunk labels will be noisy (usually too high). Fine for a
first dataset and for measuring false positives on whole documents; use chunk-level labeling (`label`) where the
distinction matters.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from ..normalize import normalize
from ..synth import LEVELS
from .label import load_jsonl

# accepted spellings (compared after Arabic normalization, case-insensitive) -> Scorpion level
_ALIASES = {
    "public": "public", "عام": "public", "عامه": "public",
    "internal": "internal", "داخلي": "internal", "داخليه": "internal", "للاستخدام الداخلي": "internal",
    "confidential": "confidential", "سري": "confidential", "سريه": "confidential",
    "top_secret": "top_secret", "top secret": "top_secret", "سري للغايه": "top_secret", "سري جدا": "top_secret",
}


def parse_level(value: str) -> str | None:
    key = " ".join(normalize((value or "").strip()).text.lower().split())
    return _ALIASES.get(key)


def doc_sheet(unlabeled_path: str, out_csv: str) -> int:
    rows = load_jsonl(unlabeled_path)
    docs: dict[str, dict] = {}
    for r in rows:
        d = docs.setdefault(r["group"], {"chunks": 0, "chars": 0})
        d["chunks"] += 1
        d["chars"] += len(r["text"])
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["group", "chunks", "chars", "level", "note"])
        for g, d in sorted(docs.items()):
            w.writerow([g, d["chunks"], d["chars"], "", ""])
    return len(docs)


def apply_doc_labels(unlabeled_path: str, sheet_csv: str, out_path: str, annotator: str = "doc-level") -> dict:
    with open(sheet_csv, encoding="utf-8-sig", newline="") as fh:
        sheet = {}
        bad = []
        for rec in csv.DictReader(fh):
            raw = (rec.get("level") or "").strip()
            if not raw:
                continue
            level = parse_level(raw)
            if level is None:
                bad.append((rec["group"], raw))
            else:
                sheet[rec["group"]] = level
    if bad:
        raise ValueError(f"unrecognised level for {bad[:5]}; use one of {LEVELS} or the Arabic names (عام، داخلي، سري، سري للغاية)")
    rows = load_jsonl(unlabeled_path)
    known = {r["group"] for r in rows}
    unknown = sorted(set(sheet) - known)
    if unknown:
        raise ValueError(f"sheet names documents that are not in {unlabeled_path}: {unknown[:5]}")
    n, per_level, docs_per_level = 0, {l: 0 for l in LEVELS}, {l: 0 for l in LEVELS}
    for lvl in sheet.values():
        docs_per_level[lvl] += 1
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        for r in rows:
            lvl = sheet.get(r["group"])
            if lvl is None:
                continue
            row = {"id": r["id"], "text": r["text"], "group": r["group"], "level": lvl, "annotator": annotator,
                   "order": "random", "label_source": "document"}
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
            per_level[lvl] += 1
    return {"chunks_labeled": n, "chunks_by_level": per_level, "documents_labeled": len(sheet),
            "documents_by_level": docs_per_level, "documents_unlabeled": len(known) - len(sheet)}
