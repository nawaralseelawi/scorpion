from __future__ import annotations

import argparse
import json

from ..classifier.evaluation import required_n
from . import docsheet, ingest, label


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="scorpion.data", description="Build a REAL labeled dataset for Scorpion")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("ingest", help="folder of .txt/.md/.docx/.pdf -> unlabeled chunks (JSONL)")
    p.add_argument("folder"); p.add_argument("--out", default="data/unlabeled.jsonl")
    p.add_argument("--wrap", action="store_true", help="wrap each chunk in a neutral prompt instruction")
    p.add_argument("--strip-markings", action="store_true", help="remove classification stamps before labeling")
    p.add_argument("--min-chars", type=int, default=200); p.add_argument("--max-chars", type=int, default=1200)
    p.add_argument("--include", nargs="+", help="only files matching these patterns, e.g. --include 'a.docx' '*report*'")
    p.add_argument("--max-per-file", type=int, help="at most N chunks per document (stops one big file dominating)")

    p = sub.add_parser("import-csv", help="import an already-labeled CSV, mapping its labels to Scorpion levels")
    p.add_argument("csv"); p.add_argument("--out", default="data/imported.jsonl")
    p.add_argument("--text-col", required=True); p.add_argument("--label-col", required=True)
    p.add_argument("--map", required=True, help="e.g. UNCLASSIFIED=public,CONFIDENTIAL=confidential,SECRET=top_secret")
    p.add_argument("--group-col"); p.add_argument("--per-class", type=int)
    p.add_argument("--keep-markings", action="store_true", help="do NOT strip stamps (not recommended)")

    p = sub.add_parser("label", help="label chunks in the terminal (resumable)")
    p.add_argument("--input", default="data/unlabeled.jsonl"); p.add_argument("--output", default="data/real_labeled.jsonl")
    p.add_argument("--annotator", required=True)
    p.add_argument("--order", default="random", choices=["random", "uncertain"])
    p.add_argument("--classifier", help="model prefix used for --order uncertain, e.g. models/sensitivity_v0")
    p.add_argument("--limit", type=int); p.add_argument("--seed", type=int, default=7)

    p = sub.add_parser("agreement", help="inter-annotator agreement (quadratic-weighted kappa)")
    p.add_argument("a"); p.add_argument("b")

    p = sub.add_parser("merge", help="consensus of two annotators; disagreements go to a separate file")
    p.add_argument("a"); p.add_argument("b")
    p.add_argument("--out", default="data/real_consensus.jsonl"); p.add_argument("--disagreements", default="data/disagreements.jsonl")

    p = sub.add_parser("doc-sheet", help="write a CSV with one row per document, for a person to fill in the level")
    p.add_argument("--input", default="data/unlabeled.jsonl"); p.add_argument("--out", default="data/doc_labels.csv")

    p = sub.add_parser("apply-doc-labels", help="copy each document's level (from the CSV) onto all of its chunks")
    p.add_argument("--input", default="data/unlabeled.jsonl"); p.add_argument("--sheet", default="data/doc_labels.csv")
    p.add_argument("--out", default="data/real_labeled.jsonl"); p.add_argument("--annotator", default="doc-level")

    p = sub.add_parser("stats", help="counts per level / group / annotator")
    p.add_argument("path")

    a = ap.parse_args(argv)
    if a.cmd == "ingest":
        n = ingest.ingest_folder(a.folder, a.out, wrap=a.wrap, strip=a.strip_markings, min_chars=a.min_chars, max_chars=a.max_chars,
                                 include=a.include, max_per_file=a.max_per_file)
        print(f"wrote {n} chunks to {a.out}")
    elif a.cmd == "import-csv":
        counts = ingest.import_csv(a.csv, a.out, a.text_col, a.label_col, ingest.parse_mapping(a.map),
                                   group_col=a.group_col, strip=not a.keep_markings, per_class=a.per_class)
        print(json.dumps(counts, indent=1))
    elif a.cmd == "label":
        scorer = label.make_scorer(a.classifier) if a.classifier else None
        n = label.label_session(a.input, a.output, a.annotator, a.order, scorer, a.limit, a.seed)
        print(f"labeled {n} items -> {a.output}")
    elif a.cmd == "agreement":
        r = label.agreement(a.a, a.b)
        print(json.dumps({**r, "disagreements": len(r["disagreements"])}, indent=1))
    elif a.cmd == "merge":
        print(json.dumps(label.merge(a.a, a.b, a.out, a.disagreements), indent=1))
    elif a.cmd == "doc-sheet":
        n = docsheet.doc_sheet(a.input, a.out)
        print(f"wrote {n} documents to {a.out}. Fill the `level` column (public/internal/confidential/top_secret or عام/داخلي/سري/سري للغاية), then run apply-doc-labels.")
    elif a.cmd == "apply-doc-labels":
        print(json.dumps(docsheet.apply_doc_labels(a.input, a.sheet, a.out, a.annotator), ensure_ascii=False, indent=1))
    elif a.cmd == "stats":
        s = label.stats(a.path)
        print(json.dumps(s, ensure_ascii=False, indent=1))
        print(f"\nrule of thumb: ~{required_n(0.8, 0.05)} examples of a class to estimate its recall within +/-5 points "
              f"(~{required_n(0.8, 0.10)} for +/-10).")
    return 0
