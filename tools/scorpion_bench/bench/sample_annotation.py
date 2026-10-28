"""Draw the double-annotation sample from a generated benchmark.

The protocol (annotation guideline v1.2, section 11; Genome section 6): 20% of the benchmark is
labelled independently by two annotators who see neither the generator label nor each other's
labels. The sample is stratified by cell (topic x level x language mode) so that every cell is
represented equally, and it is drawn with a recorded seed so that it can be reproduced.

Outputs (in --out)
  annotation_set.jsonl   id, text, policy_id, lang_mode, group   (the annotators' input; no level)
  annotation_key.jsonl   id, topic, level, cell_id, model        (kept by the researchers only)
  annotation_manifest.json  seed, per-cell count, sha256 of both files

Usage
  python -m bench.sample_annotation --out out_full --per-cell 4 --seed 7
Then each annotator runs, from the engine repository:
  python -m scorpion.data label --annotator A1 --order random --input annotation_set.jsonl --output A1.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def draw(labels: list[dict], per_cell: int, seed: int) -> list[dict]:
    """Stratified sample: `per_cell` rows from every cell, deterministic for a seed."""
    by_cell: dict[str, list[dict]] = defaultdict(list)
    for r in labels:
        by_cell[r["cell_id"]].append(r)
    rng = random.Random(seed)
    chosen: list[dict] = []
    for cell in sorted(by_cell):
        rows = sorted(by_cell[cell], key=lambda r: r["id"])
        chosen.extend(rng.sample(rows, k=min(per_cell, len(rows))))
    rng.shuffle(chosen)
    return chosen


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="out_full", help="folder holding benchmark_generator_labels.jsonl; outputs go there too")
    ap.add_argument("--per-cell", type=int, default=4, help="rows per cell (4 x 230 cells = 920 = 20%% of 4,600)")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args(argv)
    out = Path(args.out)
    labels = _read_jsonl(out / "benchmark_generator_labels.jsonl")
    sample = draw(labels, args.per_cell, args.seed)
    unl_path, key_path = out / "annotation_set.jsonl", out / "annotation_key.jsonl"
    _write_jsonl(unl_path, [{"id": r["id"], "text": r["text"], "policy_id": r.get("policy_id", "oil_generic_v1"),
                             "lang_mode": r["lang_mode"], "group": r["topic"]} for r in sample])
    _write_jsonl(key_path, [{"id": r["id"], "topic": r["topic"], "level": r["level"], "cell_id": r["cell_id"], "model": r["model"]}
                            for r in sample])
    manifest = {"seed": args.seed, "per_cell": args.per_cell, "n": len(sample), "cells": len({r["cell_id"] for r in sample}),
                "source_rows": len(labels), "source_sha256": _sha256(out / "benchmark_generator_labels.jsonl"),
                "annotation_set_sha256": _sha256(unl_path), "annotation_key_sha256": _sha256(key_path)}
    (out / "annotation_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
