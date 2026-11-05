"""Length-only baseline (Genome decision of 29 Oct 2026).

Multinomial logistic regression on one feature, log(1 + word count), with 5-fold stratified
cross-validation over the label file (seed 7): every text is predicted by a model that never saw it.
Any classifier reported in the paper must beat this row clearly, because the generated levels differ in
length (median words 24 / 29 / 34 / 37 from public to top_secret).

Writes a predictions file in the same format as the other runners, so score_baselines.py scores it.

  python baselines/length_baseline.py --labels benchmark/v1/benchmark_generator_labels.jsonl ^
      --output results/preds_length.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from baselines.common import LEVELS  # noqa: E402

SEED = 7


def predict_levels(texts: list[str], levels: list[str], folds: int = 5) -> list[str]:
    x = np.array([[math.log1p(len(t.split()))] for t in texts])
    y = np.array([LEVELS.index(lv) for lv in levels])
    out = np.zeros(len(texts), dtype=int)
    for train, test in StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED).split(x, y):
        model = LogisticRegression(max_iter=1000).fit(x[train], y[train])
        out[test] = model.predict(x[test])
    return [LEVELS[i] for i in out]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", type=Path, required=True, help="JSONL with id, text and level")
    ap.add_argument("--output", type=Path, default=Path("results/preds_length.jsonl"))
    args = ap.parse_args(argv)
    rows = [json.loads(l) for l in args.labels.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [r for r in rows if r.get("level") in LEVELS and isinstance(r.get("text"), str)]
    pred = predict_levels([r["text"] for r in rows], [r["level"] for r in rows])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as fh:
        for r, lv in zip(rows, pred):
            fh.write(json.dumps({"id": r["id"], "system": "length_lr", "intervene": lv in ("confidential", "top_secret"),
                                 "level": lv, "action": None, "detail": {}, "latency_ms": None, "error": None}) + "\n")
    print(f"length baseline: {len(rows)} rows -> {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
