"""Train the n-gram classifier of evaluation B and save it in the engine's model format.

Trains on the benchmark rows outside the expert test set (generator labels), with the C the frozen
protocol selected for evaluation B (32), and writes PREFIX.npz and PREFIX.json. The saved model is what
`run_scorpion.py --classifier PREFIX` loads, e.g. to time the engine with its classifier on another machine.

The shipped model is fitted to a solver tolerance of 1e-8, the setting of the paper from draft 0.7 on:

  python baselines/train_benchmark_classifier.py --tol 1e-8 --max-iter 100000 --out models/sensitivity_bench_v1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from baselines import classifier_experiment as ce  # noqa: E402
from baselines.common import LEVELS, REPO, sha256_file  # noqa: E402
from scorpion.classifier.features import DEFAULT_DIM  # noqa: E402
from scorpion.classifier.linear import LinearSensitivityClassifier  # noqa: E402

PROTOCOL_C = 32.0


def train(rows: list[dict], test_ids: set[str], C: float = PROTOCOL_C) -> tuple[LinearSensitivityClassifier, int]:
    pool = [r for r in rows if r["id"] not in test_ids]
    X = ce.ngram_matrix([r["text"] for r in pool])
    y = np.array([LEVELS.index(r["level"]) for r in pool])
    model = ce.fit(X, y, C)
    if list(model.classes_) != list(range(len(LEVELS))):
        raise SystemExit("the training rows do not cover all four levels")
    return LinearSensitivityClassifier(model.coef_, model.intercept_, LEVELS, DEFAULT_DIM), len(pool)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", type=Path, default=REPO / "benchmark" / "v1" / "benchmark_generator_labels.jsonl")
    ap.add_argument("--test-ids", type=Path, default=REPO / "benchmark" / "v1" / "expert_ids.txt")
    ap.add_argument("--out", type=Path, default=REPO / "models" / "sensitivity_bench_v1")
    ap.add_argument("--tol", type=float, default=ce.DEFAULT_TOL, help="solver tolerance (shipped model: 1e-8)")
    ap.add_argument("--max-iter", type=int, default=ce.MAX_ITER, help="solver iteration limit (with 1e-8: 100000)")
    args = ap.parse_args(argv)
    ce.set_solver(args.tol, args.max_iter)
    rows = ce.read_jsonl(args.benchmark)
    test_ids = {line.strip() for line in args.test_ids.read_text(encoding="utf-8").splitlines() if line.strip()}
    clf, n = train(rows, test_ids)
    clf.save(args.out, extra_meta={
        "trained_on": "benchmark v1 minus the expert test set, generator labels", "n_train": n, "C": PROTOCOL_C,
        "tol": ce.SOLVER["tol"], "max_iter": ce.SOLVER["max_iter"],
        "benchmark_sha256": sha256_file(args.benchmark), "test_ids_sha256": sha256_file(args.test_ids)})
    print(f"trained on {n} rows -> {args.out}.npz / .json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
