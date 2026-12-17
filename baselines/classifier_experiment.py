"""Classifier experiment of the frozen protocol (Genome, 10 Dec 2026).

Test set: the expert rows (benchmark/v1/expert_ids.txt). Training pool: every other benchmark row, with
generator labels. No gold label is read here: this script only trains and predicts.

Evaluation A (primary, "unseen topic"): for each topic, train on the pool rows of the other topics and
predict the test rows of that topic. Evaluation B (secondary, "seen topics"): train on the whole pool.
C is chosen by leave-one-topic-out macro-F1 on generator labels inside the training rows only (nested
inside every fold of A). Thresholds are fixed at 0.5 with the engine's ordinal rule.

Solver: scikit-learn's L-BFGS. At its default tolerance (1e-4) the fit stops before the optimum and two
runs need not stop at the same point, so the third decimal of the scores is not stable. The numbers of
the paper from draft 0.7 on use --tol 1e-8 --max-iter 100000, at which the fitted model is unique. The
defaults below remain those of the first run (tolerance 1e-4, 2000 iterations).

Features: "ngram" uses the engine's hashed n-gram features; "embedding" reads a matrix computed elsewhere
(NPZ with `ids` and `X`, one L2-normalised row per benchmark id) and fits the same kind of linear head.

Outputs, in the format of the other runners (no prompt text):
  preds_clf_<name>_A.jsonl, preds_clf_<name>_B.jsonl            classifier alone
  preds_scorpion+<name>_A.jsonl, preds_scorpion+<name>_B.jsonl  engine rules + classifier, destination cloud
  clf_<name>.meta.json                                           chosen C per fold, sizes, versions, hashes

  python baselines/classifier_experiment.py --features ngram --name ngram --tol 1e-8 --max-iter 100000 ^
      --out results
  python baselines/classifier_experiment.py --features embedding --embeddings results/e5_small.npz ^
      --name e5small --tol 1e-8 --max-iter 100000 --out results
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.sparse import csr_matrix, issparse
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from baselines.common import LEVELS, REPO, package_versions, sha256_file  # noqa: E402
from baselines.run_scorpion import INTERVENING  # noqa: E402
from scorpion import Scorpion  # noqa: E402
from scorpion.classifier import ClassifierResult  # noqa: E402
from scorpion.classifier.features import DEFAULT_DIM, featurize  # noqa: E402
from scorpion.classifier.linear import ordinal_decide  # noqa: E402
from scorpion.policy import load_policy  # noqa: E402

C_GRID = {"ngram": (0.5, 2.0, 8.0, 32.0), "embedding": (0.5, 2.0, 8.0)}
THRESHOLDS = {lv: 0.5 for lv in LEVELS[1:]}
SENSITIVE_FROM = LEVELS.index("confidential")
MAX_ITER = 2000
DEFAULT_TOL = 1e-4
SOLVER = {"tol": DEFAULT_TOL, "max_iter": MAX_ITER}


def set_solver(tol: float = DEFAULT_TOL, max_iter: int = MAX_ITER) -> None:
    """Set the stopping rule used by every fit of this module."""
    if not tol > 0 or max_iter < 1:
        raise SystemExit("--tol must be positive and --max-iter at least 1")
    SOLVER["tol"], SOLVER["max_iter"] = float(tol), int(max_iter)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def ngram_matrix(texts: list[str], dim: int = DEFAULT_DIM) -> csr_matrix:
    indptr, indices, data = [0], [], []
    for t in texts:
        f = featurize(t, dim)
        indices.extend(f.keys())
        data.extend(f.values())
        indptr.append(len(indices))
    return csr_matrix((data, indices, indptr), shape=(len(texts), dim), dtype=np.float32)


def embedding_matrix(path: Path, ids: list[str]) -> np.ndarray:
    with np.load(path, allow_pickle=False) as z:
        pos = {str(i): k for k, i in enumerate(z["ids"])}
        missing = [i for i in ids if i not in pos]
        if missing:
            raise SystemExit(f"{len(missing)} benchmark ids have no embedding in {path.name}")
        return np.asarray(z["X"], dtype=np.float32)[[pos[i] for i in ids]]


def fit(X, y: np.ndarray, C: float) -> LogisticRegression:
    model = LogisticRegression(C=C, max_iter=SOLVER["max_iter"], tol=SOLVER["tol"])
    model.fit(X, y)
    if int(np.max(model.n_iter_)) >= SOLVER["max_iter"]:
        raise SystemExit(f"the solver stopped at max_iter={SOLVER['max_iter']} before reaching tol={SOLVER['tol']}; "
                         "raise --max-iter")
    return model


def proba(model: LogisticRegression, X) -> np.ndarray:
    """Probabilities over all four levels, with zero columns for a level absent from the training rows."""
    p = model.predict_proba(X)
    full = np.zeros((p.shape[0], len(LEVELS)), dtype=np.float64)
    full[:, model.classes_] = p
    return full


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    scores = []
    for k in range(len(LEVELS)):
        tp = int(((y_pred == k) & (y_true == k)).sum())
        fp = int(((y_pred == k) & (y_true != k)).sum())
        fn = int(((y_pred != k) & (y_true == k)).sum())
        if tp + fp + fn == 0:
            continue
        scores.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(scores)) if scores else 0.0


def decide(probs: np.ndarray) -> list[str]:
    return [ordinal_decide(LEVELS, THRESHOLDS, row)[0] for row in probs]


def choose_c(X, y: np.ndarray, topics: np.ndarray, grid: tuple[float, ...]) -> tuple[float, dict[str, float]]:
    """Leave-one-topic-out macro-F1 on the given rows; ties go to the smaller C (stronger regularisation)."""
    scores: dict[str, float] = {}
    for C in grid:
        pred = np.zeros_like(y)
        for t in sorted(set(topics)):
            tr, te = topics != t, topics == t
            pred[te] = [LEVELS.index(lv) for lv in decide(proba(fit(X[tr], y[tr], C), X[te]))]
        scores[str(C)] = macro_f1(y, pred)
    best = max(grid, key=lambda c: (round(scores[str(c)], 6), -c))
    return best, scores


class LookupClassifier:
    """Engine classifier that returns probabilities computed for known texts (the test rows of one run)."""
    __name__ = "ml"

    def __init__(self, probs_by_text: dict[str, np.ndarray]):
        self._probs = probs_by_text

    def __call__(self, text: str) -> Optional[ClassifierResult]:
        probs = self._probs.get(text)
        if probs is None:
            return None
        level, conf = ordinal_decide(LEVELS, THRESHOLDS, probs)
        return ClassifierResult(level=level, confidence=conf, source="ml",
                                detail={"probs": {lv: round(float(p), 3) for lv, p in zip(LEVELS, probs)}})


def write_classifier_preds(path: Path, system: str, rows: list[dict], probs: np.ndarray) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for r, p, lv in zip(rows, probs, decide(probs)):
            fh.write(json.dumps({
                "id": r["id"], "system": system, "intervene": LEVELS.index(lv) >= SENSITIVE_FROM, "level": lv,
                "action": None, "detail": {"p_sensitive": round(float(p[SENSITIVE_FROM:].sum()), 6),
                                           "probs": [round(float(v), 6) for v in p]},
                "latency_ms": None, "error": None}) + "\n")


def write_engine_preds(path: Path, system: str, rows: list[dict], probs: np.ndarray, policy_path: Path) -> None:
    engine = Scorpion(policy=load_policy(policy_path))
    engine.classifier = LookupClassifier({r["text"]: p for r, p in zip(rows, probs)})
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            d = engine.inspect(r["text"], destination="cloud")
            fh.write(json.dumps({
                "id": r["id"], "system": system, "intervene": d.action in INTERVENING, "level": d.level,
                "action": d.action, "detail": {"finding_types": sorted({f.type for f in (d.findings or [])}),
                                               "n_findings": len(d.findings or [])},
                "latency_ms": None, "error": None}) + "\n")


def run_experiment(rows: list[dict], test_ids: set[str], X, grid: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray, dict]:
    """Returns (probs_A, probs_B) for the test rows in file order, and the selection record."""
    y = np.array([LEVELS.index(r["level"]) for r in rows])
    topics = np.array([r["topic"] for r in rows])
    is_test = np.array([r["id"] in test_ids for r in rows])
    pool = ~is_test
    n_test = int(is_test.sum())
    test_pos = np.cumsum(is_test) - 1
    probs_a = np.zeros((n_test, len(LEVELS)))
    record: dict = {"A": {}, "B": {}}
    for t in sorted(set(topics)):
        tr = pool & (topics != t)
        te = is_test & (topics == t)
        C, scores = choose_c(X[tr], y[tr], topics[tr], grid)
        probs_a[test_pos[te]] = proba(fit(X[tr], y[tr], C), X[te])
        record["A"][t] = {"C": C, "inner_macro_f1": scores, "n_train": int(tr.sum()), "n_test": int(te.sum())}
    C, scores = choose_c(X[pool], y[pool], topics[pool], grid)
    probs_b = proba(fit(X[pool], y[pool], C), X[is_test])
    record["B"] = {"C": C, "inner_macro_f1": scores, "n_train": int(pool.sum()), "n_test": n_test}
    return probs_a, probs_b, record


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", type=Path, default=REPO / "benchmark" / "v1" / "benchmark_generator_labels.jsonl")
    ap.add_argument("--test-ids", type=Path, default=REPO / "benchmark" / "v1" / "expert_ids.txt")
    ap.add_argument("--policy", type=Path, default=REPO / "oil_generic_v1.yaml")
    ap.add_argument("--features", choices=["ngram", "embedding"], required=True)
    ap.add_argument("--embeddings", type=Path, default=None, help="NPZ with ids and X (features=embedding)")
    ap.add_argument("--name", required=True, help="short system name used in file names, e.g. ngram")
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--tol", type=float, default=DEFAULT_TOL, help="solver tolerance (paper from draft 0.7: 1e-8)")
    ap.add_argument("--max-iter", type=int, default=MAX_ITER, help="solver iteration limit (with --tol 1e-8: 100000)")
    args = ap.parse_args(argv)
    set_solver(args.tol, args.max_iter)

    rows = read_jsonl(args.benchmark)
    test_ids = {line.strip() for line in args.test_ids.read_text(encoding="utf-8").splitlines() if line.strip()}
    missing = test_ids - {r["id"] for r in rows}
    if missing:
        raise SystemExit(f"{len(missing)} test ids are not in {args.benchmark.name}")
    if args.features == "embedding":
        if args.embeddings is None:
            raise SystemExit("--embeddings is required with --features embedding")
        X = embedding_matrix(args.embeddings, [r["id"] for r in rows])
    else:
        X = ngram_matrix([r["text"] for r in rows])

    started = time.time()
    probs_a, probs_b, record = run_experiment(rows, test_ids, X, C_GRID[args.features])
    test_rows = [r for r in rows if r["id"] in test_ids]
    args.out.mkdir(parents=True, exist_ok=True)
    for tag, probs in (("A", probs_a), ("B", probs_b)):
        write_classifier_preds(args.out / f"preds_clf_{args.name}_{tag}.jsonl", f"clf:{args.name}:{tag}", test_rows, probs)
        write_engine_preds(args.out / f"preds_scorpion+{args.name}_{tag}.jsonl", f"scorpion+{args.name}:{tag}",
                           test_rows, probs, args.policy)
    meta = {
        "protocol": "Genome decision log, 10 Dec 2026 (frozen before any run)",
        "features": args.features, "name": args.name, "c_grid": list(C_GRID[args.features]),
        "thresholds": THRESHOLDS, "max_iter": SOLVER["max_iter"], "tol": SOLVER["tol"],
        "benchmark_sha256": sha256_file(args.benchmark), "test_ids_sha256": sha256_file(args.test_ids),
        "policy_sha256": sha256_file(args.policy),
        "embeddings_sha256": sha256_file(args.embeddings) if args.embeddings else None,
        "n_rows": len(rows), "n_test": len(test_rows), "n_features": int(X.shape[1]), "sparse": bool(issparse(X)),
        "selection": record, "seconds": round(time.time() - started, 1),
        "versions": package_versions(["scikit-learn", "scipy", "numpy"]),
    }
    (args.out / f"clf_{args.name}.meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"{args.name}: A chosen C per topic {sorted({v['C'] for v in record['A'].values()})}, B chosen C {record['B']['C']}; "
          f"{len(test_rows)} test rows; {meta['seconds']} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
