"""Train and evaluate the sensitivity classifier (needs scikit-learn + scipy; inference does not).

    python -m scorpion.classifier.train --out models/sensitivity_v0

Evaluation is LEAVE-ONE-FAMILY-OUT: for each template family index k, train on every family whose
index != k and test on the held-out family k (all four levels). This measures generalisation to
unseen genres of text, which is what matters. A random split is also reported ONLY to show how
inflated the numbers get when templates leak between train and test.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression

from ..synth import LEVELS, generate
from .features import DEFAULT_DIM, featurize
from .evaluation import confusion as _confusion, per_level_report as _plr, prf as _prf
from .linear import LinearSensitivityClassifier

SENSITIVE = ("confidential", "top_secret")


def _matrix(texts: list[str], dim: int) -> csr_matrix:
    indptr, indices, data = [0], [], []
    for t in texts:
        f = featurize(t, dim)
        indices.extend(f.keys())
        data.extend(f.values())
        indptr.append(len(indices))
    return csr_matrix((data, indices, indptr), shape=(len(texts), dim), dtype=np.float32)


def _fit(X, y, C: float) -> LinearSensitivityClassifier:
    lr = LogisticRegression(C=C, max_iter=2000)
    lr.fit(X, y)
    assert list(lr.classes_) == list(range(len(LEVELS)))
    return LinearSensitivityClassifier(lr.coef_, lr.intercept_, LEVELS, X.shape[1])


def _predict(clf: LinearSensitivityClassifier, texts: list[str], tau: float | None = None) -> list[int]:
    if tau is not None:
        clf.thresholds = {l: tau for l in LEVELS[1:]}
    return [LEVELS.index(clf.decide(clf.predict_proba(t))[0]) for t in texts]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="models/sensitivity_v0")
    ap.add_argument("--per-template", type=int, default=40)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--dim", type=int, default=DEFAULT_DIM)
    ap.add_argument("--C", type=float, default=None, help="fix C; otherwise chosen by LOFO macro-F1")
    a = ap.parse_args()

    rows = list(generate(a.per_template, a.seed))
    texts = [r["text"] for r in rows]
    y = np.array([LEVELS.index(r["level"]) for r in rows])
    fam = np.array([r["family_idx"] for r in rows])
    X = _matrix(texts, a.dim)
    n_fam = int(fam.max()) + 1
    print(f"{len(rows)} synthetic samples, {n_fam} template families per level, dim={a.dim}")

    def lofo(C: float):
        preds = np.zeros_like(y)
        probs_clf = []
        for k in range(n_fam):
            tr, te = np.where(fam != k)[0], np.where(fam == k)[0]
            clf = _fit(X[tr], y[tr], C)
            preds[te] = _predict(clf, [texts[i] for i in te])
            probs_clf.append((te, clf))
        return preds, probs_clf

    best_C, best_f1 = None, -1.0
    for C in ([a.C] if a.C else [0.5, 2.0, 8.0, 32.0]):
        preds, _ = lofo(C)
        f1 = _plr(LEVELS, y, preds)["macro_f1"]
        print(f"  C={C:<5} leave-one-family-out macro-F1 = {f1:.3f}")
        if f1 > best_f1:
            best_C, best_f1 = C, f1
    print(f"chosen C = {best_C}")

    # ---- LOFO report (honest) ----
    preds, folds = lofo(best_C)
    rep = _plr(LEVELS, y, preds)
    print("\nLeave-one-family-out (held-out genres), tau=0.5")
    print(f"{'level':<14}{'precision':>10}{'recall':>8}{'f1':>6}")
    for lvl in LEVELS:
        r = rep[lvl]
        print(f"{lvl:<14}{r['precision']:>10.3f}{r['recall']:>8.3f}{r['f1']:>6.3f}")
    print(f"accuracy {rep['accuracy']:.3f}   macro-F1 {rep['macro_f1']:.3f}")
    cm = _confusion(LEVELS, y, preds)
    print("confusion (rows=true, cols=pred):  " + "  ".join(f"{l[:5]:>6}" for l in LEVELS))
    for l, row in zip(LEVELS, cm):
        print(f"  {l:<14}" + "  ".join(f"{v:>6}" for v in row))

    # ---- threshold sweep on held-out predictions: the leakage-prevention lever ----
    sens = {LEVELS.index(l) for l in SENSITIVE}
    print("\nThreshold sweep (held-out genres): detect text at level >= confidential")
    print(f"{'tau':>5}{'recall':>9}{'precision':>11}{'public flagged':>16}")
    sweep = []
    for tau in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        p_tau = np.zeros_like(y)
        for te, clf in folds:
            p_tau[te] = _predict(clf, [texts[i] for i in te], tau)
        pr, rc, _ = _prf(y, p_tau, sens)
        pub_mask = y == 0
        flagged = float(np.mean([p in sens for p in p_tau[pub_mask]]))
        print(f"{tau:>5.1f}{rc:>9.3f}{pr:>11.3f}{flagged:>16.3f}")
        sweep.append({"tau": tau, "recall_ge_confidential": rc, "precision": pr, "public_flagged_rate": flagged})

    # ---- random split (LEAKY): shows the inflation, do not quote it ----
    rng = random.Random(0)
    idx = list(range(len(rows)))
    rng.shuffle(idx)
    cut = int(0.8 * len(idx))
    tr, te = idx[:cut], idx[cut:]
    clf_r = _fit(X[tr], y[tr], best_C)
    leaky = _plr(LEVELS, y[te], _predict(clf_r, [texts[i] for i in te]))
    print(f"\nRandom split (templates shared between train/test, INFLATED): accuracy {leaky['accuracy']:.3f}, macro-F1 {leaky['macro_f1']:.3f}")

    # ---- final model on all families ----
    final = _fit(X, y, best_C)
    final.thresholds = {l: 0.5 for l in LEVELS[1:]}
    out = Path(a.out)
    final.save(out, extra_meta={
        "name": "sensitivity_v0", "C": best_C, "trained_on": f"scorpion.synth seed={a.seed} per_template={a.per_template}",
        "samples": len(rows), "labels_note": "illustrative synthetic labels, not an institutional classification",
        "lofo_macro_f1": rep["macro_f1"], "lofo_accuracy": rep["accuracy"],
    })
    out.with_suffix(".eval.json").write_text(json.dumps({
        "lofo": rep, "confusion": cm, "threshold_sweep": sweep,
        "random_split_inflated": leaky, "C": best_C,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nsaved {out.with_suffix('.npz')}, {out.with_suffix('.json')}, {out.with_suffix('.eval.json')}")


if __name__ == "__main__":
    main()
