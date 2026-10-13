"""Evaluation helpers shared by the training script and the embedding notebook (numpy only)."""
from __future__ import annotations

import numpy as np

from .linear import ordinal_decide_batch


def prf(y_true, y_pred, positive) -> tuple[float, float, float]:
    """Precision / recall / F1 where `positive` is a set of class indices."""
    tp = sum(1 for t, p in zip(y_true, y_pred) if t in positive and p in positive)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t not in positive and p in positive)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t in positive and p not in positive)
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
    return pr, rc, f1


def per_level_report(levels: list[str], y_true, y_pred) -> dict:
    out = {lvl: dict(zip(("precision", "recall", "f1"), prf(y_true, y_pred, {i}))) for i, lvl in enumerate(levels)}
    out["macro_f1"] = float(np.mean([out[l]["f1"] for l in levels]))
    out["accuracy"] = float(np.mean([t == p for t, p in zip(y_true, y_pred)]))
    return out


def confusion(levels: list[str], y_true, y_pred) -> list[list[int]]:
    m = [[0] * len(levels) for _ in levels]
    for t, p in zip(y_true, y_pred):
        m[t][p] += 1
    return m


def softmax_rows(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def threshold_sweep(levels: list[str], y: np.ndarray, probs: np.ndarray, taus=(0.2, 0.3, 0.4, 0.5, 0.6, 0.7),
                    sensitive=("confidential", "top_secret")) -> list[dict]:
    """For each tau (applied to every level): recall/precision of detecting level >= confidential,
    and the share of PUBLIC prompts wrongly flagged. This is the leakage-prevention trade-off."""
    sens = {levels.index(l) for l in sensitive}
    rows = []
    for tau in taus:
        pred = ordinal_decide_batch(levels, {l: tau for l in levels[1:]}, probs)
        pr, rc, _ = prf(y, pred, sens)
        pub = y == 0
        rows.append({"tau": tau, "recall_ge_confidential": rc, "precision": pr,
                     "public_flagged_rate": float(np.mean([p in sens for p in pred[pub]])) if pub.any() else 0.0})
    return rows


# ---------------------------------------------------------------- statistics for REAL-data evaluation
import math


def macro_f1_present(levels: list[str], y_true, y_pred) -> float:
    """Macro-F1 over the classes that actually occur in y_true (absent classes would otherwise count as 0)."""
    present = sorted(set(int(v) for v in y_true))
    return float(np.mean([prf(y_true, y_pred, {i})[2] for i in present])) if present else 0.0


def weighted_kappa(a, b, n_levels: int) -> float:
    """Quadratic-weighted Cohen's kappa between two annotators on ordinal labels (0..n_levels-1)."""
    a, b = np.asarray(a), np.asarray(b)
    if len(a) == 0:
        return float("nan")
    obs = np.zeros((n_levels, n_levels))
    for i, j in zip(a, b):
        obs[i, j] += 1
    obs /= obs.sum()
    exp = np.outer(obs.sum(axis=1), obs.sum(axis=0))
    w = np.array([[((i - j) / (n_levels - 1)) ** 2 for j in range(n_levels)] for i in range(n_levels)])
    den = (w * exp).sum()
    return float(1 - (w * obs).sum() / den) if den > 0 else 1.0


def bootstrap_ci(metric, groups, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float, float]:
    """Grouped (cluster) bootstrap: resample whole GROUPS (documents/sources) with replacement, so chunks of one
    document are never treated as independent. `metric(indices) -> float`. Returns (point, low, high)."""
    groups = np.asarray(groups)
    by_group: dict = {}
    for i, g in enumerate(groups):
        by_group.setdefault(g, []).append(i)
    keys = list(by_group)
    point = metric(np.arange(len(groups)))
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(len(keys), size=len(keys), replace=True)
        idx = np.concatenate([by_group[keys[k]] for k in pick])
        vals.append(metric(idx))
    lo, hi = np.nanpercentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(point), float(lo), float(hi)


def required_n(p: float = 0.8, margin: float = 0.05, z: float = 1.96) -> int:
    """Examples needed to estimate a proportion p (e.g. recall) within +/- margin at ~95% confidence."""
    return math.ceil(z * z * p * (1 - p) / (margin * margin))
