"""Linear (multinomial logistic regression) sensitivity classifier, inference side.

The model is stored as `<prefix>.npz` (coef, intercept; loaded with allow_pickle=False, so no pickle
code execution) plus `<prefix>.json` (levels, hashing config, decision thresholds, provenance).
Inference needs only numpy. Training lives in `scorpion.classifier.train` (needs scikit-learn).

Decision rule (ordinal, tunable): return the HIGHEST level L such that P(level >= L) >= tau_L.
Lower tau means more cautious. Defaults are 0.5; tune them on a validation set that resembles
the institution's real prompts (see the threshold sweep printed by the training script).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np

from . import ClassifierResult
from .features import DEFAULT_DIM, FEATURE_VERSION, featurize, tokens

MIN_TOKENS = 3


def ordinal_decide(levels: list[str], thresholds: dict[str, float], probs: np.ndarray) -> tuple[str, float]:
    """Highest level L with P(level >= L) >= tau_L, else the lowest level. Returns (level, confidence)."""
    cum = np.cumsum(probs[::-1])[::-1]  # cum[i] = P(level >= levels[i])
    for i in range(len(levels) - 1, 0, -1):
        if cum[i] >= thresholds[levels[i]]:
            return levels[i], float(cum[i])
    return levels[0], float(probs[0])


def ordinal_decide_batch(levels: list[str], thresholds: dict[str, float], probs: np.ndarray) -> np.ndarray:
    """Vectorised `ordinal_decide` over an (n, n_levels) probability matrix; returns level indices."""
    cum = np.cumsum(probs[:, ::-1], axis=1)[:, ::-1]
    pred = np.full(len(probs), -1, dtype=np.int64)
    for i in range(len(levels) - 1, 0, -1):
        pred[(pred == -1) & (cum[:, i] >= thresholds[levels[i]])] = i
    pred[pred == -1] = 0
    return pred


class LinearSensitivityClassifier:
    __name__ = "ml"

    def __init__(self, coef: np.ndarray, intercept: np.ndarray, levels: list[str],
                 dim: int = DEFAULT_DIM, thresholds: dict[str, float] | None = None, meta: dict | None = None,
                 cap: str | None = None):
        if coef.shape != (len(levels), dim):
            raise ValueError(f"coef shape {coef.shape} does not match {len(levels)} levels x dim {dim}")
        self.coef, self.intercept = coef.astype(np.float32), intercept.astype(np.float32)
        self.levels, self.dim = levels, dim
        self.thresholds = {l: 0.5 for l in levels[1:]}
        self.thresholds.update(thresholds or {})
        self.meta = meta or {}
        if cap is not None and cap not in levels:
            raise ValueError(f"cap {cap!r} is not one of {levels}")
        self.cap = cap  # highest level this ML component may assign on its own (e.g. "internal")

    # ---------- persistence ----------
    @classmethod
    def load(cls, prefix: str | Path) -> "LinearSensitivityClassifier":
        prefix = Path(prefix)
        meta = json.loads(prefix.with_suffix(".json").read_text(encoding="utf-8"))
        if meta.get("feature_version") != FEATURE_VERSION:
            raise ValueError("model was trained with a different feature version; retrain it")
        with np.load(prefix.with_suffix(".npz"), allow_pickle=False) as z:
            return cls(z["coef"], z["intercept"], meta["levels"], meta["dim"], meta.get("thresholds"), meta)

    def save(self, prefix: str | Path, extra_meta: dict | None = None) -> None:
        prefix = Path(prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(prefix.with_suffix(".npz"), coef=self.coef, intercept=self.intercept)
        meta = {**self.meta, **(extra_meta or {}), "format": 1, "feature_version": FEATURE_VERSION,
                "dim": self.dim, "levels": self.levels, "thresholds": self.thresholds}
        prefix.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------- inference ----------
    def predict_proba(self, text: str) -> np.ndarray:
        feats = featurize(text, self.dim)
        if feats:
            idx = np.fromiter(feats.keys(), dtype=np.int64, count=len(feats))
            val = np.fromiter(feats.values(), dtype=np.float32, count=len(feats))
            logits = self.coef[:, idx] @ val + self.intercept
        else:
            logits = self.intercept.copy()
        logits = logits - logits.max()
        p = np.exp(logits)
        return p / p.sum()

    def decide(self, probs: np.ndarray) -> tuple[str, float]:
        return ordinal_decide(self.levels, self.thresholds, probs)

    def __call__(self, text: str) -> Optional[ClassifierResult]:
        if len(tokens(text)) < MIN_TOKENS:
            return None  # too little evidence: no opinion
        probs = self.predict_proba(text)
        level, conf = self.decide(probs)
        detail = {"probs": {l: round(float(p), 3) for l, p in zip(self.levels, probs)}}
        if self.cap and self.levels.index(level) > self.levels.index(self.cap):
            detail["capped_from"] = level
            level = self.cap
        return ClassifierResult(level=level, confidence=conf, source="ml", detail=detail)
