"""Embedding-based sensitivity classifier: a sentence-embedding model + a linear head.

Why: the hashed bag-of-n-grams model only knows the words it was trained on. A multilingual
sentence encoder (for example multilingual-e5) maps paraphrases and unseen wording to nearby
vectors, which is what is needed to generalise beyond the training templates.

Runtime needs `sentence-transformers` (and torch) only for the real embedder. The saved head is
just numbers (.npz, loaded with allow_pickle=False) plus a .json describing which encoder to use.
The encoder itself is downloaded from the model hub on first use; for an air-gapped deployment,
download it once on a connected machine and point `model` at the local folder.

Embeddings are computed on the RAW prompt text (not the Arabic-normalised view): the encoder was
trained on natural text and handles Arabic variants itself.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional, Protocol

import numpy as np

from . import ClassifierResult
from .features import featurize, tokens
from .linear import MIN_TOKENS, ordinal_decide


def safe_name(name: str) -> str:
    """Make a model name or LOCAL PATH usable inside a file name (Windows paths contain ':' and backslashes)."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")[-80:]


class Embedder(Protocol):
    dim: int

    def encode(self, texts: list[str]) -> np.ndarray: ...   # (n, dim) float32, L2-normalised

    def to_meta(self) -> dict: ...


class SentenceTransformerEmbedder:
    """Wraps sentence-transformers. For E5 models use prefix "query: " (the model card recommends it
    for linear-probe classification features)."""

    def __init__(self, model: str = "intfloat/multilingual-e5-small", prefix: str = "query: ",
                 batch_size: int = 32, device: Optional[str] = None):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:  # pragma: no cover - depends on the user's environment
            raise ImportError("pip install sentence-transformers") from e
        self.model_name, self.prefix, self.batch_size = model, prefix, batch_size
        self._model = SentenceTransformer(model, device=device)  # trust_remote_code stays False
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def encode(self, texts: list[str]) -> np.ndarray:
        out = self._model.encode(
            [self.prefix + t for t in texts], batch_size=self.batch_size,
            normalize_embeddings=True, show_progress_bar=len(texts) > 200, convert_to_numpy=True,
        )
        return np.asarray(out, dtype=np.float32)

    def to_meta(self) -> dict:
        return {"type": "sentence-transformers", "model": self.model_name, "prefix": self.prefix, "dim": self.dim}


class StubEmbedder:
    """Deterministic hashed bag-of-words 'embedding'. For tests and dry runs of the pipeline ONLY.
    It is NOT semantic: results obtained with it say nothing about real embedding models."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for r, t in enumerate(texts):
            for i, v in featurize(t, self.dim).items():
                out[r, i] = v
        return out

    def to_meta(self) -> dict:
        return {"type": "stub", "dim": self.dim}


def embedder_from_meta(meta: dict) -> Embedder:
    kind = meta.get("type")
    if kind == "stub":
        return StubEmbedder(meta["dim"])
    if kind == "sentence-transformers":
        return SentenceTransformerEmbedder(meta["model"], meta.get("prefix", ""))
    raise ValueError(f"unknown embedder type {kind!r}")


def fit_head(X: np.ndarray, y: np.ndarray, C: float = 2.0, n_levels: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Fit the linear head (multinomial logistic regression). Needs scikit-learn (training only)."""
    from sklearn.linear_model import LogisticRegression

    lr = LogisticRegression(C=C, max_iter=3000)
    lr.fit(X, y)
    if list(lr.classes_) != list(range(n_levels)):
        raise ValueError(f"every level must appear in the training data; got classes {list(lr.classes_)}")
    return lr.coef_.astype(np.float32), lr.intercept_.astype(np.float32)


class EmbeddingSensitivityClassifier:
    __name__ = "embedding"

    def __init__(self, coef: np.ndarray, intercept: np.ndarray, levels: list[str], embedder: Embedder,
                 thresholds: dict[str, float] | None = None, cap: str | None = None, meta: dict | None = None):
        if coef.shape != (len(levels), embedder.dim):
            raise ValueError(f"head shape {coef.shape} does not match {len(levels)} levels x embedder dim {embedder.dim}")
        if cap is not None and cap not in levels:
            raise ValueError(f"cap {cap!r} is not one of {levels}")
        self.coef, self.intercept = coef.astype(np.float32), intercept.astype(np.float32)
        self.levels, self.embedder, self.cap, self.meta = levels, embedder, cap, meta or {}
        self.thresholds = {l: 0.5 for l in levels[1:]}
        self.thresholds.update(thresholds or {})

    # ---------- persistence ----------
    def save(self, prefix: str | Path, extra_meta: dict | None = None) -> None:
        prefix = Path(prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(prefix.with_suffix(".npz"), coef=self.coef, intercept=self.intercept)
        meta = {**self.meta, **(extra_meta or {}), "format": 1, "kind": "embedding_head",
                "levels": self.levels, "thresholds": self.thresholds, "embedder": self.embedder.to_meta()}
        prefix.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, prefix: str | Path, embedder: Embedder | None = None, cap: str | None = None) -> "EmbeddingSensitivityClassifier":
        prefix = Path(prefix)
        meta = json.loads(prefix.with_suffix(".json").read_text(encoding="utf-8"))
        if meta.get("kind") != "embedding_head":
            raise ValueError("not an embedding-head model file")
        emb = embedder or embedder_from_meta(meta["embedder"])
        with np.load(prefix.with_suffix(".npz"), allow_pickle=False) as z:
            return cls(z["coef"], z["intercept"], meta["levels"], emb, meta.get("thresholds"), cap, meta)

    # ---------- inference ----------
    def predict_proba(self, text: str) -> np.ndarray:
        v = self.embedder.encode([text])[0]
        logits = self.coef @ v + self.intercept
        e = np.exp(logits - logits.max())
        return e / e.sum()

    def __call__(self, text: str) -> Optional[ClassifierResult]:
        if len(tokens(text)) < MIN_TOKENS:
            return None
        probs = self.predict_proba(text)
        level, conf = ordinal_decide(self.levels, self.thresholds, probs)
        detail = {"probs": {l: round(float(p), 3) for l, p in zip(self.levels, probs)}}
        if self.cap and self.levels.index(level) > self.levels.index(self.cap):
            detail["capped_from"] = level
            level = self.cap
        return ClassifierResult(level=level, confidence=conf, source="embedding", detail=detail)
