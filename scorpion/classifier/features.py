"""Hashed lexical features for the sensitivity classifier.

Design choices (all deliberate):
* uses the same Arabic normalization as the detectors (diacritics, alef/ya/ta-marbuta, digits);
* digit runs are masked to a shape token, so "1,500,000 دينار" and "250 USD" look alike;
* word uni+bi-grams plus character 3-5-grams inside words (robust to Arabic morphology and typos);
* feature hashing with crc32 (stable across processes, unlike Python's hash()), so the model file
  contains only numbers and can be loaded with numpy `allow_pickle=False` (no pickle).
"""
from __future__ import annotations

import math
import re
import zlib

from ..normalize import normalize

FEATURE_VERSION = 1
DEFAULT_DIM = 2 ** 15

_TOKEN = re.compile(r"\w+", re.UNICODE)
_DIGITS = re.compile(r"\d+")


def tokens(text: str) -> list[str]:
    t = normalize(text).text.lower()
    t = _DIGITS.sub("0", t)  # mask numbers
    return _TOKEN.findall(t)


def _h(s: str, dim: int) -> int:
    return zlib.crc32(s.encode("utf-8")) % dim


def featurize(text: str, dim: int = DEFAULT_DIM) -> dict[int, float]:
    """Sparse L2-normalised feature vector as {index: value}."""
    toks = tokens(text)
    counts: dict[int, float] = {}

    def bump(key: str) -> None:
        i = _h(key, dim)
        counts[i] = counts.get(i, 0.0) + 1.0

    for tok in toks:
        bump("w:" + tok)
        padded = f"<{tok}>"
        for n in (3, 4, 5):
            if len(padded) >= n:
                for i in range(len(padded) - n + 1):
                    bump("c:" + padded[i:i + n])
    for a, b in zip(toks, toks[1:]):
        bump(f"b:{a}_{b}")

    # sublinear tf, then L2 normalisation
    vec = {i: 1.0 + math.log(c) for i, c in counts.items()}
    norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
    return {i: v / norm for i, v in vec.items()}
