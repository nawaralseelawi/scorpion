"""Semantic layer: classifiers that estimate the sensitivity LEVEL of a prompt.

A classifier is any callable `text -> ClassifierResult | str | None`. The engine takes the
highest of: explicit marking, classifier level, and data-type floor, so a classifier can only
RAISE the effective level, never lower it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ClassifierResult:
    level: str
    confidence: float = 1.0
    source: str = "classifier"
    detail: dict = field(default_factory=dict)  # log-safe: probabilities, counts. Never raw text or matched terms.


from .composite import CompositeClassifier  # noqa: E402
from .gazetteer import GazetteerClassifier  # noqa: E402
from .linear import LinearSensitivityClassifier  # noqa: E402
from .embedding import EmbeddingSensitivityClassifier  # noqa: E402

__all__ = [
    "ClassifierResult", "CompositeClassifier", "GazetteerClassifier", "LinearSensitivityClassifier",
    "EmbeddingSensitivityClassifier",
]
