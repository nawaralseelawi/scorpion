"""Combine several classifiers: the highest level wins."""
from __future__ import annotations

from typing import Callable, Optional

from . import ClassifierResult


class CompositeClassifier:
    def __init__(self, components: list[Callable], levels: list[str]):
        self.components = components
        self.levels = levels

    def __call__(self, text: str) -> Optional[ClassifierResult]:
        results: list[ClassifierResult] = []
        for comp in self.components:
            r = comp(text)
            if r is None:
                continue
            if isinstance(r, str):
                r = ClassifierResult(level=r, source=getattr(comp, "__name__", "component"))
            results.append(r)
        if not results:
            return None
        top = max(results, key=lambda r: (self.levels.index(r.level), r.confidence))
        detail = {"winner": top.source, "components": {r.source: {"level": r.level, "confidence": round(r.confidence, 3), **r.detail} for r in results}}
        return ClassifierResult(level=top.level, confidence=top.confidence, source="composite", detail=detail)
