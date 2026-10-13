"""Protected-terms classifier: an institution-supplied lexicon of sensitive names.

Operational names (fields, wells, facilities, project code names, internal system names) cannot be
learned from public data. The institution lists them per level; matching runs on normalized text
with word boundaries. The result carries only the level and a match COUNT; matched terms are never
returned or logged because the terms themselves can be sensitive.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import yaml

from ..normalize import normalize, normalize_pattern
from . import ClassifierResult


_CLITICS = r"(?:[وف]?(?:[بلك](?:ال)?|ال|لل)|[وف])?"


class GazetteerClassifier:
    def __init__(self, terms: dict[str, list[str]], levels: list[str]):
        self.levels = levels
        self._compiled: list[tuple[str, re.Pattern]] = []
        for level, phrases in terms.items():
            if level not in levels:
                raise ValueError(f"lexicon: unknown level {level!r}")
            for phrase in phrases:
                norm = normalize_pattern(phrase.strip())
                if not norm:
                    continue
                escaped = re.escape(norm).replace(r"\ ", r"\s+")
                # Arabic attaches conjunctions/prepositions to the next word ("ومشروع", "بمشروع", "للمشروع").
                # Allow those clitic prefixes before Arabic terms of 4+ letters; shorter terms would
                # produce false matches (e.g. a 3-letter term inside "كتاب").
                prefix = _CLITICS if len(norm) >= 4 and "\u0600" <= norm[0] <= "\u06ff" else ""
                self._compiled.append((level, re.compile(rf"(?<!\w){prefix}{escaped}(?!\w)", re.IGNORECASE)))

    @classmethod
    def from_yaml(cls, path: str | Path, levels: list[str]) -> "GazetteerClassifier":
        with open(path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        return cls(data.get("terms") or {}, levels)

    def __call__(self, text: str) -> Optional[ClassifierResult]:
        t = normalize(text).text
        best, hits = None, 0
        for level, rx in self._compiled:
            n = len(rx.findall(t))
            if n:
                hits += n
                if best is None or self.levels.index(level) > self.levels.index(best):
                    best = level
        if best is None:
            return None
        return ClassifierResult(level=best, confidence=1.0, source="gazetteer", detail={"matches": hits})
