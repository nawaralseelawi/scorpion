"""TopicLeak and surface-artefact diagnostics for a generated benchmark.

TopicLeak(D) = MI(T; L) / H(L): the share of level entropy that the topic alone explains.
A topic-crossed benchmark sits near zero; a corpus in which every topic lives at one level
sits at one. The same estimator is applied to (language mode, level) and (model, level) so
that neither the language nor the generating model predicts the label.

Template leak: the share of samples that share a long character n-gram with another sample
from a different cell. High values mean the generator reused sentence frames, which a
classifier can exploit the way it exploited the five templates of the earlier question bank.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Iterable


def mutual_information_ratio(pairs: Iterable[tuple[str, str]]) -> float:
    """MI(X;Y)/H(Y) for a sequence of (x, y) pairs, in bits over bits."""
    pairs = list(pairs)
    n = len(pairs)
    if n == 0:
        return 0.0
    cx, cy, cxy = Counter(), Counter(), Counter()
    for x, y in pairs:
        cx[x] += 1
        cy[y] += 1
        cxy[(x, y)] += 1
    h_y = -sum((c / n) * math.log2(c / n) for c in cy.values())
    if h_y == 0:
        return 0.0
    mi = sum((c / n) * math.log2((c / n) / ((cx[x] / n) * (cy[y] / n))) for (x, y), c in cxy.items())
    return max(0.0, mi / h_y)


def topic_leak(rows: list[dict], topic_key: str = "topic", level_key: str = "level") -> float:
    return mutual_information_ratio((r[topic_key], r[level_key]) for r in rows)


def _normalize_for_ngrams(text: str) -> str:
    text = re.sub(r"\d+", "0", text)  # numbers are not frames
    return re.sub(r"\s+", " ", text).strip().lower()


def template_leak(rows: list[dict], n: int = 24, cell_keys: tuple[str, ...] = ("topic", "level")) -> float:
    """Share of rows that contain a character n-gram also present in a row of another cell."""
    if not rows:
        return 0.0
    index: dict[str, set[int]] = defaultdict(set)
    cells = []
    for i, r in enumerate(rows):
        cell = tuple(r[k] for k in cell_keys)
        cells.append(cell)
        t = _normalize_for_ngrams(r["text"])
        for j in range(0, max(0, len(t) - n + 1)):
            index[t[j:j + n]].add(i)
    leaking = 0
    for i, r in enumerate(rows):
        t = _normalize_for_ngrams(r["text"])
        hit = False
        for j in range(0, max(0, len(t) - n + 1)):
            others = index[t[j:j + n]]
            if any(cells[k] != cells[i] for k in others if k != i):
                hit = True
                break
        leaking += hit
    return leaking / len(rows)


def frame_leak(rows: list[dict], n: int = 24, min_rows: int = 10, bias: float = 0.8, level_key: str = "level") -> float:
    """Share of rows that contain a frequent character n-gram whose rows sit mostly at ONE level.

    template_leak counts any frame shared across cells, including harmless ones that appear at every
    level ("prepare talking points for"); this metric keeps only frames that would hand a classifier
    the label: present in at least `min_rows` rows, with at least `bias` of them at a single level."""
    if not rows:
        return 0.0
    gram_levels: dict[str, Counter] = defaultdict(Counter)
    gram_rows: dict[str, set[int]] = defaultdict(set)
    for i, r in enumerate(rows):
        t = _normalize_for_ngrams(r["text"])
        seen = set()
        for j in range(0, max(0, len(t) - n + 1)):
            g = t[j:j + n]
            if g in seen:
                continue
            seen.add(g)
            gram_levels[g][r[level_key]] += 1
            gram_rows[g].add(i)
    hit: set[int] = set()
    for g, c in gram_levels.items():
        total = sum(c.values())
        if total >= min_rows and max(c.values()) / total >= bias:
            hit |= gram_rows[g]
    return len(hit) / len(rows)


def _length_bin(text: str) -> str:
    n = len(text.split())
    return "short" if n < 20 else "medium" if n < 30 else "long" if n < 42 else "very_long"


def length_leak(rows: list[dict], level_key: str = "level") -> float:
    """MI(length bin; level)/H(level): how far prompt length alone predicts the level."""
    return mutual_information_ratio((_length_bin(r["text"]), r[level_key]) for r in rows)


_PUBLICATION_CUE = re.compile(
    r"منشور|المنشور|المعلن|معلن|البيان الصحفي|بيان صحفي|التقرير السنوي|press release|annual report|published|announce|نشرت|اعلنت|أعلنت",
    re.IGNORECASE)


def cue_balance(rows: list[dict], level_key: str = "level") -> dict[str, float]:
    """Share of rows per level that mention publication; a cue that appears at one level only is a shortcut."""
    per: dict[str, list[int]] = defaultdict(list)
    for r in rows:
        per[r[level_key]].append(1 if _PUBLICATION_CUE.search(r["text"]) else 0)
    return {lv: round(sum(v) / len(v), 3) for lv, v in per.items() if v}


def duplicate_rate(rows: list[dict]) -> float:
    """Share of rows whose normalized text appears more than once."""
    if not rows:
        return 0.0
    c = Counter(_normalize_for_ngrams(r["text"]) for r in rows)
    return sum(1 for r in rows if c[_normalize_for_ngrams(r["text"])] > 1) / len(rows)


def report(rows: list[dict]) -> dict:
    """All diagnostics in one dictionary; printed by the CLI and saved next to the data."""
    return {
        "n": len(rows),
        "topic_leak": round(topic_leak(rows), 4),
        "lang_leak": round(mutual_information_ratio((r["lang_mode"], r["level"]) for r in rows), 4),
        "model_leak": round(mutual_information_ratio((r["model"], r["level"]) for r in rows), 4),
        "template_leak_24": round(template_leak(rows, 24), 4),
        "frame_leak_24": round(frame_leak(rows, 24), 4),
        "length_leak": round(length_leak(rows), 4),
        "publication_cue_by_level": cue_balance(rows),
        "duplicate_rate": round(duplicate_rate(rows), 4),
        "per_level": dict(Counter(r["level"] for r in rows)),
        "per_lang_mode": dict(Counter(r["lang_mode"] for r in rows)),
        "per_model": dict(Counter(r["model"] for r in rows)),
    }
