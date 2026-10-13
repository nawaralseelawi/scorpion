"""Text normalization with an index map back to the original text.

Detectors run on the normalized view (so Arabic diacritics, tatweel, zero-width
characters and Arabic-Indic digits cannot be used to dodge a pattern), but every
finding is mapped back to offsets in the ORIGINAL text so redaction is exact.
"""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass

# Characters removed from the matching view.
_REMOVE = (
    set(range(0x064B, 0x0660))  # Arabic diacritics (tashkeel)
    | {0x0670, 0x0640}  # superscript alef, tatweel
    | {0x200B, 0x200C, 0x200D, 0x200E, 0x200F}  # zero-width / direction marks
    | {0x202A, 0x202B, 0x202C, 0x202D, 0x202E, 0x2060, 0xFEFF}
)

# 1:1 substitutions applied to the matching view.
_SUB: dict[str, str] = {}
for _i, _ch in enumerate("٠١٢٣٤٥٦٧٨٩"):  # Arabic-Indic digits
    _SUB[_ch] = str(_i)
for _i, _ch in enumerate("۰۱۲۳۴۵۶۷۸۹"):  # Extended Arabic-Indic digits
    _SUB[_ch] = str(_i)
for _ch in "أإآٱ":
    _SUB[_ch] = "ا"
_SUB["ى"] = "ي"
_SUB["ة"] = "ه"

# Cyrillic / Greek look-alikes folded to Latin so "pаssword" (Cyrillic а) cannot dodge a pattern.
_HOMOGLYPHS = {
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "х": "x", "у": "y", "і": "i", "ј": "j", "ѕ": "s", "ԁ": "d",
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O", "Р": "P", "С": "C", "Т": "T", "Х": "X",
    "ο": "o", "α": "a", "ν": "v", "ι": "i", "ρ": "p",
    "Α": "A", "Β": "B", "Ε": "E", "Ι": "I", "Κ": "K", "Μ": "M", "Ν": "N", "Ο": "O", "Ρ": "P", "Τ": "T", "Χ": "X", "Ζ": "Z",
}
_SUB.update(_HOMOGLYPHS)


@dataclass(frozen=True)
class Normalized:
    text: str
    index_map: tuple[int, ...]  # normalized index -> original index
    original_length: int

    def to_original(self, start: int, end: int) -> tuple[int, int]:
        """Map a [start, end) span of the normalized text to the original text."""
        if end <= start:
            raise ValueError("empty span")
        return self.index_map[start], self.index_map[end - 1] + 1


def normalize(text: str) -> Normalized:
    out: list[str] = []
    idx: list[int] = []
    for i, ch in enumerate(text):
        if ord(ch) in _REMOVE:
            continue
        ch = _SUB.get(ch, ch)
        folded = unicodedata.normalize("NFKC", ch)
        if len(folded) == 1:  # keep the 1:1 map; skip multi-char expansions
            ch = folded
        out.append(ch)
        idx.append(i)
    return Normalized("".join(out), tuple(idx), len(text))


def normalize_pattern(pattern: str) -> str:
    """Normalize a plain marking phrase the same way as the text it will match."""
    return normalize(pattern).text
