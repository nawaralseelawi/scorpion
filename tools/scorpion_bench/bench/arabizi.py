"""Rule-based Arabic -> Arabizi transliteration for the benchmark's fifth language mode.

Arabizi has no spelling standard (Darwish 2014), so the mapping draws each ambiguous letter from
the conventions actually used by Iraqi writers, with a seeded random choice per text:

  ح -> 7        ع -> 3        خ -> 5 / kh     ق -> q / 8 / g (Iraqi)   ط -> 6 / t
  ص -> s / 9    ض -> d / 9'   ظ -> th / z     غ -> gh / 3'             ء -> 2
  ث -> th       ذ -> th / z   ش -> sh         ة -> a / ah              ى -> a

Digits, Latin text, identifiers and punctuation are left untouched, so fictional IDs such as
"SRH-07" and email-like tokens survive. The output is deterministic for a given seed, which the
generator records, so the manual clean-up pass can be reproduced.
"""
from __future__ import annotations

import random
import re

_DIACRITICS = re.compile(r"[ً-ْٰـ]")  # harakat, superscript alef, tatweel

# Letters with one conventional rendering.
_FIXED = {
    "ا": "a", "أ": "a", "إ": "i", "آ": "aa", "ب": "b", "ت": "t", "ج": "j", "ح": "7", "د": "d",
    "ر": "r", "ز": "z", "س": "s", "ش": "sh", "ع": "3", "ف": "f", "ك": "k", "ل": "l", "م": "m",
    "ن": "n", "ه": "h", "و": "w", "ي": "y", "ئ": "2", "ؤ": "2", "ء": "2", "ث": "th", "ى": "a",
    "چ": "ch", "گ": "g", "پ": "p", "ڤ": "v",
}
# Letters whose rendering varies between writers; one variant is drawn per text.
_VARIANTS = {
    "خ": ["5", "kh"], "ق": ["q", "8", "g"], "ط": ["6", "t"], "ص": ["s", "9"], "ض": ["d", "dh"],
    "ظ": ["th", "z", "dh"], "غ": ["gh"], "ذ": ["th", "z", "dh"], "ة": ["a", "ah"],
}
_ARABIC_INDIC = {ord(c): str(i) for i, c in enumerate("٠١٢٣٤٥٦٧٨٩")}
_ARABIC_INDIC.update({ord("؟"): "?", ord("،"): ",", ord("؛"): ";"})  # Arabizi writers use ASCII punctuation
_ARABIC_LETTER = re.compile(r"[ء-يٱ-ۓ]")


_VOWEL_UNITS = {"a", "aa", "i", "e", "o", "u"}


def _units(word: str, choice: dict, rng: random.Random) -> list[str]:
    """Map one Arabic word to a list of Latin units (a digraph such as "sh" is one unit)."""
    units: list[str] = []
    n = len(word)
    for i, ch in enumerate(word):
        prev_ar = word[i - 1] if i > 0 else ""
        next_ar = word[i + 1] if i + 1 < n else ""
        if ch == "ا" and i == 0 and next_ar == "ل":
            continue  # handled with the lam below
        if ch == "ل" and i == 1 and word[0] == "ا":
            units.append(rng.choice(["al", "el"]))
            continue
        if ch == "و":
            # A waw between two consonants, or after a consonant at the end of a word, is the long vowel
            # /o:/ or /u:/ (شلون -> shlon, شنو -> shno); elsewhere it is the consonant /w/.
            if i > 0 and prev_ar not in "اوي" and (not next_ar or next_ar not in "اوي"):
                units.append(rng.choice(["o", "u"]))
            else:
                units.append("w" if i == 0 or next_ar in "اوي" else rng.choice(["w", "o"]))
            continue
        if ch == "ي":
            if i == n - 1:
                units.append("i")
            elif next_ar == "ة":
                units.append("y")  # الماضية -> elmadya, not elmadeeaah
            elif i > 0 and next_ar and prev_ar not in "اوي" and next_ar not in "اوي":
                units.append(rng.choice(["i", "ee"]))
            else:
                units.append("y")
            continue
        if ch == "ة" and prev_ar == "ي":
            units.append("a")
            continue
        if ch in _FIXED:
            units.append(_FIXED[ch])
        elif ch in choice:
            units.append(choice[ch])
        else:
            units.append(ch)
    return units


def _insert_vowels(units: list[str], vowel: str) -> str:
    """Arabic spelling drops short vowels; Arabizi writers put some back. Insert one after the first
    consonant of a word that opens with two consonants, and inside every run of three consonants."""
    out: list[str] = []
    run = 0
    for i, u in enumerate(units):
        is_cons = (u not in _VOWEL_UNITS and u not in ("al", "el") and u.isalnum())
        if is_cons:
            run += 1
            nxt = units[i + 1] if i + 1 < len(units) else ""
            nxt_cons = bool(nxt) and nxt not in _VOWEL_UNITS and nxt not in ("al", "el")
            out.append(u)
            if nxt_cons and ((i == 0 and len(units) > 2) or run >= 2):
                out.append(vowel)
                run = 0
        else:
            run = 0
            out.append(u)
    return "".join(out)


def transliterate(text: str, seed: int = 0) -> str:
    """Transliterate the Arabic letters of `text` to Arabizi; everything else is kept."""
    rng = random.Random(seed)
    choice = {k: rng.choice(v) for k, v in _VARIANTS.items()}
    vowel = rng.choice(["e", "i", "a"])
    text = _DIACRITICS.sub("", text).translate(_ARABIC_INDIC)
    out = []
    for w in re.split(r"(\s+)", text):
        if not _ARABIC_LETTER.search(w):
            out.append(w)
            continue
        # Keep leading/trailing punctuation outside the word.
        m = re.match(r"^(\W*)(.*?)(\W*)$", w, re.UNICODE)
        lead, core, trail = m.group(1), m.group(2), m.group(3)
        out.append(lead + _insert_vowels(_units(core, choice, rng), vowel) + trail)
    return "".join(out)


def arabic_ratio(text: str) -> float:
    """Share of letters that are Arabic script; used to check that a mode produced what it should."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if _ARABIC_LETTER.match(c)) / len(letters)
