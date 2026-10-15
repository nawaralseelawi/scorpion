"""Rule-based detectors for structured sensitive data.

These are the cheap first layer (regex + validators). Unstructured and
contextual sensitivity (names, operational data, aggregation across a session)
needs the NER / classifier layers that plug into Scorpion(classifier=...).
"""
from __future__ import annotations

import base64
import re
from dataclasses import dataclass
from typing import Optional

from .normalize import Normalized, normalize

# type -> data-type group (policy `data_type_floors` and rules use the group)
TYPE_GROUP = {
    "private_key": "credentials",
    "jwt": "credentials",
    "api_key": "credentials",
    "password": "credentials",
    "iban": "financial",
    "card": "financial",
    "national_id": "pii_government_id",
    "email": "pii_direct",
    "phone": "pii_direct",
    "internal_ip": "internal_host",
}

# Lower number wins when two findings overlap.
_PRIORITY = {
    t: i
    for i, t in enumerate(
        ["private_key", "jwt", "api_key", "password", "iban", "card",
         "national_id", "email", "phone", "internal_ip"]
    )
}

MAX_DECODE_DEPTH = 2


@dataclass
class Finding:
    type: str
    start: int  # offsets in the ORIGINAL text
    end: int
    confidence: float = 1.0
    encoding: Optional[str] = None  # e.g. "base64" when found inside an encoded token

    @property
    def group(self) -> str:
        return TYPE_GROUP[self.type]


# ---------- validators ----------

def luhn_ok(digits: str) -> bool:
    total, alt = 0, False
    for d in reversed(digits):
        n = int(d)
        if alt:
            n *= 2
            if n > 9:
                n -= 9
        total += n
        alt = not alt
    return total % 10 == 0


def iban_ok(raw: str) -> bool:
    s = raw.replace(" ", "").upper()
    if not (15 <= len(s) <= 34) or not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]+", s):
        return False
    rearranged = s[4:] + s[:4]
    num = "".join(str(int(c, 36)) for c in rearranged)
    return int(num) % 97 == 1


def _is_placeholder(value: str) -> bool:
    v = value.strip("<>[]{}()\"'`").lower()
    if len(v) < 6:
        return True
    if re.fullmatch(r"[x*#.\-_]+", v):
        return True
    return any(w in v for w in ("your_", "your-", "example", "placeholder", "changeme", "xxxx", "<", "...", "••"))


def _decode_base64(token: str) -> Optional[str]:
    """Return the decoded text if `token` is base64 of mostly-printable UTF-8, else None."""
    s = token.rstrip("=").replace("-", "+").replace("_", "/")
    s += "=" * (-len(s) % 4)
    try:
        raw = base64.b64decode(s, validate=True)
        text = raw.decode("utf-8")
    except Exception:
        return None
    if len(text) < 8:
        return None
    printable = sum(1 for ch in text if ch.isprintable() or ch in "\n\r\t")
    return text if printable / len(text) >= 0.95 else None


# ---------- patterns (applied to the NORMALIZED text) ----------

_RE_PRIVATE_KEY = re.compile(r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----")
_RE_JWT = re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}")
_RE_KNOWN_KEYS = re.compile(
    r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"            # AWS access key id
    r"|\bgh[pousr]_[A-Za-z0-9]{36,}\b"         # GitHub tokens
    r"|\bxox[baprs]-[A-Za-z0-9-]{10,}\b"       # Slack tokens
    r"|\bsk-[A-Za-z0-9_-]{20,}\b"              # generic sk- style API keys
)
# key name ... (: | = | هي | هو) value   (Arabic names are matched in normalized form)
_KEY_NAMES = (
    r"api[_\- ]?key|secret(?:[_\- ]?key)?|access[_\- ]?token|auth[_\- ]?token|token|"
    r"passwd|password|pwd|"
    r"كلمه\s*(?:المرور|السر)|رمز\s*(?:الدخول|الوصول)|مفتاح\s*(?:الوصول|الواجهه)"
)
_RE_ASSIGN = re.compile(
    rf"(?P<name>{_KEY_NAMES})\s*(?:[:=]|\bهي\b|\bهو\b)\s*['\"`]?(?P<value>[^\s'\"`,;]{{6,}})",
    re.IGNORECASE,
)
_RE_EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}")
# Obfuscated emails: "ali @ example . com", "ali (at) example (dot) com", "ali.k at example dot com"
_AT = r"(?:\s*@\s*|\s*[\(\[\{]\s*at\s*[\)\]\}]\s*|\s+(?:at|ات)\s+)"
_DOT = r"(?:\s*\.\s*|\s*[\(\[\{]\s*dot\s*[\)\]\}]\s*|\s+(?:dot|نقطه)\s+)"
_RE_EMAIL_OBF = re.compile(
    rf"(?P<local>[A-Za-z0-9][A-Za-z0-9_%+\-]*(?:\s*\.\s*[A-Za-z0-9_%+\-]+)*){_AT}"
    rf"(?P<domain>[A-Za-z0-9\-]+(?:{_DOT}[A-Za-z0-9\-]+)*?{_DOT}[A-Za-z]{{2,6}})(?![A-Za-z0-9])"
)
# Iraqi mobile: optional prefix (+964 / 964 / 00964 / 0), then 7[3-9] and eight more digits, with an optional
# separator before any of them (so "0770 123 4567" and "077 012 34567" both match). The digit guards keep
# a longer or shorter digit run (an order number, an eleven-digit string) from matching.
_RE_PHONE = re.compile(r"(?<!\d)(?:(?:\+?964|00964|0)[\s\-.]?)?7[3-9](?:[\s\-.]?\d){8}(?!\d)")
_RE_IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?\b", re.IGNORECASE)
_RE_CARD = re.compile(r"(?<!\d)(?:\d[ \-]?){12,18}\d(?!\d)")
_RE_NATIONAL_ID = re.compile(
    r"(?:رقم\s*(?:الهويه(?:\s*الوطنيه)?|البطاقه(?:\s*الموحده|\s*الوطنيه)?)|الرقم\s*الوطني|national\s*id(?:\s*number)?)"
    r"\W{0,12}(?P<id>\d{8,14})(?!\d)",
    re.IGNORECASE,
)
_RE_IPV4 = re.compile(
    r"(?<![\d.])(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}"
    r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})(?![\d.])"
)
_RE_B64 = re.compile(r"(?<![A-Za-z0-9+/_\-=])[A-Za-z0-9+/_\-]{16,}={0,2}(?![A-Za-z0-9+/_\-=])")

_Raw = tuple  # (type, start, end, confidence, encoding)


def detect(norm: Normalized, _depth: int = 0) -> list[Finding]:
    """Run all detectors on the normalized text; return non-overlapping findings."""
    t = norm.text
    raw: list[_Raw] = []

    for m in _RE_PRIVATE_KEY.finditer(t):
        raw.append(("private_key", m.start(), m.end(), 1.0, None))
    for m in _RE_JWT.finditer(t):
        raw.append(("jwt", m.start(), m.end(), 0.95, None))
    for m in _RE_KNOWN_KEYS.finditer(t):
        raw.append(("api_key", m.start(), m.end(), 0.95, None))
    for m in _RE_ASSIGN.finditer(t):
        if _is_placeholder(m.group("value")):
            continue
        name = m.group("name").lower()
        kind = "api_key" if re.search(r"api|token|secret|مفتاح|رمز", name) else "password"
        raw.append((kind, m.start("value"), m.end("value"), 0.85, None))
    for m in _RE_EMAIL.finditer(t):
        raw.append(("email", m.start(), m.end(), 1.0, None))
    for m in _RE_EMAIL_OBF.finditer(t):
        at_text = t[m.end("local"):m.start("domain")]
        if re.search(r"[A-Za-z]|ات", at_text):  # word-style "at": demand more evidence to avoid "look at example.com"
            if not (re.search(r"[._0-9]", m.group("local")) or re.search(r"dot|نقطه", m.group("domain"), re.I)):
                continue
        raw.append(("email", m.start(), m.end(), 0.85, None))
    for m in _RE_PHONE.finditer(t):
        raw.append(("phone", m.start(), m.end(), 0.9, None))
    for m in _RE_IBAN.finditer(t):
        full = m.group(0)
        if iban_ok(full):
            raw.append(("iban", m.start(), m.end(), 1.0, None))
        else:  # the optional tail may have swallowed a following word
            trimmed = re.sub(r" ?[A-Za-z0-9]{1,3}$", "", full)
            if trimmed != full and iban_ok(trimmed):
                raw.append(("iban", m.start(), m.start() + len(trimmed), 1.0, None))
    for m in _RE_CARD.finditer(t):
        digits = re.sub(r"\D", "", m.group(0))
        if 13 <= len(digits) <= 19 and luhn_ok(digits):
            raw.append(("card", m.start(), m.end(), 0.95, None))
    for m in _RE_NATIONAL_ID.finditer(t):
        raw.append(("national_id", m.start("id"), m.end("id"), 0.6, None))
    for m in _RE_IPV4.finditer(t):
        if all(int(p) <= 255 for p in m.group(0).split(".")):
            raw.append(("internal_ip", m.start(), m.end(), 0.9, None))

    # Encoded payloads: decode base64-looking tokens and scan the decoded text.
    if _depth < MAX_DECODE_DEPTH:
        for m in _RE_B64.finditer(t):
            decoded = _decode_base64(m.group(0))
            if decoded is None:
                continue
            inner = detect(normalize(decoded), _depth + 1)
            if inner:
                best = min(inner, key=lambda f: _PRIORITY[f.type])
                raw.append((best.type, m.start(), m.end(), 0.8, "base64"))

    # Resolve overlaps: higher priority first, then longer span.
    raw.sort(key=lambda r: (_PRIORITY[r[0]], -(r[2] - r[1]), r[1]))
    taken: list[tuple[int, int]] = []
    kept: list[Finding] = []
    for typ, s, e, conf, enc in raw:
        if any(s < te and ts < e for ts, te in taken):
            continue
        taken.append((s, e))
        os_, oe = norm.to_original(s, e)
        kept.append(Finding(typ, os_, oe, conf, enc))
    kept.sort(key=lambda f: f.start)
    return kept
