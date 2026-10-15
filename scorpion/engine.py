"""The Scorpion engine: normalize -> detect -> classify -> apply policy -> act."""
from __future__ import annotations

import hashlib
import hmac
import logging
import os
import re
import secrets
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from .classifier import ClassifierResult
from .detectors import TYPE_GROUP, Finding, detect
from .normalize import normalize
from .policy import ACTION_SEVERITY, BLOCKING, Policy, load_policy

DEFAULT_POLICY_PATH = Path(__file__).resolve().parent.parent / "policies" / "default.yaml"

logger = logging.getLogger(__name__)

LOG_HMAC_KEY_ENV = "SCORPION_LOG_HMAC_KEY"
_process_key: bytes | None = None  # random fallback key, generated once per process


def _load_log_key() -> bytes:
    """Key for the log fingerprint of the prompt text. Read from the environment; if absent, a random
    key lives for the process lifetime. The key is never printed, logged or returned in any object."""
    global _process_key
    raw = os.environ.get(LOG_HMAC_KEY_ENV)
    if raw:
        return raw.encode("utf-8")
    if _process_key is None:
        _process_key = secrets.token_bytes(32)
        logger.warning(
            "%s is not set: using a random per-process key, so text_hmac_16 values "
            "will not be comparable across runs.", LOG_HMAC_KEY_ENV)
    return _process_key

# A classifier takes the raw text and returns a ClassifierResult, a bare level name, or None
# (no opinion). It can only RAISE the effective level. See scorpion.classifier.
Classifier = Callable[[str], "Optional[ClassifierResult | str]"]


@dataclass
class Decision:
    action: str
    level: str
    level_sources: dict[str, str]
    findings: list[Finding]
    destination: str
    message: Optional[str]
    matched_rules: list[str]
    text_hmac: str
    redacted_text: Optional[str] = None
    restore_map: dict[str, str] = field(default_factory=dict, repr=False)  # keep local; contains raw values
    classifier_info: dict = field(default_factory=dict)  # log-safe by contract: source, confidence, probabilities

    @property
    def allowed(self) -> bool:
        return self.action not in BLOCKING

    @property
    def route_to(self) -> Optional[str]:
        return "local" if self.action == "reroute_local" else None

    def text_to_send(self, original: str) -> Optional[str]:
        """The text that may be forwarded to the destination, or None if blocked."""
        if not self.allowed:
            return None
        return self.redacted_text if self.redacted_text is not None else original

    def to_log(self) -> dict:
        """A log-safe event: types and counts only, never raw values."""
        counts: dict[str, int] = {}
        for f in self.findings:
            counts[f.type] = counts.get(f.type, 0) + 1
        return {
            "action": self.action,
            "level": self.level,
            "level_sources": self.level_sources,
            "destination": self.destination,
            "finding_counts": counts,
            "encoded_findings": sum(1 for f in self.findings if f.encoding),
            "rules": self.matched_rules,
            "text_hmac_16": self.text_hmac,
            **({"classifier": self.classifier_info} if self.classifier_info else {}),
        }


@dataclass
class RestoreResult:
    text: str
    unresolved: list[str] = field(default_factory=list)  # placeholders left in `text` with no entry in the map


_OPENERS = set("([{«\"“<*")
_CLOSERS = set(")]}»\"”>*")
_LABEL_BEFORE = re.compile(r"(?:التصنيف|الدرجه|درجه\s*السريه|classification|marking|level)\s*[:\-=]?\s*$", re.IGNORECASE)


# "[EMAIL_1]", "[ EMAIL_1 ]", "[email_1]" or a bare "EMAIL_1". Brackets are all-or-nothing, so a stray
# bracket or surrounding whitespace is never swallowed.
_RE_PLACEHOLDER = re.compile(
    r"(?P<open>\[\s*)?\b(?P<type>[A-Za-z_]+?)_(?P<n>\d+)\b(?(open)\s*\])", re.IGNORECASE)


def _has_phrase_context(t: str, m: re.Match) -> bool:
    """A multi-word marking such as "top secret" is a stamp only if it (a) stands alone on its line,
    (b) opens the first line, or (c) follows a label such as "التصنيف:" or "Classification:".
    Anywhere else it is ordinary prose (a question about the phrase, a casual remark) and is ignored."""
    before = t[:m.start()].rstrip(" \t")
    lead = before.strip()
    if lead == "" or set(lead) <= _OPENERS:  # (b) start of the text, allowing an opening bracket or quote
        return True
    if _LABEL_BEFORE.search(before):  # (c)
        return True
    line_start = t.rfind("\n", 0, m.start()) + 1
    line_end = t.find("\n", m.end())
    line_end = len(t) if line_end == -1 else line_end
    rest = t[line_start:m.start()] + t[m.end():line_end]
    return re.search(r"\w", rest) is None  # (a) nothing but punctuation or decoration around it


def _has_stamp_context(t: str, m: re.Match) -> bool:
    """A bare word like "سري" counts as a classification stamp only in a stamp-like position:
    start of text/line, inside brackets or quotes, after a label such as "التصنيف:", before a
    separator (":" "-" "/"), or written in ALL CAPS (SECRET, CONFIDENTIAL)."""
    before = t[:m.start()].rstrip(" \t")
    after = t[m.end():].lstrip(" \t")
    if before == "" or before.endswith("\n"):
        return True
    if before[-1] in _OPENERS or _LABEL_BEFORE.search(before):
        return True
    if after[:1] in _CLOSERS and after[:1] != "":
        return True
    if after[:1] in (":", "-", "—", "–", "/"):
        return True
    word = m.group(0)
    return len(word) >= 6 and word.isupper()


class Scorpion:
    def __init__(self, policy: Policy | None = None, classifier: Classifier | None = None,
                 classifier_mode: str = "enforce"):
        """classifier_mode: "enforce" lets the classifier raise the level; "shadow" runs it and logs
        its opinion (in Decision.classifier_info) WITHOUT affecting the decision. Start in shadow mode
        on real traffic to measure false positives before enforcing."""
        if classifier_mode not in ("enforce", "shadow"):
            raise ValueError("classifier_mode must be 'enforce' or 'shadow'")
        self.policy = policy or load_policy(DEFAULT_POLICY_PATH)
        self.classifier = classifier
        self.classifier_mode = classifier_mode
        self._log_key = _load_log_key()  # read once; used only for the log fingerprint

    # ---------- public API ----------

    def inspect(self, text: str, destination: str = "cloud", user_role: str | None = None,
                lang: str | None = None) -> Decision:
        pol = self.policy
        norm = normalize(text)
        findings = detect(norm)

        # Effective level = highest of: explicit marking, classifier, data-type floor.
        candidates: dict[str, str] = {}
        marking = self._marking_level(norm.text)
        if marking:
            candidates["marking"] = marking
        classifier_info: dict = {}
        if self.classifier:
            cl = self.classifier(text)
            if isinstance(cl, str):
                cl = ClassifierResult(level=cl)
            if cl:
                if cl.level not in pol.levels:
                    raise ValueError(f"classifier returned unknown level {cl.level!r}")
                classifier_info = {"source": cl.source, "level": cl.level,
                                   "confidence": round(cl.confidence, 3), **cl.detail}
                if self.classifier_mode == "enforce":
                    candidates["classifier"] = cl.level
                else:
                    classifier_info["mode"] = "shadow"
        floors = [pol.data_type_floors[f.group] for f in findings if f.group in pol.data_type_floors]
        if floors:
            candidates["data_type_floor"] = max(floors, key=pol.level_index)
        level = max(candidates.values(), key=pol.level_index) if candidates else pol.levels[0]

        # Evaluate rules; the strongest matching action wins.
        groups = {f.group for f in findings}
        types = {f.type for f in findings}
        matched = [r for r in pol.rules if self._matches(r.when, level, destination, groups, types, user_role, pol.levels)]
        winner = max(matched, key=lambda r: ACTION_SEVERITY.index(r.action), default=None)
        action = winner.action if winner else pol.default_action

        redacted, restore_map = (None, {})
        if action == "redact":
            redacted, restore_map = self._redact(text, findings)

        message = None
        if winner and winner.message_key:
            message = self._render(winner.message_key, level, findings, lang or pol.lang)

        return Decision(
            action=action, level=level, level_sources=candidates, findings=findings,
            destination=destination, message=message,
            matched_rules=[r.id for r in matched],
            text_hmac=self._text_hmac(text),
            redacted_text=redacted, restore_map=restore_map, classifier_info=classifier_info,
        )

    @staticmethod
    def restore(response_text: str, restore_map: dict[str, str]) -> str:
        """Put original values back into a model reply (reversible tokenization).
        Tolerates a model that rewrites a placeholder; see restore_checked for unresolved tokens."""
        return Scorpion.restore_checked(response_text, restore_map).text

    @staticmethod
    def restore_checked(response_text: str, restore_map: dict[str, str]) -> RestoreResult:
        """Like restore(), but also reports placeholders that could not be resolved.

        Accepts "[EMAIL_1]", "[ EMAIL_1 ]", "[email_1]" and a bare "EMAIL_1" (whole word). A placeholder
        that is not in the map stays in the text unchanged and is listed in `unresolved`."""
        lookup: dict[str, str] = {}
        legacy: dict[str, str] = {}  # keys not shaped like TYPE_N: literal replacement, as before
        for key, original in restore_map.items():
            m = _RE_PLACEHOLDER.fullmatch(key.strip())
            if m:
                lookup[f"{m.group('type')}_{m.group('n')}".upper()] = original
            else:
                legacy[key] = original
        known_types = {k.upper() for k in TYPE_GROUP} | {k.rsplit("_", 1)[0] for k in lookup}
        unresolved: list[str] = []

        def sub(m: re.Match) -> str:
            canon = f"{m.group('type')}_{m.group('n')}".upper()
            if canon in lookup:
                return lookup[canon]
            # Report a token we could not resolve if it is bracketed or has a known placeholder type;
            # an ordinary identifier such as "file_1" is left alone and not reported.
            if m.group("open") or m.group("type").upper() in known_types:
                token = f"[{canon}]"
                if token not in unresolved:
                    unresolved.append(token)
            return m.group(0)

        # One pass over the reply, so restored values are never rescanned as placeholders.
        text = _RE_PLACEHOLDER.sub(sub, response_text)
        for placeholder, original in legacy.items():
            text = text.replace(placeholder, original)
        return RestoreResult(text=text, unresolved=unresolved)

    # ---------- internals ----------

    def _text_hmac(self, text: str) -> str:
        return hmac.new(self._log_key, text.encode("utf-8"), hashlib.sha256).hexdigest()[:16]

    def _marking_level(self, norm_text: str) -> Optional[str]:
        best = None
        for lvl, patterns in self.policy.markings.items():
            hit = any(
                mk.anywhere
                or (_has_stamp_context(norm_text, m) if mk.strict else _has_phrase_context(norm_text, m))
                for mk in patterns for m in mk.regex.finditer(norm_text)
            )
            if hit:
                if best is None or self.policy.level_index(lvl) > self.policy.level_index(best):
                    best = lvl
        return best

    @staticmethod
    def _matches(when: dict, level: str, destination: str, groups: set, types: set, user_role,
                 levels: list[str]) -> bool:
        if "level" in when and when["level"] != level:
            return False
        if "min_level" in when and levels.index(level) < levels.index(when["min_level"]):
            return False  # ordered comparison on the policy's levels, weakest first
        if "destination" in when and when["destination"] != destination:
            return False
        if "data_type" in when and when["data_type"] not in groups:
            return False
        if "type" in when and when["type"] not in types:
            return False
        if "user_role" in when and when["user_role"] != user_role:
            return False
        return True

    @staticmethod
    def _redact(text: str, findings: list[Finding]) -> tuple[str, dict[str, str]]:
        seen: dict[tuple[str, str], str] = {}
        counters: dict[str, int] = {}
        restore: dict[str, str] = {}
        out, pos = [], 0
        for f in sorted(findings, key=lambda x: x.start):
            value = text[f.start:f.end]
            key = (f.type, value)
            if key not in seen:
                counters[f.type] = counters.get(f.type, 0) + 1
                seen[key] = f"[{f.type.upper()}_{counters[f.type]}]"
                restore[seen[key]] = value
            out.append(text[pos:f.start])
            out.append(seen[key])
            pos = f.end
        out.append(text[pos:])
        return "".join(out), restore

    def _render(self, key: str, level: str, findings: list[Finding], lang: str) -> str:
        pol = self.policy
        tmpl = pol.messages[key].get(lang) or pol.messages[key].get("en", "")
        seen: list[str] = []
        for f in findings:
            label = pol.type_labels.get(f.type, {}).get(lang, f.type)
            if label not in seen:
                seen.append(label)
        level_label = pol.level_labels.get(level, {}).get(lang, level)
        sep = "، " if lang == "ar" else ", "
        if not seen:  # level came from the classifier / marking, not from a typed finding
            seen = [pol.type_labels.get("_content", {}).get(lang, "-")]
        return tmpl.format(types=sep.join(seen), level=level_label)
