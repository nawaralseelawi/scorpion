"""The Scorpion engine: normalize -> detect -> classify -> apply policy -> act."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from .classifier import ClassifierResult
from .detectors import Finding, detect
from .normalize import normalize
from .policy import ACTION_SEVERITY, BLOCKING, Policy, load_policy

DEFAULT_POLICY_PATH = Path(__file__).resolve().parent.parent / "policies" / "default.yaml"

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
    text_sha256: str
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
            "text_sha256_16": self.text_sha256,
            **({"classifier": self.classifier_info} if self.classifier_info else {}),
        }


_OPENERS = set("([{«\"“<*")
_CLOSERS = set(")]}»\"”>*")
_LABEL_BEFORE = re.compile(r"(?:التصنيف|الدرجه|درجه\s*السريه|classification|marking|level)\s*[:\-=]?\s*$", re.IGNORECASE)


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
        matched = [r for r in pol.rules if self._matches(r.when, level, destination, groups, types, user_role)]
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
            text_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
            redacted_text=redacted, restore_map=restore_map, classifier_info=classifier_info,
        )

    @staticmethod
    def restore(response_text: str, restore_map: dict[str, str]) -> str:
        """Put original values back into a model reply (reversible tokenization)."""
        for placeholder, original in restore_map.items():
            response_text = response_text.replace(placeholder, original)
        return response_text

    # ---------- internals ----------

    def _marking_level(self, norm_text: str) -> Optional[str]:
        best = None
        for lvl, patterns in self.policy.markings.items():
            hit = any(
                (not mk.strict) or _has_stamp_context(norm_text, m)
                for mk in patterns for m in mk.regex.finditer(norm_text)
            )
            if hit:
                if best is None or self.policy.level_index(lvl) > self.policy.level_index(best):
                    best = lvl
        return best

    @staticmethod
    def _matches(when: dict, level: str, destination: str, groups: set, types: set, user_role) -> bool:
        if "level" in when and when["level"] != level:
            return False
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
