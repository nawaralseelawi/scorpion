"""Policy schema: levels, markings, data-type floors, rules, messages."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .detectors import TYPE_GROUP
from .normalize import normalize_pattern

# Ordered weakest -> strongest. When several rules match, the strongest action wins.
ACTION_SEVERITY = ["allow", "allow_logged", "warn", "redact", "reroute_local", "block", "block_alert"]
BLOCKING = {"block", "block_alert"}

_WHEN_KEYS = {"level", "min_level", "destination", "data_type", "type", "user_role"}
DESTINATIONS = {"cloud", "local", "external_tool"}


class PolicyError(ValueError):
    pass


@dataclass
class Rule:
    id: str
    when: dict
    action: str
    message_key: str | None = None


@dataclass(frozen=True)
class Marking:
    regex: re.Pattern
    strict: bool  # single-word markings must appear in a stamp-like context (see engine)
    # Multi-word markings count only in stamp-like positions (standalone line, start of the first
    # line, after a label) unless listed under `markings_anywhere`, which matches in running text.
    anywhere: bool = False


@dataclass
class Policy:
    levels: list[str]
    mapping: dict
    markings: dict[str, list[Marking]]
    data_type_floors: dict[str, str]
    rules: list[Rule]
    default_action: str
    messages: dict[str, dict[str, str]]
    type_labels: dict[str, dict[str, str]]
    level_labels: dict[str, dict[str, str]]
    lang: str = "ar"
    raw: dict = field(default_factory=dict, repr=False)

    def level_index(self, level: str) -> int:
        return self.levels.index(level)


def _compile_marking(phrase: str, anywhere: bool = False) -> Marking:
    norm = normalize_pattern(phrase.strip())
    escaped = re.escape(norm).replace(r"\ ", r"\s+")
    regex = re.compile(rf"(?<!\w){escaped}(?!\w)", re.IGNORECASE)
    single = len(norm.split()) == 1
    if anywhere and single:
        raise PolicyError(f"markings_anywhere: {phrase!r} is a single word; use `markings` for single words")
    return Marking(regex=regex, strict=single, anywhere=anywhere)


def parse_policy(data: dict) -> Policy:
    levels = data.get("levels")
    if not levels or len(set(levels)) != len(levels):
        raise PolicyError("`levels` must be a non-empty list of unique names, weakest first")

    markings: dict[str, list[Marking]] = {}
    for lvl, phrases in (data.get("markings") or {}).items():
        if lvl not in levels:
            raise PolicyError(f"markings: unknown level {lvl!r}")
        markings[lvl] = [_compile_marking(p) for p in phrases]
    # Self-declaring sentences ("this document is confidential") assert the status of the text
    # itself, so they match anywhere instead of only in stamp-like positions.
    for lvl, phrases in (data.get("markings_anywhere") or {}).items():
        if lvl not in levels:
            raise PolicyError(f"markings_anywhere: unknown level {lvl!r}")
        markings.setdefault(lvl, []).extend(_compile_marking(p, anywhere=True) for p in phrases)

    floors = data.get("data_type_floors") or {}
    known_groups = set(TYPE_GROUP.values())
    for grp, lvl in floors.items():
        if grp not in known_groups:
            raise PolicyError(f"data_type_floors: unknown data type group {grp!r}; known: {sorted(known_groups)}")
        if lvl not in levels:
            raise PolicyError(f"data_type_floors: unknown level {lvl!r}")

    messages = data.get("messages") or {}
    rules: list[Rule] = []
    for i, r in enumerate(data.get("rules") or []):
        when, action = r.get("when") or {}, r.get("action")
        if action not in ACTION_SEVERITY:
            raise PolicyError(f"rule {i}: unknown action {action!r}; known: {ACTION_SEVERITY}")
        bad = set(when) - _WHEN_KEYS
        if bad:
            raise PolicyError(f"rule {i}: unknown `when` keys {sorted(bad)}")
        if "level" in when and when["level"] not in levels:
            raise PolicyError(f"rule {i}: unknown level {when['level']!r}")
        if "min_level" in when and when["min_level"] not in levels:
            raise PolicyError(f"rule {i}: unknown min_level {when['min_level']!r}")
        if "level" in when and "min_level" in when:
            raise PolicyError(f"rule {i}: `level` and `min_level` are contradictory; use only one of them")
        if "destination" in when and when["destination"] not in DESTINATIONS:
            raise PolicyError(f"rule {i}: unknown destination {when['destination']!r}")
        key = r.get("message_key")
        if key and key not in messages:
            raise PolicyError(f"rule {i}: message_key {key!r} is not defined under `messages`")
        rules.append(Rule(id=r.get("id", f"rule-{i}"), when=when, action=action, message_key=key))

    default_action = (data.get("defaults") or {}).get("action", "allow")
    if default_action not in ACTION_SEVERITY:
        raise PolicyError(f"defaults.action: unknown action {default_action!r}")

    return Policy(
        levels=list(levels),
        mapping=data.get("mapping") or {},
        markings=markings,
        data_type_floors=floors,
        rules=rules,
        default_action=default_action,
        messages=messages,
        type_labels=data.get("type_labels") or {},
        level_labels=data.get("level_labels") or {},
        lang=data.get("lang", "ar"),
        raw=data,
    )


def load_policy(path: str | Path) -> Policy:
    with open(path, encoding="utf-8") as fh:
        return parse_policy(yaml.safe_load(fh))
