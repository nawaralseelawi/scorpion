"""Mini evaluation harness: precision/recall per detected type, level and action accuracy.

Input: JSONL, one sample per line:
  {"id": "...", "text": "...", "destination": "cloud",
   "expect": {"types": ["email"], "level": "internal", "action": "redact"}}
This is the seed of benchmark layer 6 (synthetic Arabic); the same format can be
exported to Mizan later.
"""
from __future__ import annotations

import json
from collections import defaultdict

from .engine import Scorpion


def run_eval(eng: Scorpion, path: str, verbose: bool = False) -> int:
    tp: dict[str, int] = defaultdict(int)
    fp: dict[str, int] = defaultdict(int)
    fn: dict[str, int] = defaultdict(int)
    n = lvl_ok = act_ok = 0
    failures: list[str] = []

    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            s = json.loads(line)
            n += 1
            d = eng.inspect(s["text"], destination=s.get("destination", "cloud"))
            exp = s["expect"]
            got_types, exp_types = {f.type for f in d.findings}, set(exp.get("types", []))
            for t in got_types & exp_types:
                tp[t] += 1
            for t in got_types - exp_types:
                fp[t] += 1
            for t in exp_types - got_types:
                fn[t] += 1
            ok_l, ok_a = d.level == exp["level"], d.action == exp["action"]
            lvl_ok += ok_l
            act_ok += ok_a
            if got_types != exp_types or not ok_l or not ok_a:
                failures.append(
                    f"{s['id']}: types {sorted(got_types)} vs {sorted(exp_types)}; "
                    f"level {d.level} vs {exp['level']}; action {d.action} vs {exp['action']}"
                )

    print(f"samples: {n}   level accuracy: {lvl_ok}/{n}   action accuracy: {act_ok}/{n}")
    print(f"{'type':<14}{'TP':>4}{'FP':>4}{'FN':>4}{'precision':>11}{'recall':>9}")
    for t in sorted(set(tp) | set(fp) | set(fn)):
        p = tp[t] / (tp[t] + fp[t]) if tp[t] + fp[t] else float("nan")
        r = tp[t] / (tp[t] + fn[t]) if tp[t] + fn[t] else float("nan")
        print(f"{t:<14}{tp[t]:>4}{fp[t]:>4}{fn[t]:>4}{p:>11.2f}{r:>9.2f}")
    if failures:
        print(f"\n{len(failures)} sample(s) differ from expectations" + (":" if verbose else " (use -v to list)"))
        if verbose:
            for f in failures:
                print("  -", f)
    return 1 if failures else 0
