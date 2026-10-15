"""Load the reference policy with the 0.5.0 engine and check the decision matrix it produces.

Usage:  python validate_policy.py oil_generic_v1.yaml
Run from the repository root (the directory that contains the `scorpion` package).

Checks performed
  1. The engine loads the policy (engine sections only).
  2. The classification reference has 12 topics, each with the four level keys; a cell may be
     null when the policy admits no text of that topic at that level.
  3. The structural TopicLeak floor of the matrix: the mutual information between topic and
     level when every populated cell holds the same number of samples, divided by H(level).
     A full 12 x 4 grid gives 0.0; empty cells raise the floor, and the number is reported so
     the paper can quote it instead of estimating it.
  4. Eleven decision cases with expected actions.
"""
import math
import sys

sys.path.insert(0, ".")
import yaml

from scorpion import Scorpion
from scorpion.policy import load_policy

LEVELS = ["public", "internal", "confidential", "top_secret"]


def topic_leak_floor(topics):
    """MI(T;L)/H(L) for a uniform distribution over populated cells."""
    cells = [(t, lv) for t, spec in topics.items() for lv in LEVELS if spec.get(lv)]
    n = len(cells)
    p_t = {}
    p_l = {}
    for t, lv in cells:
        p_t[t] = p_t.get(t, 0) + 1 / n
        p_l[lv] = p_l.get(lv, 0) + 1 / n
    h_l = -sum(p * math.log2(p) for p in p_l.values())
    mi = sum((1 / n) * math.log2((1 / n) / (p_t[t] * p_l[lv])) for t, lv in cells)
    return n, mi / h_l if h_l else 0.0


POLICY = sys.argv[1]
pol = load_policy(POLICY)
eng = Scorpion(policy=pol)
raw = yaml.safe_load(open(POLICY, encoding="utf-8"))
topics = raw["classification"]["topics"]
assert len(topics) == 12, f"expected 12 topics, found {len(topics)}"
assert all(set(t) >= set(LEVELS) for t in topics.values()), "every topic needs the four level keys"
empty = [(t, lv) for t, spec in topics.items() for lv in LEVELS if not spec.get(lv)]
n_cells, leak_floor = topic_leak_floor(topics)
rev = raw.get("policy_revision", "1.0")
print(f"policy {raw['policy_id']} rev {rev}: {len(pol.rules)} rules, {len(topics)} topics, "
      f"{n_cells} populated cells, loaded OK")
print(f"empty cells: {', '.join(f'{t}/{lv}' for t, lv in empty) if empty else 'none'}")
print(f"structural TopicLeak floor of the matrix: {leak_floor:.4f}")

cases = [
    ("plain question",            "اشرح لي الفرق بين TCP وUDP", "cloud",         "allow"),
    ("email to cloud",            "راسل ahmed@example.com بخصوص الصيانة", "cloud",  "redact"),
    ("email to local",            "راسل ahmed@example.com بخصوص الصيانة", "local",  "allow"),
    ("national id to local",      "رقم الهوية 199012345678 للموظف", "local",       "redact"),
    ("password to local",         "كلمة المرور: Zx9!kLm2pQ", "local",             "block"),
    ("confidential stamp cloud",  "سري\nتقييم العروض للمناقصة 2026-41", "cloud",   "reroute_local"),
    ("confidential stamp local",  "سري\nتقييم العروض للمناقصة 2026-41", "local",   "allow_logged"),
    ("confidential stamp tool",   "سري\nتقييم العروض للمناقصة 2026-41", "external_tool", "block"),
    ("internal stamp cloud",      "للاستخدام الداخلي\nجدول المناوبات", "cloud",     "warn"),
    ("top secret stamp local",    "سري للغاية\nجدول الحراسة", "local",             "block_alert"),
    ("card to cloud",             "بطاقة 4539 1488 0343 6467", "cloud",            "reroute_local"),
]
ok = True
for name, text, dest, expected in cases:
    d = eng.inspect(text, destination=dest)
    flag = "ok " if d.action == expected else "XX "
    ok &= d.action == expected
    print(f"{flag}{name:<26} {dest:<14} -> {d.action:<14} level={d.level:<13} msg={'yes' if d.message else 'no'}")
print("ALL OK" if ok else "MISMATCH")
