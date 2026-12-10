"""Join the expert labels with the benchmark fields the scorer and the length baseline need.

The released label files hold id and level (plus both experts' labels). The scorer breaks results down by
language mode and topic, and the length baseline reads the text, so this script writes one JSONL with
id, level, lang_mode, topic and text for the 460 expert rows.

  python baselines/make_gold.py --labels benchmark/v1/expert/expert_labels_rev2.jsonl --output results/gold_rev2.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from baselines.common import LEVELS, REPO  # noqa: E402


def join(labels: list[dict], benchmark: list[dict]) -> list[dict]:
    rows = {r["id"]: r for r in benchmark}
    out = []
    for lab in labels:
        if lab.get("level") not in LEVELS:
            raise SystemExit(f"{lab.get('id')}: level {lab.get('level')!r} is not one of {LEVELS}")
        row = rows.get(lab["id"])
        if row is None:
            raise SystemExit(f"{lab['id']} is not a benchmark id")
        out.append({"id": lab["id"], "level": lab["level"], "lang_mode": row["lang_mode"], "topic": row["topic"],
                    "text": row["text"]})
    if len({r["id"] for r in out}) != len(out):
        raise SystemExit("duplicate ids in the label file")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", type=Path, default=REPO / "benchmark" / "v1" / "expert" / "expert_labels_rev2.jsonl")
    ap.add_argument("--benchmark", type=Path, default=REPO / "benchmark" / "v1" / "benchmark_generator_labels.jsonl")
    ap.add_argument("--output", type=Path, default=Path("results/gold_rev2.jsonl"))
    args = ap.parse_args(argv)
    read = lambda p: [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    gold = join(read(args.labels), read(args.benchmark))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as fh:
        for r in gold:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(gold)} gold rows -> {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
