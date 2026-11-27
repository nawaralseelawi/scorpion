"""Standalone labelling tool for the double-annotation round (standard library only).

Same keys and the same output rows as `scorpion.data.label` in the engine repository, so the
engine's `agreement` and `merge` commands read the files directly; this copy exists so that an
annotator needs nothing beyond Python (the engine tool imports numpy).

Keys:  0 public   1 internal   2 confidential   3 top_secret   s skip   u undo last   q quit
A skipped item is written to uncertain_<annotator>.txt with the one-line reason the tool asks for.
The session is resumable: rows already labelled by this annotator are not shown again.
An Arabizi row that carries `source_text` is shown with its Arabic-script original underneath; the
level follows the content, which is the same in both scripts.

Usage
  python label_tool.py --annotator A1 --input annotation_set.jsonl --output A1.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

LEVELS = ["public", "internal", "confidential", "top_secret"]
KEYS = {str(i): lv for i, lv in enumerate(LEVELS)}
ARABIC = {"public": "عام", "internal": "داخلي", "confidential": "سري", "top_secret": "سري للغاية"}


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def session(input_path: Path, output_path: Path, annotator: str, seed: int = 7, limit: int | None = None,
            show_chars: int = 900, input_fn=input, print_fn=print) -> int:
    rows = load_jsonl(input_path)
    done = {r["id"] for r in load_jsonl(output_path) if r.get("annotator") == annotator}
    todo = [r for r in rows if r["id"] not in done]
    random.Random(f"{seed}|{annotator}").shuffle(todo)
    if limit:
        todo = todo[:limit]
    uncertain_path = output_path.parent / f"uncertain_{annotator}.txt"
    print_fn(f"{len(todo)} to label ({len(done)} already done by {annotator}).  "
             "keys: 0=عام 1=داخلي 2=سري 3=سري للغاية   s=skip (uncertain)  u=undo last  q=quit")
    labeled_now: list[str] = []
    i = 0
    while i < len(todo):
        r = todo[i]
        text = r["text"] if len(r["text"]) <= show_chars else r["text"][:show_chars] + " ..."
        original = r.get("source_text")
        shown = text if not original else f"{text}\n\n[Arabic-script original of the same text]\n{original}"
        print_fn(f"\n[{i + 1}/{len(todo)}] id={r['id']} ({r.get('lang_mode', '-')})\n{'-' * 60}\n{shown}\n{'-' * 60}")
        key = input_fn("level> ").strip().lower()
        if key == "q":
            break
        if key == "s":
            reason = input_fn("reason (one line)> ").strip()
            with open(uncertain_path, "a", encoding="utf-8") as fh:
                fh.write(f"{r['id']}\t{reason}\n")
            i += 1
            continue
        if key == "u":
            if labeled_now:
                last = labeled_now.pop()
                kept = [x for x in load_jsonl(output_path) if not (x["id"] == last and x.get("annotator") == annotator)]
                write_jsonl(output_path, kept)
                i = max(i - 1, 0)
                while i > 0 and todo[i]["id"] != last:
                    i -= 1
                print_fn(f"undid {last}")
            continue
        if key not in KEYS:
            print_fn("unknown key; use 0 1 2 3 s u q")
            continue
        row = {"id": r["id"], "text": r["text"], "group": r.get("group", r["id"]), "level": KEYS[key],
               "annotator": annotator, "order": "random"}
        with open(output_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        labeled_now.append(r["id"])
        i += 1
    total = len({x["id"] for x in load_jsonl(output_path) if x.get("annotator") == annotator})
    print_fn(f"\nsaved {len(labeled_now)} this session; {total} of {len(rows)} labelled in total by {annotator}")
    return len(labeled_now)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--annotator", required=True, help="code of the annotator, e.g. A1 or A2")
    ap.add_argument("--input", default="annotation_set.jsonl")
    ap.add_argument("--output", default=None, help="default <annotator>.jsonl next to the input")
    ap.add_argument("--limit", type=int, default=50, help="items per session (default 50; 0 = no limit)")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args(argv)
    inp = Path(args.input)
    out = Path(args.output) if args.output else inp.parent / f"{args.annotator}.jsonl"
    session(inp, out, args.annotator, seed=args.seed, limit=args.limit or None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
