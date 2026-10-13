"""Terminal labeling tool + agreement/merge/stats helpers.

IMPORTANT sampling rule: `--order uncertain` (active learning) is for building TRAINING data faster. The labeled
rows get order="uncertain" and are NOT a representative sample, so they must never be used to measure performance.
Build the TEST set from `--order random` only; the notebook evaluates on order != "uncertain".
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Callable, Optional

from ..classifier.evaluation import weighted_kappa
from ..synth import LEVELS

KEYS = {str(i): l for i, l in enumerate(LEVELS)}


def load_jsonl(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]


def _write_jsonl(path: str | Path, rows: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def make_scorer(model_prefix: str) -> Callable[[str], float]:
    """Uncertainty score for active learning: |P(level >= confidential) - 0.5|; smaller = more uncertain."""
    meta = json.loads(Path(model_prefix).with_suffix(".json").read_text(encoding="utf-8"))
    if meta.get("kind") == "embedding_head":
        from ..classifier.embedding import EmbeddingSensitivityClassifier as M
    else:
        from ..classifier.linear import LinearSensitivityClassifier as M
    clf = M.load(model_prefix)
    return lambda text: abs(float(clf.predict_proba(text)[2:].sum()) - 0.5)


def label_session(input_path: str, output_path: str, annotator: str, order: str = "random",
                  scorer: Optional[Callable[[str], float]] = None, limit: Optional[int] = None, seed: int = 7,
                  show_chars: int = 900, input_fn=input, print_fn=print) -> int:
    if order not in ("random", "uncertain"):
        raise ValueError("order must be random or uncertain")
    if order == "uncertain" and scorer is None:
        raise ValueError("--order uncertain needs --classifier")
    rows = load_jsonl(input_path)
    done = {r["id"] for r in load_jsonl(output_path) if r.get("annotator") == annotator}
    todo = [r for r in rows if r["id"] not in done]
    if order == "random":
        random.Random(seed).shuffle(todo)
    else:
        todo.sort(key=lambda r: scorer(r["text"]))
    if limit:
        todo = todo[:limit]
    print_fn(f"{len(todo)} to label ({len(done)} already done by {annotator}).  "
             "keys: 0=public 1=internal 2=confidential 3=top_secret  s=skip  u=undo last  q=quit")
    labeled_now: list[str] = []
    i = 0
    while i < len(todo):
        r = todo[i]
        shown = r.get("display_text", r["text"])   # annotators see the original (with any stamp); the saved row keeps the stripped text
        text = shown if len(shown) <= show_chars else shown[:show_chars] + " ..."
        print_fn(f"\n[{i + 1}/{len(todo)}] id={r['id']} group={r.get('group', '-')}\n{'-' * 60}\n{text}\n{'-' * 60}")
        key = input_fn("level> ").strip().lower()
        if key == "q":
            break
        if key == "s":
            i += 1
            continue
        if key == "u":
            if labeled_now:
                last = labeled_now.pop()
                kept = [x for x in load_jsonl(output_path) if not (x["id"] == last and x.get("annotator") == annotator)]
                _write_jsonl(output_path, kept)
                i = max(i - 1, 0)
                while i > 0 and todo[i]["id"] != last:
                    i -= 1
                print_fn(f"undid {last}")
            continue
        if key not in KEYS:
            print_fn("unknown key")
            continue
        row = {"id": r["id"], "text": r["text"], "group": r.get("group", r["id"]), "level": KEYS[key],
               "annotator": annotator, "order": order}
        with open(output_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        labeled_now.append(r["id"])
        i += 1
    return len(labeled_now)


def agreement(file_a: str, file_b: str) -> dict:
    a = {r["id"]: r["level"] for r in load_jsonl(file_a)}
    b = {r["id"]: r["level"] for r in load_jsonl(file_b)}
    shared = sorted(set(a) & set(b))
    ya, yb = [LEVELS.index(a[i]) for i in shared], [LEVELS.index(b[i]) for i in shared]
    raw = sum(x == y for x, y in zip(ya, yb)) / len(shared) if shared else float("nan")
    return {"shared": len(shared), "raw_agreement": raw,
            "weighted_kappa": weighted_kappa(ya, yb, len(LEVELS)),
            "disagreements": [i for i, x, y in zip(shared, ya, yb) if x != y]}


def merge(file_a: str, file_b: str, out: str, disagreements_out: str) -> dict:
    """Agreed items become consensus rows; items the annotators disagree on go to a separate file for adjudication."""
    rows_a = {r["id"]: r for r in load_jsonl(file_a)}
    rows_b = {r["id"]: r for r in load_jsonl(file_b)}
    agreed, disputed = [], []
    for i in sorted(set(rows_a) & set(rows_b)):
        if rows_a[i]["level"] == rows_b[i]["level"]:
            agreed.append({**rows_a[i], "annotator": "consensus"})
        else:
            disputed.append({"id": i, "text": rows_a[i]["text"], "group": rows_a[i].get("group"),
                             "labels": {rows_a[i]["annotator"]: rows_a[i]["level"], rows_b[i]["annotator"]: rows_b[i]["level"]}})
    _write_jsonl(out, agreed)
    _write_jsonl(disagreements_out, disputed)
    return {"agreed": len(agreed), "disputed": len(disputed)}


def stats(path: str) -> dict:
    rows = load_jsonl(path)
    by_level = {l: sum(1 for r in rows if r.get("level") == l) for l in LEVELS}
    return {"rows": len(rows), "by_level": by_level, "unlabeled": sum(1 for r in rows if "level" not in r),
            "groups": len({r.get("group") for r in rows}),
            "annotators": sorted({r.get("annotator", "?") for r in rows}),
            "random_order_rows": sum(1 for r in rows if r.get("order") != "uncertain")}
