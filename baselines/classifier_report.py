"""Protocol metrics for the classifier experiment that score_baselines.py does not compute.

For each prediction file with a continuous score (`detail.p_sensitive`): AUROC and recall at a reference
false-positive rate (the judge's). For every listed system: paired bootstrap difference in binary F1
against each reference system, and binary recall / FPR by text-length tercile. Bootstrap: 1,000 resamples
of texts, seed 7, 95% interval.

  python baselines/classifier_report.py --labels gold_with_text.jsonl ^
      --reference results/preds_judge_qwen2.5-7b.jsonl --reference results/preds_length_rev2.jsonl ^
      results/preds_clf_ngram_A.jsonl results/preds_clf_ngram_B.jsonl --out results/report_ngram.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Optional

POSITIVE = {"confidential", "top_secret"}
BOOT = 1000
SEED = 7


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def auroc(pos: list[float], neg: list[float]) -> Optional[float]:
    """Probability that a positive text scores above a negative one (ties count one half)."""
    if not pos or not neg:
        return None
    ranked = sorted([(s, 1) for s in pos] + [(s, 0) for s in neg])
    rank_sum, i = 0.0, 0
    while i < len(ranked):
        j = i
        while j < len(ranked) and ranked[j][0] == ranked[i][0]:
            j += 1
        mid = (i + j + 1) / 2.0
        rank_sum += mid * sum(lbl for _, lbl in ranked[i:j])
        i = j
    return (rank_sum - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg))


def recall_at_fpr(pos: list[float], neg: list[float], target: float) -> Optional[float]:
    """Recall at the lowest threshold whose false-positive rate does not exceed `target`."""
    if not pos or not neg:
        return None
    best = 0.0
    for thr in sorted(set(pos + neg), reverse=True):
        fpr = sum(s >= thr for s in neg) / len(neg)
        if fpr > target:
            break
        best = sum(s >= thr for s in pos) / len(pos)
    return best


def f1(pairs: list[tuple[bool, bool]]) -> float:
    tp = sum(1 for y, p in pairs if y and p)
    fp = sum(1 for y, p in pairs if not y and p)
    fn = sum(1 for y, p in pairs if y and not p)
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0


def interval(values: list[float]) -> list[float]:
    values = sorted(values)
    return [round(values[int(0.025 * len(values))], 4), round(values[int(0.975 * len(values)) - 1], 4)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("preds", nargs="+", type=Path)
    ap.add_argument("--labels", type=Path, required=True, help="JSONL with id, level and text")
    ap.add_argument("--reference", type=Path, action="append", default=[], help="prediction file to compare against")
    ap.add_argument("--fpr", type=float, default=0.084, help="reference false-positive rate for recall@FPR")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    gold = {r["id"]: r for r in read_jsonl(args.labels)}
    ids = sorted(gold)
    y = {i: gold[i]["level"] in POSITIVE for i in ids}
    words = sorted(len(gold[i]["text"].split()) for i in ids)
    cut1, cut2 = words[len(words) // 3], words[2 * len(words) // 3]

    def tercile(i: str) -> str:
        n = len(gold[i]["text"].split())
        return "short" if n < cut1 else ("medium" if n < cut2 else "long")

    def load(path: Path) -> dict[str, dict]:
        preds = {p["id"]: p for p in read_jsonl(path) if p.get("error") is None}
        lost = [i for i in ids if i not in preds]
        if lost:
            raise SystemExit(f"{path.name}: {len(lost)} gold ids have no prediction")
        return preds

    refs = {p.name: load(p) for p in args.reference}
    rng = random.Random(SEED)
    samples = [[rng.randrange(len(ids)) for _ in ids] for _ in range(BOOT)]
    report = {"labels": args.labels.name, "n": len(ids), "n_pos": sum(y.values()), "fpr_reference": args.fpr,
              "length_terciles_words": {"short": f"< {cut1}", "medium": f"{cut1} to {cut2 - 1}", "long": f">= {cut2}"},
              "systems": []}
    for path in args.preds:
        preds = load(path)
        dec = {i: bool(preds[i]["intervene"]) for i in ids}
        entry: dict = {"file": path.name, "system": preds[ids[0]]["system"],
                       "f1": round(f1([(y[i], dec[i]) for i in ids]), 4)}
        scores = {i: (preds[i].get("detail") or {}).get("p_sensitive") for i in ids}
        if all(s is not None for s in scores.values()):
            pos = [scores[i] for i in ids if y[i]]
            neg = [scores[i] for i in ids if not y[i]]
            aucs, recs = [], []
            for s in samples:
                bp = [scores[ids[k]] for k in s if y[ids[k]]]
                bn = [scores[ids[k]] for k in s if not y[ids[k]]]
                a, r = auroc(bp, bn), recall_at_fpr(bp, bn, args.fpr)
                if a is not None:
                    aucs.append(a)
                    recs.append(r)
            entry["auroc"] = round(auroc(pos, neg), 4)
            entry["auroc_ci95"] = interval(aucs)
            entry["recall_at_fpr"] = round(recall_at_fpr(pos, neg, args.fpr), 4)
            entry["recall_at_fpr_ci95"] = interval(recs)
        entry["f1_minus_reference"] = {}
        for name, ref in refs.items():
            rdec = {i: bool(ref[i]["intervene"]) for i in ids}
            diffs = [f1([(y[ids[k]], dec[ids[k]]) for k in s]) - f1([(y[ids[k]], rdec[ids[k]]) for k in s]) for s in samples]
            point = f1([(y[i], dec[i]) for i in ids]) - f1([(y[i], rdec[i]) for i in ids])
            entry["f1_minus_reference"][name] = {"diff": round(point, 4), "ci95": interval(diffs)}
        entry["by_length"] = {}
        for band in ("short", "medium", "long"):
            sel = [i for i in ids if tercile(i) == band]
            n_pos = sum(y[i] for i in sel)
            n_neg = len(sel) - n_pos
            entry["by_length"][band] = {
                "n": len(sel), "n_pos": n_pos,
                "recall": round(sum(dec[i] for i in sel if y[i]) / n_pos, 4) if n_pos else None,
                "fpr": round(sum(dec[i] for i in sel if not y[i]) / n_neg, 4) if n_neg else None}
        report["systems"].append(entry)

    text = json.dumps(report, indent=1)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    for e in report["systems"]:
        line = f"{e['system']:28s} F1 {e['f1']:.3f}"
        if "auroc" in e:
            line += f"  AUROC {e['auroc']:.3f} {e['auroc_ci95']}  recall@FPR{args.fpr} {e['recall_at_fpr']:.3f} {e['recall_at_fpr_ci95']}"
        print(line)
        for name, d in e["f1_minus_reference"].items():
            print(f"    F1 minus {name}: {d['diff']:+.3f} {d['ci95']}")
        print("    by length:", {k: (v["recall"], v["fpr"]) for k, v in e["by_length"].items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
