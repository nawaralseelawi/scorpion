"""Score prediction files against a label file.

Labels: JSONL with id and level (and, when present, lang_mode and topic). Today that is the generator label
file (benchmark/v1/benchmark_generator_labels.jsonl, provisional); after adjudication it is the human label
file of the 920-row sample. Only ids present in the label file (and in --ids, when given) are scored.

Binary view (all systems): positive = confidential or top_secret.
  recall      share of positive texts the system intervened on
  fpr         share of public/internal texts the system intervened on (a false intervention is a failure)
  precision, f1
Level view (systems that output a level: scorpion, judge, length baseline):
  accuracy, macro-F1 over the four levels, quadratic-weighted kappa
Every rate carries a 95% bootstrap interval (1,000 resamples of texts, seed 7). Breakdown by lang_mode.
Latency: median and 95th percentile per text, from the prediction files.

  python baselines/score_baselines.py --labels benchmark/v1/benchmark_generator_labels.jsonl ^
      results/preds_scorpion.jsonl results/preds_presidio.jsonl --out results/scores.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from baselines.common import LEVELS  # noqa: E402

POSITIVE = {"confidential", "top_secret"}
BOOT = 1000
SEED = 7


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def latest_by_id(preds: list[dict]) -> dict[str, dict]:
    """Keep the last successful prediction per id (a resumed run may hold an earlier failed attempt)."""
    out: dict[str, dict] = {}
    for p in preds:
        if p.get("error") is None:
            out[p["id"]] = p
    return out


def intervene_of(p: dict, presidio_threshold: Optional[float], exclude: set[str]) -> Optional[bool]:
    ents = p.get("detail", {}).get("entities")
    if ents is not None and (presidio_threshold is not None or exclude):
        thr = presidio_threshold if presidio_threshold is not None else 0.5
        return any(e["score"] >= thr and e["type"] not in exclude for e in ents)
    return p.get("intervene")


def binary(pairs: list[tuple[str, bool]]) -> dict[str, Optional[float]]:
    tp = sum(1 for lv, y in pairs if lv in POSITIVE and y)
    fn = sum(1 for lv, y in pairs if lv in POSITIVE and not y)
    fp = sum(1 for lv, y in pairs if lv not in POSITIVE and y)
    tn = sum(1 for lv, y in pairs if lv not in POSITIVE and not y)
    recall = tp / (tp + fn) if tp + fn else None
    fpr = fp / (fp + tn) if fp + tn else None
    precision = tp / (tp + fp) if tp + fp else None
    if precision is None or recall is None:
        f1 = None
    else:
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"recall": recall, "fpr": fpr, "precision": precision, "f1": f1, "n_pos": tp + fn, "n_neg": fp + tn}


def qwk(gold: list[str], pred: list[str]) -> Optional[float]:
    k = len(LEVELS)
    idx = {lv: i for i, lv in enumerate(LEVELS)}
    n = len(gold)
    if n == 0:
        return None
    obs = [[0.0] * k for _ in range(k)]
    for g, p in zip(gold, pred):
        obs[idx[g]][idx[p]] += 1
    hg = [sum(obs[i]) for i in range(k)]
    hp = [sum(obs[i][j] for i in range(k)) for j in range(k)]
    num = den = 0.0
    for i in range(k):
        for j in range(k):
            w = ((i - j) ** 2) / ((k - 1) ** 2)
            num += w * obs[i][j]
            den += w * hg[i] * hp[j] / n
    return 1.0 - num / den if den else None


def level_metrics(gold: list[str], pred: list[str]) -> dict[str, Optional[float]]:
    if not gold:
        return {"accuracy": None, "macro_f1": None, "qwk": None}
    acc = sum(g == p for g, p in zip(gold, pred)) / len(gold)
    f1s = []
    for lv in LEVELS:
        tp = sum(1 for g, p in zip(gold, pred) if g == lv and p == lv)
        fp = sum(1 for g, p in zip(gold, pred) if g != lv and p == lv)
        fn = sum(1 for g, p in zip(gold, pred) if g == lv and p != lv)
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    return {"accuracy": acc, "macro_f1": sum(f1s) / len(f1s), "qwk": qwk(gold, pred)}


def bootstrap(ids: list[str], stat, rng: random.Random) -> Optional[list[float]]:
    vals = []
    for _ in range(BOOT):
        sample = [ids[rng.randrange(len(ids))] for _ in ids]
        v = stat(sample)
        if v is not None:
            vals.append(v)
    if len(vals) < BOOT * 0.9:
        return None
    vals.sort()
    return [round(vals[int(0.025 * len(vals))], 4), round(vals[int(0.975 * len(vals)) - 1], 4)]


def percentile(values: list[float], q: float) -> Optional[float]:
    if not values:
        return None
    s = sorted(values)
    return round(s[min(len(s) - 1, int(q * len(s)))], 2)


def score_system(name: str, preds: dict[str, dict], labels: dict[str, dict], ids: list[str],
                 presidio_threshold: Optional[float], exclude: set[str]) -> dict[str, Any]:
    present = [i for i in ids if i in preds and intervene_of(preds[i], presidio_threshold, exclude) is not None]
    rng = random.Random(SEED)
    inter = {i: bool(intervene_of(preds[i], presidio_threshold, exclude)) for i in present}
    pairs = lambda sub: [(labels[i]["level"], inter[i]) for i in sub]  # noqa: E731
    res: dict[str, Any] = {"system": name, "n_labels": len(ids), "n_scored": len(present),
                           "n_missing": len(ids) - len(present), "binary": binary(pairs(present))}
    for key in ("recall", "fpr", "f1"):
        res["binary"][f"{key}_ci95"] = bootstrap(present, lambda sub, k=key: binary(pairs(sub))[k], rng)
    with_level = [i for i in present if preds[i].get("level") in LEVELS]
    if with_level and len(with_level) == len(present):
        g = lambda sub: [labels[i]["level"] for i in sub]  # noqa: E731
        p = lambda sub: [preds[i]["level"] for i in sub]  # noqa: E731
        res["levels"] = level_metrics(g(present), p(present))
        res["levels"]["qwk_ci95"] = bootstrap(present, lambda sub: qwk(g(sub), p(sub)), rng)
        res["levels"]["confusion"] = {gl: {pl: sum(1 for i in present if labels[i]["level"] == gl and preds[i]["level"] == pl)
                                           for pl in LEVELS} for gl in LEVELS}
    modes = sorted({labels[i].get("lang_mode") for i in present if labels[i].get("lang_mode")})
    res["by_lang_mode"] = {m: binary(pairs([i for i in present if labels[i].get("lang_mode") == m])) for m in modes}
    lat = [float(preds[i]["latency_ms"]) for i in present if preds[i].get("latency_ms") is not None]
    res["latency_ms"] = {"p50": percentile(lat, 0.5), "p95": percentile(lat, 0.95)}
    return res


def fmt(v: Optional[float]) -> str:
    return "-" if v is None else f"{v:.3f}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("preds", nargs="+", type=Path)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--ids", type=Path, default=None, help="score only these ids (one per line)")
    ap.add_argument("--presidio-threshold", type=float, default=None,
                    help="re-apply a score threshold to Presidio entities")
    ap.add_argument("--exclude-entities", default="", help="comma-separated Presidio entity types to ignore")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    labels = {r["id"]: r for r in read_jsonl(args.labels) if r.get("level") in LEVELS}
    ids = sorted(labels)
    if args.ids:
        wanted = {l.strip() for l in args.ids.read_text(encoding="utf-8").splitlines() if l.strip()}
        ids = [i for i in ids if i in wanted]
    exclude = {e.strip() for e in args.exclude_entities.split(",") if e.strip()}
    results = []
    for path in args.preds:
        preds = latest_by_id(read_jsonl(path))
        name = next(iter(preds.values()))["system"] if preds else path.stem
        results.append(score_system(name, preds, labels, ids, args.presidio_threshold, exclude))

    print(f"labels: {args.labels.name}  scored ids: {len(ids)}")
    print("| system | n | recall | FPR | F1 | QWK | accuracy | p50 ms |")
    print("|---|---|---|---|---|---|---|---|")
    for r in results:
        b, lv = r["binary"], r.get("levels", {})
        print(f"| {r['system']} | {r['n_scored']} | {fmt(b['recall'])} | {fmt(b['fpr'])} | {fmt(b['f1'])} | "
              f"{fmt(lv.get('qwk'))} | {fmt(lv.get('accuracy'))} | {r['latency_ms']['p50']} |")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"labels": args.labels.name, "n_ids": len(ids), "results": results},
                                       ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
