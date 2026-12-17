"""Exploratory checks on the classifier experiment. NOT part of the protocol frozen on 10 Dec 2026:
they were added after the protocol results were seen and are reported as exploratory.

1. Leave-one-generator-out: train on the pool rows written by two generator models, predict the test rows
   written by the third (C fixed to the value the protocol selected: 32 for n-grams, 8 for embeddings).
2. Highest-weight word and bigram features of the n-gram model trained on the whole pool.
3. A one-line rule, "the text contains at least k number tokens", scored against the gold labels and
   against generator labels on the whole benchmark.

  python baselines/exploratory_checks.py RESULTS_DIR GOLD_DIR EMBEDDINGS_DIR [TOL MAX_ITER]
  (GOLD_DIR holds expert_labels_final_rev2.jsonl; EMBEDDINGS_DIR holds e5_small.npz; the paper from
  draft 0.7 on uses TOL 1e-8 and MAX_ITER 100000, the defaults are 1e-4 and 2000)
"""
import collections, json, sys
import numpy as np
sys.path.insert(0, ".")
from baselines import classifier_experiment as ce
from scorpion.classifier.features import DEFAULT_DIM, tokens, _h

R, A, E = sys.argv[1:4]
if len(sys.argv) > 4:
    ce.set_solver(float(sys.argv[4]), int(sys.argv[5]) if len(sys.argv) > 5 else ce.MAX_ITER)
rows = ce.read_jsonl(ce.REPO / "benchmark/v1/benchmark_generator_labels.jsonl")
gold = {r["id"]: r["level"] for r in ce.read_jsonl(__import__("pathlib").Path(A) / "expert_labels_final_rev2.jsonl")}
y = np.array([ce.LEVELS.index(r["level"]) for r in rows])
model = np.array([r["model"] for r in rows]); is_test = np.array([r["id"] in gold for r in rows])
P = {"confidential", "top_secret"}
def binary(pred_lv, ids):
    yt = [gold[i] in P for i in ids]; yp = [ce.LEVELS.index(l) >= 2 for l in pred_lv]
    tp = sum(a and b for a, b in zip(yt, yp)); fp = sum((not a) and b for a, b in zip(yt, yp)); fn = sum(a and not b for a, b in zip(yt, yp)); tn = len(yt) - tp - fp - fn
    return {"n": len(yt), "recall": round(tp / (tp + fn), 3), "fpr": round(fp / (fp + tn), 3), "f1": round(2 * tp / (2 * tp + fp + fn), 3)}
out = {}
for name, X, C in (("ngram", ce.ngram_matrix([r["text"] for r in rows]), 32.0), ("e5small", ce.embedding_matrix(__import__("pathlib").Path(E) / "e5_small.npz", [r["id"] for r in rows]), 8.0)):
    pooled_pred, pooled_ids = [], []
    for m in sorted(set(model)):
        tr = (~is_test) & (model != m); te = is_test & (model == m)
        pred = ce.decide(ce.proba(ce.fit(X[tr], y[tr], C), X[te])); ids = [r["id"] for r, t in zip(rows, te) if t]
        out[f"{name}|held-out {m.split('/')[-1]}"] = {**binary(pred, ids), "n_train": int(tr.sum())}
        pooled_pred += pred; pooled_ids += ids
    out[f"{name}|pooled leave-one-generator-out"] = binary(pooled_pred, pooled_ids)
for k, v in out.items(): print(k, v)

# top n-gram features of the model trained on the whole pool (C=32), mapped back from hash buckets
pool = ~is_test
Xn = ce.ngram_matrix([r["text"] for r in rows])
clf = ce.fit(Xn[pool], y[pool], 32.0)
bucket = collections.defaultdict(collections.Counter)
for r in rows:
    toks = tokens(r["text"])
    for t in toks: bucket[_h("w:" + t, DEFAULT_DIM)]["w:" + t] += 1
    for a, b in zip(toks, toks[1:]): bucket[_h(f"b:{a}_{b}", DEFAULT_DIM)][f"b:{a}_{b}"] += 1
sens = clf.coef_[2] + clf.coef_[3] - clf.coef_[0] - clf.coef_[1]
def names(idx): return [(bucket[i].most_common(1)[0][0] if bucket[i] else f"char-ngram#{i}", round(float(sens[i]), 2)) for i in idx]
order = np.argsort(sens)
wordish = [i for i in order if bucket[i]]
print("TOP toward sensitive:", names(wordish[::-1][:45]))
print("TOP toward non-sensitive:", names(wordish[:45]))

# number rule: tokens that contain a digit after the engine's normalisation (digit runs are masked to "0")
def n_numbers(text): return sum(1 for t in tokens(text) if "0" in t)
def rule(items, k):
    yt = [lv in P for _, lv in items]; yp = [n_numbers(t) >= k for t, _ in items]
    tp = sum(a and b for a, b in zip(yt, yp)); fp = sum((not a) and b for a, b in zip(yt, yp)); fn = sum(a and not b for a, b in zip(yt, yp)); tn = len(yt) - tp - fp - fn
    return {"recall": round(tp / (tp + fn), 3), "fpr": round(fp / (fp + tn), 3), "f1": round(2 * tp / (2 * tp + fp + fn), 3)}
gold_items = [(r["text"], gold[r["id"]]) for r in rows if r["id"] in gold]
gen_items = [(r["text"], r["level"]) for r in rows]
for k in (1, 2, 3):
    print(f"rule >= {k} number tokens | gold rev2 ({len(gold_items)}): {rule(gold_items, k)} | generator labels ({len(gen_items)}): {rule(gen_items, k)}")
for name, items in (("gold rev2", gold_items), ("generator labels", gen_items)):
    by = collections.defaultdict(list)
    for t, lv in items: by[lv].append(n_numbers(t))
    print(name, "share of texts with any number:", {lv: round(sum(1 for x in by[lv] if x) / len(by[lv]), 3) for lv in ce.LEVELS})
