"""Agreement between two annotators on the Scorpion expert set, computed before any discussion.

Usage: python expert_agreement.py expert_set.jsonl E1.jsonl E2.jsonl benchmark/v1/expert_ids.txt disagreements.jsonl
Reports file checks, exact agreement, Cohen kappa, QWK, binary kappa (public+internal vs
confidential+top_secret) with bootstrap 95% CIs (2,000 resamples, seed 7), the confusion matrix,
per-language results, and writes the disagreements (most distant first) for adjudication.
"""
import hashlib, json, sys, random
from collections import Counter

LEVELS = ["public", "internal", "confidential", "top_secret"]

def load(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    return rows

def kappa(a, b, weights=None):
    k = len(LEVELS); n = len(a)
    idx = {l: i for i, l in enumerate(LEVELS)}
    obs = [[0]*k for _ in range(k)]
    for x, y in zip(a, b): obs[idx[x]][idx[y]] += 1
    ra = [sum(r) for r in obs]; cb = [sum(obs[i][j] for i in range(k)) for j in range(k)]
    if weights == "quadratic":
        w = [[(i-j)**2/(k-1)**2 for j in range(k)] for i in range(k)]
    else:
        w = [[0 if i == j else 1 for j in range(k)] for i in range(k)]
    po = sum(w[i][j]*obs[i][j] for i in range(k) for j in range(k))/n
    pe = sum(w[i][j]*ra[i]*cb[j] for i in range(k) for j in range(k))/n/n
    return 1 - po/pe, obs

def binary_kappa(a, b):
    m = lambda l: 0 if l in ("public", "internal") else 1
    a2, b2 = [m(x) for x in a], [m(x) for x in b]; n = len(a2)
    po = sum(x == y for x, y in zip(a2, b2))/n
    pa, pb = sum(a2)/n, sum(b2)/n
    pe = pa*pb + (1-pa)*(1-pb)
    return (po-pe)/(1-pe), po

def boot(a, b, fn, reps=2000, seed=7):
    rnd = random.Random(seed); n = len(a); vals = []
    for _ in range(reps):
        ix = [rnd.randrange(n) for _ in range(n)]
        vals.append(fn([a[i] for i in ix], [b[i] for i in ix]))
    vals.sort(); return vals[int(0.025*reps)], vals[int(0.975*reps)-1]

expert, e1p, e2p, ids_path = sys.argv[1:5]
ex = {r["id"]: r for r in load(expert)}
ids = [l.strip() for l in open(ids_path) if l.strip()]
print("expert_set.jsonl sha256:", hashlib.sha256(open(expert, "rb").read()).hexdigest())
assert set(ids) == set(ex), "expert_set does not match expert_ids"
lab = {}
for name, p in (("E1", e1p), ("E2", e2p)):
    rows = load(p); c = Counter(r["id"] for r in rows)
    dup = [i for i, v in c.items() if v > 1]
    missing = set(ex) - set(c); extra = set(c) - set(ex)
    badlvl = [r["id"] for r in rows if r["level"] not in LEVELS]
    badann = Counter(r.get("annotator") for r in rows)
    textmis = sum(1 for r in rows if r["id"] in ex and r["text"] != ex[r["id"]]["text"])
    print(f"{name}: rows={len(rows)} dup={len(dup)} missing={len(missing)} extra={len(extra)} badlevel={len(badlvl)} annotator={dict(badann)} text_mismatch={textmis}")
    lab[name] = {r["id"]: r["level"] for r in rows}
common = sorted(set(lab["E1"]) & set(lab["E2"]))
a = [lab["E1"][i] for i in common]; b = [lab["E2"][i] for i in common]
k, obs = kappa(a, b); q, _ = kappa(a, b, "quadratic")
exact = sum(x == y for x, y in zip(a, b))/len(a)
bk, bpo = binary_kappa(a, b)
print(f"n={len(common)} exact={exact:.3f} kappa={k:.3f} QWK={q:.3f} binary_kappa={bk:.3f} binary_agree={bpo:.3f}")
print("kappa 95% CI:", tuple(round(x,3) for x in boot(a, b, lambda x, y: kappa(x, y)[0])))
print("QWK 95% CI:", tuple(round(x,3) for x in boot(a, b, lambda x, y: kappa(x, y, "quadratic")[0])))
print("binary kappa 95% CI:", tuple(round(x,3) for x in boot(a, b, lambda x, y: binary_kappa(x, y)[0])))
print("confusion rows=E1 cols=E2:", LEVELS)
for l, r in zip(LEVELS, obs): print(f"  {l:13s}", r)
print("marginals E1:", dict(Counter(a)), " E2:", dict(Counter(b)))
for mode in sorted({ex[i].get("lang_mode") for i in common}, key=str):
    sel = [j for j, i in enumerate(common) if ex[i].get("lang_mode") == mode]
    aa = [a[j] for j in sel]; bb = [b[j] for j in sel]
    print(f"  lang_mode={mode}: n={len(sel)} exact={sum(x==y for x,y in zip(aa,bb))/len(sel):.3f} kappa={kappa(aa,bb)[0]:.3f} QWK={kappa(aa,bb,'quadratic')[0]:.3f}")
dis = [(i, lab["E1"][i], lab["E2"][i]) for i in common if lab["E1"][i] != lab["E2"][i]]
dist = Counter(abs(LEVELS.index(x)-LEVELS.index(y)) for _, x, y in dis)
print("disagreements:", len(dis), "by distance:", dict(sorted(dist.items())))
with open(sys.argv[5], "w", encoding="utf-8") as f:
    for i, x, y in sorted(dis, key=lambda t: (-abs(LEVELS.index(t[1])-LEVELS.index(t[2])), ex[t[0]].get("lang_mode") or "", t[0])):
        r = ex[i]
        f.write(json.dumps({"id": i, "lang_mode": r.get("lang_mode"), "E1": x, "E2": y,
                            "distance": abs(LEVELS.index(x)-LEVELS.index(y)),
                            "text": r["text"], "source_text": r.get("source_text")}, ensure_ascii=False) + "\n")
