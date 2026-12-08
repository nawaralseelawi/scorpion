"""Merge the E1/E2 adjudication into final expert labels and compare E1, E2 and final with generator labels.

Usage: python expert_final.py expert_set.jsonl E1.jsonl E2.jsonl adjudication.jsonl disagreements.jsonl
       benchmark_generator_labels.jsonl expert_labels_final.jsonl
Bootstrap 95% CIs: 2,000 resamples, seed 7. Run only after adjudication, so that the generator comparison
cannot anchor the discussion.
"""
import json, sys, random
from collections import Counter
L = ["public", "internal", "confidential", "top_secret"]
def rd(p): return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
def kap(a, b, quad=False, cats=L):
    k = len(cats); ix = {c: i for i, c in enumerate(cats)}; n = len(a)
    o = [[0]*k for _ in range(k)]
    for x, y in zip(a, b): o[ix[x]][ix[y]] += 1
    ra = [sum(r) for r in o]; cb = [sum(o[i][j] for i in range(k)) for j in range(k)]
    w = (lambda i, j: (i-j)**2/(k-1)**2) if quad else (lambda i, j: float(i != j))
    po = sum(w(i, j)*o[i][j] for i in range(k) for j in range(k))/n
    pe = sum(w(i, j)*ra[i]*cb[j] for i in range(k) for j in range(k))/n/n
    return 1 - po/pe
B = lambda l: "low" if l in ("public", "internal") else "high"
def ci(a, b, fn, reps=2000, seed=7):
    r = random.Random(seed); n = len(a); v = []
    for _ in range(reps):
        s = [r.randrange(n) for _ in range(n)]; v.append(fn([a[i] for i in s], [b[i] for i in s]))
    v.sort(); return round(v[int(.025*reps)], 3), round(v[int(.975*reps)-1], 3)

expert, e1p, e2p, adjp, disp, genp, outp = sys.argv[1:8]
ex = {r["id"]: r for r in rd(expert)}
E1 = {r["id"]: r["level"] for r in rd(e1p)}; E2 = {r["id"]: r["level"] for r in rd(e2p)}
adj = {r["id"]: r for r in rd(adjp)}; dis = {r["id"] for r in rd(disp)}
assert set(adj) == dis, (len(set(adj) ^ dis))
assert all(adj[i]["E1"] == E1[i] and adj[i]["E2"] == E2[i] and adj[i]["final"] in L for i in adj)
final = {i: (adj[i]["final"] if i in adj else E1[i]) for i in ex}
assert all(E1[i] == E2[i] for i in ex if i not in adj)
print("adjudication rows:", len(adj), "notes:", sum(1 for r in adj.values() if r["note"].strip()))
side = Counter("E1" if r["final"] == r["E1"] else "E2" if r["final"] == r["E2"] else "neither" for r in adj.values())
print("final sided with:", dict(side))
for pair, c in Counter((r["E1"], r["E2"]) for r in adj.values()).most_common():
    rows = [r for r in adj.values() if (r["E1"], r["E2"]) == pair]
    print(f"  {pair[0]:>12s} vs {pair[1]:<12s} n={c:3d} ->", dict(Counter(r["final"] for r in rows)))
print("final distribution:", {l: sum(1 for v in final.values() if v == l) for l in L})
print("E1 distribution:   ", {l: sum(1 for v in E1.values() if v == l) for l in L})
print("E2 distribution:   ", {l: sum(1 for v in E2.values() if v == l) for l in L})
gen = {}
for r in rd(genp):
    if r["id"] in ex: gen[r["id"]] = r["level"]
assert set(gen) == set(ex)
ids = sorted(ex)
for name, lab in (("E1", E1), ("E2", E2), ("final", final)):
    a = [lab[i] for i in ids]; g = [gen[i] for i in ids]
    ab = [B(x) for x in a]; gb = [B(x) for x in g]
    print(f"{name:5s} vs generator: exact={sum(x==y for x,y in zip(a,g))/460:.3f} kappa={kap(a,g):.3f} {ci(a,g,kap)} "
          f"QWK={kap(a,g,True):.3f} {ci(a,g,lambda x,y:kap(x,y,True))} binary_kappa={kap(ab,gb,cats=['low','high']):.3f} "
          f"{ci(ab,gb,lambda x,y:kap(x,y,cats=['low','high']))}")
print("generator distribution:", {l: sum(1 for v in gen.values() if v == l) for l in L})
print("confusion final(rows) x generator(cols):")
for l in L: print(f"  {l:13s}", [sum(1 for i in ids if final[i] == l and gen[i] == m) for m in L])
with open(outp, "w", encoding="utf-8") as f:
    for i in ids:
        f.write(json.dumps({"id": i, "level": final[i], "E1": E1[i], "E2": E2[i],
                            "source": "adjudicated" if i in adj else "agreed"}) + "\n")
