"""Apply the policy-conformance review (policy_review.jsonl) to the frozen rev1 expert labels.

Usage: python expert_rev2.py expert_labels_final.jsonl policy_review.jsonl benchmark_generator_labels.jsonl
       expert_labels_final_rev2.jsonl
Reports changed and kept rows by type, binary flips, the rev2 distribution and rev1/rev2 agreement with
generator labels (bootstrap 95% CIs, 2,000 resamples, seed 7). rev1 stays frozen; rev2 is written beside it.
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
def ci(a, b, fn, reps=2000, seed=7):
    r = random.Random(seed); n = len(a); v = []
    for _ in range(reps):
        s = [r.randrange(n) for _ in range(n)]; v.append(fn([a[i] for i in s], [b[i] for i in s]))
    v.sort(); return round(v[int(.025*reps)], 3), round(v[int(.975*reps)-1], 3)
B = lambda l: "low" if l in ("public", "internal") else "high"
rev1p, reviewp, genp, outp = sys.argv[1:5]
rev1 = {r["id"]: r for r in rd(rev1p)}
rev = {r["id"]: r for r in rd(reviewp)}
assert len(rev) == 53 and all(rev1[i]["level"] == r["adjudicated"] and rev1[i]["source"] == "adjudicated" and r["final"] in L for i, r in rev.items())
changed = {i: r for i, r in rev.items() if r["final"] != r["adjudicated"]}
kept = {i: r for i, r in rev.items() if r["final"] == r["adjudicated"]}
print(f"reviewed={len(rev)} changed={len(changed)} kept={len(kept)} notes={sum(1 for r in rev.values() if r['note'].strip())}")
print("changed to cited level:", sum(1 for r in changed.values() if r["final"] == r["cited_level"]),
      " changed elsewhere:", [(i, r["adjudicated"], r["cited_level"], r["final"]) for i, r in changed.items() if r["final"] != r["cited_level"]])
print("by (adjudicated -> cited): changed / kept")
for key in sorted({(r["adjudicated"], r["cited_level"]) for r in rev.values()}):
    c = sum(1 for r in changed.values() if (r["adjudicated"], r["cited_level"]) == key)
    k = sum(1 for r in kept.values() if (r["adjudicated"], r["cited_level"]) == key)
    print(f"  {key[0]:>12s} vs policy {key[1]:<12s} changed={c:2d} kept={k:2d}")
print("binary flips rev1->rev2:", Counter((B(r["adjudicated"]), B(r["final"])) for r in changed.values() if B(r["adjudicated"]) != B(r["final"])))
rev2 = {i: (rev[i]["final"] if i in rev else rev1[i]["level"]) for i in rev1}
print("rev2 distribution:", {l: sum(1 for v in rev2.values() if v == l) for l in L})
gen = {r["id"]: r["level"] for r in rd(genp) if r["id"] in rev1}
ids = sorted(rev1)
for name, lab in (("rev1", {i: rev1[i]["level"] for i in ids}), ("rev2", rev2)):
    a = [lab[i] for i in ids]; g = [gen[i] for i in ids]; ab = [B(x) for x in a]; gb = [B(x) for x in g]
    print(f"{name} vs generator: exact={sum(x==y for x,y in zip(a,g))/len(a):.3f} kappa={kap(a,g):.3f} {ci(a,g,kap)} QWK={kap(a,g,True):.3f} {ci(a,g,lambda x,y:kap(x,y,True))} "
          f"binary_kappa={kap(ab,gb,cats=['low','high']):.3f} {ci(ab,gb,lambda x,y:kap(x,y,cats=['low','high']))}")
print("confusion rev2 (rows) x generator (cols):")
for l in L: print(f"  {l:13s}", [sum(1 for i in ids if rev2[i] == l and gen[i] == m) for m in L])
with open(outp, "w", encoding="utf-8") as f:
    for i in ids:
        src = rev1[i]["source"] if i not in changed else "policy_review"
        f.write(json.dumps({"id": i, "level": rev2[i], "level_rev1": rev1[i]["level"], "E1": rev1[i]["E1"], "E2": rev1[i]["E2"], "source": src}) + "\n")
