"""After `tune.py head` and `tune.py twophase`: list the configurations to be scored again on the held-out seeds 3-4 in
results/tune/holdout_specs_<V>.txt. These are, for every head, the best constant, the best value per instance class and
the best two-phase schedule; the tuned static action, roulette wheel and rule, which were selected and scored on the same
seeds 0-2; and the schedule "tuned static action with MIN, then SLACK from T/2"."""
import os, sys
import pandas as pd
V = sys.argv[1]
D = "results/tune"
EXPERT = (18, 4, 1, 1, 0)
h = pd.read_csv(f"{D}/head_{V}.csv")
t = pd.read_csv(f"{D}/twophase_{V}.csv")
specs = set()
s = h[h.spec != "kc"].groupby("spec").score.mean()
for k in range(5):
    cand = [sp for sp in s.index if all(int(x) == EXPERT[j] for j, x in enumerate(sp[7:].split("-")) if j != k)]
    if cand:
        specs.add(s[cand].idxmax())
# class-oracle choices (best value of each head per class), so that the class oracle is also re-evaluated held-out
hc = h[h.spec != "kc"].groupby(["cls", "spec"]).score.mean()
for k in range(5):
    for c in hc.index.get_level_values(0).unique():
        x = hc[c]
        cand = [sp for sp in x.index if all(int(v) == EXPERT[j] for j, v in enumerate(sp[7:].split("-")) if j != k)]
        if cand:
            specs.add(x[cand].idxmax())
ts = t[t.spec != "kc"].groupby("spec").score.mean()
for k in range(5):
    cand = [sp for sp in ts.index if all(int(a) == EXPERT[j] and int(b) == EXPERT[j]
            for j, (a, b) in enumerate(zip(*(p.split("-") for p in sp[6:].split("/")))) if j != k)
            and sp[6:].split("/")[0] != sp[6:].split("/")[1]]
    if cand:
        specs.add(ts[cand].idxmax())
for name in ("static", "rw", "rule"):
    fn = f"{D}/tuned_{name}_{V}.txt"
    if os.path.exists(fn):
        specs.add(open(fn).read().strip())
fn = f"{D}/tuned_static_{V}.txt"
if V == "PR" and os.path.exists(fn):
    a = open(fn).read().strip().split(":")[1].split("-")
    A, B = list(a), list(a)
    A[3], B[3] = "1", "3"                                      # a4: MIN, then SLACK after T/2
    specs.add("sched:" + "-".join(A) + "/" + "-".join(B))
open(f"{D}/holdout_specs_{V}.txt", "w").write("\n".join(sorted(specs)) + "\n")
print("\n".join(sorted(specs)))
