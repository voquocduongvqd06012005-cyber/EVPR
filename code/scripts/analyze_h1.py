"""Headroom of the control levers against the strength of the base solver (Sect. 5.4, Fig. 3). Run from code/; writes
results/h1_summary.json.

Data: the headroom runs on the 24 generated tuning instances with three solvers: v2.1 (no ejection pool, no local search;
results_v2_1/), v3 (ejection pool, squeeze, local search on every candidate; results_v3/) and v3.1 (results/). Score of a
run = 100 dNV + 100 dTD / TD against ALNS-KC on the same instance and seed (positive = better), as in tune.py; one
vehicle = 100 points. Per lever, variant and solver:
  holdout  registered headroom, as in Gate 2: the class oracle or the two-phase schedule chosen on seeds 0-2 by
           analyze_tune.py, scored on the held-out seeds 3-4 against the best constant chosen on seeds 0-2; per instance,
           mean over the two seeds;
  cv       class-oracle headroom cross-validated over the seeds 0-2 of `tune.py head` (available for every version): best
           constant and best value per instance class chosen on two seeds, scored on the third, rotating;
  spread   range of the mean score over the constant values of the lever (how much the setting matters at all).
Tests: Wilcoxon signed-rank over the 24 instances, v2.1 against v3.1 and v3 against v3.1, two-sided, for each measure;
Holm over the levers of a variant, separately for each comparison and measure.
fleet_phase: from the Gate 1 runs of ALNS-KC on the benchmark, the fleet of the greedy start, after the first route
minimisation (first trace point) and at the end, and the share of runs whose main phase lowers the fleet.
"""
import json, os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, t as student

ROUNDS = (("v2.1", "results_v2_1"), ("v3", "results_v3"), ("v3.1", "results"))
TAGS = [t for t, _ in ROUNDS]
COMPARE = (("v2.1", "v3.1"), ("v3", "v3.1"))
MEASURES = ("holdout", "cv")
EXPERT = (18, 4, 1, 1, 0)
HEADS = ("a1 operators", "a2 destroy scale", "a3 temperature", "a4 recharging", "a5 station rule")
COLS = ["score", "nvg", "tdg"]


def parse(sp):
    return [int(x) for x in sp.split(":")[1].split("-")]


def spec_of(k, v):
    a = list(EXPERT)
    a[k] = v
    return "static:" + "-".join(map(str, a))


def lever_rows(h, k):
    """Runs of head k: each of its values with the other heads at the expert action (the expert included)."""
    h = h[h.spec != "kc"]
    a = h.spec.map(parse)
    keep = a.map(lambda v: all(v[j] == EXPERT[j] for j in range(5) if j != k))
    x = h[keep].copy()
    x["val"] = a[keep].map(lambda v: v[k])
    return x


def cv_inst(x):
    """Per instance: mean over the seed folds of score(class choice) - score(constant), both chosen on the other seeds."""
    rows = []
    for s in sorted(x.seed.unique()):
        tr, te = x[x.seed != s], x[x.seed == s]
        const = tr.groupby("val").score.mean().idxmax()
        choice = tr.groupby(["cls", "val"]).score.mean().unstack().idxmax(axis=1)
        tt = te.set_index(["inst", "val"])[COLS]
        for i, c in te.groupby("inst").cls.first().items():
            d = tt.loc[(i, choice[c])] - tt.loc[(i, const)]
            rows.append(dict(inst=i, **d.to_dict()))
    return pd.DataFrame(rows).groupby("inst")[COLS].mean()


def holdout_inst(d, V, k, r):
    """Per instance: held-out difference (seeds 3-4) of the gate-2 source of lever k (class oracle or two-phase
    schedule, chosen on seeds 0-2 by analyze_tune.py) against the best constant; its mean is the gate-2 headroom."""
    fn, src = f"{d}/tune/holdout_{V}.csv", r.get("holdout_headroom_source")
    if src is None or not os.path.exists(fn):
        return None
    ho = pd.read_csv(fn)
    m = lambda z: z.groupby("inst")[COLS].mean()
    base = m(ho[ho.spec == spec_of(k, r["best_const"])])
    if src == "class":
        alt = pd.concat([m(ho[(ho.cls == c) & (ho.spec == spec_of(k, v))]) for c, v in r["class_choice"].items()])
    else:
        alt = m(ho[ho.spec == r["best_sched"]])
    return (alt - base.reindex(alt.index)).dropna()


def ci95(v):
    v = np.asarray(v, float)
    if len(v) < 2:
        return float("nan"), float("nan")
    h = student.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return float(v.mean() - h), float(v.mean() + h)


def holm(ps):
    ps = np.asarray(ps, float)
    adj, run = np.empty_like(ps), 0.0
    for r, i in enumerate(np.argsort(ps)):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def stats(z):
    lo, hi = ci95(z.score)
    return dict(mean=float(z.score.mean()), lo=lo, hi=hi, nv=float(z.nvg.mean()), td=float(z.tdg.mean()),
                pos=int((z.score > 1e-9).sum()), neg=int((z.score < -1e-9).sum()), n=int(len(z)))


out, inst = {"rounds": dict(ROUNDS)}, {}
for tag, d in ROUNDS:
    e5 = json.load(open(f"{d}/e5_summary.json")) if os.path.exists(f"{d}/e5_summary.json") else {}
    for V in ("PR", "FR"):
        fn = f"{d}/tune/head_{V}.csv"
        if not os.path.exists(fn):
            continue
        h = pd.read_csv(fn)
        for k in range(5):
            if V == "FR" and k == 3:
                continue
            x = lever_rows(h, k)
            sc = x.groupby("val").score.mean()
            q = dict(git=sorted(set(h.git_hash.astype(str))), best_const=int(sc.idxmax()), spread=float(sc.max() - sc.min()))
            inst[(tag, V, k, "cv")] = cv_inst(x)
            q["cv"] = stats(inst[(tag, V, k, "cv")])
            r = e5.get(V, {}).get(str(k), {})
            z = holdout_inst(d, V, k, r)
            if z is not None:
                inst[(tag, V, k, "holdout")] = z
                q["holdout"] = stats(z)
                q["holdout"]["source"] = r["holdout_headroom_source"]
                q["holdout"]["gate2_value"] = r.get("holdout_headroom")      # consistency check: equals mean
            out.setdefault(V, {}).setdefault(str(k), {"lever": HEADS[k]})[tag] = q

for V in ("PR", "FR"):
    for meas in MEASURES:
        for a, b in COMPARE:
            ks = [k for k in out.get(V, {}) if (a, V, int(k), meas) in inst and (b, V, int(k), meas) in inst]
            ps = []
            for k in ks:
                da, db = inst[(a, V, int(k), meas)].score, inst[(b, V, int(k), meas)].score
                diff = (da - db.reindex(da.index)).dropna()
                p = 1.0 if np.allclose(diff, 0) else float(wilcoxon(diff, zero_method="wilcox").pvalue)
                ps.append(p)
                out[V][k][f"{meas}:{a}_vs_{b}"] = dict(n=int(len(diff)), mean_diff=float(diff.mean()), p=p,
                                                       higher=int((diff > 1e-9).sum()), lower=int((diff < -1e-9).sum()))
            for k, pa in zip(ks, holm(ps) if ps else []):
                out[V][k][f"{meas}:{a}_vs_{b}"]["p_holm"] = float(pa)
    # the most any single lever offers, per round (held-out, as gate 2)
    for tag in TAGS:
        hs = {k: r[tag]["holdout"]["mean"] for k, r in out.get(V, {}).items() if tag in r and "holdout" in r[tag]}
        if hs:
            kb = max(hs, key=hs.get)
            out.setdefault("best_lever", {}).setdefault(V, {})[tag] = dict(lever=HEADS[int(kb)], headroom=hs[kb])


def fleet_phase(d):
    """ALNS-KC on the benchmark (Gate 1 runs): fleet of the greedy start, after the start phase, at the end."""
    fn = f"{d}/e1.csv"
    if not os.path.exists(fn):
        return {}
    e = pd.read_csv(fn, usecols=["method", "variant", "NV", "nv_init", "trace"])
    e = e[e.method == "kc"]
    e = e.assign(nv0=e.trace.map(lambda t: int(json.loads(t)[0][2] // 1e4)))
    return {V: dict(runs=int(len(x)), greedy=float(x.nv_init.mean()), start=float(x.nv0.mean()), final=float(x.NV.mean()),
                    cut=float(100 * (x.NV < x.nv0).mean())) for V, x in e.groupby("variant")}


out["fleet_phase"] = {tag: fleet_phase(d) for tag, d in ROUNDS}
json.dump(out, open("results/h1_summary.json", "w"), indent=1)

# ---------------------------------------------------------------- console summary
for V in ("PR", "FR"):
    for k, r in out.get(V, {}).items():
        cells = []
        for tag in TAGS:
            if tag in r:
                q = r[tag]
                ho = q.get("holdout")
                cells.append(f"{tag}: sp {q['spread']:5.1f} cv {q['cv']['mean']:+5.2f}"
                             + (f" ho {ho['mean']:+6.2f} [{ho['lo']:+.1f},{ho['hi']:+.1f}] nv {ho['nv']:+.3f} td {ho['td']:+.2f}"
                                if ho else ""))
        tests = [f"{m}:{a}_vs_{b} {r[f'{m}:{a}_vs_{b}']['p_holm']:.3g}" for m in MEASURES for a, b in COMPARE
                 if f"{m}:{a}_vs_{b}" in r]
        print(V, r["lever"][:14].ljust(14), " | ".join(cells), " | ", ", ".join(tests))
print("best lever (held-out):", out.get("best_lever"))
