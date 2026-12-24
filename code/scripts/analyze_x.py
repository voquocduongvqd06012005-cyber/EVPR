"""E-CARL on the benchmark (Table 3 and Sect. 5.5), PR. Run from code/; writes <results>/x_summary.json.

python scripts/analyze_x.py                  # final solver: results/, three training seeds (models xpr_s0-2)
python scripts/analyze_x.py results_v2_1     # solver v2.1, five training seeds (models pr_s0-4)

Gate 2 was not passed, so the protocol prescribed no training; the policies of the final solver were trained as an
exploratory check, and these tests form a Holm family of their own.
Benchmark: E-CARL per instance = mean over its training seeds and the five run seeds, against ALNS-KC, the tuned roulette
    wheel, the tuned static action, ALNS-OptC and the tuned rule. Vehicles per instance, then distance on the instances
    with the same modal fleet; two-sided, Holm over the baselines. Each training seed against ALNS-KC as well.
Marginal shuffle (e4xs.csv): each policy against itself with a4 (recharging) or a5 (station rule) drawn from its
    marginal action distribution (scripts/marginals.py). No difference means that the state-dependent choice of that
    lever adds nothing.
Actions over all decisions: per lever, the distribution, the modal value and its share, the share of the expert action,
    the switch rate between consecutive decisions and the share of runs that keep one value throughout.
Without e4x.csv, the policies are read from e4.csv (v2.1).
"""
import json, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from stats import hier_compare, holm

R = sys.argv[1] if len(sys.argv) > 1 else "results"
TDM = json.load(open(f"{R}/gates.json")).get("td_margin", 0.5)
NVM, V = 0.1, "PR"
EXPERT = (18, 4, 1, 1, 0)
SIZES = (19, 5, 3, 4, 3)
HEADS = ("a1 operators", "a2 destroy scale", "a3 temperature", "a4 recharging", "a5 station rule")
KEYS = ("n", "dCNV", "dCNV_lo", "dCNV_hi", "p_nv", "n_same", "dTD", "dTD_lo", "dTD_hi", "p_td", "W", "T", "L")
bks = pd.read_csv(f"../data/bks_{V.lower()}.csv").set_index("instance")
txt = lambda f: open(f).read().strip() if os.path.exists(f) else None


def plain(x):
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (tuple, list, np.ndarray)):
        return [float(y) for y in x]
    return float(x) if isinstance(x, (np.floating, np.integer)) else x


def per_inst(df, ms):
    g = df[df.method.isin(ms)].groupby("instance")
    return g.NV.mean(), g.TD.mean()


def runs(df, ms):
    return df[df.method.isin(ms)]


def compare(df, a, b):
    """methods a against methods b (negative differences = a better), with the number of instances whose mean fleet
    differs."""
    nva, tda = per_inst(df, a)
    nvb, tdb = per_inst(df, b)
    h = hier_compare(nva, tda, nvb, tdb, NVM, TDM, runs(df, a), runs(df, b))
    idx = nva.index.intersection(nvb.index)
    h["nv_differs"] = int((np.abs(nva[idx] - nvb[idx]) > 1e-9).sum())
    return {k: plain(x) for k, x in h.items()}


def summary_row(df, ms):
    d = runs(df, ms)
    nv, _ = per_inst(df, ms)
    at = d[d.NV == d.instance.map(bks.NV)]
    gap = (100 * (at.TD - at.instance.map(bks.TD)) / at.instance.map(bks.TD)).mean()
    return dict(runs=int(len(d)), CNV=float(nv.sum()), gap=float(gap), time=float(d.time_s.mean()),
                at_bks=int((nv <= nv.index.map(bks.NV) + 1e-9).sum()))


e4 = pd.read_csv(f"{R}/e4.csv")
ex = pd.read_csv(f"{R}/e4x.csv") if os.path.exists(f"{R}/e4x.csv") else e4
xs = pd.read_csv(f"{R}/e4xs.csv") if os.path.exists(f"{R}/e4xs.csv") else e4
e4 = e4[e4.variant == V]
ex = ex[(ex.variant == V) & ex.method.str.startswith("sg:")]
xs = xs[(xs.variant == V) & xs.method.str.startswith("shuf:")]
sg = sorted(set(ex.method))
both = pd.concat([e4[~e4.method.isin(sg)], ex], ignore_index=True)
out = dict(results=R, td_margin=TDM, nv_margin=NVM, variant=V, models=sg, sg=summary_row(both, sg),
           seeds=[dict(method=m, **summary_row(both, [m]), **{k: compare(both, [m], ["kc"])[k] for k in KEYS})
                  for m in sg])

# ------------------------------------------------------------------------------------------------ against the baselines
st, rw, ru = (txt(f"{R}/tune/tuned_{n}_{V}.txt") for n in ("static", "rw", "rule"))
base = [("ALNS-KC", "kc"), ("Tuned ALNS-RW", rw), ("Tuned static", st), ("ALNS-OptC", "rwp:3-0"), ("Tuned rule", ru)]
base = [(n, m) for n, m in base if m and len(runs(both, [m]))]
rows = [dict(name=n, method=m, **summary_row(both, [m]), **compare(both, sg, [m])) for n, m in base]
for key in ("p_nv", "p_td"):
    for r, a in zip(rows, holm([r[key] if not np.isnan(r[key]) else 1.0 for r in rows])):
        r[f"{key}_holm"] = float(a)
out["e4x"] = rows

# ------------------------------------------------------------------------------------------------ marginal shuffle
if len(xs):
    allx = pd.concat([ex, xs], ignore_index=True)
    sh, pooled = [], []
    for k in (3, 4):
        ss = []
        for m in sg:
            s = f"shuf:{m.split(':', 1)[1]}:{k}"
            if len(runs(allx, [s])):
                h = compare(allx, [m], [s])
                sh.append(dict(model=m, head=k, **{x: h[x] for x in KEYS}))
                ss.append(s)
        if len(ss) == len(sg):
            h = compare(allx, sg, ss)
            pooled.append(dict(head=k, **{x: h[x] for x in KEYS}))
    out["shuffle"], out["shuffle_pooled"] = sh, pooled

# ------------------------------------------------------------------------------------------------ actions
seqs = [np.array([a[1:] for a in json.loads(s)]) for s in ex[ex.method.isin(sg)].actions]
acts = np.concatenate(seqs)
act = []
for k in range(5):
    c = np.bincount(acts[:, k], minlength=SIZES[k])
    act.append(dict(head=HEADS[k], expert=EXPERT[k], mode=int(c.argmax()), mode_share=float(c.max() / len(acts)),
                    expert_share=float(c[EXPERT[k]] / len(acts)), dist=(c / len(acts)).round(4).tolist(),
                    switch_rate=float(np.mean([np.mean(q[1:, k] != q[:-1, k]) for q in seqs if len(q) > 1])),
                    one_value_runs=float(np.mean([len(set(q[:, k])) == 1 for q in seqs]))))
out["actions"] = act
mins = [json.load(open(fn))["wall_s"] / 60 for m in sg
        if os.path.exists(fn := f"{R}/models/{m.split(':', 1)[1]}/cpu.json")]
if mins:
    out["train_minutes"] = mins
json.dump(out, open(f"{R}/x_summary.json", "w"), indent=1, default=float)

# ------------------------------------------------------------------------------------------------ console
print("E-CARL", {k: round(v, 2) for k, v in out["sg"].items()})
for r in out["seeds"]:
    print(" ", r["method"], f"CNV {r['CNV']:.1f} gap {r['gap']:.2f} | vs KC dCNV {r['dCNV']:+.1f} p {r['p_nv']:.3g} "
          f"dTD {r['dTD']:+.2f}% p {r['p_td']:.3g}")
for r in rows:
    print("vs", r["name"].ljust(14), f"CNV {r['CNV']:.1f} | fleet differs on {r['nv_differs']}/{r['n']} | dCNV "
          f"{r['dCNV']:+.1f} [{r['dCNV_lo']:+.1f}, {r['dCNV_hi']:+.1f}] p {r['p_nv_holm']:.3g} TOST {r['tost_nv']} | dTD "
          f"{r['dTD']:+.2f}% on {r['n_same']} p {r['p_td_holm']:.3g} TOST {r['tost_td']} | W/T/L {r['W']}/{r['T']}/{r['L']}")
for r in out.get("shuffle_pooled", []):
    print("shuffle a%d pooled" % (r["head"] + 1), f"dCNV {r['dCNV']:+.1f} p {r['p_nv']:.3g} dTD {r['dTD']:+.2f}% "
          f"p {r['p_td']:.3g} W/T/L {r['W']}/{r['T']}/{r['L']}")
for a in act:
    print(a["head"].ljust(17), f"mode {a['mode']} ({a['mode_share']:.2f}) expert {a['expert']} ({a['expert_share']:.2f})"
          f" switch {a['switch_rate']:.3f} one-value runs {a['one_value_runs']:.2f}")
