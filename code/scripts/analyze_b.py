"""Benchmark comparison of the tuned baselines (Table 3) and SLACK as a fixed recharging policy (Sect. 5.5).
Run from code/; writes results/b_summary.json.

Benchmark (results/e4.csv, run seeds 0-4). Every tuned baseline against ALNS-KC: vehicles per instance, then distance on
    the instances where both methods have the same modal fleet. Two-sided Wilcoxon tests over the instances, Holm over
    the baselines of a variant; equivalence tests with margins of 0.1 vehicle per instance and the distance margin of
    gates.json. Baselines: tuned roulette wheel (ALNS-RW), tuned static action, ALNS-OptC (ALNS-KC with SLACK, PR) and
    the tuned rule (PR).
SLACK against MIN in the main iterations, by battery scale (the start and the route minimisation always use SLACK):
    tuning instances (results/tune, run seeds 0-2): the constant action with a4 = SLACK against a4 = MIN, the other
        levers at the expert action; differences per instance (mean over the seeds), negative = SLACK better, Wilcoxon
        test on the score, Holm over the scales;
    generated test instances (results/e10_<scale>.csv): ALNS-OptC and the tuned static action against ALNS-KC, as on
        the benchmark, Holm over the scales.
"""
import json, os, sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
sys.path.insert(0, os.path.dirname(__file__))
from stats import hier_compare, holm

R = "results"
gates = json.load(open(f"{R}/gates.json"))
TDM = gates.get("td_margin", 0.5)
NVM = 0.1
EXPERT = (18, 4, 1, 1, 0)
bks = {v: pd.read_csv(f"../data/bks_{v.lower()}.csv").set_index("instance") for v in ("FR", "PR")}
txt = lambda f: open(f).read().strip() if os.path.exists(f) else None
tuned = {v: dict(static=txt(f"{R}/tune/tuned_static_{v}.txt"), rw=txt(f"{R}/tune/tuned_rw_{v}.txt")) for v in ("PR", "FR")}
rule_pr = txt(f"{R}/tune/tuned_rule_PR.txt")
out = dict(results=R, td_margin=TDM, nv_margin=NVM)


def per_inst(df, m, v):
    g = df[(df.variant == v) & (df.method == m)].groupby("instance")
    return g.NV.mean(), g.TD.mean()


def runs(df, m, v):
    return df[(df.variant == v) & (df.method == m)]


def compare(df, a, b, v):
    """a against b (negative differences = a better), with the share of instances whose mean fleet differs."""
    nva, tda = per_inst(df, a, v)
    nvb, tdb = per_inst(df, b, v)
    h = hier_compare(nva, tda, nvb, tdb, NVM, TDM, runs(df, a, v), runs(df, b, v))
    idx = nva.index.intersection(nvb.index)
    h["nv_differs"] = int((np.abs(nva[idx] - nvb[idx]) > 1e-9).sum())
    h["tost_nv_ci"], h["tost_td_ci"] = list(map(float, h["tost_nv_ci"])), list(map(float, h["tost_td_ci"]))
    return {k: (bool(x) if isinstance(x, (bool, np.bool_)) else x) for k, x in h.items()}


def summary_row(df, m, v):
    d = runs(df, m, v)
    b = bks[v]
    nv, td = per_inst(df, m, v)
    at = d[d.NV == d.instance.map(b.NV)]
    gap = (100 * (at.TD - at.instance.map(b.TD)) / at.instance.map(b.TD)).mean()
    return dict(runs=int(len(d)), CNV=float(nv.sum()), gap=float(gap), time=float(d.time_s.mean()),
                at_bks=int((nv <= nv.index.map(b.NV) + 1e-9).sum()))


def holm_rows(rows):
    if rows:
        for key in ("p_nv", "p_td"):
            adj = holm([r[key] if not np.isnan(r[key]) else 1.0 for r in rows])
            for r, a in zip(rows, adj):
                r[f"{key}_holm"] = float(a)
    return rows


# ------------------------------------------------------------------------------------------------ benchmark
if os.path.exists(f"{R}/e4.csv"):
    e4 = pd.read_csv(f"{R}/e4.csv")
    for v in ("PR", "FR"):
        base = [("Tuned ALNS-RW", tuned[v]["rw"]), ("Tuned static", tuned[v]["static"])]
        if v == "PR":
            base += [("ALNS-OptC", "rwp:3-0"), ("Tuned rule", rule_pr)]
        base = [(n, m) for n, m in base if m and len(runs(e4, m, v))]
        rows = holm_rows([dict(name=n, method=m, **summary_row(e4, m, v), **compare(e4, m, "kc", v)) for n, m in base])
        out[f"e4_{v}"] = dict(kc=summary_row(e4, "kc", v), rows=rows)

# ------------------------------------------------------------------------------------------------ tuning instances
SL, MI = "static:" + "-".join(map(str, EXPERT[:3] + (3,) + EXPERT[4:])), "static:" + "-".join(map(str, EXPERT))
h4 = []
for s, fn in (("0.8", "battery_0.8_PR.csv"), ("0.9", "battery_0.9_PR.csv"), ("1.0", "head_PR.csv"),
              ("1.2", "battery_1.2_PR.csv")):
    if not os.path.exists(f"{R}/tune/{fn}"):
        continue
    t = pd.read_csv(f"{R}/tune/{fn}")
    a = t[t.spec == SL].groupby("inst")[["score", "nvg", "tdg"]].mean()
    b = t[t.spec == MI].groupby("inst")[["score", "nvg", "tdg"]].mean()
    d = (a - b.reindex(a.index)).dropna()
    p = 1.0 if np.allclose(d.score, 0) else float(wilcoxon(d.score, zero_method="wilcox").pvalue)
    h4.append(dict(scale=float(s), n_inst=int(len(d)), dNV=-float(d.nvg.mean()), dTD=-float(d.tdg.mean()),
                   slack_better=int((d.score > 1e-9).sum()), slack_worse=int((d.score < -1e-9).sum()), p=p))
if h4:
    for r, a in zip(h4, holm([r["p"] for r in h4])):
        r["p_holm"] = float(a)
    out["h4_tuning"] = h4

# ------------------------------------------------------------------------------------------------ test instances
e10 = []
st_pr = tuned["PR"]["static"]
for s in ("0.8", "0.9", "1.0", "1.2"):
    fn = f"{R}/e10_{s}.csv"
    if not os.path.exists(fn):
        continue
    d = pd.read_csv(fn)
    for name, m in (("ALNS-OptC", "rwp:3-0"), ("Tuned static", st_pr)):
        if m and len(runs(d, m, "PR")) and len(runs(d, "kc", "PR")):
            e10.append(dict(scale=float(s), name=name, method=m, **compare(d, m, "kc", "PR")))
if e10:
    for name in {r["name"] for r in e10}:
        holm_rows([r for r in e10 if r["name"] == name])
    out["h4_e10"] = e10
json.dump(out, open(f"{R}/b_summary.json", "w"), indent=1, default=float)

# ------------------------------------------------------------------------------------------------ console
for v in ("PR", "FR"):
    e = out.get(f"e4_{v}")
    if e:
        print(v, "KC", {x: round(y, 2) for x, y in e["kc"].items()})
        for r in e["rows"]:
            print(v, r["name"].ljust(14), f"CNV {r['CNV']:.1f} at_bks {r['at_bks']} gap {r['gap']:.2f} | fleet differs on "
                  f"{r['nv_differs']}/{r['n']} | dCNV {r['dCNV']:+.1f} p {r['p_nv_holm']:.3g} TOST {r['tost_nv']} | dTD "
                  f"{r['dTD']:+.2f}% on {r['n_same']} p {r['p_td_holm']:.3g} TOST {r['tost_td']} | W/T/L {r['W']}/{r['T']}/{r['L']}")
for r in out.get("h4_tuning", []):
    print("SLACK against MIN, tuning instances", {x: (round(y, 3) if isinstance(y, float) else y) for x, y in r.items()})
for r in out.get("h4_e10", []):
    print("test instances, scale", r["scale"], r["name"], f"dCNV {r['dCNV']:+.1f} p {r['p_nv_holm']:.3g} "
          f"dTD {r['dTD']:+.2f} p {r['p_td_holm']:.3g}")
