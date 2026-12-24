"""Exploratory E-CARL on the prereg-v3.1 solver (docs/08 8.12, decision of 17/12/2026). Gate 2 was not met and E5r was
small, so the protocol trains no policy (outcome B); E-CARL was trained anyway with the preregistered recipe
(configs/default.yaml, scripts/train.py), PR only, training seeds 0-2 (models xpr_s0-2). Reported as exploratory: none
of these tests belongs to a preregistered Holm family. Run from code/ (or pass another results directory).
  E4x (benchmark, run seeds 0-4; results/e4x.csv against results/e4.csv): E-CARL per instance = mean over its 3
      training seeds x 5 run seeds, against ALNS-KC, tuned ALNS-RW, tuned static, ALNS-OptC and the tuned rule,
      hierarchical as in analyze_main.py (vehicles per instance, then distance at the same modal fleet), two-sided, Holm
      over these baselines; each training seed against ALNS-KC as well.
  Marginal shuffle (results/e4xs.csv): each training seed against itself with head a4 (recharging) or a5 (station rule)
      drawn from its marginal action distribution on the benchmark (scripts/marginals.py). No difference means that the
      state-dependent choice of that head adds nothing: for it, the policy acts as a randomised fixed configuration.
  Actions over all decisions on the benchmark, per head: distribution, modal value and its share, share of the expert
      (ALNS-KC) action, switch rate between consecutive decisions, share of runs that keep one value throughout.
-> results/x_summary{X_TAG}.json, ../paper/generated/tab_x_e4{X_TAG}.tex (GEN_DIR; body rows) and
../paper/generated/x_numbers{X_TAG}.tex (macros: prefix xFinal for prereg-v3.1, xBasic for X_TAG=_v21_*).
X_VARIANT (default PR) selects the variant. Without e4x.csv / e4xs.csv the policies and their shuffles are read from
e4.csv, as in the rounds where E-CARL was part of E4 (prereg-v2.1: analyze_x.py results_prereg_v2_1 with X_TAG)."""
import json, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from stats import hier_compare, holm

R = sys.argv[1] if len(sys.argv) > 1 else "results"
G = os.environ.get("GEN_DIR", "../paper/generated")
os.makedirs(G, exist_ok=True)
TDM = json.load(open(f"{R}/gates.json")).get("td_margin", 0.5)
NVM, V = 0.1, os.environ.get("X_VARIANT", "PR")
TAG = os.environ.get("X_TAG", "")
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


def fmt_p(p):
    return "--" if p is None or np.isnan(p) else ("$<$0.001" if p < 0.001 else f"{p:.3f}")


def sgn(v, d=1):
    """signed number with a real minus sign (as write_numbers.sgn)"""
    if v is None or np.isnan(v):
        return "--"
    return f"$0.{'0' * d}$" if round(v, d) == 0 else f"${v:+.{d}f}$"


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

# ------------------------------------------------------------------------------------------------ E4x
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
json.dump(out, open(f"{R}/x_summary{TAG}.json", "w"), indent=1, default=float)

# ------------------------------------------------------------------------------------------------ table (body rows)
s = out["sg"]
lines = ["% AUTO-GENERATED by scripts/analyze_x.py (exploratory, outside the preregistered families)",
         f"E-CARL ({len(sg)} seeds) & {s['CNV']:.1f} & {s['at_bks']} & {s['gap']:.2f} & -- & -- & -- & -- & --\\\\"]
for r in rows:
    lines.append(f"vs {r['name']} & {r['CNV']:.1f} & {r['at_bks']} & {r['gap']:.2f} & {r['nv_differs']} & "
                 f"{sgn(r['dCNV'])} & {fmt_p(r['p_nv_holm'])} & {sgn(r['dTD'], 2)} & {fmt_p(r['p_td_holm'])}\\\\")
open(f"{G}/tab_x_e4{TAG}.tex", "w").write("\n".join(lines) + "\n")
sg_ = sg

# ------------------------------------------------------------------------------------------------ macros (letters only)
# prefix x + solver (Basic = prereg-v2.1, Final = prereg-v3.1) ... + variant
SOL = "Basic" if TAG.startswith("_v21") else "Final"
MN = {"ALNS-KC": "Kc", "Tuned ALNS-RW": "Rw", "Tuned static": "Static", "ALNS-OptC": "Opt", "Tuned rule": "Rule"}
HN = ("Op", "Ds", "Temp", "Chg", "Stn")
mac = {f"x{SOL}Cnv{V}": f"{s['CNV']:.1f}", f"x{SOL}AtBks{V}": str(s["at_bks"]), f"x{SOL}Gap{V}": f"{s['gap']:.2f}",
       f"x{SOL}Nseeds{V}": str(len(sg_)), f"x{SOL}Time{V}": f"{s['time']:.1f}"}
for r in rows:
    M = MN[r["name"]] + V
    mac.update({f"x{SOL}Dcnv{M}": sgn(r["dCNV"]), f"x{SOL}DcnvCi{M}": f"[{sgn(r['dCNV_lo'])}, {sgn(r['dCNV_hi'])}]",
                f"x{SOL}Pnv{M}": fmt_p(r["p_nv_holm"]), f"x{SOL}Dtd{M}": sgn(r["dTD"], 2),
                f"x{SOL}Ptd{M}": fmt_p(r["p_td_holm"]), f"x{SOL}Diff{M}": str(r["nv_differs"]),
                f"x{SOL}Tost{M}": "equivalent" if r["tost_nv"] and r["tost_td"] else "not equivalent"})
mac[f"x{SOL}Switch{V}"] = f"{100 * max(a['switch_rate'] for a in act):.1f}"
mac[f"x{SOL}OneVal{V}"] = f"{100 * min(a['one_value_runs'] for a in act):.0f}"
for k, a in enumerate(act):
    mac[f"x{SOL}Mode{HN[k]}{V}"] = f"{100 * a['mode_share']:.0f}"
for r in out.get("shuffle_pooled", []):
    H = HN[r["head"]] + V
    mac.update({f"x{SOL}ShufDcnv{H}": sgn(r["dCNV"]), f"x{SOL}ShufPnv{H}": fmt_p(r["p_nv"]),
                f"x{SOL}ShufDtd{H}": sgn(r["dTD"], 2), f"x{SOL}ShufPtd{H}": fmt_p(r["p_td"])})
mins = []
for m in sg_:
    fn = f"{R}/models/{m.split(':', 1)[1]}/cpu.json"
    if os.path.exists(fn):
        mins.append(json.load(open(fn))["wall_s"] / 60)
if mins:
    mac[f"x{SOL}TrainMin{V}"] = f"{np.mean(mins):.0f}"
    out["train_minutes"] = mins
open(f"{G}/x_numbers{TAG}.tex", "w").write("% AUTO-GENERATED by scripts/analyze_x.py\n"
                                          + "".join(f"\\newcommand{{\\{k}}}{{{x}}}\n" for k, x in mac.items()))
json.dump(out, open(f"{R}/x_summary{TAG}.json", "w"), indent=1, default=float)


# ------------------------------------------------------------------------------------------------ console
print("E-CARL", {k: round(v, 2) for k, v in s.items()})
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
