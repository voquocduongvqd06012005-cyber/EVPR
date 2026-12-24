"""Outcome B of prereg-v3.1 (gate 2 and E5r both below their margins, so no policy is trained; docs/08 8.12, review 10
3.3 and 5.5). Analyses that need no trained policy -> results/b_summary{B_TAG}.json, ../paper/generated/tab_b_e4{B_TAG}.tex,
tab_h4{B_TAG}.tex and b_numbers{B_TAG}.tex (macros). Run from code/ (or pass another results directory as the first
argument; B_TAG=_v21 for results_prereg_v2_1, whose macros are prefixed with Basic).
  E4 (benchmark, run seeds 0-4): every tuned baseline against ALNS-KC, hierarchical as in analyze_main.py (vehicles per
     instance, then distance on the instances whose modal fleet is the same; review 10 3.5 reports both tiers: the
     share of instances whose mean fleet differs, then distance at equal fleet), two-sided, Holm over the baselines of
     a variant, TOST margins 0.1 vehicle per instance and the TD margin of gates.json. Baselines: tuned ALNS-RW, tuned
     static, ALNS-OptC (KC with SLACK in the main iterations; PR) and the tuned rule (PR).
  H4 (review 10 5.3; Slack as a fixed recharging policy), SLACK against MIN in the main iterations; the start and the
     route-removal phases use SLACK for every method since prereg-v3.1:
     - benchmark: ALNS-OptC against ALNS-KC (E4, PR);
     - tuning instances by battery scale (E5, run seeds 0-2): static a4 = SLACK against a4 = MIN with the other heads
       at the expert action, scales 0.8, 0.9, 1.2 (tune.py battery) and 1.0 (tune.py head); per instance (mean over
       the seeds), dNV = NV(SLACK) - NV(MIN) and dTD = 100 (TD(SLACK) - TD(MIN)) / TD(KC), negative = SLACK better as
       in E4; Wilcoxon over instances of the score difference, Holm over the scales;
     - generated test instances by battery scale (E10): ALNS-OptC and the tuned static action against ALNS-KC,
       hierarchical, Holm over the scales.
"""
import json, os, sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
sys.path.insert(0, os.path.dirname(__file__))
from stats import hier_compare, holm

R = sys.argv[1] if len(sys.argv) > 1 else "results"
G = os.environ.get("GEN_DIR", "../paper/generated")          # GEN_DIR / B_OUT / B_TAG: runs on another round
TAG = os.environ.get("B_TAG", "")
PFX = {"": "", "_v21": "Basic"}.get(TAG, TAG.strip("_").capitalize())
os.makedirs(G, exist_ok=True)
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


def fmt_p(p):
    return "--" if p is None or np.isnan(p) else ("$<$0.001" if p < 0.001 else f"{p:.3f}")


def sg(v, d=1):
    """signed number with a real minus sign (as write_numbers.sgn)"""
    if v is None or np.isnan(v):
        return "--"
    return f"$0.{'0' * d}$" if round(v, d) == 0 else f"${v:+.{d}f}$"


# ------------------------------------------------------------------------------------------------ E4 (baselines only)
if os.path.exists(f"{R}/e4.csv"):
    e4 = pd.read_csv(f"{R}/e4.csv")
    for v in ("PR", "FR"):
        base = [("Tuned ALNS-RW", tuned[v]["rw"]), ("Tuned static", tuned[v]["static"])]
        if v == "PR":
            base += [("ALNS-OptC", "rwp:3-0"), ("Tuned rule", rule_pr)]
        base = [(n, m) for n, m in base if m and len(runs(e4, m, v))]
        rows = holm_rows([dict(name=n, method=m, **summary_row(e4, m, v), **compare(e4, m, "kc", v)) for n, m in base])
        out[f"e4_{v}"] = dict(kc=summary_row(e4, "kc", v), rows=rows)

# ------------------------------------------------------------------------------------------------ H4, tuning instances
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

# ------------------------------------------------------------------------------------------------ H4, E10 test instances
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
json.dump(out, open(os.environ.get("B_OUT", f"{R}/b_summary{TAG}.json"), "w"), indent=1, default=float)

# ------------------------------------------------------------------------------------------------ tables (body rows)
lines = ["% AUTO-GENERATED by scripts/analyze_b.py"]
for v in ("PR", "FR"):
    e = out.get(f"e4_{v}")
    if not e:
        continue
    if len(lines) > 1:
        lines.append("\\midrule")
    k = e["kc"]
    lines.append(f"{v} & ALNS-KC & {k['CNV']:.1f} & {k['at_bks']} & {k['gap']:.2f} & -- & -- & -- & -- & --\\\\")
    for r in e["rows"]:
        lines.append(f" & {r['name']} & {r['CNV']:.1f} & {r['at_bks']} & {r['gap']:.2f} & {r['nv_differs']} & "
                     f"{sg(r['dCNV'])} & {fmt_p(r['p_nv_holm'])} & {sg(r['dTD'], 2)} & {fmt_p(r['p_td_holm'])}\\\\")
if len(lines) > 1:
    open(f"{G}/tab_b_e4{TAG}.tex", "w").write("\n".join(lines) + "\n")
lines = ["% AUTO-GENERATED by scripts/analyze_b.py"]
for r in out.get("h4_tuning", []):
    t = [x for x in out.get("h4_e10", []) if x["scale"] == r["scale"] and x["name"] == "ALNS-OptC"]
    t = t[0] if t else None
    lines.append(f"{r['scale']:.1f} & {r['n_inst']} & {sg(r['dNV'], 3)} & {sg(r['dTD'], 2)} & {fmt_p(r['p_holm'])} & "
                 + (f"{sg(t['dCNV'])} & {sg(t['dTD'], 2)} & {fmt_p(t['p_nv_holm'])} & {fmt_p(t['p_td_holm'])}"
                    if t else "-- & -- & -- & --") + "\\\\")
if len(lines) > 1:
    open(f"{G}/tab_h4{TAG}.tex", "w").write("\n".join(lines) + "\n")

# ------------------------------------------------------------------------------------------------ macros (letters only)
MN = {"Tuned ALNS-RW": "Rw", "Tuned static": "Static", "ALNS-OptC": "Opt", "Tuned rule": "Rule"}
SN = {0.8: "Low", 0.9: "Mid", 1.0: "Std", 1.2: "High"}
mac = {}
for v in ("PR", "FR"):
    e = out.get(f"e4_{v}")
    if not e:
        continue
    k = e["kc"]
    mac[f"b{PFX}CnvKc{v}"], mac[f"b{PFX}AtBksKc{v}"], mac[f"b{PFX}GapKc{v}"] = f"{k['CNV']:.1f}", str(k["at_bks"]), f"{k['gap']:.2f}"
    for r in e["rows"]:
        M = MN[r["name"]] + v
        mac.update({f"b{PFX}Cnv{M}": f"{r['CNV']:.1f}", f"b{PFX}AtBks{M}": str(r["at_bks"]), f"b{PFX}Gap{M}": f"{r['gap']:.2f}",
                    f"b{PFX}Diff{M}": str(r["nv_differs"]), f"b{PFX}Same{M}": str(r["n_same"]),
                    f"b{PFX}Dcnv{M}": sg(r["dCNV"]), f"b{PFX}DcnvCi{M}": f"[{sg(r['dCNV_lo'])}, {sg(r['dCNV_hi'])}]",
                    f"b{PFX}Pnv{M}": fmt_p(r["p_nv_holm"]), f"b{PFX}Dtd{M}": sg(r["dTD"], 2), f"b{PFX}Ptd{M}": fmt_p(r["p_td_holm"])})
for r in out.get("h4_tuning", []):
    S = SN.get(r["scale"], str(r["scale"]))
    mac.update({f"hf{PFX}Dnv{S}": sg(r["dNV"], 3), f"hf{PFX}Dtd{S}": sg(r["dTD"], 2), f"hf{PFX}P{S}": fmt_p(r["p_holm"]),
                f"hf{PFX}Better{S}": str(r["slack_better"]), f"hf{PFX}Worse{S}": str(r["slack_worse"]),
                f"hf{PFX}N{S}": str(r["n_inst"])})
for r in out.get("h4_e10", []):
    S, M = SN.get(r["scale"], str(r["scale"])), MN[r["name"]]
    mac.update({f"hf{PFX}Eten{M}Dcnv{S}": sg(r["dCNV"]), f"hf{PFX}Eten{M}Pnv{S}": fmt_p(r["p_nv_holm"]),
                f"hf{PFX}Eten{M}Dtd{S}": sg(r["dTD"], 2), f"hf{PFX}Eten{M}Ptd{S}": fmt_p(r["p_td_holm"]),
                f"hf{PFX}Eten{M}Diff{S}": str(r["nv_differs"]), f"hf{PFX}Eten{M}N{S}": str(r["n"])})
open(f"{G}/b_numbers{TAG}.tex", "w").write("% AUTO-GENERATED by scripts/analyze_b.py\n"
                                          + "".join(f"\\newcommand{{\\{k}}}{{{x}}}\n" for k, x in mac.items()))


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
    print("H4 tuning", {x: (round(y, 3) if isinstance(y, float) else y) for x, y in r.items()})
for r in out.get("h4_e10", []):
    print("H4 E10", r["scale"], r["name"], f"dCNV {r['dCNV']:+.1f} p {r['p_nv_holm']:.3g} dTD {r['dTD']:+.2f} p {r['p_td_holm']:.3g}")
