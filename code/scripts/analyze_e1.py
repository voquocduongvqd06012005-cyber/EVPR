"""Gate 1: ALNS-KC against the best-known solutions (FR, PR), the A/A test and the distance margin of the equivalence
tests. Reads results/e1*.csv (run_e1.sh); writes results/e1_summary.csv and results/gates.json, before any training."""
import json, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from stats import hier_compare

R = "results"
e1 = pd.read_csv(f"{R}/e1.csv")
bks = {v: pd.read_csv(f"../data/bks_{v.lower()}.csv").set_index("instance") for v in ("FR", "PR")}
rows, gates = [], {}
for v in ("FR", "PR"):
    d = e1[e1.variant == v].copy()
    b = bks[v]
    d["NV_bks"] = d.instance.map(b.NV)
    d["TD_bks"] = d.instance.map(b.TD)
    d["gap"] = 100 * (d.TD - d.TD_bks) / d.TD_bks
    g = d.groupby("instance")
    inst = pd.DataFrame({"NV": g.NV.mean(), "TD": g.TD.mean(), "NV_bks": g.NV_bks.first(), "cls": g["class"].first()})
    at = d[d.NV == d.NV_bks]
    hit = (inst.NV <= inst.NV_bks + 1e-9).sum()
    gap_at = at.gap.mean()
    gates[v] = dict(instances_at_bks_fleet=int(hit), share=float(hit / len(inst)), td_gap_at_bks_fleet=float(gap_at),
                    runs_at_bks_fleet=int(len(at)), runs=int(len(d)), cnv=float(inst.NV.sum()), cnv_bks=int(inst.NV_bks.sum()),
                    pass_=bool(hit / len(inst) >= 2 / 3 and gap_at <= 2.0), time_mean=float(d.time_s.mean()))
    for c, x in inst.groupby("cls"):
        a = at[at["class"] == c]
        rows.append(dict(variant=v, cls=c, CNV=x.NV.sum(), CNV_bks=x.NV_bks.sum(), at_bks=int((x.NV <= x.NV_bks).sum()),
                         n=len(x), gap=a.gap.mean() if len(a) else np.nan, time=d[d["class"] == c].time_s.mean()))
pd.DataFrame(rows).to_csv(f"{R}/e1_summary.csv", index=False)
print(pd.DataFrame(rows).round(2).to_string(index=False))
# A/A
if os.path.exists(f"{R}/e1_aa.csv"):
    aa = pd.read_csv(f"{R}/e1_aa.csv")
    for v in ("FR", "PR"):
        A = e1[e1.variant == v].groupby("instance")
        B = aa[aa.variant == v].groupby("instance")
        h = hier_compare(A.NV.mean(), A.TD.mean(), B.NV.mean(), B.TD.mean(),
                         runsA=e1[e1.variant == v], runsB=aa[aa.variant == v])
        gates[v]["aa"] = {k: (list(x) if isinstance(x, tuple) else x) for k, x in h.items()}
    # distance margin: 0.5 % if the A/A 90 % CI half-width is below 0.25 % in both variants, else 1 %
    hw = max((gates[v]["aa"]["tost_td_ci"][1] - gates[v]["aa"]["tost_td_ci"][0]) / 2 for v in ("FR", "PR"))
    gates["td_margin"] = 0.5 if hw < 0.25 else 1.0
    gates["aa_td_halfwidth"] = float(hw)
if os.path.exists(f"{R}/e1_long.csv"):
    lg = pd.read_csv(f"{R}/e1_long.csv")
    for v in ("FR", "PR"):
        d = lg[lg.variant == v].copy()
        b = bks[v]
        d["gap"] = 100 * (d.TD - d.instance.map(b.TD)) / d.instance.map(b.TD)
        at = d[d.NV == d.instance.map(b.NV)]
        inst = d.groupby("instance").NV.mean()
        gates[v]["long"] = dict(T=25000, instances_at_bks_fleet=int((inst <= inst.index.map(b.NV)).sum()),
                                td_gap_at_bks_fleet=float(at.gap.mean()), cnv=float(inst.sum()))
json.dump(gates, open(f"{R}/gates.json", "w"), indent=1, default=float)
print(json.dumps(gates, indent=1, default=float))
