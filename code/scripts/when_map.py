"""N4: when does state-dependent control pay off? Gain of E-CARL over the tuned static action per instance, against
instance features computed from the instance files (no run needed). Writes results/when_map.json.

Features (customers i = 1..n, stations = nodes n+1..N-1, depot 0, B battery, h consumption rate, g recharge time):
    kappa      battery tightness B / (h * mean_i d(0, i))                      (small = tight battery)
    tw_width   mean_i (l_i - e_i) / l_0                                        (relative time-window width)
    st_dist    mean_i min_s d(i, s) / (B / h)                                   (distance to the nearest station)
    chg_time   g * B / l_0                                                      (full-recharge time / horizon)
Gain = 100 * dNV + 100 * dTD / TD (tuned static minus E-CARL; positive = E-CARL better), as in the tuning score.
Sets: the 56 benchmark instances (E4, PR and FR, mean over the 5 policy seeds) and the 24 generated instances at 4
battery scales (E10, PR, policy seed 0). Spearman correlation of every feature with the gain, Holm over the features
within each set.
"""
import json, os, sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from sgalnse.instance import read_schneider
from stats import holm

R = "results"
FEATS = ["kappa", "tw_width", "st_dist", "chg_time"]
LAM_NV = 100.0


def features(inst):
    c = np.arange(1, inst.n + 1)
    s = np.arange(inst.n + 1, inst.N)
    rng = inst.B / inst.h
    return dict(kappa=float(inst.B / (inst.h * inst.d[0, c].mean())),
                tw_width=float(((inst.l[c] - inst.e[c]) / inst.l[0]).mean()),
                st_dist=float(inst.d[np.ix_(c, s)].min(1).mean() / rng),
                chg_time=float(inst.g * inst.B / inst.l[0]))


def gains(df, msA, msB, v):
    a = df[(df.variant == v) & df.method.isin(msA)].groupby("instance")[["NV", "TD"]].mean()
    b = df[(df.variant == v) & df.method.isin(msB)].groupby("instance")[["NV", "TD"]].mean()
    i = a.index.intersection(b.index)
    return pd.DataFrame(dict(dNV=b.NV[i] - a.NV[i], dTD=100 * (b.TD[i] - a.TD[i]) / b.TD[i],
                             gain=LAM_NV * (b.NV[i] - a.NV[i]) + 100 * (b.TD[i] - a.TD[i]) / b.TD[i]))


def correlate(d):
    rho, p = zip(*[spearmanr(d[f], d.gain) for f in FEATS])
    ph = holm(list(p))
    return {f: dict(rho=float(r), p=float(q), p_holm=float(h)) for f, r, q, h in zip(FEATS, rho, p, ph)}


if __name__ == "__main__":
    tuned = {v: open(f"{R}/tune/tuned_static_{v}.txt").read().strip() for v in ("PR", "FR")}
    out, rows = {}, []
    if os.path.exists(f"{R}/e4.csv"):
        e4 = pd.read_csv(f"{R}/e4.csv")
        for v in ("PR", "FR"):
            pre = "pr" if v == "PR" else "fr"
            g = gains(e4, [f"sg:{pre}_s{s}" for s in range(5)], [tuned[v]], v)
            for ins, r in g.iterrows():
                rows.append(dict(set=f"bench_{v}", instance=ins, scale=1.0, **r.to_dict(),
                                 **features(read_schneider(f"../data/schneider/{ins}.txt"))))
    for S in ("0.8", "0.9", "1.0", "1.2"):
        f = f"{R}/e10_{S}.csv"
        if os.path.exists(f):
            g = gains(pd.read_csv(f), ["sg:pr_s0"], [tuned["PR"]], "PR")
            for ins, r in g.iterrows():
                rows.append(dict(set="gen_PR", instance=ins, scale=float(S), **r.to_dict(),
                                 **features(read_schneider(f"../data/gen_b{S}/{ins}.txt"))))
    df = pd.DataFrame(rows)
    if len(df):
        for st, d in df.groupby("set"):
            out[st] = dict(n=len(d), gain_mean=float(d.gain.mean()), corr=correlate(d))
        pr = df[df.set.isin(["bench_PR", "gen_PR"])]
        if len(pr):
            out["all_PR"] = dict(n=len(pr), gain_mean=float(pr.gain.mean()), corr=correlate(pr))
    out["rows"] = df.round(5).to_dict("records")
    json.dump(out, open(f"{R}/when_map.json", "w"), indent=1)
    for k, v in out.items():
        if k != "rows":
            print(k, v["n"], {f: round(c["rho"], 3) for f, c in v["corr"].items()})
