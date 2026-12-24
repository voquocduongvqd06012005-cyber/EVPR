"""Analysis of E2-E4, E6, E7, E9, E10 -> results/main_summary.json and paper tables (../paper/generated/*.tex).
E-CARL per instance = mean over its 5 training seeds x 5 run seeds. Comparisons: hierarchical, two-sided; Holm over
the preregistered baselines of a table (KC, tuned RW, tuned static, and OptC under PR); E-CARL-Rule and E-CARL-Tree,
added after prereg-v2, form a separate Holm family so that the preregistered p-values do not change (review 08).
TOST margins 0.1 vehicle per instance and the TD margin of results/gates.json."""
import glob, json, os, sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(__file__))
from stats import hier_compare, holm

R, G = "results", "../paper/generated"
os.makedirs(G, exist_ok=True)
gates = json.load(open(f"{R}/gates.json"))
TDM = gates.get("td_margin", 0.5)
LAM_NV = 100.0                                   # weight of one vehicle in scores (N1)
bks = {v: pd.read_csv(f"../data/bks_{v.lower()}.csv").set_index("instance") for v in ("FR", "PR")}
tuned = {v: (open(f"{R}/tune/tuned_static_{v}.txt").read().strip(), open(f"{R}/tune/tuned_rw_{v}.txt").read().strip())
         for v in ("PR", "FR")}
RULE = f"{R}/tune/tuned_rule_PR.txt"
rule_pr = open(RULE).read().strip() if os.path.exists(RULE) else None
out = {}


def per_inst(df, methods, v):
    d = df[(df.variant == v) & (df.method.isin(methods))]
    g = d.groupby("instance")
    return g.NV.mean(), g.TD.mean()


def runs_of(df, methods, v):
    return df[(df.variant == v) & (df.method.isin(methods))]


def compare(df, msA, msB, v, dfB=None):
    """hier_compare of methods msA against msB (run-level TD at the modal NV)."""
    dfB = df if dfB is None else dfB
    nvA, tdA = per_inst(df, msA, v)
    nvB, tdB = per_inst(dfB, msB, v)
    return hier_compare(nvA, tdA, nvB, tdB, 0.1, TDM, runs_of(df, msA, v), runs_of(dfB, msB, v))


def primal_integral(trace, f_bks):
    """Primal integral (%) of the ALNS phase (Berthold 2013), normalised by its duration: the primal gap
    (f - f_bks) / max(f, f_bks), f = 1e4 NV + TD, integrated from the end of the fleet-reduction phase (first trace
    point, common to all controllers) to the end of the run."""
    tr = json.loads(trace) if isinstance(trace, str) else trace
    if len(tr) < 2:
        return np.nan
    t0, t_end = tr[0][1], tr[-1][1]
    if t_end <= t0:
        return np.nan
    area = 0.0
    for (_, t, f), (_, t_next, _) in zip(tr[:-1], tr[1:]):
        area += max(0.0, (f - f_bks) / max(f, f_bks)) * (t_next - t)
    return 100.0 * area / (t_end - t0)


def summary_row(df, methods, v):
    d = df[(df.variant == v) & (df.method.isin(methods))].copy()
    b = bks[v]
    nv, td = per_inst(df, methods, v)
    at = d[d.NV == d.instance.map(b.NV)]
    gap = (100 * (at.TD - at.instance.map(b.TD)) / at.instance.map(b.TD)).mean()
    fb = (1e4 * b.NV + b.TD)
    pi = [primal_integral(t, fb[i]) for t, i in zip(d.trace, d.instance)] if "trace" in d else []
    return dict(CNV=float(nv.sum()), CTD=float(td.sum()), gap=float(gap), time=float(d.time_s.mean()),
                at_bks=int((nv <= nv.index.map(b.NV) + 1e-9).sum()), PI=float(np.nanmean(pi)) if pi else np.nan)


NEMENYI_Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}


def friedman_nemenyi(df, groups, v):
    """Friedman test over all methods on per-instance mean f = 1e4 NV + TD (rank 1 = best), with the Nemenyi critical
    difference of the mean ranks at alpha = 0.05 (Demsar 2006). groups: list of (name, [methods])."""
    from scipy.stats import friedmanchisquare, rankdata
    cols = {}
    for name, ms in groups:
        nv, td = per_inst(df, ms, v)
        if len(nv):                                     # methods without runs would turn every row into NaN
            cols[name] = 1e4 * nv + td
    F = pd.DataFrame(cols).dropna()
    k, n = F.shape[1], F.shape[0]
    if k < 3 or n < 2:
        return None
    ranks = np.apply_along_axis(rankdata, 1, F.values)
    stat, p = friedmanchisquare(*[F[c].values for c in F.columns])
    cd = NEMENYI_Q05[k] * np.sqrt(k * (k + 1) / (6.0 * n))
    return dict(mean_rank={c: float(r) for c, r in zip(F.columns, ranks.mean(0))}, chi2=float(stat), p=float(p),
                cd=float(cd), n=int(n))


EXTRA = ("E-CARL-Rule", "E-CARL-Tree")              # not in the preregistered Holm family


def compare_table(df, v, sg_methods, baselines):
    rows = []
    for name, m in baselines:
        ms = m if isinstance(m, list) else [m]          # a list: several seeds of one method (distilled trees)
        if not runs_of(df, ms, v).shape[0]:
            continue
        h = compare(df, sg_methods, ms, v)
        rows.append(dict(name=name, method=m, family="extra" if name in EXTRA else "prereg",
                         **summary_row(df, ms, v), **h))
    for fam in ("prereg", "extra"):
        rr = [r for r in rows if r["family"] == fam]
        if rr:
            ph = holm([r["p_nv"] for r in rr])
            pt = holm([r["p_td"] if not np.isnan(r["p_td"]) else 1.0 for r in rr])
            for r, a, b in zip(rr, ph, pt):
                r["p_nv_holm"], r["p_td_holm"] = float(a), float(b)
    return rows


def fmt_p(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


# ------------------------------------------------------------------------------------------------ E4
e4 = pd.read_csv(f"{R}/e4.csv")
for v in ("PR", "FR"):
    pre = "pr" if v == "PR" else "fr"
    sg = [f"sg:{pre}_s{s}" for s in range(5)]
    st, rw = tuned[v]
    base = [("ALNS-KC", "kc"), ("Tuned ALNS-RW", rw), ("Tuned static", st)]
    if v == "PR":
        base.append(("ALNS-OptC", "rwp:3-0"))
        if rule_pr and rule_pr in set(e4.method):
            base.append(("E-CARL-Rule", rule_pr))
    trees = [f"tree:{pre}_s{s}" for s in range(5) if f"tree:{pre}_s{s}" in set(e4.method)]
    if trees:
        base.append(("E-CARL-Tree", trees))
    rows = compare_table(e4, v, sg, base)
    seeds = [summary_row(e4, [m], v) for m in sg]
    fn = friedman_nemenyi(e4, [(n, m if isinstance(m, list) else [m]) for n, m in base] + [("E-CARL", sg)], v)
    out[f"e4_{v}"] = dict(sg=summary_row(e4, sg, v), seeds=seeds, rows=rows, friedman=fn)
    # marginal shuffle: each seed against its shuffled version (charging head a4 for PR, a5 for both)
    sh = []
    for s in range(5):
        for k in ((3, 4) if v == "PR" else (4,)):
            m = f"shuf:{pre}_s{s}:{k}"
            if m in set(e4.method):
                h = compare(e4, [f"sg:{pre}_s{s}"], [m], v)
                sh.append(dict(seed=s, head=k, **{x: h[x] for x in ("dCNV", "p_nv", "dTD", "p_td", "W", "T", "L")}))
    out[f"shuffle_{v}"] = sh

# action statistics of the trained policies (greedy, on the benchmark)
acts = {}
for m in sorted(set(e4.method)):
    if not m.startswith("sg:"):
        continue
    A = np.array([a[1:] for s in e4[e4.method == m].actions for a in json.loads(s)])
    if len(A) == 0:
        continue
    acts[m] = {k: dict(top=int(np.bincount(A[:, k]).argmax()), share=float(np.bincount(A[:, k]).max() / len(A)),
                       n=int((np.bincount(A[:, k]) > 0).sum())) for k in range(5)}
    sw = [np.mean([sum(1 for i in range(1, len(x)) if x[i][1 + k] != x[i - 1][1 + k]) for x in map(json.loads, e4[e4.method == m].actions)])
          for k in range(5)]
    for k in range(5):
        acts[m][k]["switches"] = float(sw[k])
out["actions"] = acts

# ------------------------------------------------------------------------------------------------ E2 probes
if os.path.exists(f"{R}/probe.csv"):
    pb = pd.read_csv(f"{R}/probe.csv")
    rate = pb.groupby(["model", "head"]).changed.mean().unstack()
    tv = pb.groupby(["model", "head"]).tv.mean().unstack()
    res = {}
    for v, pre in (("PR", "pr_s"), ("FR", "fr_s")):
        ms = [m for m in rate.index if m.startswith(pre)]
        plac = np.quantile(rate.loc[ms, 5], 0.95) if ms else np.nan
        thr = max(0.05, plac)
        coll = {k: int((rate.loc[ms, k] < thr).sum()) for k in range(5)}
        res[v] = dict(placebo95=float(plac), threshold=float(thr), collapsed=coll, n=len(ms),
                      rate={k: rate.loc[ms, k].round(4).tolist() for k in range(6)},
                      tv={k: tv.loc[ms, k].round(4).tolist() for k in range(6)},
                      by_group=pb[pb.model.isin(ms)].groupby(["probe", "head"]).changed.mean().unstack().round(4).to_dict())
    res["other_models"] = {m: rate.loc[m].round(4).to_dict() for m in rate.index if not m.startswith(("pr_s", "fr_s"))}
    out["probe"] = res
    if os.path.exists(f"{R}/probe_features.csv"):
        fd = pd.read_csv(f"{R}/probe_features.csv")
        fd = fd[fd.model.str.startswith("pr_s")]
        out["features"] = fd.groupby(["head", "feature"]).agg(changed=("changed", "mean"), tv=("tv", "mean")).round(4).reset_index().to_dict("records")

# ------------------------------------------------------------------------------------------------ E6, E7, E9, E10
if os.path.exists(f"{R}/e6.csv"):
    e6 = pd.read_csv(f"{R}/e6.csv")
    for v in ("PR", "FR"):
        pre = "pr" if v == "PR" else "fr"
        st, rw = tuned[v]
        sgdf = e4[e4.method == f"sg:{pre}_s0"]
        both = pd.concat([sgdf, e6[e6.variant == v]])
        base = [("ALNS-KC", "kc"), ("Tuned ALNS-RW", rw), ("Tuned static", st)] + ([("ALNS-OptC", "rwp:3-0")] if v == "PR" else [])
        if v == "PR" and rule_pr:
            base.append(("E-CARL-Rule", rule_pr))
        out[f"e6_{v}"] = dict(sg=summary_row(both, [f"sg:{pre}_s0"], v),
                              rows=compare_table(both, v, [f"sg:{pre}_s0"], base))
if os.path.exists(f"{R}/e7.csv"):
    e7 = pd.read_csv(f"{R}/e7.csv")
    e7 = pd.concat([e7, e4[(e4.variant == "PR") & e4.method.isin(["kc", tuned["PR"][0], "rwp:3-0", "sg:pr_s0"]) & (e4.seed < 3)]])
    rows = []
    for T, d in e7.groupby("T"):
        r = dict(T=int(T))
        for m in ["kc", tuned["PR"][0], "rwp:3-0", "sg:pr_s0"]:
            nv, td = per_inst(d, [m], "PR")
            r[m] = dict(CNV=float(nv.sum()), CTD=float(td.sum()))
        h = compare(d, ["sg:pr_s0"], [tuned["PR"][0]], "PR")
        r["sg_vs_static"] = {x: h[x] for x in ("dCNV", "p_nv", "dTD", "p_td", "W", "T", "L")}
        rows.append(r)
    out["e7"] = rows
if os.path.exists(f"{R}/e9.csv"):
    e9 = pd.concat([pd.read_csv(f"{R}/e9.csv"), e4[e4.method == "sg:pr_s0"]])
    rows = []
    for m in sorted(set(e9.method) - {"sg:pr_s0"}):
        h = compare(e9, [m], ["sg:pr_s0"], "PR")
        rows.append(dict(method=m, **summary_row(e9, [m], "PR"), **{x: h[x] for x in ("dCNV", "p_nv", "dTD", "p_td", "W", "T", "L")}))
    # leave-one-class-out: R2 only
    r2 = e9[e9["class"] == "R2"]
    out["loco_R2"] = {m: float(r2[(r2.method == m)].groupby("instance").NV.mean().sum()) for m in ("sg:pr_loco", "sg:pr_s0")}
    out["e9"] = rows
e10 = {}
for S in ("0.8", "0.9", "1.0", "1.2"):
    f = f"{R}/e10_{S}.csv"
    if not os.path.exists(f):
        continue
    d = pd.read_csv(f)
    st = tuned["PR"][0]
    nvA, tdA = per_inst(d, ["sg:pr_s0"], "PR")
    nvB, tdB = per_inst(d, [st], "PR")
    gain = LAM_NV * (nvB - nvA) + 100 * (tdB - tdA) / tdB
    r = dict(gain_mean=float(gain.mean()), gain=gain.round(4).tolist())
    for m in ("kc", st, "rwp:3-0", rule_pr, "sg:pr_s0", "sg:pr_b08"):
        if m is None or m not in set(d.method):
            continue                                    # not run at this battery level: no fake CNV = 0
        nv, td = per_inst(d, [m], "PR")
        r[m] = dict(CNV=float(nv.sum()), CTD=float(td.sum()))
    tb = f"{R}/tune/battery_{S}_PR.csv" if S != "1.0" else f"{R}/tune/head_PR.csv"
    if os.path.exists(tb):
        t = pd.read_csv(tb)
        t = t[t.spec.isin([f"static:18-4-1-{p}-0" for p in range(4)])]
        sc = t.groupby("spec").score.mean()
        r["a4_scores"] = sc.round(4).to_dict()
        r["a4_headroom"] = float(sc.max() - sc.get("static:18-4-1-1-0", 0.0))
    e10[S] = r
if e10:
    xs = [float(s) for s in e10 for _ in e10[s]["gain"]]
    ys = [g for s in e10 for g in e10[s]["gain"]]
    rho, p = spearmanr(xs, ys)
    out["e10"] = dict(levels=e10, spearman_scale_gain=float(rho), p=float(p))

# ------------------------------------------------------------------------------------------------ N3 trees, N5 cost
tr = {}
for f in sorted(glob.glob(f"{R}/models/*/tree.json")):
    t = json.load(open(f))
    tr[os.path.basename(os.path.dirname(f))] = dict(agree=t["agree_holdout"], majority=t["majority_holdout"],
                                                    text_a4=t["text"]["3"])
out["trees"] = tr
cost = {}
logs = [pd.read_csv(f) for f in sorted(glob.glob(f"{R}/models/[pf]r_s[0-9]/train_log.csv"))]
if logs:
    import yaml
    dirs = sorted(glob.glob(f"{R}/models/[pf]r_s[0-9]"))
    wall = [float(l.time_s.iloc[-1]) / 3600 for l in logs]
    cost["train_wall_h"] = float(np.mean(wall))                     # one training run
    ub = []
    for d_, w in zip(dirs, wall):                                   # n_envs of each model's own config.yaml
        cf = os.path.join(d_, "config.yaml")
        ne = (yaml.safe_load(open(cf)) or {}).get("ppo", {}).get("n_envs", 8) if os.path.exists(cf) else 8
        ub.append(w * (ne + 1))
    cost["train_cpu_ub_h"] = float(np.mean(ub))                     # environment processes + learner (upper bound)
    cpu = []
    for d_ in dirs:                                                 # measured CPU time (process + children), if logged
        cf = os.path.join(d_, "cpu.json")
        if os.path.exists(cf):
            cpu.append(json.load(open(cf))["cpu_s"] / 3600)
    if cpu:
        cost["train_cpu_h"] = float(np.mean(cpu))
    else:
        cost["train_cpu_h"] = cost["train_cpu_ub_h"]
# tuning cost of the tuned baselines only: what a practitioner pays to obtain them (not twophase/holdout/battery)
tcsv = [f for f in glob.glob(f"{R}/tune/*.csv") if os.path.basename(f).split("_")[0] in ("head", "static2", "rw", "rule")]
if tcsv:
    cost["tune_cpu_h"] = float(sum(pd.read_csv(f).cpu_s.sum() for f in tcsv) / 3600)   # both variants
sgr = e4[e4.method.str.startswith("sg:")]
if len(sgr):
    cost["t_pol_share"] = float((sgr.t_pol / sgr.time_s).mean())     # share of run time spent in the network
    cost["t_pol_s"] = float(sgr.t_pol.mean())
out["cost"] = cost
if os.path.exists(f"{R}/when_map.json"):
    w = json.load(open(f"{R}/when_map.json"))
    out["when"] = {k: v for k, v in w.items() if k != "rows"}
json.dump(out, open(f"{R}/main_summary.json", "w"), indent=1, default=float)
print("written results/main_summary.json")
