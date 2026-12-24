"""Write every number of the paper from the result files (docs/07, C2). Run from code/ after the analysis scripts:

    python scripts/analyze_e1.py; python scripts/analyze_tune.py; python scripts/analyze_main.py
    python scripts/write_numbers.py

Writes ../paper/generated/results_numbers.tex (macros) and ../paper/generated/tab_*.tex (table bodies). A value whose
source does not exist yet is written as \\TBDv{...}, so the script can run at any stage of the pipeline.
"""
import json, os, re, subprocess, sys
import numpy as np
import pandas as pd

R, G = "results", "../paper/generated"
os.makedirs(G, exist_ok=True)
VARS = ("PR", "FR")
CLASSES = ["C1", "C2", "R1", "R2", "RC1", "RC2"]
Q_LABEL = ("5\\%", "10\\%", "20\\%", "30\\%", "U[5,30]\\%")
T_LABEL = ("0.3", "1", "3")
POL_LABEL = ("\\textsc{Full}", "\\textsc{Min}", "\\textsc{Buffer}", "\\textsc{Slack}")
RULE_LABEL = ("detour", "earliest", "latest")
D_LABEL = ("random", "worst", "Shaw", "string", "route", "wait")
R_LABEL = ("greedy", "regret-3", "noisy")
TBD = lambda s: f"\\TBDv{{{s}}}"


def load_json(path):
    return json.load(open(path)) if os.path.exists(path) else None


def num(x, d=1):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    return f"{x:,.{d}f}".replace(",", "{,}")


def sgn(x, d=1):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    s = f"{x:+.{d}f}"
    return f"$0.{'0' * d}$" if float(s) == 0 else f"${s}$"


def pval(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "--"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def a1_label(v):
    if v == 18:
        return "RW"
    d, r = divmod(v, 3)
    return f"{D_LABEL[d]}/{R_LABEL[r]}"


def static_label(spec):
    a = [int(x) for x in spec.split(":")[1].split("-")]
    return f"$(${a1_label(a[0])}, {Q_LABEL[a[1]]}, $m={T_LABEL[a[2]]}$, {POL_LABEL[a[3]]}, {RULE_LABEL[a[4]]}$)$"


def rw_label(spec):
    K, rho, qhi, m = spec.split(":")[1].split("-")
    return f"$({K},\\,{rho},\\,{round(100 * float(qhi))}\\%,\\,{float(m):g})$"


M = {}


def put(name, value, comment=""):
    M[name] = (value, comment)


# ------------------------------------------------------------------------------------------------ E0
log = "logs/test_core.log"
if os.path.exists(log):
    t = open(log, encoding="utf-8").read()
    m1 = re.search(r"\[1\] SLACK vs LP: (\d+)/(\d+) agree", t)
    m3 = re.search(r"FULL/MIN/BUFFER (\d+)/(\d+).*SLACK (\d+)/(\d+)", t)
    m4 = re.search(r"\[4\] checker: (\d+) runs", t)
    put("eLpTests", num(int(m1.group(2)), 0), "random insertions on which SLACK and the LP agree")
    mf = re.search(r"agree \((\d+) LP-feasible\)", t)
    put("eLpFeasible", num(int(mf.group(1)), 0) if mf else TBD("E0"), "of them feasible for the LP")
    put("eCheckedRuns", m4.group(1), "E0 runs re-checked by the independent checker")
    put("eFilterN", num(int(m3.group(2)), 0), "FULL/MIN/BUFFER-feasible insertions tested against the O(1) filter")
    put("eFilterSlackMiss", f"{m3.group(3)} of {m3.group(4)}", "SLACK-feasible insertions rejected by the filter")
else:
    for k in ("eLpTests", "eLpFeasible", "eCheckedRuns", "eFilterN", "eFilterSlackMiss"):
        put(k, TBD("E0"))

# ------------------------------------------------------------------------------------------------ E1
bks = {v: pd.read_csv(f"../data/bks_{v.lower()}.csv").set_index("instance") for v in VARS}
put("eBksCnvFR", str(int(bks["FR"].NV.sum())), "BKS cumulative vehicles")
put("eBksCnvPR", str(int(bks["PR"].NV.sum())))
gates = load_json(f"{R}/gates.json")
if gates:
    for v in VARS:
        g = gates[v]
        put(f"eCnv{v}", num(g["cnv"]))
        put(f"eAtBks{v}", str(g["instances_at_bks_fleet"]), "instances whose mean NV reaches the BKS fleet (of 56)")
        put(f"eGap{v}", num(g["td_gap_at_bks_fleet"], 2), "TD gap (%) over the runs that reach the BKS fleet")
        put(f"eTime{v}", num(g["time_mean"]), "mean wall time per run (s), 8 workers")
        put(f"gOne{v}", "met" if g["pass_"] else "not met")
        if "long" in g:
            put(f"eCnvLong{v}", num(g["long"]["cnv"]))
            put(f"eAtBksLong{v}", str(g["long"]["instances_at_bks_fleet"]))
            put(f"eGapLong{v}", num(g["long"]["td_gap_at_bks_fleet"], 2))
        a = g.get("aa")
        if a:
            put(f"aaDcnv{v}", sgn(a["dCNV"]), "A/A difference in CNV")
            put(f"aaDcnvCi{v}", f"$[{a['dCNV_lo']:.1f},\\,{a['dCNV_hi']:.1f}]$")
            put(f"aaPnv{v}", pval(a["p_nv"]))
            put(f"aaPtd{v}", pval(a["p_td"]))
            put(f"aaWtl{v}", f"{a['W']}/{a['T']}/{a['L']}")
            put(f"aaTost{v}", "equivalent" if (a["tost_nv"] and a["tost_td"]) else "not equivalent")
    put("aaHalfTD", num(gates["aa_td_halfwidth"], 3), "largest half-width (%) of the A/A 90% CI of the TD difference")
    put("tostTD", f"{gates['td_margin']:g}", "TD equivalence margin (%), fixed after the A/A test, before training")
    put("gapBaseFR", "\\eGapFR")
else:
    for k in ("eCnvFR", "eCnvPR", "aaHalfTD"):
        put(k, TBD("E1"))
    put("tostTD", "1")

# per-class table of E1 (only once E1 is complete: gates.json is written by analyze_e1.py after run_e1.sh)
if os.path.exists(f"{R}/e1.csv") and os.path.exists(f"{R}/gates.json"):
    e1 = pd.read_csv(f"{R}/e1.csv")
    lg = pd.read_csv(f"{R}/e1_long.csv") if os.path.exists(f"{R}/e1_long.csv") else None
    lines = []
    for v in ("FR", "PR"):
        b = bks[v]
        for j, c in enumerate(CLASSES + ["All"]):
            cells = []
            for d in (e1, lg):
                if d is None:
                    cells += ["--"] * 3
                    continue
                x = d[d.variant == v].copy()
                if c != "All":
                    x = x[x["class"] == c]
                inst = x.groupby("instance").NV.mean()
                at = x[x.NV == x.instance.map(b.NV)]
                gap = (100 * (at.TD - at.instance.map(b.TD)) / at.instance.map(b.TD)).mean()
                cells += [num(inst.sum()), str(int((inst <= inst.index.map(b.NV) + 1e-9).sum())), num(gap, 2)]
            bi = b[b.index.isin(x.instance.unique())] if c != "All" else b
            n = len(e1[(e1.variant == v) & ((e1["class"] == c) if c != "All" else True)].instance.unique())
            lab = (v if j == 0 else "") + " & " + c
            if c == "All":
                lines.append("\\cmidrule(lr){2-10}")
            lines.append(f"{lab} & {n} & {int(bi.NV.sum())} & " + " & ".join(cells) + "\\\\")
        if v == "FR":
            lines.append("\\midrule")
    open(f"{G}/tab_e1.tex", "w").write("% AUTO-GENERATED by scripts/write_numbers.py\n" + "\n".join(lines) + "\n")
else:
    lines = []
    for v in ("FR", "PR"):
        for j, c in enumerate(CLASSES + ["All"]):
            if c == "All":
                lines.append("\\cmidrule(lr){2-10}")
            lines.append((v if j == 0 else "") + f" & {c} & " + " & ".join(["\\TBDv{E1}"] * 8) + "\\\\")
        if v == "FR":
            lines.append("\\midrule")
    open(f"{G}/tab_e1.tex", "w").write("% AUTO-GENERATED by scripts/write_numbers.py (E1 not complete yet)\n"
                                       + "\n".join(lines) + "\n")

# ------------------------------------------------------------------------------------------------ tuned baselines
for v in VARS:
    f1, f2 = f"{R}/tune/tuned_static_{v}.txt", f"{R}/tune/tuned_rw_{v}.txt"
    put(f"tunedStatic{v}", static_label(open(f1).read().strip()) if os.path.exists(f1) else TBD(f"E5: tuned static {v}"))
    put(f"tunedRw{v}", rw_label(open(f2).read().strip()) if os.path.exists(f2) else TBD(f"E5: tuned RW {v}"))
f3 = f"{R}/tune/tuned_rule_PR.txt"
if os.path.exists(f3):
    th = open(f3).read().strip().split(":")[2].split("-")
    put("tunedRulePR", f"$\\theta_1 = {th[0]}$, $\\theta_2 = {th[1]}$", "tuned thresholds of E-CARL-Rule (N2)")
else:
    put("tunedRulePR", TBD("N2: tuned rule thresholds"))

# ------------------------------------------------------------------------------------------------ E5 headroom, gate 2
e5 = load_json(f"{R}/e5_summary.json")
HEADS5 = ["$a^1$ operators", "$a^2$ destroy scale", "$a^3$ temperature", "$a^4$ recharging", "$a^5$ station rule"]
if e5:
    pr = e5.get("PR", {})
    hr = lambda k, key: pr.get(str(k), {}).get(key)
    put("hClassOp", sgn(hr(0, "holdout_class_headroom"), 2), "held-out class-oracle headroom of a1 (score units)")
    put("hClassChg", sgn(hr(3, "holdout_class_headroom"), 2), "held-out class-oracle headroom of a4 (score units)")
    best_sched = max(((k, hr(k, "holdout_sched_headroom")) for k in range(5) if hr(k, "holdout_sched_headroom") is not None),
                     key=lambda x: x[1], default=(None, None))
    put("hTwoPhase", sgn(best_sched[1], 2) + (f" (head $a^{best_sched[0] + 1}$)" if best_sched[0] is not None else ""),
        "best held-out two-phase headroom (score units)")
    sc4 = (pr.get("3") or {}).get("scores", {})
    if sc4:
        others = max(v for k, v in sc4.items() if k != "3")
        put("hRouteChg", sgn(sc4.get("3", np.nan) - others, 2), "SLACK (OptC) minus best other constant a4 (score units)")
    g2 = e5.get("gate2", {})
    if g2:
        hn, ht = g2.get("a4_holdout_headroom_nv"), g2.get("a4_holdout_headroom_td")
        put("gTwo", ("passed" if g2["outcome"] == "A" else "not passed")
            + (f" (held-out headroom of $a^4$: {hn:+.2f} vehicles per instance and {ht:+.2f}\\% distance, against "
               f"margins of {g2['nv_margin']:.1f} vehicle and {g2['td_margin']:.1f}\\%)" if hn is not None else ""), "")
        put("gTwoOutcome", g2["outcome"])
    rows = []
    for k in range(5):
        cells = []
        for v in VARS:
            r = e5.get(v, {}).get(str(k))
            if r is None:
                cells += ["--"] * 3
            else:
                cells += [f"{a1_label(r['best_const']) if k == 0 else r['best_const']} ({r['best_score']:+.2f})",
                          sgn(r.get("holdout_class_headroom"), 2), sgn(r.get("holdout_sched_headroom"), 2)]
        rows.append(HEADS5[k] + " & " + " & ".join(cells) + "\\\\")
    open(f"{G}/tab_headroom.tex", "w").write("% AUTO-GENERATED by scripts/write_numbers.py\n" + "\n".join(rows) + "\n")
else:
    for k in ("hClassOp", "hClassChg", "hTwoPhase", "hRouteChg", "gTwo"):
        put(k, TBD("E5"))
    open(f"{G}/tab_headroom.tex", "w").write("% AUTO-GENERATED by scripts/write_numbers.py (no E5 data yet)\n" + "\n".join(
        HEADS5[k] + " & " + " & ".join(["\\TBDv{E5}"] * 3 + (["--"] * 3 if k == 3 else ["\\TBDv{E5}"] * 3)) + "\\\\"
        for k in range(5)) + "\n")
rj = f"{R}/tune/rejections_PR.csv"
if os.path.exists(rj):
    d = pd.read_csv(rj).groupby("policy")[["feasible_exact", "rejected"]].sum()
    for p in d.index:
        put(f"rejFeas{p.capitalize()}", num(100 * d.loc[p, "rejected"] / d.loc[p, "feasible_exact"], 1),
            f"% of SLACK-feasible insertions rejected by {p}")
else:
    put("rejFeasMin", TBD("E5: \\% rejected"))

# ------------------------------------------------------------------------------------------------ E2-E4, E6-E10
ms = load_json(f"{R}/main_summary.json") or {}
pb = ms.get("probe", {})
if pb:
    n = sum(pb[v]["n"] for v in VARS if v in pb)
    put("pNpol", str(n))
    put("pCollapsedOp", str(sum(pb[v]["collapsed"]["0"] for v in VARS)))
    put("pCollapsedChg", str(pb["PR"]["collapsed"]["3"]) + f" of {pb['PR']['n']}")
    put("pCollapsedRule", str(sum(pb[v]["collapsed"]["4"] for v in VARS)))
    put("pCfChgPR", num(100 * np.mean(pb["PR"]["rate"]["3"]), 1))
    put("pCfOpPR", num(100 * np.mean(pb["PR"]["rate"]["0"]), 1))
    put("pCfPlacebo", num(100 * pb["PR"]["placebo95"], 1))
    put("pTvChgPR", num(np.mean(pb["PR"]["tv"]["3"]), 3))
    # robustness of the classification to thresholds of 1 % and 10 %
    changed = 0
    for v in VARS:
        thr = pb[v]["threshold"]
        for k in range(5):
            if v == "FR" and k == 3:
                continue
            for x in pb[v]["rate"][str(k)]:
                base = x < thr
                changed += sum((x < max(t, pb[v]["placebo95"])) != base for t in (0.01, 0.10))
    put("pRobust", str(changed))
    om = pb.get("other_models", {})
    if "pr_s0_noplacebo" in om:
        put("pPlaceboCheck", TBD("see training logs"))
for v in VARS:
    e4 = ms.get(f"e4_{v}")
    if not e4:
        continue
    rows = {r["name"]: r for r in e4["rows"]}
    put(f"cnvSge{v}", num(e4["sg"]["CNV"]))
    put(f"gapSge{v}", num(e4["sg"]["gap"], 2))
    if "ALNS-KC" in rows:
        put(f"cnvKc{v}", num(rows["ALNS-KC"]["CNV"]))
        put(f"gapKc{v}", num(rows["ALNS-KC"]["gap"], 2))
    if "Tuned static" in rows:
        r = rows["Tuned static"]
        put(f"cnvStatic{v}", num(r["CNV"]))
        put(f"dcnvStatic{v}", f"{sgn(r['dCNV'])} $[{r['dCNV_lo']:.1f},\\,{r['dCNV_hi']:.1f}]$")
        put(f"pStatic{v}", pval(r["p_nv_holm"]))
    if "ALNS-OptC" in rows:
        put(f"cnvOpt{v}", num(rows["ALNS-OptC"]["CNV"]))
    if "E-CARL-Rule" in rows:
        r = rows["E-CARL-Rule"]
        put(f"cnvRule{v}", num(r["CNV"]), "CNV of E-CARL-Rule (N2)")
        put(f"dcnvRule{v}", f"{sgn(r['dCNV'])} ($p={pval(r['p_nv_holm'])}$)", "E-CARL minus E-CARL-Rule")
    if "E-CARL-Tree" in rows:
        r = rows["E-CARL-Tree"]
        put(f"cnvTree{v}", num(r["CNV"]), "CNV of the distilled trees (N3), mean over policy seeds")
        put(f"dcnvTree{v}", f"{sgn(r['dCNV'])} ($p={pval(r['p_nv_holm'])}$)", "E-CARL minus its trees")
    sh = [x for x in ms.get(f"shuffle_{v}", []) if x["head"] == (3 if v == "PR" else 4)]
    if sh:
        put(f"dcnvShuf{v}", sgn(float(np.mean([x["dCNV"] for x in sh]))), "mean over seeds of CNV(SG) - CNV(shuffled)")
        cnv_seed = [s["CNV"] for s in e4["seeds"]]
        put(f"cnvShuf{v}", num(float(np.mean([cnv_seed[x["seed"]] - x["dCNV"] for x in sh]))),
            "CNV of the policy with the charging head shuffled, mean over seeds")
    e6 = ms.get(f"e6_{v}")
    if e6:
        r = {x["name"]: x for x in e6["rows"]}.get("Tuned static")
        if r:
            put(f"dcnvEqTime{v}", f"{sgn(r['dCNV'])} ($p={pval(r['p_nv_holm'])}$)")
if "e10" in ms:
    put("rhoBattery", f"{ms['e10']['spearman_scale_gain']:.2f}")
    put("pBattery", pval(ms["e10"]["p"]))

# ------------------------------------------------------------------------------------------------ N3, N4, N5
trees = {m: t for m, t in ms.get("trees", {}).items() if re.match(r"pr_s\d$", m)}
tree_tex = f"{G}/tree_a4.tex"
if "pr_s0" in trees:
    open(tree_tex, "w").write("% AUTO-GENERATED by scripts/write_numbers.py: tree of a4 distilled from PR seed 0\n"
                              "\\begin{verbatim}\n" + trees["pr_s0"]["text_a4"] + "\\end{verbatim}\n")
else:
    open(tree_tex, "w").write("% AUTO-GENERATED by scripts/write_numbers.py\n\\TBDv{N3: tree of $a^4$ (PR, seed 0)}\n")
if trees:
    put("treeAgree", num(100 * float(np.mean([t["agree"]["3"] for t in trees.values()])), 0),
        "agreement (%) of the depth-3 tree of a4 with the PR policy on held-out runs, mean over seeds")
    put("treeAgreeMaj", num(100 * float(np.mean([t["majority"]["3"] for t in trees.values()])), 0),
        "share (%) of the most frequent a4 action (agreement of a constant)")
wm = ms.get("when", {}).get("all_PR")
if wm:
    for f, mac in (("kappa", "rhoKappa"), ("tw_width", "rhoTW"), ("st_dist", "rhoStDist"), ("chg_time", "rhoChg")):
        c = wm["corr"][f]
        put(mac, f"{c['rho']:+.2f} ($p_{{\\text{{Holm}}}}={pval(c['p_holm'])}$)", f"Spearman of {f} with the gain, PR")
cost = ms.get("cost", {})
if "train_cpu_h" in cost:
    put("cpuTrain", num(cost["train_cpu_h"], 0), "CPU-hours of one training run (measured, learner + environment "
        "processes; upper bound n_envs + 1 processes x wall time if cpu.json is missing)")
    put("wallTrain", num(cost["train_wall_h"], 1), "wall-clock hours of one training run")
if "tune_cpu_h" in cost:
    put("cpuTune", num(cost["tune_cpu_h"], 0), "CPU-hours of tuning the baselines (head, static2, rw, rule; both variants)")
if "t_pol_share" in cost:
    put("tPolShare", num(100 * cost["t_pol_share"], 0), "share (%) of E-CARL run time spent in the network")

# ------------------------------------------------------------------------------------------------ training, commits
logs = [f for f in os.listdir("logs") if f.startswith("train_") and f.endswith(".log")] if os.path.isdir("logs") else []
mins = []
for f in logs:
    t = open(os.path.join("logs", f), encoding="utf-8", errors="ignore").read()
    s = re.findall(r"\|\s*(\d+)s\s*$", t, re.M)
    if s and re.match(r"train_(pr|fr)_s\d\.log", f):
        mins.append(int(s[-1]) / 60)
put("tTrainMin", num(float(np.mean(mins)), 0) if mins else TBD("min/run"), "mean minutes per main training run")
put("tSeeds", "5", "training seeds (fixed beforehand)")


def tag_info(tag):
    try:
        h = subprocess.run(["git", "rev-list", "-n", "1", "--abbrev-commit", tag], capture_output=True, text=True).stdout.strip()
        d = subprocess.run(["git", "log", "-1", "--format=%cs", tag], capture_output=True, text=True).stdout.strip()
        return f"\\texttt{{{h}}}, {d}" if h else None
    except OSError:
        return None


put("commitPreregOne", tag_info("prereg-v1") or TBD("commit hash, date"))
# prereg-v3 (docs/08 8.11): the solver was strengthened after a complete prereg-v2.1 round; prereg-v3.1 (8.12,
# review 10) changed it again before training, so gate 2 is recorded a third time
put("commitPrereg", tag_info("prereg-v3.1") or tag_info("prereg-v3") or tag_info("prereg-v2") or TBD("commit hash, date"))
put("commitGateTwo", tag_info("gate2-v3.1") or TBD("commit hash, date"))

# ------------------------------------------------------------------------------------------------ write
TBD_DEFAULTS = ["pNpol", "pCollapsedOp", "pCollapsedChg", "pCollapsedRule", "pCfChgPR", "pCfOpPR", "pCfPlacebo",
                "pTvChgPR", "pRobust", "pPlaceboCheck", "cnvSgePR", "cnvStaticPR", "cnvKcPR", "cnvSgeFR",
                "cnvStaticFR", "gapSgePR", "gapKcPR", "dcnvShufPR", "cnvShufPR", "cnvOptPR", "dcnvStaticPR", "pStaticPR",
                "dcnvEqTimePR", "rhoBattery", "pBattery", "gTwoOutcome", "rejFeasMin"]
for k in TBD_DEFAULTS:
    if k not in M:
        put(k, TBD(k))
# every macro the paper uses as \name{} and that no .tex file defines gets a placeholder, so that the paper compiles
# at any stage of the pipeline
import glob as _glob
P = os.path.join(G, "..")
tex = {f: open(f, encoding="utf-8").read() for f in _glob.glob(os.path.join(P, "sections", "*.tex"))
       + [os.path.join(P, "main.tex"), os.path.join(P, "preamble.tex")] if os.path.exists(f)}
defined = set(re.findall(r"\\(?:new|renew|provide)command\*?\{?\\([A-Za-z]+)", "\n".join(tex.values())))
used = set(re.findall(r"\\([A-Za-z]+)\{\}", "\n".join(t for f, t in tex.items() if "sections" in f)))
for k in sorted(used - defined - set(M)):
    put(k, TBD(k))
with open(f"{G}/results_numbers.tex", "w", encoding="utf-8") as f:
    f.write("% AUTO-GENERATED by code/scripts/write_numbers.py from code/results -- do not edit by hand\n")
    for k, (v, c) in M.items():
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}" + (f"  % {c}" if c else "") + "\n")
n_tbd = sum("\\TBDv" in v for v, _ in M.values())
print(f"wrote {len(M)} macros ({n_tbd} still TBD) to {G}/results_numbers.tex")
