"""H1 (review 10, 3.2; docs/08 8.12): headroom of the classical ALNS levers a1-a5 against the strength of the base
solver. Data: the E5 runs on the 24 generated tuning instances of three solvers: prereg-v2.1 (no ejection pool, no
local search; results_prereg_v2_1/), prereg-v3 (ejection pool, squeeze, local search on every candidate;
results_prereg_v3/) and prereg-v3.1 (results/). Score of a run = 100 dNV + 100 dTD / TD against ALNS-KC on the same
instance and seed (positive = better), as in tune.py; one vehicle = 100 score points. Per lever, variant and solver:
  holdout  gate-2 headroom, measured as gate 2 (primary): the class oracle or the two-phase schedule chosen on seeds
           0-2 by analyze_tune.py, scored on the held-out seeds 3-4 against the best constant chosen on seeds 0-2;
           per instance, mean over the two seeds (mean over instances = the gate-2 headroom of e5_summary.json);
  cv       class-oracle headroom cross-validated over the `head` seeds 0-2 (secondary, available for every round):
           best constant and best value per instance class chosen on two seeds, scored on the third, rotating;
  spread   range of the mean `head` score over the lever's constant values (how much the setting matters at all).
Test: Wilcoxon signed-rank over the 24 instances, prereg-v2.1 against prereg-v3.1 and prereg-v3 against prereg-v3.1,
two-sided, for each measure; Holm over the levers of a variant, separately for each comparison and measure.
Also, from the E1 runs of ALNS-KC on the benchmark (56 instances x 5 seeds, T = 5000), how much of the fleet the start
phase fixes: greedy fleet, fleet after the start and route-removal phase (first trace point), final fleet, and the share
of runs whose main phase lowers the fleet.
Writes results/h1_summary.json, ../paper/generated/tab_h1.tex, ../paper/generated/h1_numbers.tex (macros) and
../paper/figures/f9_h1.pdf.
"""
import json, os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, t as student
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROUNDS = (("v2.1", "results_prereg_v2_1"), ("v3", "results_prereg_v3"), ("v3.1", "results"))
TAGS = [t for t, _ in ROUNDS]
COMPARE = (("v2.1", "v3.1"), ("v3", "v3.1"))
MEASURES = ("holdout", "cv")
EXPERT = (18, 4, 1, 1, 0)
HEADS = ("a1 operators", "a2 destroy scale", "a3 temperature", "a4 recharging", "a5 station rule")
NV_MARGIN = 0.1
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
    """ALNS-KC on the benchmark (E1): fleet of the greedy start, after the start phase, at the end."""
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

# ---------------------------------------------------------------- table (body rows; the paper sets the header)
# Lever | per round: spread, held-out headroom | Holm p, v2.1 vs v3.1 (held-out)
lines = ["% AUTO-GENERATED by scripts/analyze_h1.py"]
sg = lambda v, d=1: f"$0.{'0' * d}$" if round(v, d) == 0 else f"${v:+.{d}f}$"   # signed, real minus sign
f1 = sg
for V in ("PR", "FR"):
    if V not in out:
        continue
    if len(lines) > 1:
        lines.append("\\midrule")
    for j, (k, r) in enumerate(out[V].items()):
        cells = [V if j == 0 else "", f"$a^{int(k) + 1}$"]
        for tag in TAGS:
            q = r.get(tag)
            cells += ([f"{q['spread']:.1f}", f1(q["holdout"]["mean"]) if "holdout" in q else "--"] if q else ["--", "--"])
        c = r.get("holdout:v2.1_vs_v3.1")
        cells.append(f"{c['p_holm']:.2f}" if c else "--")
        lines.append(" & ".join(cells) + "\\\\")
os.makedirs("../paper/generated", exist_ok=True)
open("../paper/generated/tab_h1.tex", "w").write("\n".join(lines) + "\n")

# ---------------------------------------------------------------- macros (names: letters only)
RN = {"v2.1": "Basic", "v3": "Mid", "v3.1": "Final"}
LN = ("Op", "Ds", "Temp", "Chg", "Stn")
mac = {}
for V in ("PR", "FR"):
    for k, r in out.get(V, {}).items():
        L = LN[int(k)]
        for tag in TAGS:
            q, R = r.get(tag), RN[tag]
            ho = (q or {}).get("holdout")
            mac[f"sp{L}{R}{V}"] = f"{q['spread']:.1f}" if q else "--"
            mac[f"ho{L}{R}{V}"] = f1(ho["mean"]) if ho else "--"
            mac[f"hoNv{L}{R}{V}"] = sg(ho["nv"], 3) if ho else "--"
            mac[f"hoCi{L}{R}{V}"] = f"[{sg(ho['lo'])}, {sg(ho['hi'])}]" if ho else "--"
    ps = [r["holdout:v2.1_vs_v3.1"]["p_holm"] for r in out.get(V, {}).values() if "holdout:v2.1_vs_v3.1" in r]
    mac[f"hOneP{V}"] = f"{min(ps):.2f}" if ps else "--"
    for tag in TAGS:
        b = out.get("best_lever", {}).get(V, {}).get(tag)
        mac[f"hoMax{RN[tag]}{V}"] = sg(b["headroom"], 2) if b else "--"
        mac[f"hoMaxLever{RN[tag]}{V}"] = f"$a^{HEADS.index(b['lever']) + 1}$" if b else "--"
for tag in TAGS:
    nvs = [r[tag]["holdout"]["nv"] for V in ("PR", "FR") for r in out.get(V, {}).values()
           if tag in r and "holdout" in r[tag]]
    mac[f"hoNvMax{RN[tag]}"] = f"{max(nvs):.3f}" if nvs else "--"
    for V, f in out["fleet_phase"].get(tag, {}).items():
        mac[f"flGreedy{RN[tag]}{V}"], mac[f"flStart{RN[tag]}{V}"] = f"{f['greedy']:.2f}", f"{f['start']:.2f}"
        mac[f"flFinal{RN[tag]}{V}"], mac[f"flCut{RN[tag]}{V}"] = f"{f['final']:.2f}", f"{f['cut']:.0f}"
# E5r of the final solver (H2): reduction timing, class oracle over early / late / no periodic calls (seeds 3-4)
if os.path.exists("results/tune/redsched_PR.json"):
    rs = json.load(open("results/tune/redsched_PR.json"))
    t = pd.read_csv("results/tune/redsched_PR.csv")
    nn = t[t.spec == "kcr:none"]
    mac.update(rsNv=sg(rs["dnv"], 3), rsTd=sg(rs["dtd"], 2), rsRuns=str(rs["runs"]),
               rsNoneWorse=str(int((nn.nvg < 0).sum())), rsNoneRuns=str(len(nn)))
open("../paper/generated/h1_numbers.tex", "w").write(
    "% AUTO-GENERATED by scripts/analyze_h1.py\n" + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()))

# ---------------------------------------------------------------- figure F9: held-out headroom by lever and solver
TW = 4.6
LABEL = {"v2.1": "Basic (no EP, no LS)", "v3": "+EP, LS", "v3.1": "Final"}
S1, S2, S3 = "#257de0", "#f47230", "#00b894"         # categorical slots 1-3 of make_figures.py, fixed order
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
                     "legend.frameon": False, "pdf.fonttype": 42})
fig, axes = plt.subplots(1, 2, figsize=(TW, 2.2), sharey=True, gridspec_kw=dict(width_ratios=[5, 4]))
for ax, V in zip(axes, ("PR", "FR")):
    res = out.get(V, {})
    ks = list(res)
    x = np.arange(len(ks))
    for j, (tag, col, hatch) in enumerate(zip(TAGS, (S1, S2, S3), ("", "//", ".."))):
        get = lambda k, f: res[k][tag]["holdout"][f] if tag in res[k] and "holdout" in res[k][tag] else np.nan
        m, lo, hi = ([get(k, f) for k in ks] for f in ("mean", "lo", "hi"))
        xx = x + (j - 1) * 0.27
        ax.bar(xx, m, 0.25, color=col, hatch=hatch, edgecolor="white", linewidth=0.8, label=LABEL[tag])
        ax.errorbar(xx, m, yerr=[np.subtract(m, lo), np.subtract(hi, m)], fmt="none", ecolor=INK, elinewidth=0.6,
                    capsize=1.5)
        for xi, mi in zip(xx, m):                         # a round without held-out runs is marked, not left blank
            if np.isnan(mi):
                ax.text(xi, 0.4, "n/a", rotation=90, ha="center", va="bottom", color=INK2, fontsize=5.5)
    ax.axhline(100 * NV_MARGIN, color=INK2, lw=0.8, ls="--")
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xticks(x, [f"$a^{int(k) + 1}$" for k in ks])
    ax.set_title(V, fontsize=8, color=INK)
axes[1].text(1.01, 100 * NV_MARGIN, "0.1 vehicle", transform=axes[1].get_yaxis_transform(), ha="left", va="center",
             color=INK2, fontsize=7)
axes[0].set_ylabel("Held-out headroom (score)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=3, fontsize=7, handlelength=1.4)
os.makedirs("../paper/figures", exist_ok=True)
fig.savefig("../paper/figures/f9_h1.pdf", bbox_inches="tight")
print("wrote results/h1_summary.json, ../paper/generated/tab_h1.tex, ../paper/figures/f9_h1.pdf")
