"""Figures of the paper (docs/07, C3) -> ../paper/figures/*.pdf. Run from code/ after analyze_tune.py and
analyze_main.py. A figure whose data do not exist yet is skipped.

F2 headroom by head (E5), F3 actions against search progress (E2), F4 counterfactual change rates against the placebo
head (E2), F5 cumulative vehicles against run time (E4), F6 headroom of a4 and gain of E-CARL against the battery
scale (E10), F7 "when" map: gain of E-CARL over the tuned static action against battery tightness and time-window
width (N4). Colours: categorical slots in fixed order, each series also told apart by line style, hatch or a direct
label, so that the figures stay readable in grayscale print.
"""
import json, os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R, F = "results", "../paper/figures"
TW = 4.6        # svmult (LNNS) text width 117 mm: figures are drawn at their printed size, so 8 pt stays 8 pt
os.makedirs(F, exist_ok=True)
S1, S2, S3, S4 = "#257de0", "#f47230", "#00b894", "#f2a600"      # categorical slots 1-4 (validated, light)
OTHER, INK, INK2, GRID = "#bdbdbd", "#191919", "#666666", "#e6e6e6"
HATCH = ("", "//", "..", "\\\\")
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
                     "legend.frameon": False, "pdf.fonttype": 42, "lines.linewidth": 1.4})
HEADS = ["$a^1$ operators", "$a^2$ destroy", "$a^3$ temperature", "$a^4$ recharging", "$a^5$ station"]
LABELS = {1: ("FULL", "MIN", "BUFFER", "SLACK"), 4: ("detour", "earliest", "latest"),
          2: ("0.3", "1", "3"), 1.5: ("5%", "10%", "20%", "30%", "U")}
made = []


def save(fig, name):
    fig.savefig(f"{F}/{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    made.append(name)


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


# ---------------------------------------------------------------- F2 headroom by head (held-out, score units)
e5 = load(f"{R}/e5_summary.json")
if e5:
    fig, axes = plt.subplots(1, 2, figsize=(TW, 2.2), sharey=True)
    for ax, v in zip(axes, ("PR", "FR")):
        res = e5.get(v, {})
        ks = [k for k in range(5) if str(k) in res]
        x = np.arange(len(ks))
        kinds = [("holdout_class_headroom", "class oracle", S1, ""), ("holdout_sched_headroom", "two-phase", S2, "//")]
        for j, (key, lab, col, h) in enumerate(kinds):
            vals = [res[str(k)].get(key, np.nan) for k in ks]
            ax.bar(x + (j - 0.5) * 0.38, vals, 0.36, color=col, hatch=h, edgecolor="white", linewidth=0.8, label=lab)
        ax.axhline(100 * 0.1, color=INK2, lw=0.8, ls="--")      # 0.1 vehicle per instance (gate-2 NV margin)
        ax.text(len(ks) - 0.5, 100 * 0.1, "0.1 vehicle", ha="right", va="bottom", color=INK2, fontsize=7)
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_xticks(x, [HEADS[k].split(" ")[0] for k in ks])
        ax.set_title(f"{v}: held-out headroom", fontsize=8, color=INK)
    axes[0].set_ylabel("score (100$\\Delta$NV + 100$\\Delta$TD/TD)")
    axes[0].legend(loc="upper left", fontsize=7)
    save(fig, "f2_headroom")

# ---------------------------------------------------------------- F3 actions against search progress
if os.path.exists(f"{R}/e4.csv"):
    e4 = pd.read_csv(f"{R}/e4.csv", usecols=["method", "variant", "T", "actions"])
    for v, pre in (("PR", "sg:pr_s"), ("FR", "sg:fr_s")):
        d = e4[(e4.variant == v) & e4.method.str.startswith(pre)]
        if d.empty:
            continue
        rows = []
        for T, acts in zip(d["T"], d.actions):
            for a in json.loads(acts):
                rows.append([a[0] / T] + a[1:6])
        A = pd.DataFrame(rows, columns=["t"] + [f"a{k}" for k in range(5)])
        A["bin"] = np.minimum((A.t * 10).astype(int), 9)
        heads = [k for k in range(5) if not (v == "FR" and k == 3)]
        fig, axes = plt.subplots(1, len(heads), figsize=(TW, 2.0), sharey=True)
        for ax, k in zip(axes, heads):
            col = A[f"a{k}"]
            top = col.value_counts().index[:3].tolist()
            share = pd.crosstab(A["bin"], col.where(col.isin(top), -1), normalize="index")
            order = top + ([-1] if -1 in share.columns else [])
            xs = (share.index.values + 0.5) / 10
            ys = [share[c].values if c in share.columns else np.zeros(len(xs)) for c in order]
            cols = [S1, S2, S3][:len(top)] + ([OTHER] if -1 in order else [])
            stk = ax.stackplot(xs, ys, colors=cols, edgecolor="white", linewidth=0.8)
            for poly, h in zip(stk, HATCH):
                poly.set_hatch(h)
            names = []
            for c in order:
                if c == -1:
                    names.append("other")
                elif k == 0:
                    names.append("RW" if c == 18 else f"pair {c}")
                else:
                    names.append({3: ("FULL", "MIN", "BUFFER", "SLACK"), 4: ("detour", "earliest", "latest"),
                                  2: ("m=0.3", "m=1", "m=3"), 1: ("5%", "10%", "20%", "30%", "U[5,30]")}[k][c])
            ax.legend(stk, names, fontsize=6, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2,
                      handlelength=1.0, columnspacing=0.6)
            ax.set_xlim(0, 1); ax.set_ylim(0, 1)
            ax.set_xlabel("search progress $t/T$")
            ax.text(0.5, -0.42, HEADS[k], transform=ax.transAxes, ha="center", fontsize=7, color=INK)
        axes[0].set_ylabel("share of segments")
        save(fig, f"f3_actions_{v}")

# ---------------------------------------------------------------- F4 counterfactual change rate per head vs placebo
if os.path.exists(f"{R}/probe.csv"):
    pb = pd.read_csv(f"{R}/probe.csv")
    fig, axes = plt.subplots(1, 2, figsize=(TW, 2.2), sharey=True)
    for ax, (v, pre) in zip(axes, (("PR", "pr_s"), ("FR", "fr_s"))):
        d = pb[pb.model.str.match(rf"^{pre}\d$")]
        if d.empty:
            continue
        rate = d.groupby(["model", "head"]).changed.mean().unstack()
        heads = [k for k in range(6) if not (v == "FR" and k == 3)]
        for i, k in enumerate(heads):
            y = 100 * rate[k].values
            ax.scatter(np.full(len(y), i) + np.linspace(-0.12, 0.12, len(y)), y, s=18,
                       color=OTHER if k == 5 else S1, edgecolor="white", linewidth=0.6, zorder=3)
        p95 = 100 * np.quantile(rate[5].values, 0.95)
        thr = max(5.0, p95)
        ax.axhline(thr, color=INK2, ls="--", lw=0.8)
        ax.text(len(heads) - 0.6, thr, f" threshold {thr:.1f}%", va="bottom", ha="right", fontsize=7, color=INK2)
        ax.set_xticks(range(len(heads)), [("placebo" if k == 5 else HEADS[k].split(" ")[0]) for k in heads])
        ax.set_title(f"{v}: action changed by a counterfactual", fontsize=8)
    axes[0].set_ylabel("% of counterfactuals (one dot per seed)")
    save(fig, "f4_counterfactual")

# ---------------------------------------------------------------- F5 cumulative vehicles against run time (E4)
ms = load(f"{R}/main_summary.json")
if os.path.exists(f"{R}/e4.csv"):
    e4t = pd.read_csv(f"{R}/e4.csv", usecols=["method", "instance", "variant", "seed", "trace"])
    tuned = {v: open(f"{R}/tune/tuned_static_{v}.txt").read().strip() for v in ("PR", "FR")
             if os.path.exists(f"{R}/tune/tuned_static_{v}.txt")}
    fig, axes = plt.subplots(1, 2, figsize=(TW, 2.3), sharey=False)
    for ax, v in zip(axes, ("PR", "FR")):
        pre = "sg:pr_s" if v == "PR" else "sg:fr_s"
        groups = [("ALNS-KC", lambda m: m == "kc", S1, "-"), ("tuned static", lambda m: m == tuned.get(v), S2, "--"),
                  ("E-CARL", lambda m: m.startswith(pre), S3, "-")]
        if v == "PR":
            groups.insert(2, ("ALNS-OptC", lambda m: m == "rwp:3-0", S4, ":"))
        d = e4t[e4t.variant == v]
        grid = np.linspace(0, 1, 41)
        for name, sel, col, ls in groups:
            x = d[d.method.map(sel)]
            if x.empty:
                continue
            # Up to the slowest run: from prereg-v3 on, the start phase of some large instances ends after the median
            # run, and the curve is drawn only where every run already has a solution.
            tmax = max(json.loads(t)[-1][1] for t in x.trace)
            times = grid * tmax * 1.0
            cnv = np.zeros(len(times))
            ninst = x.instance.nunique()
            for tr in x.trace:
                tr = np.array(json.loads(tr))
                idx = np.searchsorted(tr[:, 1], times, side="right") - 1
                f = np.where(idx >= 0, tr[np.maximum(idx, 0), 2], np.nan)
                cnv += np.floor(f / 1e4)
            cnv = cnv * ninst / len(x)
            ok = ~np.isnan(cnv)
            if not ok.any():
                continue
            ax.plot(times[ok], cnv[ok], color=col, ls=ls, label=name)
            ax.annotate(name, (times[ok][-1], cnv[ok][-1]), xytext=(3, 0), textcoords="offset points",
                        fontsize=6.5, color=INK, va="center")
        ax.set_xlabel("wall time per run (s)")
        ax.set_title(v, fontsize=8)
    axes[0].set_ylabel("cumulative vehicles (56 instances)")
    axes[0].legend(fontsize=7, loc="upper right")
    save(fig, "f5_time")

# ---------------------------------------------------------------- F6 battery tightness (E10)
if ms and "e10" in ms:
    lv = ms["e10"]["levels"]
    sc = sorted(lv, key=float)
    fig, axes = plt.subplots(1, 2, figsize=(TW, 2.1))
    hr = [lv[s].get("a4_headroom", np.nan) for s in sc]
    axes[0].plot([float(s) for s in sc], hr, color=S1, marker="o", ms=4)
    axes[0].set_xlabel("battery scale"); axes[0].set_ylabel("headroom of $a^4$ (score units)")
    axes[0].set_title("best constant $a^4$ over MIN", fontsize=8)
    for i, s in enumerate(sc):
        g = np.array(lv[s]["gain"])
        axes[1].scatter(np.full(len(g), float(s)) + np.linspace(-0.02, 0.02, len(g)), g, s=8, color=OTHER, zorder=2)
        axes[1].plot([float(s) - 0.035, float(s) + 0.035], [g.mean()] * 2, color=S2, lw=2, zorder=3)
    axes[1].axhline(0, color=INK2, lw=0.6)
    axes[1].set_xlabel("battery scale"); axes[1].set_ylabel("gain over tuned static (score units)")
    axes[1].set_title(f"E-CARL per instance (bar: mean), $\\rho$ = {ms['e10']['spearman_scale_gain']:.2f}",
                      fontsize=8)
    save(fig, "f6_battery")

# ---------------------------------------------------------------- F7 "when" map (N4)
wm = load(f"{R}/when_map.json")
if wm and wm.get("rows"):
    d = pd.DataFrame(wm["rows"])
    d = d[d.set.isin(["bench_PR", "gen_PR"])]
    if len(d):
        fig, ax = plt.subplots(figsize=(TW * 0.75, 2.6))
        big = max(float(d.gain.abs().max()), 1e-9)
        for mask, col, mk, lab in ((d.gain > 0, S1, "o", "E-CARL better"), (d.gain < 0, S2, "s", "tuned static better"),
                                   (d.gain == 0, OTHER, "o", "tie")):
            x = d[mask]
            if len(x):
                ax.scatter(x.kappa, x.tw_width, s=6 + 60 * x.gain.abs() / big, color=col, marker=mk, alpha=0.8,
                           edgecolors="white", linewidths=0.3, label=lab, zorder=2)
        ax.set_xscale("log")
        ticks = [t for t in (2, 3, 5, 10, 15, 20, 30) if d.kappa.min() * 0.9 <= t <= d.kappa.max() * 1.1]
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel(r"battery range $\beta = B / (h\,\bar d_{0i})$ (log scale)")
        ax.set_ylabel("relative time-window width")
        c = wm.get("all_PR", {}).get("corr", {})
        if c:
            ax.set_title(f"PR, {len(d)} instances; Spearman with gain: $\\beta$ {c['kappa']['rho']:+.2f}, "
                         f"width {c['tw_width']['rho']:+.2f}", fontsize=7)
        from matplotlib.lines import Line2D
        hd = [Line2D([], [], ls="", marker=m, color=c, ms=4, label=l) for c, m, l in
              ((S1, "o", "E-CARL better"), (S2, "s", "tuned static better"))]
        ax.legend(handles=hd + [Line2D([], [], ls="", marker="o", color=OTHER, ms=2, label="size $\\propto$ |gain|")],
                  fontsize=6, loc="lower center", bbox_to_anchor=(0.5, 1.12), ncol=3, handletextpad=0.2,
                  columnspacing=0.8)
        save(fig, "f7_when")

print("figures:", ", ".join(made) if made else "none (no data yet)")
