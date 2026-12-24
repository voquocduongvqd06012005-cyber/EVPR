"""Figures 2 and 3 of the paper, drawn from the stored runs:

python scripts/paper_figures.py     -> results/figures/fig2.pdf, fig3.pdf (and .png)

Fig. 2: vehicles removed by the initial ejection pool and by the main phase (results/e4.csv: ALNS-KC, 56 instances, run
        seeds 0-4).
Fig. 3: spread and held-out class-oracle headroom of every lever for the solver versions v2.1, v3 and v3.1
        (tune/head_*.csv, seeds 0-2; tune/holdout_*.csv, seeds 3-4).
"""
import json
import os
from decimal import ROUND_HALF_UP, Decimal
from fractions import Fraction

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch, Rectangle

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f"{CODE}/results/figures"
WIDTH = 117 / 25.4 * 72                                                  # pt, the text width of the paper
INK, INK2, AXIS = "#191919", "#555555", "#8c8c8c"
START, MAIN = "#1b64be", "#f47230"
GRID, NOTE = "#e2e2e2", "#6b6b6b"
# name, results folder, fill: one blue from light to dark, so the order also shows in black and white
VERSIONS = (("v2.1", "results_v2_1", "#84b9f3"), ("v3", "results_v3", "#2b78d4"),
            ("v3.1", "results", "#0f3a78"))
CLASSES = ("C1", "C2", "R1", "R2", "RC1", "RC2")
LEVERS = ("operator", "destroy", "temp.", "recharge", "station")
EXPERT = (18, 4, 1, 1, 0)
MINUS = "\u2212"

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans"], "font.size": 8,
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
    "pdf.fonttype": 42, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "legend.fontsize": 8})


# ---------------------------------------------------------------------------------------------------------------- data
def removed():
    """{variant: {class or "All": (removed by the initial ejection pool, removed in the main phase)}}, means per run."""
    d = pd.read_csv(f"{CODE}/results/e4.csv", usecols=["method", "class", "variant", "NV", "nv_init", "trace"])
    d = d[d.method == "kc"]
    after = d.trace.map(lambda s: round(json.loads(s)[0][2] / 1e4))      # f = 1e4 NV + TD after the initial pool
    d = d.assign(first=d.nv_init - after, main=after - d.NV)
    return {v: {c: tuple(Fraction(int(x[k].sum()), len(x)) for k in ("first", "main"))
                for c, x in [*g.groupby("class"), ("All", g)]} for v, g in d.groupby("variant")}


def action(spec):
    return tuple(int(q) for q in spec.split(":")[1].split("-"))


def headroom(folder, v):
    """{lever index: (spread on seeds 0-2, class-oracle headroom on seeds 3-4 or None)}"""
    h = pd.read_csv(f"{CODE}/{folder}/tune/head_{v}.csv")
    path = f"{CODE}/{folder}/tune/holdout_{v}.csv"
    ho = pd.read_csv(path) if os.path.exists(path) else None
    out = {}
    for i in range(5):
        if v == "FR" and i == 3:
            continue
        own = [s for s in h.spec.unique() if s.startswith("static:")
               and all(action(s)[j] == EXPERT[j] or j == i or (v == "FR" and j == 3) for j in range(5))]
        x = h[h.spec.isin(own)]
        m = x.groupby("spec").score.mean()
        gain = None
        if ho is not None:
            choice = x.groupby(["cls", "spec"]).score.mean().unstack().idxmax(axis=1)
            q, cls = ho.groupby(["spec", "inst"]).score.mean(), ho.groupby("inst").cls.first()
            gain = float(sum(q[(choice[c], k)] - q[(m.idxmax(), k)] for k, c in cls.items()) / len(cls))
        out[i] = (float(m.max() - m.min()), gain)
    return out


def two(x):
    """Two decimals, halves rounded up (3/40 = 0.075 -> 0.08)."""
    return str((Decimal(x.numerator) / Decimal(x.denominator)).quantize(Decimal("0.01"), ROUND_HALF_UP))


# ------------------------------------------------------------------------------------------------------------- drawing
def canvas(height):
    fig = plt.figure(figsize=(WIDTH / 72, height / 72))
    return fig, lambda x, y, w, h: fig.add_axes((x / WIDTH, y / height, w / WIDTH, h / height))


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}/{name}.{ext}", dpi=300)
    plt.close(fig)


def bare(ax, ticks):
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.tick_params(axis="both", length=0, pad=3)
    ax.set_xticks(ticks, [str(t).replace("-", MINUS) for t in ticks])


def fig2(data):
    H, left, gap, base, body = 138, 22, 12, 21, 93
    fig, add = canvas(H)
    w = (WIDTH - left - gap) / 2
    rows = dict(zip((*CLASSES, "All"), (0, 1, 2, 3, 4, 5, 6.4)))         # the "All" row is set apart
    for k, (v, name) in enumerate((("PR", "PR (partial recharge)"), ("FR", "FR (full recharge)"))):
        ax = add(left + k * (w + gap), base, w, body)
        ax.set_xlim(0, 5.42)
        ax.set_ylim(6.9, -0.5)
        pt = 5.42 / w                                                    # data units per point
        ax.plot([0, 5.42], [5.7, 5.7], color=INK2, lw=0.6, dashes=(2, 2), zorder=1)
        for c, y in rows.items():
            a, b = data[v][c]
            ax.add_patch(Rectangle((0, y - 0.39), float(a), 0.78, fc=START, lw=0))
            ax.add_patch(Rectangle((float(a), y - 0.39), float(b), 0.78, fc=MAIN, lw=0))
            if b:
                ax.plot([float(a)] * 2, [y - 0.4, y + 0.4], color="white", lw=0.5, solid_capstyle="butt")
            ax.text(float(a) - 3 * pt, y, two(a), ha="right", va="center_baseline", color="white")
            ax.text(float(a + b) + 3 * pt, y, "+" + two(b), ha="left", va="center_baseline")
        ax.set_yticks([*rows.values()], [*rows] if k == 0 else [""] * len(rows))
        bare(ax, (0, 1, 2, 3, 4))
        ax.set_title(name, loc="left", pad=3, fontweight="bold")
        ax.set_xlabel("Vehicles removed per run", labelpad=2, loc="left")
    fig.legend([Patch(fc=START), Patch(fc=MAIN)], ["initial ejection pool", "main phase (incl. periodic reductions)"],
               loc="upper left", bbox_to_anchor=(left / WIDTH, 1 - 2 / H), ncol=2, frameon=False, borderaxespad=0,
               borderpad=0.1, handlelength=1.1, handleheight=0.8, handletextpad=0.5, columnspacing=1.6)
    save(fig, "fig2")


def fig3(data):
    """Levers on the x-axis, PR | FR, spread above headroom; every axes is in points.
    Numbers are printed for v2.1 and v3.1, in the headroom row only from 1 point up. A bar too low to be seen gets its
    value in any case, so that it is not taken for missing data."""
    H, left, mid, bw, gap = 214, 31, 12, 7.8, 0.7
    fig, add = canvas(H)
    u = (WIDTH - left - mid - 1) / 9                                     # width of one lever: 5 in PR, 4 in FR
    rows = ((112, 75, 0, 32, (0, 10, 20, 30), "Spread (score)"), (24, 76, -4, 12.6, (0, 5, 10), "Headroom (score)"))
    for m, (base, h, lo, hi, ticks, title) in enumerate(rows):
        k = h / (hi - lo)                                                # points per score unit
        zero = -lo * k
        for c, (v, levers) in enumerate((("PR", (0, 1, 2, 3, 4)), ("FR", (0, 1, 2, 4)))):
            w = len(levers) * u
            ax = add(left + c * (5 * u + mid), base, w, h)
            ax.set_xlim(0, w)
            ax.set_ylim(0, h)
            ax.axis("off")
            for t in ticks:
                y = zero + t * k
                if c == 0:
                    ax.text(-4, y, str(t), ha="right", va="center_baseline", color=INK2)
                if m and t == 10:
                    ax.plot([0, w], [y, y], color=INK, lw=0.8, dashes=(4, 2.5), zorder=2)
                    ax.text(0, y + 3, "Gate 2 threshold (0.1 vehicle)", va="baseline")
                elif t:
                    ax.plot([0, w], [y, y], color=GRID, lw=0.5, zorder=1, clip_on=False)
            for q, i in enumerate(levers):
                for j, (_, folder, face) in enumerate(VERSIONS):
                    z = data[folder, v][i][m]
                    if z is None:
                        continue
                    x = (q + 0.5) * u + (j - 1) * (bw + gap) - bw / 2
                    ax.add_patch(Rectangle((x, zero + min(z, 0) * k), bw, abs(z) * k, fc=face, lw=0, zorder=3))
                    tiny = abs(z) < 0.05
                    if not tiny and (j == 1 or (m and abs(z) < 1)):
                        continue
                    label = "0" if z == 0 else f"{z:.{2 if tiny else 1}f}".replace("-", MINUS)
                    end = zero + z * k
                    if m and z > 8:                                      # beside the bar: no room under the threshold
                        at, how = (x - 2, end - 6.3), dict(ha="right", va="baseline")
                    elif z < 0:                                          # flush with the outer edge of the group
                        at = x + (bw if j == 2 else 0), end - 2.2
                        how = dict(ha="right" if j == 2 else "left", va="top")
                    elif j == 2 and (data["results_v3", v][i][m] or 0) > z + 0.3:           # clear of the taller v3 bar
                        at, how = (x + 0.3, end + 2.2), dict(ha="left", va="baseline")
                    else:
                        at, how = (x + bw / 2, end + 2.2), dict(ha="center", va="baseline")
                    ax.text(*at, label, zorder=2.5, bbox=dict(fc="white", lw=0, pad=0.4), **how)
                if m:
                    ax.text((q + 0.5) * u, -8, LEVERS[i], ha="center", va="baseline")
                    ax.text((q + 0.5) * u, -19, f"$a^{i + 1}$", ha="center", va="baseline", color=INK2)
            ax.plot([0, w], [zero, zero], color=AXIS, lw=0.6, zorder=4, clip_on=False)
            if m and v == "FR":
                ax.text(w, zero + 7.4 * k, "v3: no held-out run", ha="right", va="center_baseline", color=NOTE)
            if not m:
                ax.text(0, h + 4, ("PR (partial recharge)", "FR (full recharge)")[c], va="baseline", fontweight="bold")
        fig.text(7 / WIDTH, (base + h / 2) / H, title, rotation=90, ha="center", va="center")
    fig.legend([Patch(fc=face) for *_, face in VERSIONS], ["v2.1 (weakest solver)", "v3", "v3.1 (final solver)"],
               loc="upper left", bbox_to_anchor=(left / WIDTH, 1 - 2 / H), ncol=3, frameon=False, borderaxespad=0,
               borderpad=0.1, handlelength=1.1, handleheight=0.8, handletextpad=0.5, columnspacing=1.6)
    save(fig, "fig3")


if __name__ == "__main__":
    fig2(removed())
    fig3({(f, v): headroom(f, v) for _, f, _ in VERSIONS for v in ("PR", "FR")})
    print("written to", OUT)
