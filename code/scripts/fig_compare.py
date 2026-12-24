"""Comparison of every method with ALNS-KC on the benchmark (prereg-v3.1, E4 and exploratory E4x)
-> ../paper/figures/f10_compare_vi.png (Vietnamese, with title and notes) and f10_compare.pdf (English, for the paper).
Run from code/ after analyze_b.py and analyze_x.py; reads results/b_summary.json and results/x_summary.json only.

Left: distance difference (%, instances with the same modal fleet); right: cumulative vehicles over the 56 instances.
Negative = better than ALNS-KC. Bars are the 90 % intervals of the TOST, so a bar inside the grey band means
equivalence at the registered margins (0.5 % distance, 0.1 vehicle per instance = 5.6 vehicles in total). A filled
marker means a significant difference (Wilcoxon over instances, Holm p < 0.05).
"""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

os.makedirs("../paper/figures", exist_ok=True)
BASE, RL, BAND, INK, INK2 = "#257de0", "#f47230", "#ececec", "#191919", "#666666"
N = 56
b, x = json.load(open("results/b_summary.json")), json.load(open("results/x_summary.json"))
row = {(v, r["name"]): r for v in ("PR", "FR") for r in b[f"e4_{v}"]["rows"]}
row["PR", "E-CARL"] = next(r for r in x["e4x"] if r["method"] == "kc")       # E-CARL minus ALNS-KC

TXT = {
    "vi": dict(names={"ALNS-OptC": "ALNS-OptC", "Tuned rule": "Rule (đã tune)", "E-CARL": "E-CARL (RL, thăm dò)",
                      "Tuned static": "Static (đã tune)", "Tuned ALNS-RW": "ALNS-RW (đã tune)"},
               groups={"PR": "PR: sạc một phần", "FR": "FR: sạc đầy"},
               td="Chênh lệch quãng đường so với ALNS-KC (%)", nv="Chênh lệch tổng số xe (56 instance)",
               better="← tốt hơn", worse="kém hơn →", same="0 (trùng KC)",
               leg=["Có ý nghĩa (p Holm < 0,05)", "Không có ý nghĩa", "Vùng tương đương (±0,5%; ±5,6 xe)"],
               title="Mức lệch trung bình so với ALNS-KC đều dưới 0,5% quãng đường và dưới 1 xe",
               note="Benchmark Schneider, 56 instance, 5 seed chạy mỗi phương pháp (E-CARL: 3 seed train × 5 seed chạy). "
                    "Thanh ngang: khoảng tin cậy 90% của TOST.\nE-CARL chỉ train cho PR và nằm ngoài phần đăng ký trước. "
                    "Nguồn: b_summary.json, x_summary.json (prereg-v3.1)."),
    "en": dict(names={"ALNS-OptC": "ALNS-OptC", "Tuned rule": "Tuned rule", "E-CARL": "E-CARL (exploratory)",
                      "Tuned static": "Tuned static", "Tuned ALNS-RW": "Tuned ALNS-RW"},
               groups={"PR": "PR: partial recharging", "FR": "FR: full recharging"},
               td="Distance vs. ALNS-KC (%)", nv="Total vehicles vs. ALNS-KC", better="← better", worse="worse →",
               same="0 (= KC)", leg=["Significant (Holm p < 0.05)", "Not significant",
                                           "Equivalence margin (±0.5%; ±5.6 vehicles)"], title=None, note=None),
}


def num(v, d, lang):
    s = f"{v:+.{d}f}" if round(v, d) else "0"
    s = s.replace("-", "\u2212")
    return s.replace(".", ",") if lang == "vi" else s


def draw(lang, path):
    t = TXT[lang]
    plt.rcParams.update({"font.family": "sans-serif" if lang == "vi" else "serif", "font.size": 8.5,
                         "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"], "pdf.fonttype": 42})
    ys, y = [], 0.0                                              # rows of a variant sorted by distance difference
    heads = []
    for v in ("PR", "FR"):
        heads.append((y, t["groups"][v]))
        for (_, name), r in sorted(((k, r) for k, r in row.items() if k[0] == v), key=lambda q: q[1]["dTD"]):
            y += 1
            ys.append((y, name, r))
        y += 1.25
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.5), sharey=True, gridspec_kw=dict(width_ratios=(1.25, 1), wspace=0.08))
    spec = [("dTD", "tost_td_ci", 1, "p_td_holm", 2, 0.5, (-0.72, 1.0), (-0.5, 0, 0.5), t["td"]),
            ("dCNV", "tost_nv_ci", N, "p_nv_holm", 1, 0.1 * N, (-7.2, 9.4), (-5, 0, 5), t["nv"])]
    for ax, (key, ci, k, pk, d, m, xlim, ticks, lab) in zip(axes, spec):
        ax.axvspan(-m, m, color=BAND, lw=0, zorder=0)
        ax.axvline(0, color=INK2, lw=0.9, zorder=1)
        for yy, name, r in ys:
            c = RL if name == "E-CARL" else BASE
            lo, hi = (k * q for q in r[ci])
            ax.plot([lo, hi], [yy, yy], color=c, lw=2, solid_capstyle="round", zorder=2)
            ax.plot(r[key], yy, "s" if name == "E-CARL" else "o", ms=6.5, mec=c, mew=1.6, zorder=3,
                    mfc=c if r[pk] < 0.05 else "white")
            same = key == "dTD" and abs(lo) < 1e-6 and abs(hi) < 1e-6
            ax.text(xlim[1], yy, t["same"] if same else num(r[key], d, lang), ha="right", va="center_baseline", color=INK)
        ax.set_xlim(*xlim)
        ax.set_xticks(ticks, [num(q, 1 if m < 1 else 0, lang) for q in ticks])
        ax.set_ylim(ys[-1][0] + 0.7, -0.55)
        ax.set_xlabel(lab, color=INK, x=(0 - xlim[0]) / (xlim[1] - xlim[0]))
        for s, xx, ha in ((t["better"], -m, "left"), (t["worse"], m, "right")):
            ax.text(xx, -0.62, s, ha=ha, va="bottom", color=INK2, fontsize=7.5)
        ax.tick_params(length=0, colors=INK2)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#bdbdbd")
    axes[0].set_yticks([q[0] for q in ys], [t["names"][q[1]] for q in ys], color=INK)
    for yy, s in heads:
        axes[0].text(-0.02, yy, s, transform=axes[0].get_yaxis_transform(), ha="right", va="center", color=INK,
                     fontweight="bold")
    h = [Line2D([], [], marker="o", ls="", ms=6.5, mew=1.6, mec=INK2, mfc=f) for f in (INK2, "white")]
    fig.legend(h + [Patch(color=BAND)], t["leg"], loc="upper center", bbox_to_anchor=(0.5, -0.015), ncol=3,
               frameon=False, fontsize=8, handletextpad=0.5, columnspacing=1.6)
    if t["title"]:
        fig.text(-0.09, 0.97, t["title"], ha="left", va="bottom", fontsize=11, fontweight="bold", color=INK)
    if t["note"]:
        fig.text(-0.09, -0.115, t["note"], ha="left", va="top", fontsize=7.2, color=INK2, linespacing=1.4)
    fig.savefig(path, bbox_inches="tight", dpi=300, facecolor="white")
    plt.close(fig)
    print("wrote", path)


draw("vi", "../paper/figures/f10_compare_vi.png")
draw("en", "../paper/figures/f10_compare.pdf")
