"""Fig. 1 of the paper: evaluation protocol (Gate 1, A/A test, per-lever headroom, Gate 2, outcomes)
-> ../paper/figures/f1_protocol.pdf and .png. Run from code/. Drawn at its printed size (svmult text width 117 mm, so
8 pt stays 8 pt when included at \\textwidth); all coordinates are in inches. Stops if a text does not fit its box.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

os.makedirs("../paper/figures", exist_ok=True)
W, H, FS, LEAD = 4.6, 1.42, 8, 0.142
INK, GREY, LINE, BLUE, TINT = "#191919", "#666666", "#8a8a8a", "#1757ac", "#e3eefb"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": FS, "mathtext.fontset": "custom", "mathtext.rm": "Arial",
                     "mathtext.it": "Arial:italic", "pdf.fonttype": 42})
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes((0, 0, 1, 1))
ax.set(xlim=(0, W), ylim=(0, H))
ax.axis("off")
texts = []


def box(x0, x1, y0, y1, title, lines, edge=INK, face="white", lw=0.8, color=INK):
    r = 0.04
    ax.add_patch(FancyBboxPatch((x0 + r, y0 + r), x1 - x0 - 2 * r, y1 - y0 - 2 * r, zorder=3, ec=edge, fc=face, lw=lw,
                                boxstyle=f"round,pad={r},rounding_size={r}"))
    y = (y0 + y1) / 2 + LEAD * len(lines) / 2
    for i, s in enumerate([title] + lines):
        t = ax.text((x0 + x1) / 2, y - i * LEAD, s, ha="center", va="center", color=color, zorder=4,
                    fontweight="bold" if i == 0 else "normal")
        texts.append((t, x0, x1))


def arrow(p, q, color=INK, lw=0.9, z=2):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>,head_length=3.2,head_width=1.7", mutation_scale=1, lw=lw,
                                 color=color, shrinkA=0, shrinkB=0, zorder=z, joinstyle="miter", capstyle="butt"))


T0, T1, B0, B1 = 0.84, 1.41, 0.01, 0.43                         # rows: steps (top), outcomes (bottom)
gap = 0.19
cols, x = [], 0.01
for w in (1.13, 0.62, 1.03, 1.23):
    cols.append((x, x + w))
    x += w + gap
steps = [("Gate 1", ["best-known fleet", "on ≥ 2/3, gap ≤ 2 %"], TINT),
         ("A/A test", ["margins", r"$\delta_{\mathrm{NV}}$, $\delta_{\mathrm{TD}}$"], "white"),
         ("Headroom", ["per lever (Alg. 1),", "held-out seeds"], "white"),
         ("Gate 2", [r"$a^4$ in PR: $\geq\delta_{\mathrm{NV}}$, or", r"$\geq\delta_{\mathrm{TD}}$ at equal fleet"], TINT)]
for (x0, x1), (t, ls, f) in zip(cols, steps):
    box(x0, x1, T0, T1, t, ls, face=f)
for a, b in zip(cols, cols[1:]):
    arrow((a[1], (T0 + T1) / 2), (b[0], (T0 + T1) / 2))

ctl, res = (0.01, 1.80), (W - 1.80, W - 0.01)
box(*res, B0, B1, "Outcome B (this study)", ["headroom, tuned baselines"], edge=BLUE, lw=1.5)
box(*ctl, B0, B1, "Controller", ["train and evaluate"], edge=LINE)
xg, yc, xc = sum(cols[3]) / 2, 0.64, sum(ctl) / 2
ax.plot([xg, xc, xc], [yc, yc, B1 + 0.03], color=LINE, lw=0.9, solid_joinstyle="miter", zorder=1)
arrow((xc, yc), (xc, B1), color=LINE)
arrow((xg, T0), (xg, B1), color=BLUE, lw=1.6)
ym = (B0 + B1) / 2                                              # dashed shaft and solid head drawn separately
ax.plot([res[0], ctl[1] + 0.06], [ym, ym], color=INK, lw=0.9, ls=(0, (3, 2)), zorder=2)
arrow((ctl[1] + 0.05, ym), (ctl[1], ym))
ax.text(xg + 0.07, yc, "fail", color=BLUE, va="center", fontweight="bold")
ax.text((xg + xc) / 2, yc + 0.03, "pass", color=GREY, va="bottom", ha="center")
xm = (res[0] + ctl[1]) / 2
ax.text(xm, ym + 0.03, "exploratory", va="bottom", ha="center", color=INK)
ax.text(xm, ym - 0.04, "(Sect. 5.5)", va="top", ha="center", color=INK)

fig.canvas.draw()
for t, x0, x1 in texts:
    e = t.get_window_extent().transformed(ax.transData.inverted())
    print(f"{ascii(t.get_text()):50s} margin {min(e.x0 - x0, x1 - e.x1):.3f} in")
    assert min(e.x0 - x0, x1 - e.x1) > 0.03, t.get_text()
for ext in ("pdf", "png"):
    fig.savefig(f"../paper/figures/f1_protocol.{ext}", dpi=600)
    print("wrote", ext)
