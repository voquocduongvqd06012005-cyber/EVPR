"""Our results against the BKS and against published methods (layout of Table 2 / Fig. 2 of the SG-ALNS paper).

python scripts/compare_bks.py --runs results/e1.csv:kc="ALNS-KC (ours)" [results/e1_long.csv:kc="ALNS-KC, 25k iterations (ours)"]
                              [results/e4.csv:sg:pr_s0=E-CARL ...]  (labels must be distinct and contain no "=")
                              [--variants FR PR] [--name lit]

Outputs results/<name>.md (report), results/<name>.json, results/<name>_instances.csv (one row per instance and
method), ../paper/generated/tab_<name>_{FR,PR}.tex and ../paper/figures/f8_<name>.pdf.

Conventions (as in the sources): hierarchical objective, vehicles first, then distance. Published values are the best
solution each paper reports per instance, so the like-for-like comparison is our best of the seeds; the mean over seeds
(± sd of the per-seed totals) is reported as well, as in the SG-ALNS paper. Gap = TD gap to the BKS over the instances
(best) or runs (mean) that reach the BKS fleet. A tie is a distance within 0.01 (sources print two decimals).
W/T/L: our best against a published method, lexicographic (NV, TD); p = two-sided sign test on W vs L, Holm over the
methods of one variant. Run times are not compared: the sources use other machines and much larger budgets.
"""
import argparse, json, os, re, sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from literature import load as load_lit, LABEL, YEAR
from stats import holm

TOL = 0.01
CLASSES = ["C1", "C2", "R1", "R2", "RC1", "RC2"]


def cls(inst):
    m = re.match(r"^(rc|c|r)(\d)", inst)
    return (m.group(1) + m.group(2)).upper()


def lex(a, b):
    """+1 if solution a=(NV, TD) is better than b, -1 if worse, 0 if tied."""
    if a[0] != b[0]:
        return 1 if a[0] < b[0] else -1
    if abs(a[1] - b[1]) <= TOL:
        return 0
    return 1 if a[1] < b[1] else -1


def summarize(sol, bks, runs=None):
    """sol: {inst: (NV, TD)} (one solution per instance). runs: DataFrame of all runs (for the mean rows)."""
    insts = list(bks.index)
    nv = np.array([sol[i][0] for i in insts]); td = np.array([sol[i][1] for i in insts])
    bnv, btd = bks.NV.values, bks.TD.values
    at = nv == bnv
    row = dict(n=len(insts), CNV=int(nv.sum()), dCNV=int(nv.sum() - bnv.sum()), CTD=float(td.sum()),
               n_fleet=int(at.sum()), n_fewer=int((nv < bnv).sum()),
               n_bks=int(sum(lex(sol[i], (bks.NV[i], bks.TD[i])) >= 0 for i in insts)),
               gap=float(np.mean((td[at] - btd[at]) / btd[at] * 100)) if at.any() else float("nan"))
    if runs is not None:
        per_seed = runs.groupby("seed").agg(NV=("NV", "sum"), TD=("TD", "sum"))
        r = runs.join(bks[["NV", "TD"]].rename(columns={"NV": "bNV", "TD": "bTD"}), on="instance")
        f = r[r.NV == r.bNV]
        row.update(CNV_mean=float(per_seed.NV.mean()), CNV_sd=float(per_seed.NV.std(ddof=1)),
                   CTD_mean=float(per_seed.TD.mean()), CTD_sd=float(per_seed.TD.std(ddof=1)),
                   n_fleet_runs=int(len(f)), n_runs=int(len(r)),
                   gap_runs=float(((f.TD - f.bTD) / f.bTD * 100).mean()) if len(f) else float("nan"),
                   time_s=float(runs.time_s.mean()), seeds=int(runs.seed.nunique()))
    return row


def best_of(runs):
    return {i: min(((int(r.NV), float(r.TD)) for r in g.itertuples()), key=lambda s: (s[0], s[1]))
            for i, g in runs.groupby("instance")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help='file:method=label, e.g. results/e1.csv:kc="ALNS-KC"')
    ap.add_argument("--variants", nargs="+", default=["FR", "PR"])
    ap.add_argument("--name", default="lit")
    a = ap.parse_args()
    lit = load_lit()
    ours = []
    for spec in a.runs:
        path, rest = spec.split(":", 1)
        meth, label = rest.rsplit("=", 1) if "=" in rest else (rest, rest)
        ours.append((path, meth, label))
    out, md, inst_rows = {}, [], []
    for v in a.variants:
        bks = pd.read_csv(f"../data/bks_{v.lower()}.csv").set_index("instance")
        bsol = {i: (int(bks.NV[i]), float(bks.TD[i])) for i in bks.index}
        rows, lits = [], sorted([m for (vv, m) in lit if vv == v], key=lambda m: (YEAR[m], m))
        rows.append(dict(method="BKS", kind="bks", **summarize(bsol, bks)))
        for m in lits:
            rows.append(dict(method=LABEL[m], key=m, kind="lit", **summarize(lit[(v, m)], bks)))
            for i in bks.index:
                inst_rows.append(dict(variant=v, method=m, instance=i, NV=lit[(v, m)][i][0], TD=lit[(v, m)][i][1]))
        wtl = {}
        for path, meth, label in ours:
            df = pd.read_csv(path)
            runs = df[(df.method == meth) & (df.variant == v)]
            if runs.empty:
                continue
            missing = set(bks.index) - set(runs.instance)
            if missing:
                print(f"{v} {meth}: {len(missing)} instances missing, skipped")
                continue
            best = best_of(runs)
            rows.append(dict(method=label, key=label, kind="ours", **summarize(best, bks, runs)))
            for i in bks.index:
                inst_rows.append(dict(variant=v, method=label, instance=i, NV=best[i][0], TD=best[i][1],
                                      NV_mean=runs[runs.instance == i].NV.mean(),
                                      TD_mean=runs[runs.instance == i].TD.mean()))
            res = []
            for ref, sol in [("BKS", bsol)] + [(m, lit[(v, m)]) for m in lits]:
                c = [lex(best[i], sol[i]) for i in bks.index]
                W, T, L = c.count(1), c.count(0), c.count(-1)
                p = binomtest(W, W + L).pvalue if W + L else 1.0
                res.append(dict(ref=ref, W=W, T=T, L=L, p=float(p)))
            ph = holm([r["p"] for r in res[1:]]) if len(res) > 1 else []
            for r, q in zip(res[1:], ph):
                r["p_holm"] = float(q)
            wtl[label] = res
        # per class: CNV / CTD
        per_cls = {}
        for r in rows:
            if r["kind"] == "bks":
                sol = bsol
            elif r["kind"] == "lit":
                sol = lit[(v, r["key"])]
            else:
                sol = {x["instance"]: (x["NV"], x["TD"]) for x in inst_rows
                       if x["variant"] == v and x["method"] == r["key"]}
            per_cls[r["method"]] = {c: (int(sum(sol[i][0] for i in bks.index if cls(i) == c)),
                                        float(sum(sol[i][1] for i in bks.index if cls(i) == c))) for c in CLASSES}
        out[v] = dict(rows=rows, wtl=wtl, per_class=per_cls)
        md += report_md(v, rows, wtl, per_cls)
        write_tex(v, rows, wtl, a.name)
    os.makedirs("results", exist_ok=True)
    json.dump(out, open(f"results/{a.name}.json", "w"), indent=1)
    pd.DataFrame(inst_rows).to_csv(f"results/{a.name}_instances.csv", index=False)
    open(f"results/{a.name}.md", "w", encoding="utf-8").write("\n".join(md) + "\n")
    figure(out, a.name)
    print("\n".join(md))
    print(f"-> results/{a.name}.md, .json, _instances.csv; ../paper/generated/tab_{a.name}_*.tex; "
          f"../paper/figures/f8_{a.name}.pdf")


def f2(x, d=2):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:,.{d}f}"


def report_md(v, rows, wtl, per_cls):
    L = [f"## {v}: comparison with the BKS and published methods (56 instances)", "",
         "| Method | Solutions | CNV | ΔCNV | CTD | #NV=BKS | #NV<BKS | #≤BKS | Gap % | Time s |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        src = {"bks": "best known", "lit": "best reported"}.get(r["kind"], f"best of {r.get('seeds', '')} seeds")
        L.append(f"| {r['method']} | {src} | {r['CNV']} | {r['dCNV']:+d} | {f2(r['CTD'])} | {r['n_fleet']} | "
                 f"{r['n_fewer']} | {r['n_bks']} | {f2(r['gap'], 3)} | – |")
        if r["kind"] == "ours":
            L.append(f"| {r['method']} | mean ± sd over seeds | {r['CNV_mean']:.1f} ± {r['CNV_sd']:.1f} | "
                     f"{r['CNV_mean'] - rows[0]['CNV']:+.1f} | {f2(r['CTD_mean'])} ± {f2(r['CTD_sd'])} | "
                     f"{r['n_fleet_runs']}/{r['n_runs']} runs | | | {f2(r['gap_runs'], 3)} | {r['time_s']:.1f} |")
    L += ["", "Gap = mean TD gap to the BKS over the instances (best) or runs (mean) with the BKS fleet. "
          "#≤BKS = instances where the solution matches or beats the BKS (NV first, then TD within 0.01).", ""]
    for lab, res in wtl.items():
        L += [f"**W/T/L of {lab} (best of seeds) against each reference** (lexicographic NV, TD; sign test)", "",
              "| Reference | W | T | L | p | p (Holm) |", "|---|---|---|---|---|---|"]
        for r in res:
            name = r["ref"] if r["ref"] == "BKS" else LABEL[r["ref"]]
            L.append(f"| {name} | {r['W']} | {r['T']} | {r['L']} | {r['p']:.3g} | "
                     f"{f2(r.get('p_holm'), 3) if 'p_holm' in r else '–'} |")
        L.append("")
    L += [f"**{v}: CNV / CTD per instance class**", "", "| Method | " + " | ".join(CLASSES) + " |",
          "|---|" + "---|" * len(CLASSES)]
    for m, d in per_cls.items():
        L.append(f"| {m} | " + " | ".join(f"{d[c][0]} / {d[c][1]:,.1f}" for c in CLASSES) + " |")
    return L + [""]


def tex_label(s):
    return s.replace("&", r"\&").replace("ć", r"\'c").replace("Ç", r"\c{C}")


def write_tex(v, rows, wtl, name):
    os.makedirs("../paper/generated", exist_ok=True)
    first = next(iter(wtl.values()), None)
    w = {r["ref"]: r for r in first} if first else {}
    lines = [r"\begin{tabular}{lrrrrrl}", r"\hline",
             r"Method & CNV & $\Delta$CNV & CTD & \#BKS & Gap\,\% & W/T/L \\", r"\hline"]
    for r in rows:
        k = r.get("key", "BKS")
        wl = f"{w[k]['W']}/{w[k]['T']}/{w[k]['L']}" if k in w and r["kind"] != "ours" else "–"
        lab = tex_label(r["method"]) + (r" (best)" if r["kind"] == "ours" else "")
        lines.append(f"{lab} & {r['CNV']} & {r['dCNV']:+d} & {r['CTD']:,.2f} & {r['n_bks']} & "
                     f"{'–' if np.isnan(r['gap']) else f'{r['gap']:.2f}'} & {wl} \\\\")
        if r["kind"] == "ours":
            lines.append(f"{tex_label(r['method'])} (mean $\\pm$ sd) & {r['CNV_mean']:.1f}$\\pm${r['CNV_sd']:.1f} & "
                         f"{r['CNV_mean'] - rows[0]['CNV']:+.1f} & {r['CTD_mean']:,.0f}$\\pm${r['CTD_sd']:.0f} & – & "
                         f"{r['gap_runs']:.2f} & – \\\\")
    lines += [r"\hline", r"\end{tabular}"]
    open(f"../paper/generated/tab_{name}_{v}.tex", "w", encoding="utf-8").write("\n".join(lines) + "\n")


def figure(out, name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    S1, OTHER, INK, INK2, GRID = "#257de0", "#bdbdbd", "#191919", "#666666", "#e6e6e6"
    WIN, TIE, LOSS = "#257de0", "#d9d9d9", "#f47230"
    plt.rcParams.update({"font.family": "serif", "font.size": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
                         "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42})
    vs = list(out)
    fig, ax = plt.subplots(len(vs), 3, figsize=(4.6, 2.9 * len(vs)), squeeze=False)
    for k, v in enumerate(vs):
        rows = [r for r in out[v]["rows"] if r["kind"] != "bks"]
        names = [r["method"].replace(" (", "\n(") for r in rows]
        col = [S1 if r["kind"] == "ours" else OTHER for r in rows]
        y = np.arange(len(rows))
        for j, (key, lab) in enumerate([("dCNV", "CNV − BKS (vehicles)"), ("gap", "Gap to BKS at BKS fleet (%)")]):
            vals = [r[key] for r in rows]
            ax[k, j].barh(y, vals, color=col, height=0.6, edgecolor="white", linewidth=1)
            for yy, x in zip(y, vals):
                ax[k, j].text(x, yy, f" {x:+d}" if key == "dCNV" else f" {x:.2f}", va="center", fontsize=7,
                              color=INK)
            ax[k, j].set_yticks(y, names if j == 0 else [""] * len(y))
            ax[k, j].invert_yaxis()
            ax[k, j].axvline(0, color=INK2, lw=0.8)
            ax[k, j].set_xlabel(lab)
            ax[k, j].margins(x=0.25)
        first = next(iter(out[v]["wtl"].items()), None)
        a3 = ax[k, 2]
        if first:
            lab, res = first
            res = [r for r in res if r["ref"] != "BKS"]
            yy = np.arange(len(res))
            Wv = np.array([r["W"] for r in res]); Tv = np.array([r["T"] for r in res]); Lv = np.array([r["L"] for r in res])
            a3.barh(yy, Wv, color=WIN, height=0.6, label="win", edgecolor="white", linewidth=1)
            a3.barh(yy, Tv, left=Wv, color=TIE, height=0.6, label="tie", edgecolor="white", linewidth=1)
            a3.barh(yy, Lv, left=Wv + Tv, color=LOSS, height=0.6, label="loss", hatch="//", edgecolor="white",
                    linewidth=1)
            for i, r in enumerate(res):
                a3.text(56.5, i, f"{r['W']}/{r['T']}/{r['L']}", va="center", fontsize=7, color=INK)
            a3.set_yticks(yy, [LABEL[r["ref"]].replace(" (", "\n(") for r in res])
            a3.invert_yaxis()
            a3.set_xlim(0, 70)
            a3.set_xlabel(f"{lab} (best) vs. published: instances")
            a3.legend(loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=3, fontsize=7)
        ax[k, 0].set_title(f"{v}", loc="left", fontsize=9, color=INK)
    fig.tight_layout()
    os.makedirs("../paper/figures", exist_ok=True)
    fig.savefig(f"../paper/figures/f8_{name}.pdf", bbox_inches="tight")
    fig.savefig(f"results/f8_{name}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
