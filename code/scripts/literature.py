"""Per-instance results of published methods on the Schneider et al. (2014) benchmark, read from data/bks_sources.md.

python scripts/literature.py     -> data/literature.csv  (method, variant, instance, NV, TD, table)

Every value is copied from the tables in bks_sources.md (which were themselves read from the sources); nothing is
estimated. Published values are best-of-runs (each paper reports its best solution per instance), so they are compared
with our best-of-seeds, never with our mean. Methods:
  FR: SSG  Schneider, Stenger & Goeke (2014) VNS/TS      (T-DRL column, cross-checked with T-SD)
      GS   Goeke & Schneider (2015) ALNS                  (T-DRL)
      HPH  Hiermann et al. (2016) ALNS/branch-and-price   (T-DRL)
      KC   Keskin & Catay (2016) ALNS                     (T-KC22)
      EC   Erdelic & Caric (2022) ALNS                    (T-ER-FR)
  PR: KC   Keskin & Catay (2016) ALNS, q free             (T-KC24; rc102 TD 1155.50 is a typo for 1555.50, caveat 2)
      EC   Erdelic & Caric (2022) ALNS                    (T-ER-PR)
Yu et al. (2023) report PR distances without vehicle counts and are left out (no NV, so no lexicographic comparison).
"""
import csv, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "data")
LABEL = {"SSG": "Schneider et al. (2014)", "GS": "Goeke & Schneider (2015)", "HPH": "Hiermann et al. (2016)",
         "KC": "Keskin & Çatay (2016)", "EC": "Erdelić & Carić (2022)"}
YEAR = {"SSG": 2014, "GS": 2015, "HPH": 2016, "KC": 2016, "EC": 2022}


def tables(path):
    out, cur = {}, None
    for line in open(path, encoding="utf-8"):
        m = re.match(r"^### (T-[A-Z0-9-]+)\.", line)
        if m:
            cur = m.group(1)
            out[cur] = []
            continue
        if line.startswith("#"):
            cur = None
        if cur and line.startswith("|") and not line.startswith("|---"):
            out[cur].append([c.strip() for c in line.strip().strip("|").split("|")])
    return {k: (v[0], v[1:]) for k, v in out.items() if v}


def num(s):
    try:
        return float(s)
    except ValueError:
        return None


def rows():
    T = tables(os.path.join(DATA, "bks_sources.md"))
    res = []

    def add(meth, var, inst, nv, td, tab):
        nv, td = num(nv), num(td)
        if nv is not None and td is not None:
            res.append(dict(method=meth, variant=var, instance=inst, NV=int(nv), TD=td, table=tab))

    h, R = T["T-DRL"]
    for r in R:
        for meth in ("SSG", "GS", "HPH"):
            v = r[h.index(meth)]
            if "/" in v:
                add(meth, "FR", r[0], *v.split("/"), "T-DRL")
    h, R = T["T-KC22"]
    for r in R:
        add("KC", "FR", r[0], r[h.index("KC NV")], r[h.index("KC TD")], "T-KC22")
    h, R = T["T-ER-FR"]
    for r in R:
        add("EC", "FR", r[0], r[h.index("ALNS Kbest")], r[h.index("ALNS dbest")], "T-ER-FR")
    h, R = T["T-KC24"]
    for r in R:
        td = r[h.index("PR q-free TD")]
        if r[0] == "rc102_21" and td == "1155.50":
            td = "1555.50"                                   # caveat 2 in bks_sources.md
        add("KC", "PR", r[0], r[h.index("PR q-free NV")], td, "T-KC24")
    h, R = T["T-ER-PR"]
    for r in R:
        add("EC", "PR", r[0], r[h.index("ALNS Kbest")], r[h.index("ALNS dbest")], "T-ER-PR")
    return res


def load():
    """{(variant, method): {instance: (NV, TD)}} from data/literature.csv (built on first use)."""
    p = os.path.join(DATA, "literature.csv")
    if not os.path.exists(p):
        main()
    out = {}
    for r in csv.DictReader(open(p, encoding="utf-8")):
        out.setdefault((r["variant"], r["method"]), {})[r["instance"]] = (int(r["NV"]), float(r["TD"]))
    return out


def main():
    res = rows()
    p = os.path.join(DATA, "literature.csv")
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["method", "variant", "instance", "NV", "TD", "table"])
        w.writeheader()
        w.writerows(res)
    cnt = {}
    for r in res:
        k = (r["variant"], r["method"])
        c = cnt.setdefault(k, [0, 0, 0.0])
        c[0] += 1; c[1] += r["NV"]; c[2] += r["TD"]
    for k, (n, nv, td) in sorted(cnt.items()):
        print(f"{k[0]} {k[1]:4s} {n:2d} instances  CNV {nv:4d}  CTD {td:10.2f}")
    print("->", os.path.normpath(p))


if __name__ == "__main__":
    sys.exit(main())
