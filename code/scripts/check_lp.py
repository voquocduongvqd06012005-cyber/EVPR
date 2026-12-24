"""LP-based check of the stored solutions, independent of the solver: it reads the instance files itself and imports
nothing from ecarl/ (the solver has its own checker, ecarl.instance.check_solution, applied to every run).

python scripts/check_lp.py [file ...]     # CSV files in results/; default: Gate 1 (e1, e1_long) and the benchmark
                                          # comparison (e4, e4x), 3,864 solutions

For every route, a linear program over the recharged amounts and the arrival times tests the battery, the time windows
and the recharging times; under full recharging (FR), every station visit must fill the battery. The script also checks
the load, that every customer is served exactly once, and the stored number of vehicles and distance. As a control, it
damages 300 routes on purpose (stations removed, order reversed), nearly all of which must be rejected.
"""
import json, math, os, random, re, sys, time
import multiprocessing as mp
from collections import Counter
import numpy as np
import pandas as pd
from scipy.optimize import linprog

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(os.path.dirname(CODE), "data", "schneider")
EPS = 1e-6


def load(name):
    """Nodes [type, x, y, demand, ready, due, service] in the order depot (0), customers (1..n), stations; n; parameters
    Q (battery), C (load), r (consumption), g (inverse recharging rate), v (speed)."""
    rows, par = [], {}
    for line in open(os.path.join(DATA, name + ".txt"), encoding="utf-8"):
        p = line.split()
        if len(p) >= 8 and p[1] in "dfc":
            rows.append((p[1], *map(float, p[2:8])))
        m = re.search(r"/([\d.]+)/", line)
        if m:
            par[p[0]] = float(m.group(1))
    of = lambda t: [r for r in rows if r[0] == t]
    return of("d")[:1] + of("c") + of("f"), len(of("c")), par


def dist(a, b):
    return math.hypot(a[1] - b[1], a[2] - b[2])


def route_error(nodes, n, par, route, full):
    """"" if the route is feasible, otherwise the reason."""
    if any(not 0 < v < len(nodes) for v in route):
        return "node index"
    if sum(nodes[v][3] for v in route if v <= n) > par["C"] + EPS:
        return "capacity"
    path = [0, *route, 0]
    m = len(path)
    stations = {i: j for j, i in enumerate(i for i in range(1, m - 1) if path[i] > n)}      # position -> LP column
    k = len(stations)
    d = [dist(nodes[a], nodes[b]) for a, b in zip(path, path[1:])]
    A, b, A_eq, b_eq, used = [], [], [], [], 0.0
    for i in range(1, m):                                     # variables: k recharged amounts, m arrival times
        used += par["r"] * d[i - 1]
        before = [j for s, j in stations.items() if s < i]
        row = np.zeros(k + m)
        row[before] = -1
        A.append(row)                                         # charge on arrival >= 0
        b.append(par["Q"] - used)
        if i in stations:                                     # charge after the stop <= Q, = Q under FR
            row = np.zeros(k + m)
            row[before] = 1
            row[stations[i]] = 1
            (A_eq if full else A).append(row)
            (b_eq if full else b).append(used)
        row = np.zeros(k + m)                                 # t_i >= t_{i-1} + service + recharging + travel
        row[k + i - 1], row[k + i] = 1, -1
        if i - 1 in stations:
            row[stations[i - 1]] = par["g"]
        A.append(row)
        b.append(-(nodes[path[i - 1]][6] + d[i - 1] / par["v"]))
    bounds = [(0, par["Q"])] * k + [(nodes[v][4], nodes[v][5]) for v in path]
    res = linprog(np.zeros(k + m), A_ub=np.array(A), b_ub=np.array(b) + EPS, A_eq=np.array(A_eq) if A_eq else None,
                  b_eq=np.array(b_eq) if b_eq else None, bounds=bounds, method="highs")
    return "" if res.status == 0 else "time or battery"


def job(args):
    name, full, routes = args
    inst = load(name)
    return [((name, full, r), route_error(*inst, r, full)) for r in routes]


def main(files):
    t0 = time.time()
    cols = ["method", "instance", "variant", "seed", "NV", "TD", "routes"]
    runs = pd.concat([pd.read_csv(f"{CODE}/results/{f}.csv", usecols=cols).assign(file=f) for f in files])
    runs["routes"] = runs.routes.map(json.loads)
    inst = {i: load(i) for i in runs.instance.unique()}
    distinct = {}                                             # identical routes are checked once
    for r in runs.itertuples():
        distinct.setdefault((r.instance, r.variant == "FR"), set()).update(map(tuple, r.routes))
    jobs = [(*key, c[i:i + 60]) for key, s in distinct.items() for c in [sorted(s)] for i in range(0, len(c), 60)]
    print(len(runs), "solutions,", sum(map(len, runs.routes)), "routes,", sum(map(len, distinct.values())), "distinct",
          flush=True)
    with mp.get_context("spawn").Pool(min(8, os.cpu_count())) as pool:
        error = dict(x for part in pool.imap_unordered(job, jobs) for x in part)

    bad, worst = [], 0.0
    for r in runs.itertuples():
        nodes, n, _ = inst[r.instance]
        why = [e for x in r.routes if (e := error[r.instance, r.variant == "FR", tuple(x)])]
        if Counter(v for x in r.routes for v in x if v <= n) != Counter(range(1, n + 1)):
            why.append("customers")
        if len(r.routes) != r.NV:
            why.append("vehicles")
        td = sum(dist(nodes[a], nodes[b]) for x in r.routes for a, b in zip([0, *x], [*x, 0]))
        worst = max(worst, abs(td - r.TD))
        if abs(td - r.TD) > 1e-4:
            why.append("distance")
        if why:
            bad.append((r.file, r.method, r.instance, r.variant, r.seed, why))
    print("solutions per file:", runs.groupby(["file", "variant"]).size().to_dict())
    print("infeasible or inconsistent:", len(bad), bad[:5], "| largest distance error:", f"{worst:.1e}")

    keys = sorted(k for k in error if any(v > inst[k[0]][1] for v in k[2]))                 # routes with a station
    random.Random(1).shuffle(keys)
    rejected = Counter()
    for name, full, route in keys[:300]:
        n = inst[name][1]
        rejected["stations removed"] += bool(route_error(*inst[name], [v for v in route if v <= n], full))
        rejected["order reversed"] += bool(route_error(*inst[name], route[::-1], full))
    print(f"damaged routes rejected, of {len(keys[:300])}:", dict(rejected), f"| {time.time() - t0:.0f} s")
    return len(bad)


if __name__ == "__main__":
    sys.exit(1 if main(sys.argv[1:] or ["e1", "e1_long", "e4", "e4x"]) else 0)
