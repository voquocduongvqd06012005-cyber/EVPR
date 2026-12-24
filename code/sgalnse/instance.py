"""E-VRPTW instances: Schneider et al. (2014) reader, Schneider-like generator, independent solution checker.

Node layout: 0 = depot, 1..n = customers, n+1..n+F = recharging stations (the station at the depot included).
Travel time = distance (v = 1), energy = h * distance, recharging time = g * amount (linear charging).
"""
import os
import re
import numpy as np


class Instance:
    def __init__(self, name, xy, demand, ready, due, service, n, cap, B, g, h=1.0, knn=10, labels=None):
        self.name = name
        self.xy = np.asarray(xy, float)
        self.n = int(n)
        self.N = len(self.xy)
        self.F = self.N - 1 - self.n
        self.dem = np.asarray(demand, float)
        self.e = np.asarray(ready, float)
        self.l = np.asarray(due, float)
        self.s = np.asarray(service, float)
        self.cap, self.B, self.g, self.h = float(cap), float(B), float(g), float(h)
        self.labels = labels or [str(i) for i in range(self.N)]
        self.d = np.sqrt(((self.xy[:, None, :] - self.xy[None, :, :]) ** 2).sum(-1))
        self.dmax = float(self.d.max())
        n = self.n
        dc = self.d[1:n + 1, 1:n + 1]
        order = np.argsort(dc, axis=1)
        self.adj = np.ascontiguousarray(
            np.array([[j + 1 for j in row if j != i] for i, row in enumerate(order)], dtype=np.int32))
        self.isst = np.zeros(self.N, np.bool_)
        self.isst[n + 1:] = True
        # best station (minimum detour) for every arc (i, j)
        st = np.arange(n + 1, self.N)
        det = self.d[:, st][:, None, :] + self.d[st, :].T[None, :, :] - self.d[:, :, None]
        # a station co-located with an end of the arc does not split its energy: exclude it
        same = (self.d[:, st] < 1e-9)[:, None, :] | (self.d[st, :].T < 1e-9)[None, :, :]
        det = np.where(same, np.inf, det)
        self.arcst = np.ascontiguousarray(st[np.argsort(det, -1)[:, :, :3]].astype(np.int32))
        # distance from every node to its nearest charge point (station or depot), itself excluded for customers
        cpts = np.r_[0, st]
        dcp = self.d[:, cpts].copy()
        self.ncp = np.where(self.isst | (np.arange(self.N) == 0), 0.0, dcp.min(1))
        # k-NN graph for the policy over all nodes (customers and stations), depot linked to its k nearest
        k = min(knn, self.N - 2)
        dd = self.d.copy()
        np.fill_diagonal(dd, np.inf)
        nn = np.argsort(dd, axis=1)[:, :k]
        src = np.repeat(np.arange(self.N), k)
        self.knn_edges = np.stack([src, nn.reshape(-1)]).astype(np.int64)
        self.max_cnt = int((np.cumsum(np.sort(self.dem[1:n + 1])) <= self.cap).sum())
        self.L = self.max_cnt + 12                       # route array width: customers + stations
        self.ins = (self.d, self.dem, self.e, self.l, self.s, self.cap, self.adj, self.dmax,
                    self.n, self.B, self.g, self.h, self.isst, self.arcst, self.ncp)


def read_schneider(path, knn=10):
    txt = open(path, encoding="utf-8").read()
    par = {m.group(1): float(m.group(2)) for m in re.finditer(r"^(\w) .*?/([\d.]+)/", txt, re.M)}
    rows = [ln.split() for ln in txt.splitlines()[1:] if len(ln.split()) == 8]
    dep = [r for r in rows if r[1] == "d"]
    cus = [r for r in rows if r[1] == "c"]
    sta = [r for r in rows if r[1] == "f"]
    allr = dep + cus + sta
    a = np.array([[float(x) for x in r[2:]] for r in allr])
    name = os.path.splitext(os.path.basename(path))[0]
    assert par.get("v", 1.0) == 1.0
    return Instance(name, a[:, 0:2], a[:, 2], a[:, 3], a[:, 4], a[:, 5], len(cus), par["C"], par["Q"], par["g"],
                    par["r"], knn, [r[0] for r in allr])


# ------------------------------------------------------------------------------------------------ generator
# Ratios measured on the 56 Schneider instances (n = 100, 21 stations):
#   B / max_i dist(customer i, nearest charge point): type 1: 3.3-4.9, type 2: 6.6-15
#   g * B / horizon: R1, RC1: 0.13; C1: 0.22; R2, RC2: 0.03; C2: 0.08
def _clustered(n, k, rng):
    centres = rng.uniform(10, 90, (k, 2))
    sig = rng.uniform(4, 10, k)
    idx = rng.integers(0, k, n)
    return np.clip(centres[idx] + rng.normal(0, 1, (n, 2)) * sig[idx, None], 0, 100)


def _singleton_ok(inst, c):
    """Can customer c be served alone (depot - c - depot, with at most one station before and one after)?"""
    from . import core as C
    seqs = [[c]]
    st = list(range(inst.n + 1, inst.N))
    s1 = inst.arcst[0, c, 0]
    s2 = inst.arcst[c, 0, 0]
    seqs += [[s1, c], [c, s2], [s1, c, s2]]
    for s in st:
        seqs += [[s, c, s]]
    bt = np.zeros(8)
    y = np.zeros(8)
    dl = np.zeros(8)
    for sq in seqs:
        arr = np.array(sq, np.int32)
        ok, _, _ = C.simulate(arr, len(arr), inst.ins, 1, 3, bt, y, dl)
        if ok:
            return True
    return False


def generate(n, kind, wide, rng, name=None, F=21, battery_scale=1.0):
    """Schneider-like instance: Solomon-like customers, F stations (one at the depot), B and g set to the
    benchmark ratios. Customers that cannot be served alone are resampled (at the smallest battery scale too)."""
    if kind == "R":
        xy = rng.uniform(0, 100, (n, 2))
    elif kind == "C":
        xy = _clustered(n, int(rng.integers(5, 11)), rng)
    else:
        xy = np.vstack([rng.uniform(0, 100, (n // 2, 2)), _clustered(n - n // 2, 8, rng)])
    depot = np.array([50.0, 50.0])
    sxy = np.vstack([depot, rng.uniform(0, 100, (F - 1, 2))])
    H = (3390.0 if kind == "C" else 1000.0) if wide else (1236.0 if kind == "C" else 230.0)
    pts = np.vstack([sxy, xy])
    dn = np.sqrt(((xy[:, None] - sxy[None]) ** 2).sum(-1)).min(1).max()
    kappa = rng.uniform(6.6, 15.0) if wide else rng.uniform(3.3, 4.9)
    B = kappa * dn * battery_scale
    ratio = {("C", True): 0.08, ("C", False): 0.22}.get((kind, wide), 0.03 if wide else 0.13)
    g = ratio * H / (kappa * dn)                      # keep g fixed when the battery is scaled
    d0 = np.linalg.norm(xy - depot, axis=1)
    svc = (90.0 if kind == "C" else 10.0) * np.ones(n)
    centre = rng.uniform(d0, np.maximum(d0, H - d0 - svc))
    half = rng.uniform(30, 120, n) if wide else rng.uniform(5, 30, n)
    e = np.maximum(d0, centre - half)
    l = np.maximum(np.minimum(H - d0 - svc, centre + half), e)
    q = rng.integers(1, 51, n).astype(float)
    cap = (700.0 if kind == "C" else 1000.0) if wide else 200.0
    nm = name or f"gen_{kind}{'2' if wide else '1'}_{n}"
    for _ in range(50):
        allxy = np.vstack([depot, xy, sxy])
        inst = Instance(nm, allxy, np.r_[0, q, np.zeros(F)], np.r_[0, e, np.zeros(F)],
                        np.r_[H, l, np.full(F, H)], np.r_[0, svc, np.zeros(F)], n, cap, B, g)
        bad = [c for c in range(1, n + 1) if not _singleton_ok(inst, c)]
        if not bad:
            return inst
        for c in bad:                                 # widen the window to the whole horizon, then move closer
            i = c - 1
            e[i] = 0.0
            l[i] = H - d0[i] - svc[i]
            xy[i] = depot + 0.7 * (xy[i] - depot)
            d0[i] = np.linalg.norm(xy[i] - depot)
            l[i] = max(H - d0[i] - svc[i] - g * B, d0[i])
    raise RuntimeError("generator could not make every customer serviceable")


def random_instance(rng, sizes=(50, 100), battery_scale=1.0, classes=None, tries=100):
    """Random training instance. An instance on which the greedy start cannot insert every customer under full
    (FR) or partial (PR) recharging is discarded and drawn again (about 1 % of draws fail under FR). PR is checked
    under every charging policy, the rule of tune.feasible and write_gen.feasible: since prereg-v3.1 the greedy start
    uses SLACK (alns.RED_POL), and a draw that passes under MIN can fail under SLACK (17/12/2026, docs/08 §8.12)."""
    from .alns import greedy_start, make_cfg
    from . import core as C
    cl = classes or ["R1", "R2", "C1", "C2", "RC1", "RC2"]
    for _ in range(tries):
        n = int(rng.choice(sizes))
        c = str(rng.choice(cl))
        inst = generate(n, c[:-1], c[-1] == "2", rng, battery_scale=battery_scale)
        try:
            greedy_start(inst, make_cfg(0, C.P_FULL, 0))
            for p in range(4):
                greedy_start(inst, make_cfg(1, p, 0))
        except RuntimeError:
            continue
        return inst
    raise RuntimeError("no instance with a feasible greedy start")


# ------------------------------------------------------------------------------------------------ checker
def check_solution(inst, routes, amounts, full_recharge, tol=1e-6):
    """Independent check. routes: list of node lists (customers and stations, depot excluded);
    amounts: list of lists with the recharged amount at every position (0 for customers).
    Returns (ok, NV, TD, message)."""
    seen, td = set(), 0.0
    if len(routes) != len(amounts):
        return False, 0, 0.0, f"{len(routes)} routes but {len(amounts)} recharge lists"
    for r, am in zip(routes, amounts):
        if not r:
            continue
        if len(r) != len(am):
            return False, 0, 0.0, "route and recharge list differ in length"
        if any(not (0 < c < inst.N) for c in r):
            return False, 0, 0.0, "node index out of range"
        t, prev, load, y = 0.0, 0, 0.0, inst.B
        for c, a in zip(r, am):
            t += inst.d[prev, c]
            y -= inst.h * inst.d[prev, c]
            td += inst.d[prev, c]
            if y < -tol:
                return False, 0, 0.0, f"battery empty before {c}"
            t = max(t, inst.e[c])
            if t > inst.l[c] + tol:
                return False, 0, 0.0, f"time window violated at {c}"
            if c > inst.n:                            # station
                if a < -tol or y + a > inst.B + tol:
                    return False, 0, 0.0, f"invalid amount {a} at station {c}"
                if full_recharge and abs(y + a - inst.B) > 1e-5:
                    return False, 0, 0.0, f"partial recharge at {c} in the full-recharge variant"
                y += a
                t += inst.g * a
            else:
                if c in seen or c < 1:
                    return False, 0, 0.0, f"customer {c} duplicated/invalid"
                seen.add(c)
                load += inst.dem[c]
                t += inst.s[c]
            prev = c
        t += inst.d[prev, 0]
        y -= inst.h * inst.d[prev, 0]
        td += inst.d[prev, 0]
        if y < -tol:
            return False, 0, 0.0, "battery empty before the depot"
        if t > inst.l[0] + tol:
            return False, 0, 0.0, "depot horizon violated"
        if load > inst.cap + tol:
            return False, 0, 0.0, "capacity violated"
    if len(seen) != inst.n:
        return False, 0, 0.0, "not all customers served"
    return True, sum(1 for r in routes if r), td, "ok"
