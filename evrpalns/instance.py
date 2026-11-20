"""EVRPTW instances: reader, generator, independent checker.

Nodes: 0 = depot, 1..n_cust = customers, (n_cust+1)..N = charging stations.
Full-recharge model: at each station visit the battery is recharged to full.
Charging time at station i = (battery_cap - battery_arrival_i) / charge_rate.
"""
import os
import numpy as np


class Instance:
    """EVRPTW instance.  Node 0 is the depot.  Distances are unrounded Euclidean."""

    def __init__(self, name, xy, demand, ready, due, service, cap,
                 battery_cap, energy_rate, charge_rate, n_cust, knn=10):
        self.name = name
        self.xy = np.asarray(xy, float)
        self.n = len(self.xy) - 1                     # total non-depot nodes
        self.n_cust = int(n_cust)                     # customers  1 .. n_cust
        self.n_sta = self.n - self.n_cust             # stations   n_cust+1 .. n
        self.dem = np.asarray(demand, float)
        self.e = np.asarray(ready, float)
        self.l = np.asarray(due, float)
        self.s = np.asarray(service, float)
        self.cap = float(cap)
        self.bcap = float(battery_cap)
        self.erate = float(energy_rate)
        self.crate = float(charge_rate)

        # distance matrix
        self.d = np.sqrt(((self.xy[:, None, :] - self.xy[None, :, :]) ** 2).sum(-1))
        self.dmax = float(self.d.max())

        # station flags
        self.is_sta = np.zeros(self.n + 1, dtype=np.bool_)
        for i in range(self.n_cust + 1, self.n + 1):
            self.is_sta[i] = True

        # nearest-neighbour table (all non-depot nodes)
        order = np.argsort(self.d[1:, 1:], axis=1)
        self.adj = np.ascontiguousarray(
            np.array([[j + 1 for j in row if j != i]
                      for i, row in enumerate(order)], dtype=np.int32))

        # sparse k-NN graph for the GNN policy
        k = min(knn, self.n - 1)
        src = np.repeat(np.arange(1, self.n + 1), k)
        dst = self.adj[:, :k].reshape(-1)
        dn = np.argsort(self.d[0, 1:])[:k] + 1
        self.knn_edges = np.stack([
            np.concatenate([src, np.zeros(k, int), dn]),
            np.concatenate([dst, dn, np.zeros(k, int)])
        ]).astype(np.int64)

        # upper bound on nodes per route (capacity bound + room for stations)
        cap_bound = int((np.cumsum(np.sort(self.dem[1:self.n_cust + 1]))
                         <= self.cap).sum())
        self.max_cnt = cap_bound + self.n_sta + 4

        # Numba-friendly tuple  (13 elements)
        self.ins = (self.d, self.dem, self.e, self.l, self.s, self.cap,
                    self.adj, self.dmax,
                    self.erate, self.bcap, self.crate,
                    self.is_sta, np.int32(self.n_cust))


# --------------------------------------------------------------------------- I/O

def read_evrp(path, knn=10):
    """Read EVRPTW instance (extended Solomon / Schneider-style text format).

    Nodes whose demand == 0 (except the depot) are treated as charging stations.
    Extra keyword lines: BATTERY_CAPACITY, ENERGY_CONSUMPTION, CHARGING_RATE.
    """
    with open(path, encoding="utf-8") as f:
        lines = [ln.split() for ln in f.read().splitlines()]
    cap, bcap, erate, crate = None, 200.0, 1.0, 1.0
    rows = []
    for i, tok in enumerate(lines):
        if not tok:
            continue
        up = tok[0].upper()
        if up == "NUMBER" and i + 1 < len(lines):
            cap = float(lines[i + 1][1])
        if up == "BATTERY_CAPACITY":
            bcap = float(tok[1])
        if up in ("ENERGY_CONSUMPTION", "FUEL_CONSUMPTION"):
            erate = float(tok[1])
        if up in ("CHARGING_RATE", "REFUELING_RATE"):
            crate = float(tok[1])
        if len(tok) == 7:
            try:
                rows.append([float(x) for x in tok])
            except ValueError:
                pass
    a = np.array(rows)
    a = a[np.argsort(a[:, 0], kind="stable")]
    # reorder: depot, customers (demand>0), stations (demand==0)
    depot = a[0:1]
    custs = a[1:][a[1:, 3] > 0]
    stas = a[1:][a[1:, 3] == 0]
    a = np.vstack([depot, custs] + ([stas] if len(stas) else []))
    name = os.path.splitext(os.path.basename(path))[0]
    return Instance(name, a[:, 1:3], a[:, 3], a[:, 4], a[:, 5], a[:, 6],
                    cap, bcap, erate, crate, len(custs), knn)


def write_evrp(inst, path):
    """Write instance in extended Solomon text format."""
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"{inst.name}\n\nVEHICLE\nNUMBER     CAPACITY\n"
                f"  {inst.n:d}    {inst.cap:g}\n\n")
        f.write("CUSTOMER\nCUST NO.  XCOORD.   YCOORD.    DEMAND"
                "   READY TIME  DUE DATE   SERVICE TIME\n\n")
        for i in range(inst.n + 1):
            f.write(f"{i:5d} {inst.xy[i, 0]:10.4f} {inst.xy[i, 1]:10.4f}"
                    f" {inst.dem[i]:8.0f} {inst.e[i]:10.4f}"
                    f" {inst.l[i]:10.4f} {inst.s[i]:8.0f}\n")
        f.write(f"\nBATTERY_CAPACITY {inst.bcap:g}\n")
        f.write(f"ENERGY_CONSUMPTION {inst.erate:g}\n")
        f.write(f"CHARGING_RATE {inst.crate:g}\n")


# --------------------------------------------------------------------------- generator

def _clustered(n, k, rng):
    centres = rng.uniform(10, 90, (k, 2))
    sig = rng.uniform(4, 10, k)
    idx = rng.integers(0, k, n)
    return np.clip(centres[idx] + rng.normal(0, 1, (n, 2)) * sig[idx, None], 0, 100)


def generate(n_cust, kind, wide, rng, n_stations=None, name=None,
             battery_cap=None, energy_rate=1.0, charge_rate=3.33):
    """Solomon-like EVRPTW instance.

    kind ∈ {R, C, RC};  wide=True → type-2 (long horizon, wide windows).
    If *battery_cap* is None it is set so that a full charge covers ≈55 %
    of the area diagonal, requiring at least one recharge on longer routes.
    """
    # customer locations
    if kind == "R":
        xy_c = rng.uniform(0, 100, (n_cust, 2))
    elif kind == "C":
        xy_c = _clustered(n_cust, int(rng.integers(5, 11)), rng)
    else:
        xy_c = np.vstack([rng.uniform(0, 100, (n_cust // 2, 2)),
                          _clustered(n_cust - n_cust // 2, 8, rng)])

    # station locations (scattered across the area)
    if n_stations is None:
        n_stations = max(3, n_cust // 5)
    xy_s = rng.uniform(5, 95, (n_stations, 2))

    depot = np.array([50.0, 50.0])
    H = 1000.0 if wide else 230.0

    # customer time windows
    d0 = np.linalg.norm(xy_c - depot, axis=1)
    sc = np.full(n_cust, 10.0)
    centre = rng.uniform(d0, H - d0 - sc)
    half = rng.uniform(30, 120, n_cust) if wide else rng.uniform(5, 30, n_cust)
    ec = np.maximum(d0, centre - half)
    lc = np.maximum(np.minimum(H - d0 - sc, centre + half), ec)
    qc = rng.integers(1, 51, n_cust).astype(float)
    cap = (700.0 if kind == "C" else 1000.0) if wide else 200.0

    # stations: always-open time windows, zero demand & service
    es = np.zeros(n_stations)
    ls = np.full(n_stations, H)
    ss = np.zeros(n_stations)
    qs = np.zeros(n_stations)

    # battery capacity: ensure sufficient range so all generated customers are reachable
    if battery_cap is None:
        battery_cap = 130.0 if not wide else 150.0

    xy = np.vstack([depot, xy_c, xy_s])
    return Instance(
        name or f"evrp_{kind}{'2' if wide else '1'}_{n_cust}",
        xy,
        np.r_[0, qc, qs],
        np.r_[0, ec, es],
        np.r_[H, lc, ls],
        np.r_[0, sc, ss],
        cap, battery_cap, energy_rate, charge_rate, n_cust)


def random_instance(rng, sizes=(50, 100)):
    n = int(rng.choice(sizes))
    return generate(n, str(rng.choice(["R", "C", "RC"])),
                    bool(rng.integers(0, 2)), rng)


# --------------------------------------------------------------------------- checker

def check_solution(inst, routes, tol=1e-6):
    """Check an EVRPTW solution from scratch.

    *routes*: list of node-id lists.  Returns ``(ok, NV, TD, message)``.
    """
    seen, td = set(), 0.0
    for route in routes:
        if not route:
            continue
        t, prev, load, batt = 0.0, 0, 0.0, inst.bcap
        for c in route:
            if c < 1 or c > inst.n:
                return False, 0, 0.0, f"node {c} out of range"
            if c <= inst.n_cust:
                if c in seen:
                    return False, 0, 0.0, f"customer {c} visited twice"
                seen.add(c)
            dist = inst.d[prev, c]
            batt -= inst.erate * dist
            if batt < -tol:
                return False, 0, 0.0, (f"battery depleted before node {c} "
                                       f"(batt={batt:.2f})")
            t = max(t + dist, inst.e[c])
            if t > inst.l[c] + tol:
                return False, 0, 0.0, f"time window at node {c}"
            if inst.is_sta[c]:
                t += max(0.0, (inst.bcap - batt) / inst.crate)
                batt = inst.bcap
            else:
                t += inst.s[c]
                load += inst.dem[c]
            td += dist
            prev = c
        dist = inst.d[prev, 0]
        batt -= inst.erate * dist
        if batt < -tol:
            return False, 0, 0.0, "battery depleted on return"
        t += dist
        td += dist
        if t > inst.l[0] + tol:
            return False, 0, 0.0, "depot horizon"
        if load > inst.cap + tol:
            return False, 0, 0.0, "capacity"
    if len(seen) != inst.n_cust:
        return False, 0, 0.0, (f"served {len(seen)}/{inst.n_cust} customers")
    return True, sum(1 for r in routes if r), td, "ok"
