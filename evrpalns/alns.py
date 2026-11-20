"""ALNS engine for EVRPTW: Solomon I1 construction, vehicle reduction,
segment-level driving loop, and non-learned baselines.

Every method shares the I1 start, a 10n-iteration vehicle-reduction phase,
the operator portfolio and the SA schedule.
"""
import time
import numpy as np
from . import core as C
from .instance import Instance

N_OPS = C.N_D + C.N_R
Q_LO, Q_HI = 0.05, 0.30
RHO = 0.1


def alloc_state(R, L, N):
    """Allocate a 9-tuple solution state for N non-depot nodes."""
    return (np.zeros((R, L), np.int32),       # routes
            np.zeros(R, np.int32),             # rl
            np.zeros((R, L + 1)),              # bt
            np.zeros((R, L + 1)),              # fs
            np.zeros(R),                       # ld
            np.zeros(R),                       # rc
            np.full(N + 1, -1, np.int32),      # where
            np.zeros((R, L + 1)),              # batt
            np.zeros((R, L + 1)))              # mbf


def clone_state(st):
    return tuple(a.copy() for a in st)


def state_routes(st):
    routes, rl = st[0], st[1]
    return [routes[r, :rl[r]].tolist() for r in range(len(rl)) if rl[r] > 0]


def flat_routes(routes):
    rid = [r for r, route in enumerate(routes) for _ in route]
    cs  = [c for route in routes for c in route]
    return np.array(rid, np.int32), np.array(cs, np.int32)


# --------------------------------------------------------------------------- construction

def solomon_i1(inst: Instance, lam=2.0):
    """Solomon I1 for customers only, then fix_stations on each route."""
    n_cust = inst.n_cust
    st = alloc_state(n_cust, inst.max_cnt + 2, inst.n)
    C.load_routes(st, inst.ins, np.zeros(0, np.int32), np.zeros(0, np.int32))

    unrouted = set(range(1, n_cust + 1))
    r = 0
    while unrouted:
        seed = max(unrouted, key=lambda u: inst.d[0, u])
        C.insert_at(st, inst.ins, r, 0, seed)
        unrouted.discard(seed)
        while True:
            best_u, best_p, best_c2 = -1, -1, -1e18
            for u in unrouted:
                c, p = C.best_in_route(st, inst.ins, u, r, 0.0)
                if c < C.INF and lam * inst.d[0, u] - c > best_c2:
                    best_u, best_p, best_c2 = u, p, lam * inst.d[0, u] - c
            if best_u < 0:
                break
            C.insert_at(st, inst.ins, r, best_p, best_u)
            unrouted.discard(best_u)
        # insert charging stations where needed
        C.fix_stations(st, inst.ins, r)
        r += 1
    return state_routes(st)


def try_insert_cust(inst: Instance, r: list, u: int, stations: list, d: np.ndarray):
    """Attempt cheapest direct or station-assisted feasible insertion of customer u into route r."""
    n = len(r)
    best_cand = None
    best_d = 1e18

    # 1. Direct insertion
    for p in range(n + 1):
        cand = r[:p] + [u] + r[p:]
        arr = np.zeros((1, len(cand) + 2), np.int32)
        for idx, x in enumerate(cand):
            arr[0, idx] = x
        if C.is_route_feasible(arr, np.array([len(cand)], np.int32), 0, inst.ins):
            cost = d[0, cand[0]] + sum(d[cand[i], cand[i+1]] for i in range(len(cand)-1)) + d[cand[-1], 0]
            if cost < best_d:
                best_d, best_cand = cost, cand
    if best_cand is not None:
        return best_cand

    # 2. Station-assisted insertion
    for sid in stations:
        for p in range(n + 1):
            cand = r[:p] + [sid, u] + r[p:]
            arr = np.zeros((1, len(cand) + 2), np.int32)
            for idx, x in enumerate(cand):
                arr[0, idx] = x
            if C.is_route_feasible(arr, np.array([len(cand)], np.int32), 0, inst.ins):
                cost = d[0, cand[0]] + sum(d[cand[i], cand[i+1]] for i in range(len(cand)-1)) + d[cand[-1], 0]
                if cost < best_d:
                    best_d, best_cand = cost, cand
        for p in range(n + 1):
            cand = r[:p] + [u, sid] + r[p:]
            arr = np.zeros((1, len(cand) + 2), np.int32)
            for idx, x in enumerate(cand):
                arr[0, idx] = x
            if C.is_route_feasible(arr, np.array([len(cand)], np.int32), 0, inst.ins):
                cost = d[0, cand[0]] + sum(d[cand[i], cand[i+1]] for i in range(len(cand)-1)) + d[cand[-1], 0]
                if cost < best_d:
                    best_d, best_cand = cost, cand
    return best_cand


def eliminate_routes(inst: Instance, routes: list):
    """Aggressively eliminate short routes by absorbing customers into other routes."""
    d, is_sta, n_cust = inst.ins[0], inst.ins[11], inst.ins[12]
    stations = [sid for sid in range(n_cust + 1, len(is_sta)) if is_sta[sid]]
    routes = [list(r) for r in routes]
    changed = True
    while changed:
        changed = False
        routes.sort(key=lambda r: len([c for c in r if not is_sta[c]]))
        for r_idx in range(len(routes)):
            target_r = routes[r_idx]
            target_custs = [c for c in target_r if not is_sta[c]]
            if len(target_custs) == 0:
                continue
            rem_routes = [list(routes[i]) for i in range(len(routes)) if i != r_idx]
            success = True
            for u in target_custs:
                best_ri, best_cand = -1, None
                min_cost = 1e18
                for ri, r in enumerate(rem_routes):
                    cand = try_insert_cust(inst, r, u, stations, d)
                    if cand is not None:
                        cost = d[0, cand[0]] + sum(d[cand[i], cand[i+1]] for i in range(len(cand)-1)) + d[cand[-1], 0]
                        if cost < min_cost:
                            min_cost, best_ri, best_cand = cost, ri, cand
                if best_cand is not None:
                    rem_routes[best_ri] = best_cand
                else:
                    success = False
                    break
            if success:
                routes = rem_routes
                changed = True
                break
    return routes


def intra_route_2opt(inst: Instance, routes: list):
    """Post-processing 2-opt search to untangle crossings within each route."""
    d = inst.ins[0]
    out_routes = []
    for r in routes:
        curr = list(r)
        improved = True
        while improved:
            improved = False
            n = len(curr)
            for i in range(n - 1):
                for j in range(i + 1, n):
                    cand = curr[:i] + curr[i:j+1][::-1] + curr[j+1:]
                    cost_curr = d[0, curr[0]] + sum(d[curr[k], curr[k+1]] for k in range(n - 1)) + d[curr[-1], 0]
                    cost_cand = d[0, cand[0]] + sum(d[cand[k], cand[k+1]] for k in range(n - 1)) + d[cand[-1], 0]
                    if cost_cand < cost_curr - 1e-4:
                        arr = np.zeros((1, len(cand) + 2), np.int32)
                        for idx, x in enumerate(cand):
                            arr[0, idx] = x
                        if C.is_route_feasible(arr, np.array([len(cand)], np.int32), 0, inst.ins):
                            curr = cand
                            improved = True
                            break
                if improved:
                    break
        out_routes.append(curr)
    return out_routes


# --------------------------------------------------------------------------- engine

class Engine:
    """One ALNS run.  Call ``segment()`` to advance K iterations."""

    def __init__(self, inst: Instance, seed, T=5000,
                 red_iters=None, eta=0.025, w_init=0.05, spare=6):
        self.inst, self.T, self.eta = inst, T, eta
        C.seed_rng(int(seed))
        routes0 = solomon_i1(inst)
        routes0 = eliminate_routes(inst, routes0)
        self.nv_init = len(routes0)
        spare = max(spare, int(0.25 * self.nv_init))
        R = min(inst.n, self.nv_init + spare)
        self.st  = alloc_state(R, inst.max_cnt + 2, inst.n)
        C.load_routes(self.st, inst.ins, *flat_routes(routes0))
        self.bst = clone_state(self.st)
        self.cst = clone_state(self.st)
        self.rem  = np.zeros(inst.n + 1, np.int32)
        self.unpl = np.zeros(inst.n + 1, np.int32)
        self.f_init = float(C.fval(self.st))
        td0 = C.nv_td(self.st)[1]

        # vehicle-reduction phase
        t0 = time.perf_counter()
        red_iters = int(10 * inst.n_cust) if red_iters is None else red_iters
        if red_iters > 0:
            tau_r = w_init * td0 / (inst.n_cust * np.log(2.0))
            C.run_reduction(
                self.st, self.bst, self.cst, inst.ins, red_iters,
                max(2, int(0.05 * inst.n_cust)),
                max(3, int(0.15 * inst.n_cust)),
                self.rem, self.unpl, eta, tau_r)
            C.copy_state(self.st, self.bst)
        self.t_red = time.perf_counter() - t0

        # SA schedule
        self.tau0 = w_init * C.nv_td(self.st)[1] / np.log(2.0)
        self.cool = 0.01 ** (1.0 / T)
        f = float(C.fval(self.st))
        self.sc = np.array([self.tau0, self.cool, 0.0, f, f])
        self.uses   = np.zeros(N_OPS, np.int64)
        self.succ   = np.zeros(N_OPS, np.int64)
        self.scores = np.zeros(N_OPS)
        self.w      = np.ones(N_OPS)
        self.iter   = 0
        self.f_start = f
        self.trace  = [(0, 0.0, f)]
        self.t_run  = 0.0

    # ------------------------------------------------------------------
    def segment(self, K, pD, pR, qmin, qmax, tau_mult=1.0, rho=RHO, c_strat=0, s_rule=0):
        self.sc[0] = self.tau0 * self.cool ** self.iter * tau_mult
        self.uses[:] = 0
        self.succ[:] = 0
        self.scores[:] = 0
        t0 = time.perf_counter()
        C.run_segment(
            self.st, self.bst, self.cst, self.inst.ins, int(K),
            np.ascontiguousarray(pD, dtype=np.float64),
            np.ascontiguousarray(pR, dtype=np.float64),
            int(qmin), int(qmax), self.sc,
            self.uses, self.succ, self.scores,
            self.rem, self.unpl, self.eta,
            int(c_strat), int(s_rule))
        self.t_run += time.perf_counter() - t0
        self.iter  += int(K)
        self.trace.append((self.iter, self.t_run + self.t_red,
                           float(self.sc[4])))
        mean_s = np.where(self.uses > 0,
                          self.scores / np.maximum(self.uses, 1), 0.0)
        self.w = np.maximum((1 - rho) * self.w + rho * mean_s, 1e-3)

    def rw_probs(self):
        wd, wr = self.w[:C.N_D], self.w[C.N_D:]
        return wd / wd.sum(), wr / wr.sum()

    def q_range(self, ratio=None, qhi=Q_HI):
        n = self.inst.n_cust
        if ratio is None:
            return max(2, round(Q_LO * n)), max(3, round(qhi * n))
        q = max(2, int(round(ratio * n)))
        return q, q

    @property
    def f_best(self):
        return float(self.sc[4])

    @property
    def f_cur(self):
        return float(self.sc[3])

    @property
    def nv_best(self):
        return int(C.nv_td(self.bst)[0])

    @property
    def td_best(self):
        return float(C.nv_td(self.bst)[1])

    @property
    def tau(self):
        return float(self.sc[0])

    def best_routes(self):
        C.remove_redundant_stations(self.bst, self.inst.ins)
        routes = state_routes(self.bst)
        routes = eliminate_routes(self.inst, routes)
        routes = intra_route_2opt(self.inst, routes)
        C.load_routes(self.bst, self.inst.ins, *flat_routes(routes))
        C.remove_redundant_stations(self.bst, self.inst.ins)
        return state_routes(self.bst)

    def time_total(self):
        return self.t_run + self.t_red


# --------------------------------------------------------------------------- baselines

def run_baseline(inst, method, T, seed,
                 K=100, rho=RHO, red_iters=None,
                 qhi=Q_HI, fixed_q=None, tau_mult=1.0):
    """'uni': uniform;  'rw': roulette wheel."""
    eng = Engine(inst, seed, T, red_iters)
    qmin, qmax = eng.q_range(fixed_q, qhi)
    uni = (np.full(C.N_D, 1 / C.N_D), np.full(C.N_R, 1 / C.N_R))
    while eng.iter < T:
        pD, pR = eng.rw_probs() if method == "rw" else uni
        eng.segment(min(K, T - eng.iter), pD, pR, qmin, qmax, tau_mult, rho)
    return eng
