"""ALNS engine for the E-VRPTW, driven segment by segment, and the non-learned baselines.

Every method shares: a greedy-insertion start; an ejection-pool route minimisation (Nagata & Braysy 2009, with
recharging stations) of RED_INIT * n pool removals and, every RED_PERIOD main iterations, a further RED_MAIN * n
removals on the best solution (neither counted in T, both counted in wall-clock time); the operator portfolio; a
squeeze of every repaired candidate that needs more routes than the current solution (a short ejection pool, discarded
if it fails); a local search on every candidate (2-opt*, relocate, exchange, intra-route 2-opt and or-opt, station
re-placement); and the SA schedule tau_0 -> 0.01 tau_0 over the T main iterations (tau_0 accepts a 5 % worse solution
w.p. 0.5), as in SG-ALNS (paper 1). The greedy start and every reduction phase use a fixed recharging policy and
station rule (RED_POL, RED_RULE), whatever the method's action: these phases are outside the control of every method.

prereg-v3 added the ejection pool, the squeeze and the local search (docs/08 8.11); ls_mode=0, red_mode=0, sq_pops=0
and red_iters=50n give the prereg-v2.1 solver. prereg-v3.1 (docs/08 8.12, review 10: S2 and C4) reduces every 500
iterations instead of every 0.1 T and fixes the recharging of the start and reduction phases; red_period=0.1 and
fixed_red=False give the prereg-v3 solver. The selective local search of review 10 (S1, ls_mode=2) failed its
confirmation on the tuning instances (+0.8 % distance at equal fleet) and is not used.
"""
import time
import numpy as np
from . import core as C

N_OPS = C.N_D + C.N_R
Q_LO, Q_HI = 0.05, 0.30
RHO = 0.1
RED_INIT = 100                    # initial route minimisation: RED_INIT * n pool removals (prereg-v3; prereg-v2.1:
                                  # 50n iterations of the ALNS reduction phase, 10n before)
RED_PERIOD, RED_MAIN = 500, 20    # periodic reduction in the main phase: every RED_PERIOD main iterations
                                  # (prereg-v3.1; a value below 1 is a fraction of T, 0.1 in prereg-v2.1 and v3),
                                  # RED_MAIN * n pool removals on the best solution (0 = off)
RED_POL, RED_RULE = C.P_SLACK, 0  # recharging policy and station rule of the greedy start and of every reduction
                                  # phase, for every method (prereg-v3.1): SLACK accepts every route that another
                                  # policy accepts (Proposition 1), the natural choice for a phase that seeks
                                  # feasibility; before, these phases used the start action and the current action
RED_MODE = 1                      # 1 = ejection pool (prereg-v3), 0 = ALNS reduction phase (prereg-v2.1)
EP_KMAX, EP_IRAND, EP_KN = 3, 50, 15    # ejection pool: at most 3 ejected customers (2 in routes of more than
                                        # core.EP_LONG customers), 50 random relocations per perturbation, insertion
                                        # into routes of the 15 nearest customers
LS_MODE, LS_KN, LS_PASS = 3, 15, 3      # local search on every candidate (prereg-v3, kept in v3.1; 2 = only within
                                        # ls_delta of the best, rejected in docs/08 8.12; 0 = off, prereg-v2.1),
                                        # granular on the 15 nearest customers, at most 3 passes (core.local_search)
SQ_POPS, SQ_KMAX = 20, 1                # squeeze: at most 20 pool removals, one ejected customer (0 = off)
EXPERT_POL, EXPERT_RULE = C.P_MIN, 0        # expert recharging (minimum amount, Keskin & Catay 2016) and station rule
RED_SCHEDS = {"even": None,                              # reduction schedules of ALNS-KC for E5r (review 10, H2) at
              "early": tuple(range(250, 2251, 250)),     # T = 5000: 9 calls, as many as the default schedule (500,
              "late": tuple(range(2750, 4751, 250)),     # 1000, ..., 4500), early or late in the main phase; "none"
              "none": ()}                                # has no call


def alloc_state(R, L, n):
    return (np.zeros((R, L), np.int32), np.zeros(R, np.int32), np.zeros((R, L + 1)), np.zeros((R, L + 1)),
            np.zeros(R), np.zeros(R), np.full(n + 1, -1, np.int32), np.zeros((R, L + 1)), np.zeros((R, L)),
            np.zeros((R, L + 1)))


def clone_state(st):
    return tuple(a.copy() for a in st)


def state_routes(st):
    routes, rl, dl = st[0], st[1], st[8]
    return ([routes[r, :rl[r]].tolist() for r in range(len(rl)) if rl[r] > 0],
            [dl[r, :rl[r]].tolist() for r in range(len(rl)) if rl[r] > 0])


def flat_routes(routes):
    rid = [r for r, route in enumerate(routes) for _ in route]
    cs = [c for route in routes for c in route]
    return np.array(rid, np.int32), np.array(cs, np.int32)


def make_cfg(variant, pol, rule):
    return np.array([variant, pol if variant == 1 else C.P_FULL, rule], np.int64)


def greedy_start(inst, cfg):
    """Greedy insertion of all customers (stations inserted on demand), routes opened one at a time."""
    n = inst.n
    st = alloc_state(n, inst.L, n)
    C.load_routes(st, inst.ins, np.zeros(0, np.int32), np.zeros(0, np.int32), cfg)
    rem = np.arange(1, n + 1, dtype=np.int32)
    unpl = np.zeros(n + 1, np.int32)
    cnt = np.zeros(2, np.int64)
    nu = C.repair(st, inst.ins, rem, n, 0, True, 0.0, unpl, cfg, cnt, C.make_work(inst.L))
    if nu > 0:
        raise RuntimeError(f"{inst.name}: {nu} customers cannot be inserted")
    return state_routes(st)[0]


class Engine:
    def __init__(self, inst, seed, T=5000, red_iters=None, variant=1, eta=0.025, w_init=0.05, spare=6,
                 start_pol=EXPERT_POL, start_rule=EXPERT_RULE, red_period=None, red_main=None,
                 ls_mode=LS_MODE, ls_delta=0.02, ls_kn=LS_KN, ls_pass=LS_PASS, red_mode=RED_MODE, ep_kmax=EP_KMAX,
                 ep_irand=EP_IRAND, ep_kn=EP_KN, sq_pops=SQ_POPS, sq_kmax=SQ_KMAX, red_at=None, fixed_red=True,
                 red_ctrl=False):
        """red_at: iterations after which the periodic reduction runs (replaces the RED_PERIOD schedule; E5r).
        fixed_red: start and reduction phases with (RED_POL, RED_RULE) (prereg-v3.1); False = with the start action
        and the current action (prereg-v3). red_ctrl: no scheduled reduction; the caller asks for one with
        segment(..., reduce=True), at most as many times as the default schedule would run (review 10, A1)."""
        self.ls = (ls_mode, ls_delta, ls_kn, ls_pass)        # local search, see core.run_segment
        self.sq = (sq_pops, sq_kmax)                         # squeeze of candidates with extra routes
        self.red_mode, self.ep = red_mode, (ep_kmax, ep_irand, ep_kn)
        self.inst, self.T, self.eta, self.variant, self.w_init = inst, T, eta, variant, w_init
        self.n_red_main = 0
        self.red_period = RED_PERIOD if red_period is None else red_period
        self.red_main = RED_MAIN if red_main is None else red_main
        self.red_at = None if red_at is None else tuple(sorted(int(x) for x in red_at))
        self.red_ctrl = bool(red_ctrl)
        P = self._period(1)
        self.red_left = (len(self.red_at) if self.red_at is not None else ((T - 1) // P if P else 0)) if red_ctrl else 0
        self.n_red_calls = 0
        self.f_pre_red, self.red_done = 0.0, False
        self.cfg = make_cfg(variant, start_pol, start_rule)
        self.cfg_red = make_cfg(variant, RED_POL, RED_RULE) if fixed_red else None
        cfg0 = self.cfg_red if fixed_red else self.cfg
        C.seed_rng(int(seed))
        t0 = time.perf_counter()
        routes0 = greedy_start(inst, cfg0)
        self.nv_init = len(routes0)
        R = min(inst.n, self.nv_init + spare)
        self.st = alloc_state(R, inst.L, inst.n)
        C.load_routes(self.st, inst.ins, *flat_routes(routes0), cfg0)
        self.bst, self.cst = clone_state(self.st), clone_state(self.st)
        self.rem = np.zeros(inst.n + 1, np.int32)
        self.unpl = np.zeros(inst.n + 1, np.int32)
        self.wk = C.make_work(inst.L)
        self.cnt = np.zeros(2, np.int64)
        self.f_init = float(C.fval(self.st))
        td0 = C.nv_td(self.st)[1]
        red_iters = int(RED_INIT * inst.n) if red_iters is None else red_iters
        if red_iters > 0:
            if self.red_mode == 1:
                C.run_reduction_ep(self.st, self.bst, inst.ins, red_iters, cfg0, self.wk, *self.ep)
            else:
                tau_r = w_init * td0 / (inst.n * np.log(2.0))
                C.run_reduction(self.st, self.bst, self.cst, inst.ins, red_iters,
                                max(2, int(0.05 * inst.n)), max(3, int(0.15 * inst.n)),
                                self.rem, self.unpl, eta, tau_r, cfg0, self.cnt, self.wk)
            C.copy_state(self.st, self.bst)
        self.t_red = time.perf_counter() - t0
        self.tau0 = w_init * C.nv_td(self.st)[1] / np.log(2.0)
        self.cool = 0.01 ** (1.0 / T)
        f = float(C.fval(self.st))
        self.sc = np.array([self.tau0, self.cool, 0.0, f, f, *self.ls, *self.sq], dtype=np.float64)
        self.uses = np.zeros(N_OPS, np.int64)
        self.succ = np.zeros(N_OPS, np.int64)
        self.scores = np.zeros(N_OPS)
        self.w = np.ones(N_OPS)
        self.iter = 0
        self.f_start = f
        self.trace = [(0, self.t_red, f)]
        self.t_run = 0.0
        self.energy_rej = 0.0

    def _period(self, K):
        """Iterations between two scheduled reductions (0 = none): RED_PERIOD iterations, or a fraction of T."""
        if self.red_main <= 0 or self.red_period <= 0:
            return 0
        P = int(self.red_period) if self.red_period >= 1 else int(self.red_period * self.T)
        return max(int(K), P)

    def segment(self, K, pD, pR, qmin, qmax, tau_mult=1.0, rho=RHO, pol=EXPERT_POL, rule=EXPERT_RULE, reduce=False):
        self.cfg[:] = make_cfg(self.variant, pol, rule)
        self.sc[0] = self.tau0 * self.cool ** self.iter * tau_mult
        self.uses[:] = 0
        self.succ[:] = 0
        self.scores[:] = 0
        self.cnt[:] = 0
        t0 = time.perf_counter()
        C.run_segment(self.st, self.bst, self.cst, self.inst.ins, int(K),
                      np.ascontiguousarray(pD, dtype=np.float64), np.ascontiguousarray(pR, dtype=np.float64),
                      int(qmin), int(qmax), self.sc, self.uses, self.succ, self.scores,
                      self.rem, self.unpl, self.eta, self.cfg, self.cnt, self.wk)
        self.iter += int(K)
        self.f_pre_red, self.red_done = float(self.sc[4]), False       # best before any reduction (review 10, A2)
        if self.red_main > 0 and self.iter < self.T:
            if self.red_ctrl:
                due = bool(reduce) and self.red_left > 0
                self.red_left -= int(due)
            elif self.red_at is not None:
                due = any(self.iter - int(K) < m <= self.iter for m in self.red_at)
            else:
                P = self._period(K)
                due = P > 0 and self.iter // P > (self.iter - int(K)) // P
            if due:
                self._reduce_main()
                self.red_done = True
                self.n_red_calls += 1
        self.t_run += time.perf_counter() - t0
        self.energy_rej = self.cnt[1] / max(self.cnt[0], 1)
        self.trace.append((self.iter, self.t_run + self.t_red, float(self.sc[4])))
        used = self.uses > 0                          # Ropke & Pisinger (2006): unused operators keep their weight
        mean_score = np.where(used, self.scores / np.maximum(self.uses, 1), 0.0)
        self.w = np.maximum(np.where(used, (1 - rho) * self.w + rho * mean_score, self.w), 1e-3)

    def _reduce_main(self):
        """Try to empty one more route of the best solution (same kernel as the initial reduction phase); on success
        the reduced solution becomes the current and the best one. Not counted in T, counted in run time."""
        n = self.inst.n
        tmp = clone_state(self.bst)
        tb, tc = clone_state(tmp), clone_state(tmp)
        nv0, td0 = C.nv_td(self.bst)
        cnt = np.zeros(2, np.int64)
        cfg = self.cfg_red if self.cfg_red is not None else self.cfg
        if self.red_mode == 1:
            C.run_reduction_ep(tmp, tb, self.inst.ins, int(self.red_main * n), cfg, self.wk, *self.ep)
        else:
            C.run_reduction(tmp, tb, tc, self.inst.ins, int(self.red_main * n), max(2, int(0.05 * n)),
                            max(3, int(0.15 * n)), self.rem, self.unpl, self.eta, self.w_init * td0 / (n * np.log(2.0)),
                            cfg, cnt, self.wk)
        if C.nv_td(tb)[0] < nv0:
            C.copy_state(self.bst, tb)
            C.copy_state(self.st, tb)
            f = float(C.fval(tb))
            self.sc[3] = self.sc[4] = f
            self.n_red_main += int(nv0 - C.nv_td(tb)[0])

    def rw_probs(self):
        wd, wr = self.w[:C.N_D], self.w[C.N_D:]
        return wd / wd.sum(), wr / wr.sum()

    def q_range(self, ratio=None, qhi=Q_HI):
        n = self.inst.n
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
        return state_routes(self.bst)

    def time_total(self):
        return self.t_run + self.t_red


def run_baseline(inst, method, T, seed, variant=1, K=100, rho=RHO, red_iters=None, qhi=Q_HI, fixed_q=None,
                 tau_mult=1.0, pol=EXPERT_POL, rule=EXPERT_RULE, time_limit=None, red_period=None, red_main=None,
                 ls_mode=LS_MODE, ls_delta=0.02, ls_kn=LS_KN, ls_pass=LS_PASS, ls_final=0, red_mode=RED_MODE,
                 ep_kmax=EP_KMAX, ep_irand=EP_IRAND, ep_kn=EP_KN, w_init=0.05, sq_pops=SQ_POPS, sq_kmax=SQ_KMAX,
                 red_at=None, fixed_red=True):
    """'uni' or 'rw' (Ropke-Pisinger roulette wheel) with a fixed recharging policy and station rule.
    time_limit (s): run until the wall-clock budget is used instead of T iterations (T then sets the cooling)."""
    t0 = time.perf_counter()
    eng = Engine(inst, seed, T, red_iters, variant, w_init=w_init, start_pol=pol, start_rule=rule,
                 red_period=red_period, red_main=red_main, ls_mode=ls_mode, ls_delta=ls_delta, ls_kn=ls_kn,
                 ls_pass=ls_pass, red_mode=red_mode, ep_kmax=ep_kmax, ep_irand=ep_irand, ep_kn=ep_kn, sq_pops=sq_pops,
                 sq_kmax=sq_kmax, red_at=red_at, fixed_red=fixed_red)
    qmin, qmax = eng.q_range(fixed_q, qhi)
    uni = (np.full(C.N_D, 1 / C.N_D), np.full(C.N_R, 1 / C.N_R))
    while (eng.iter < T) if time_limit is None else (time.perf_counter() - t0 < time_limit):
        pD, pR = eng.rw_probs() if method == "rw" else uni
        k = min(K, T - eng.iter) if time_limit is None else K
        eng.segment(k, pD, pR, qmin, qmax, tau_mult, rho, pol, rule)
        eng.trace[-1] = (eng.iter, time.perf_counter() - t0, eng.f_best)
    if ls_final > 0:                                  # optional final local search on the best solution (off)
        C.local_search(eng.bst, inst.ins, eng.cfg, np.zeros(2, np.int64), eng.wk, int(ls_kn), int(ls_final))
        eng.sc[4] = float(C.fval(eng.bst))
    eng.wall = time.perf_counter() - t0
    return eng
