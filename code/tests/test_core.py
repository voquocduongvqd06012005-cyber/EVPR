"""E0: correctness tests of the E-VRPTW core.

1. SLACK decides feasibility of a fixed sequence exactly: compared with an LP over the recharged amounts on routes
   perturbed from ALNS solutions (partial recharging).
2. Every policy is dominated by SLACK (a route feasible under FULL / MIN / BUFFER is feasible under SLACK).
3. Tier-1 filter of the insertion test never rejects an insertion that is feasible under FULL, MIN or BUFFER
   (energy rejections excepted, they are exact). Under SLACK the filter is heuristic; its rejections are reported.
4. Solutions of short ALNS runs pass the independent checker, for both variants and all policies.
5. Local search, ejection-pool reduction and squeeze (prereg-v3) applied to plain-ALNS solutions: the result passes
   the independent checker, the local search never worsens the objective, the reduction never adds a vehicle, and a
   successful squeeze of a destroyed-and-repaired copy keeps the fleet of the reduced solution.
Prints a summary; exits with status 1 on any failure. Under pytest: test_core runs the five checks.
The log read by write_numbers.py: python tests/test_core.py > logs/test_core.log (run_all.sh does this).
"""
import os, sys, glob
import numpy as np
from scipy.optimize import linprog
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sgalnse.instance import read_schneider, check_solution
from sgalnse import core as C
from sgalnse.alns import run_baseline, make_cfg, alloc_state, state_routes

DATA = os.path.join(os.path.dirname(__file__), "..", "..", "data", "schneider")


def lp_feasible(inst, seq):
    """LP over start times b_1..b_{m+1} and amounts delta at stations (partial recharging). The load is checked
    first, with the tolerance of core.simulate: it does not depend on charging, and without it a perturbed route that
    only exceeds the capacity counts as a disagreement (rc103_21 under the rejected S1 trial, docs/08 8.12)."""
    if sum(inst.dem[c] for c in seq if c <= inst.n) > inst.cap + C.EPS:
        return False
    m = len(seq)
    st_idx = [k for k, c in enumerate(seq) if c > inst.n]
    nb, nd = m + 1, len(st_idx)
    dpos = {k: nb + j for j, k in enumerate(st_idx)}
    A, ub = [], []
    def row():
        return np.zeros(nb + nd)
    # energy: y_k = B - h * dist(0..k) + sum_{stations j < k} delta_j >= 0 ; y_k + delta_k <= B
    cum = 0.0
    prev = 0
    for k in range(m + 1):
        c = seq[k] if k < m else 0
        cum += inst.h * inst.d[prev, c]
        r = row()
        for j in st_idx:
            if j < k:
                r[dpos[j]] = -1.0
        A.append(r); ub.append(inst.B - cum)                 # -sum delta <= B - cum   (y_k >= 0)
        if k < m and c > inst.n:
            r2 = -r.copy(); r2[dpos[k]] = 1.0
            A.append(r2); ub.append(cum)                      # sum delta + delta_k <= cum   (y_k + delta_k <= B)
        prev = c
    # time: b_{k+1} >= b_k + serv_k + d ; b_k >= e ; b_k <= l
    bounds = []
    prev = 0
    for k in range(m + 1):
        c = seq[k] if k < m else 0
        lo = inst.e[c] if k < m else 0.0
        hi = inst.l[c] if k < m else inst.l[0]
        if k == 0:
            lo = max(lo, inst.d[0, c])
        bounds.append((lo, hi))
        if k > 0:
            p = seq[k - 1]
            r = row(); r[k - 1] = 1.0; r[k] = -1.0
            if p > inst.n:
                r[dpos[k - 1]] = inst.g
                ub.append(-inst.d[p, c])
            else:
                ub.append(-inst.s[p] - inst.d[p, c])
            A.append(r)
        prev = c
    bounds += [(0, None)] * nd
    res = linprog(np.zeros(nb + nd), A_ub=np.array(A), b_ub=np.array(ub), bounds=bounds, method="highs")
    return res.status == 0


def perturbed_routes(inst, rng, k):
    e = run_baseline(inst, "rw", 300, 0, variant=1, pol=C.P_SLACK)
    routes = e.best_routes()[0]
    S = list(range(inst.n + 1, inst.N))
    out = []
    for _ in range(k):
        r = list(routes[rng.integers(len(routes))])
        kind = rng.integers(4)
        if kind == 0:                                         # insert a random customer
            u = int(rng.integers(1, inst.n + 1))
            if u not in r:
                r.insert(int(rng.integers(len(r) + 1)), u)
        elif kind == 1 and any(c > inst.n for c in r):        # drop a station
            idx = [i for i, c in enumerate(r) if c > inst.n]
            r.pop(int(rng.choice(idx)))
        elif kind == 2:                                       # add a station
            r.insert(int(rng.integers(len(r) + 1)), int(rng.choice(S)))
        else:                                                 # swap two nodes
            if len(r) > 1:
                i, j = rng.choice(len(r), 2, replace=False)
                r[i], r[j] = r[j], r[i]
        out.append(r)
    return out


def main():
    rng = np.random.default_rng(0)
    fail = 0
    names = ["r101_21", "r105_21", "rc103_21", "c101_21", "r202_21", "rc204_21", "c205_21"]
    bt, yy, dd = np.zeros(80), np.zeros(80), np.zeros(80)
    n_eq = n_tot = n_feas = dom_viol = 0
    t1_miss = t1_tot = t1_miss_slack = t1_tot_slack = 0
    for name in names:
        inst = read_schneider(os.path.join(DATA, name + ".txt"))
        for seq in perturbed_routes(inst, rng, 1000):
            arr = np.array(seq, np.int32)
            ok_s = C.simulate(arr, len(arr), inst.ins, 1, C.P_SLACK, bt, yy, dd)[0]
            ok_lp = lp_feasible(inst, seq)
            n_tot += 1
            n_feas += ok_lp
            n_eq += ok_s == ok_lp
            if ok_s != ok_lp:
                fail += 1
            for pol in (C.P_FULL, C.P_MIN, C.P_BUF):
                if C.simulate(arr, len(arr), inst.ins, 1, pol, bt, yy, dd)[0] and not ok_s:
                    dom_viol += 1
        # tier-1 filter vs exact simulation, on a solution of a short run, all policies
        for pol in (C.P_FULL, C.P_MIN, C.P_BUF, C.P_SLACK):
            e = run_baseline(inst, "rw", 200, 1, variant=1, pol=pol)
            st, cfg = e.st, make_cfg(1, pol, 0)
            for _ in range(300):
                r = int(rng.integers(st[1].shape[0]))
                m = st[1][r]
                if m == 0:
                    continue
                u = int(rng.integers(1, inst.n + 1))
                if st[6][u] == r:
                    continue
                for p in range(m + 1):
                    seq = list(st[0][r, :m]); seq.insert(p, u)
                    arr = np.array(seq, np.int32)
                    exact = C.simulate(arr, len(arr), inst.ins, 1, pol, bt, yy, dd)[0] and st[4][r] + inst.dem[u] <= inst.cap
                    if not exact:
                        continue
                    t1_tot += 1
                    t1_tot_slack += pol == C.P_SLACK
                    # replicate tier 1 (time part)
                    prev = st[0][r, p - 1] if p > 0 else 0
                    dep = (st[2][r, p - 1] + (inst.g * st[8][r, p - 1] if prev > inst.n else inst.s[prev])) if p > 0 else 0.0
                    nx = st[0][r, p] if p < m else 0
                    bu = max(dep + inst.d[prev, u], inst.e[u])
                    bn = bu + inst.s[u] + inst.d[u, nx]
                    if p < m:
                        bn = max(bn, inst.e[nx])
                    if bu > inst.l[u] + 1e-7 or bn - st[2][r, p] > st[3][r, p] + 1e-7:
                        if pol == C.P_SLACK:
                            t1_miss_slack += 1
                        else:
                            t1_miss += 1
        print(f"{name}: done", flush=True)
    print(f"[1] SLACK vs LP: {n_eq}/{n_tot} agree ({n_feas} LP-feasible)")
    print(f"[2] dominance violations (policy feasible, SLACK infeasible): {dom_viol}")
    print(f"[3] tier-1 rejections of policy-feasible insertions: FULL/MIN/BUFFER {t1_miss}/{t1_tot - t1_tot_slack} "
          f"(must be 0); SLACK {t1_miss_slack}/{t1_tot_slack} (heuristic filter: its schedule recharges extra energy "
          f"where the delay is absorbed, and an insertion can cut that extra)")
    if dom_viol:
        fail += 1
    if t1_miss:
        fail += 1
    # [4] checker on all policies and both variants
    nchk = 0
    for path in sorted(glob.glob(os.path.join(DATA, "*_21.txt")))[::7]:
        inst = read_schneider(path)
        for v in (0, 1):
            for pol in ((C.P_FULL,) if v == 0 else (C.P_FULL, C.P_MIN, C.P_BUF, C.P_SLACK)):
                for rule in (0, 1, 2):
                    e = run_baseline(inst, "rw", 150, 2, variant=v, pol=pol, rule=rule)
                    R, A = e.best_routes()
                    ok, nv, td, msg = check_solution(inst, R, A, v == 0)
                    nchk += 1
                    if not ok or nv != e.nv_best or abs(td - e.td_best) > 1e-6:
                        print("CHECK FAIL", inst.name, v, pol, rule, msg)
                        fail += 1
    print(f"[4] checker: {nchk} runs checked")
    # [5] local search and ejection pool on solutions of the plain ALNS (no local search, no reduction phase)
    n5 = bad5 = 0
    for path in sorted(glob.glob(os.path.join(DATA, "*_21.txt")))[3::9]:
        inst = read_schneider(path)
        for v in (0, 1):
            for pol in ((C.P_FULL,) if v == 0 else (C.P_MIN, C.P_SLACK)):
                e = run_baseline(inst, "rw", 100, 3, variant=v, pol=pol, ls_mode=0, red_mode=0, red_iters=0,
                                 sq_pops=0)
                cfg = make_cfg(v, pol, 0)
                st = tuple(a.copy() for a in e.bst)
                f0 = C.fval(st)
                C.local_search(st, inst.ins, cfg, np.zeros(2, np.int64), C.make_work(inst.L), 10, 5)
                R, A = state_routes(st)
                ok, nv, td, msg = check_solution(inst, R, A, v == 0)
                n5 += 1
                if not ok or C.fval(st) > f0 + 1e-6 or abs(td - C.nv_td(st)[1]) > 1e-6:
                    print("LS FAIL", inst.name, v, pol, msg)
                    bad5 += 1
                bst = tuple(a.copy() for a in st)
                C.run_reduction_ep(st, bst, inst.ins, 2000, cfg, C.make_work(inst.L), 2, 20, 15)
                R, A = state_routes(st)
                ok, nv2, td2, msg = check_solution(inst, R, A, v == 0)
                n5 += 1
                if not ok or nv2 > nv or abs(td2 - C.nv_td(st)[1]) > 1e-6:
                    print("EP FAIL", inst.name, v, pol, msg)
                    bad5 += 1
                # squeeze: destroy and repair copies of the reduced solution; squeeze those that need extra routes
                wk = C.make_work(inst.L)
                rem, unpl = np.zeros(inst.n + 1, np.int32), np.zeros(inst.n + 1, np.int32)
                for trial in range(30):
                    cst = tuple(a.copy() for a in st)
                    k = C.destroy(trial % C.N_D, cst, inst.ins, max(3, inst.n // 4), rem, cfg, wk)
                    nu = C.repair(cst, inst.ins, rem, k, trial % C.N_R, True, 0.025, unpl, cfg,
                                  np.zeros(2, np.int64), wk)
                    if nu or C.nv_td(cst)[0] <= nv2:
                        continue
                    if C.squeeze(cst, inst.ins, nv2, 20, 1, 15, cfg, wk):
                        R, A = state_routes(cst)
                        ok, nv3, td3, msg = check_solution(inst, R, A, v == 0)
                        n5 += 1
                        if not ok or nv3 > nv2 or abs(td3 - C.nv_td(cst)[1]) > 1e-6:
                            print("SQUEEZE FAIL", inst.name, v, pol, msg)
                            bad5 += 1
    print(f"[5] local search, ejection pool and squeeze: {n5} checks, {bad5} failures")
    fail += bad5
    print("FAILURES:", fail)
    return fail


def test_core():
    """pytest entry point: all five checks."""
    assert main() == 0


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
