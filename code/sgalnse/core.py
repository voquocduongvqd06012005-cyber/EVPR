"""Numba kernels of the E-VRPTW ALNS (hard time windows, recharging stations, linear charging).

Instance ``ins = (d, dem, e, l, s, cap, adj, dmax, n, B, g, h, isst, arcst)``: node 0 = depot, 1..n customers,
n+1.. stations. A route is a sequence of customers and stations (depot excluded at both ends).

Solution state ``st = (routes, rl, bt, fs, ld, rc, where, y, dl, ae)``:
    routes int32[R, L]     nodes of each route (customers and stations)
    rl     int32[R]        route length
    bt     float64[R, L+1] start of service (start of recharging at stations); bt[r, rl[r]] = depot return
    fs     float64[R, L+1] forward time slack
    ld, rc float64[R]      load, distance
    where  int32[n+1]      route of each customer (-1 if unrouted)
    y      float64[R, L+1] state of charge on arrival
    dl     float64[R, L]   recharged amount at every position (0 at customers)
    ae     float64[R, L+1] energy of the charge segment that contains the arc entering position p

Configuration ``cfg = int64[3]``: cfg[0] variant (0 = full recharge FR, 1 = partial recharge PR),
cfg[1] recharging policy (0 FULL, 1 MIN, 2 BUFFER, 3 SLACK), cfg[2] station rule (0 min detour, 1 earliest arc,
2 latest arc). Under FR the policy is FULL whatever cfg[1].

Recharging policies at a station with arrival charge y, energy E to the next charge point, remaining route energy N:
    FULL   B - y;   MIN  max(0, E - y);   BUFFER  min(B - y, MIN + 0.2 B)
    SLACK  MIN + min(B - y - MIN, N - y - MIN, D / g), D = the largest delay at the station that every later
           customer up to the next charge point absorbs by waiting (arrival there unchanged). SLACK decides route
           feasibility exactly for a fixed sequence (checked against an LP in tests/test_core.py).

prereg-v3 (docs/08 8.11) added a local search (local_search: 2-opt* with a station at the junction when a new route
runs out of energy, relocate, exchange, intra-route 2-opt and or-opt, station re-placement), an ejection-pool route
minimisation (run_reduction_ep, Nagata & Braysy 2009 with recharging stations) and the squeeze of repaired candidates
that need extra routes (squeeze). Moves are evaluated with the policy and station rule of cfg.
"""
import numpy as np
from numba import njit

OMEGA = 1e4
INF = 1e18
EPS = 1e-7
BIG = 1e7
SIG1, SIG2, SIG3 = 33.0, 9.0, 13.0
N_D, N_R = 6, 3
P_FULL, P_MIN, P_BUF, P_SLACK = 0, 1, 2, 3
MAX_T2 = 4          # exact simulations per (customer, route) before giving up on direct insertion
MAX_ST = 3          # candidate positions for station-assisted insertion
MAX_SIM_ST = 4      # exact simulations per position for station-assisted insertion (after the energy pre-filter)
EP_LONG = 15        # ejection pool: routes with more customers eject at most 2 (triples only in short routes)


@njit(cache=True)
def seed_rng(s):
    np.random.seed(s)


# ============================================================================ route simulation
@njit(cache=True)
def simulate(seq, m, ins, variant, pol, bt, y, dl):
    """Schedule seq[:m] from the depot and back. Fills bt[0..m] (bt[m] = depot return), y[0..m] (arrival
    charge), dl[0..m-1] (amounts). Returns (feasible, distance, load)."""
    d, dem, e, l, s = ins[0], ins[1], ins[2], ins[3], ins[4]
    n, B, g, h, isst = ins[8], ins[9], ins[10], ins[11], ins[12]
    if variant == 0:
        pol = P_FULL
    # backward: energy to the next charge point and to the end
    enext = np.empty(m + 1)
    erem = np.empty(m + 1)
    acc_n, acc_r = 0.0, 0.0
    nxt = 0
    for p in range(m - 1, -1, -1):
        c = seq[p]
        acc_n += h * d[c, nxt]
        acc_r += h * d[c, nxt]
        enext[p] = acc_n
        erem[p] = acc_r
        if isst[c]:
            acc_n = 0.0
        nxt = c
    t, cy, prev, cost, load = 0.0, B, 0, 0.0, 0.0
    feas = True
    for p in range(m):
        c = seq[p]
        t += d[prev, c]
        cy -= h * d[prev, c]
        cost += d[prev, c]
        if cy < -EPS:
            feas = False
        b = max(t, e[c])
        if b > l[c] + EPS:
            feas = False
        bt[p] = b
        y[p] = cy
        if isst[c]:
            dmin = max(0.0, enext[p] - cy)
            if pol == P_FULL:
                a = B - cy
            elif pol == P_MIN:
                a = dmin
            elif pol == P_BUF:
                a = min(B - cy, dmin + 0.2 * B)
            else:
                cap_x = min(B - cy, erem[p] - cy) - dmin
                a = dmin
                if cap_x > EPS:
                    # largest delay absorbed before the next charge point
                    tt = b + g * dmin
                    pv = c
                    D = INF
                    W = 0.0
                    q = p + 1
                    while True:
                        cq = seq[q] if q < m else 0
                        tt += d[pv, cq]
                        if q >= m or isst[cq]:
                            D = min(D, W)
                            break
                        bq = max(tt, e[cq])
                        D = min(D, W + l[cq] - tt)       # a delay x keeps cq on time iff x - W <= l - arrival
                        W += bq - tt
                        tt = bq + s[cq]
                        pv = cq
                        q += 1
                    if D > 0.0:
                        a = dmin + min(cap_x, D / g)
            if a < 0.0:
                a = 0.0
            if cy + a > B + EPS:
                feas = False
            dl[p] = a
            cy += a
            t = b + g * a
        else:
            dl[p] = 0.0
            load += dem[c]
            t = b + s[c]
        prev = c
    t += d[prev, 0]
    cy -= h * d[prev, 0]
    cost += d[prev, 0]
    bt[m] = t
    y[m] = cy
    if cy < -EPS or t > l[0] + EPS or load > ins[5] + EPS:
        feas = False
    return feas, cost, load


@njit(cache=True)
def _finish(st, ins, r):
    """Forward slack and segment energies of route r from bt, dl (after simulate)."""
    routes, rl, bt, fs, ae, dl = st[0], st[1], st[2], st[3], st[9], st[8]
    d, e, l, s, g, h, isst = ins[0], ins[2], ins[3], ins[4], ins[10], ins[11], ins[12]
    m = rl[r]
    fs[r, m] = l[0] - bt[r, m]
    for p in range(m - 1, -1, -1):
        c = routes[r, p]
        nx = routes[r, p + 1] if p + 1 < m else 0
        sv = g * dl[r, p] if isst[c] else s[c]
        wait = max(0.0, bt[r, p + 1] - (bt[r, p] + sv + d[c, nx]))
        fs[r, p] = min(l[c] - bt[r, p], wait + fs[r, p + 1])
    # energy of each charge segment, assigned to the arcs it contains
    p0, acc, prev = 0, 0.0, 0
    for p in range(m + 1):
        c = routes[r, p] if p < m else 0
        acc += h * d[prev, c]
        if p == m or isst[c]:
            for k in range(p0, p + 1):
                ae[r, k] = acc
            p0, acc = p + 1, 0.0
        prev = c


@njit(cache=True)
def rebuild(st, ins, r, cfg):
    """Re-schedule route r with the configured policy; if that is infeasible (e.g. after a removal under another
    policy), fall back to the exact SLACK rule. Returns feasibility."""
    routes, rl, bt, fs, ld, rc, where, y, dl = st[0], st[1], st[2], st[3], st[4], st[5], st[6], st[7], st[8]
    n = ins[8]
    m = rl[r]
    if m == 0:
        bt[r, 0] = 0.0
        fs[r, 0] = ins[3][0]
        ld[r] = 0.0
        rc[r] = 0.0
        y[r, 0] = ins[9]
        st[9][r, 0] = 0.0
        return True
    ok, cost, load = simulate(routes[r], m, ins, cfg[0], cfg[1], bt[r], y[r], dl[r])
    if not ok and cfg[0] == 1 and cfg[1] != P_SLACK:
        ok, cost, load = simulate(routes[r], m, ins, cfg[0], P_SLACK, bt[r], y[r], dl[r])
    rc[r] = cost
    ld[r] = load
    for p in range(m):
        c = routes[r, p]
        if c <= n:
            where[c] = r
    _finish(st, ins, r)
    return ok


@njit(cache=True)
def copy_state(dst, src):
    dst[0][:] = src[0]
    dst[1][:] = src[1]
    dst[2][:] = src[2]
    dst[3][:] = src[3]
    dst[4][:] = src[4]
    dst[5][:] = src[5]
    dst[6][:] = src[6]
    dst[7][:] = src[7]
    dst[8][:] = src[8]
    dst[9][:] = src[9]


@njit(cache=True)
def nv_td(st):
    rl, rc = st[1], st[5]
    nv, td = 0, 0.0
    for r in range(rl.shape[0]):
        if rl[r] > 0:
            nv += 1
            td += rc[r]
    return nv, td


@njit(cache=True)
def fval(st):
    nv, td = nv_td(st)
    return OMEGA * nv + td


@njit(cache=True)
def _ins_node(routes, rl, r, p, u):
    for k in range(rl[r], p, -1):
        routes[r, k] = routes[r, k - 1]
    routes[r, p] = u
    rl[r] += 1


@njit(cache=True)
def _del_pos(routes, rl, r, p):
    for k in range(p, rl[r] - 1):
        routes[r, k] = routes[r, k + 1]
    routes[r, rl[r] - 1] = 0
    rl[r] -= 1


@njit(cache=True)
def insert_at(st, ins, r, p, u, q, sn, cfg):
    """Insert u at position p of route r and, if q >= 0, station sn at position q of the resulting route."""
    _ins_node(st[0], st[1], r, p, u)
    if q >= 1000:                                   # two stations (see best_in_route)
        q1, q2 = q % 1000, q // 1000 - 1
        s1, s2 = sn % 1000, sn // 1000
        _ins_node(st[0], st[1], r, q2, s2)
        _ins_node(st[0], st[1], r, q1, s1)
    elif q >= 0:
        _ins_node(st[0], st[1], r, q, sn)
    rebuild(st, ins, r, cfg)


@njit(cache=True)
def clean_stations(st, ins, r, cfg, buf, bt, yy, dd):
    """Drop stations of route r that are not needed (route stays feasible and gets shorter), and stations at the
    route ends adjacent to the depot."""
    routes, rl = st[0], st[1]
    n, isst = ins[8], ins[12]
    changed = True
    while changed:
        changed = False
        m = rl[r]
        for p in range(m):
            if not isst[routes[r, p]]:
                continue
            k = 0
            for j in range(m):
                if j != p:
                    buf[k] = routes[r, j]
                    k += 1
            ok, _, _ = simulate(buf, k, ins, cfg[0], cfg[1], bt, yy, dd)
            if not ok and cfg[0] == 1:
                ok, _, _ = simulate(buf, k, ins, cfg[0], P_SLACK, bt, yy, dd)
            if ok:
                _del_pos(routes, rl, r, p)
                changed = True
                break
    # a route with stations only is empty
    only = True
    for p in range(rl[r]):
        if routes[r, p] <= n:
            only = False
    if only:
        rl[r] = 0
    rebuild(st, ins, r, cfg)


@njit(cache=True)
def remove_cust(st, ins, u, cfg):
    routes, rl, where = st[0], st[1], st[6]
    r = where[u]
    p = 0
    while routes[r, p] != u:
        p += 1
    _del_pos(routes, rl, r, p)
    where[u] = -1
    rebuild(st, ins, r, cfg)
    return r


@njit(cache=True)
def load_routes(st, ins, rid, nodes, cfg):
    routes, rl, where = st[0], st[1], st[6]
    routes[:] = 0
    rl[:] = 0
    where[:] = -1
    for i in range(nodes.shape[0]):
        r = rid[i]
        routes[r, rl[r]] = nodes[i]
        rl[r] += 1
    for r in range(rl.shape[0]):
        rebuild(st, ins, r, cfg)


# ============================================================================ insertion
@njit(cache=True)
def best_in_route(st, ins, u, r, noise_amp, cfg, cnt, buf, bt, yy, dd, cp, cc):
    """Cheapest feasible insertion of u into route r -> (cost, p, q, station). Tier 1 filters positions in O(1)
    (capacity, own window, push-forward vs forward slack, segment energy); tier 2 simulates the cheapest survivors
    with the configured policy. If only energy blocks the insertion, a station is added by the station rule.
    cnt[0] += positions examined, cnt[1] += positions rejected for energy only."""
    routes, rl, btr, fs, ld, dl, ae = st[0], st[1], st[2], st[3], st[4], st[8], st[9]
    d, dem, e, l, s, cap = ins[0], ins[1], ins[2], ins[3], ins[4], ins[5]
    B, g, h, isst, arcst = ins[9], ins[10], ins[11], ins[12], ins[13]
    m = rl[r]
    if ld[r] + dem[u] > cap + EPS or m >= routes.shape[1] - 3:
        return INF, -1, -1, -1
    nc, ne = 0, 0
    ecost = np.empty(m + 1)
    epos = np.empty(m + 1, np.int64)
    for p in range(m + 1):
        if p > 0:
            prev = routes[r, p - 1]
            dep = btr[r, p - 1] + (g * dl[r, p - 1] if isst[prev] else s[prev])
        else:
            prev = 0
            dep = 0.0
        nx = routes[r, p] if p < m else 0
        cnt[0] += 1
        bu = max(dep + d[prev, u], e[u])
        if bu > l[u] + EPS:
            continue
        bn = bu + s[u] + d[u, nx]
        if p < m:
            bn = max(bn, e[nx])
        if bn - btr[r, p] > fs[r, p] + EPS:
            continue
        c = d[prev, u] + d[u, nx] - d[prev, nx]
        if ae[r, p] + h * c > B + EPS:
            cnt[1] += 1
            ecost[ne] = c
            epos[ne] = p
            ne += 1
            continue
        if noise_amp > 0.0:
            c += noise_amp * (2.0 * np.random.random() - 1.0)
        cc[nc] = c
        cp[nc] = p
        nc += 1
    # tier 2: exact schedule of the cheapest candidates
    if nc > 0:
        order = np.argsort(cc[:nc])
        for t in range(min(nc, MAX_T2)):
            p = cp[order[t]]
            k = 0
            for j in range(m + 1):
                if j == p:
                    buf[k] = u
                    k += 1
                if j < m:
                    buf[k] = routes[r, j]
                    k += 1
            ok, _, _ = simulate(buf, k, ins, cfg[0], cfg[1], bt, yy, dd)
            if ok:
                return cc[order[t]], p, -1, -1
    # station-assisted insertion for the cheapest energy-blocked positions
    if ne == 0:
        return INF, -1, -1, -1
    order = np.argsort(ecost[:ne])
    for t in range(min(ne, MAX_ST)):
        p = epos[order[t]]
        k = 0
        for j in range(m + 1):
            if j == p:
                buf[k] = u
                k += 1
            if j < m:
                buf[k] = routes[r, j]
                k += 1
        # charge segment of the new route containing u: [lo, hi] are positions of its arcs (arc q enters q)
        lo = p
        while lo > 0 and not isst[buf[lo - 1]]:
            lo -= 1
        hi = p + 1
        while hi < k and not isst[buf[hi]]:
            hi += 1
        # candidate arcs q in [lo, hi]; station between buf[q-1] (or depot) and buf[q] (or depot)
        na = hi - lo + 1
        best_q, best_sn, best_c = -1, -1, INF
        # nodes of the segment: v_0 = buf[lo-1] (or depot), v_a = buf[lo+a-1], v_na = buf[hi] (or depot);
        # arc a (inserted at position q = lo + a) joins v_a and v_{a+1}; cum[a] = energy from v_0 to v_a
        vv = np.empty(na + 1, np.int64)
        for a in range(na + 1):
            if a == 0:
                vv[a] = buf[lo - 1] if lo > 0 else 0
            else:
                vv[a] = buf[lo + a - 1] if lo + a - 1 < k else 0
        cum = np.zeros(na + 1)
        for a in range(1, na + 1):
            cum[a] = cum[a - 1] + h * d[vv[a - 1], vv[a]]
        etot = cum[na]
        # single station: energy pre-filter in O(1), then simulate in the order of the station rule
        det = np.full(3 * na, INF)
        for a in range(na):
            for z3 in range(3):
                sn = arcst[vv[a], vv[a + 1], z3]
                e1 = cum[a] + h * d[vv[a], sn]
                e2 = h * d[sn, vv[a + 1]] + etot - cum[a + 1]
                if e1 <= B + EPS and e2 <= B + EPS:
                    det[3 * a + z3] = d[vv[a], sn] + d[sn, vv[a + 1]] - d[vv[a], vv[a + 1]]
        if cfg[2] == 0:
            oa = np.argsort(det)
        else:
            oa = np.arange(3 * na)
            if cfg[2] == 2:
                for a in range(na):
                    for z3 in range(3):
                        oa[3 * a + z3] = 3 * (na - 1 - a) + z3
        tried = 0
        for a in range(3 * na):
            ia = oa[a]
            if det[ia] >= INF or tried >= MAX_SIM_ST:
                continue
            tried += 1
            q = lo + ia // 3
            sn = arcst[vv[ia // 3], vv[ia // 3 + 1], ia % 3]
            for z in range(k, q, -1):
                buf[z] = buf[z - 1]
            buf[q] = sn
            ok, _, _ = simulate(buf, k + 1, ins, cfg[0], cfg[1], bt, yy, dd)
            for z in range(q, k):
                buf[z] = buf[z + 1]
            if ok:
                best_q, best_sn, best_c = q, sn, det[ia]
                break
        if best_q >= 0:
            c = ecost[order[t]] + best_c
            if noise_amp > 0.0:
                c += noise_amp * (2.0 * np.random.random() - 1.0)
            return c, p, best_q, best_sn
        # two stations: one on an arc before u, one after u (min-detour stations), energy pre-filter, cheapest first
        au = p - lo                                  # u = v_{au+1}; arcs a1 <= au, a2 >= au + 1
        npair = (au + 1) * (na - au - 1)
        if npair <= 0:
            continue
        pc = np.full(npair, INF)
        pa1 = np.empty(npair, np.int64)
        pa2 = np.empty(npair, np.int64)
        z = 0
        for a1 in range(au + 1):
            s1 = arcst[vv[a1], vv[a1 + 1], 0]
            for a2 in range(au + 1, na):
                s2 = arcst[vv[a2], vv[a2 + 1], 0]
                pa1[z], pa2[z] = a1, a2
                e1 = cum[a1] + h * d[vv[a1], s1]
                e2 = h * d[s1, vv[a1 + 1]] + cum[a2] - cum[a1 + 1] + h * d[vv[a2], s2]
                e3 = h * d[s2, vv[a2 + 1]] + etot - cum[a2 + 1]
                if e1 <= B + EPS and e2 <= B + EPS and e3 <= B + EPS:
                    pc[z] = (d[vv[a1], s1] + d[s1, vv[a1 + 1]] - d[vv[a1], vv[a1 + 1]]
                             + d[vv[a2], s2] + d[s2, vv[a2 + 1]] - d[vv[a2], vv[a2 + 1]])
                z += 1
        op = np.argsort(pc)
        for zz in range(min(npair, MAX_SIM_ST)):
            iz = op[zz]
            if pc[iz] >= INF:
                break
            a1, a2 = pa1[iz], pa2[iz]
            q1, q2 = lo + a1, lo + a2
            s1 = arcst[vv[a1], vv[a1 + 1], 0]
            s2 = arcst[vv[a2], vv[a2 + 1], 0]
            kk = 0
            for x in range(k + 1):
                if x == q1:
                    cp[kk] = s1
                    kk += 1
                if x == q2:
                    cp[kk] = s2
                    kk += 1
                if x < k:
                    cp[kk] = buf[x]
                    kk += 1
            seq2 = cp[:kk].astype(np.int32)
            ok, _, _ = simulate(seq2, kk, ins, cfg[0], cfg[1], bt, yy, dd)
            if ok:
                c = ecost[order[t]] + pc[iz]
                if noise_amp > 0.0:
                    c += noise_amp * (2.0 * np.random.random() - 1.0)
                return c, p, q1 + 1000 * (q2 + 1), s1 + 1000 * s2
    return INF, -1, -1, -1


@njit(cache=True)
def _fill_column(st, ins, rem, placed, m, cost_c, pos_c, q_c, s_c, r, noise_amp, cfg, cnt, wk):
    buf, bt, yy, dd, cp, cc = wk
    pen = OMEGA if st[1][r] == 0 else 0.0
    for i in range(m):
        if placed[i]:
            continue
        c, p, q, sn = best_in_route(st, ins, rem[i], r, noise_amp, cfg, cnt, buf, bt, yy, dd, cp, cc)
        cost_c[i, r] = c + pen if c < INF else c
        pos_c[i, r] = p
        q_c[i, r] = q
        s_c[i, r] = sn


@njit(cache=True)
def make_work(L):
    return (np.zeros(L + 4, np.int32), np.zeros(L + 4), np.zeros(L + 4), np.zeros(L + 4),
            np.zeros(L + 4, np.int64), np.zeros(L + 4))


@njit(cache=True)
def repair(st, ins, rem, m, mode, allow_new, eta, unpl, cfg, cnt, wk):
    rl = st[1]
    R = rl.shape[0]
    noise_amp = eta * ins[7] if mode == 2 else 0.0
    cost_c = np.full((m, R), INF)
    pos_c = np.full((m, R), -1, np.int64)
    q_c = np.full((m, R), -1, np.int64)
    s_c = np.full((m, R), -1, np.int64)
    placed = np.zeros(m, np.bool_)
    empty_r = -1
    if allow_new:
        for r in range(R):
            if rl[r] == 0:
                empty_r = r
                break
    for r in range(R):
        if rl[r] > 0 or r == empty_r:
            _fill_column(st, ins, rem, placed, m, cost_c, pos_c, q_c, s_c, r, noise_amp, cfg, cnt, wk)
    nleft = m
    while nleft > 0:
        best_val, bi, br = -INF, -1, -1
        for i in range(m):
            if placed[i]:
                continue
            c1, c2, c3, r1 = INF, INF, INF, -1
            for r in range(R):
                c = cost_c[i, r]
                if c < c1:
                    c3, c2, c1, r1 = c2, c1, c, r
                elif c < c2:
                    c3, c2 = c2, c
                elif c < c3:
                    c3 = c
            if r1 < 0:
                continue
            if mode == 1:
                x2 = c2 if c2 < INF else c1 + BIG
                x3 = c3 if c3 < INF else c1 + BIG
                val = (x2 - c1) + (x3 - c1) - 1e-6 * c1
            else:
                val = -c1
            if val > best_val:
                best_val, bi, br = val, i, r1
        if bi < 0:
            break
        insert_at(st, ins, br, pos_c[bi, br], rem[bi], q_c[bi, br], s_c[bi, br], cfg)
        placed[bi] = True
        nleft -= 1
        _fill_column(st, ins, rem, placed, m, cost_c, pos_c, q_c, s_c, br, noise_amp, cfg, cnt, wk)
        if allow_new and br == empty_r:
            empty_r = -1
            for r in range(R):
                if rl[r] == 0:
                    empty_r = r
                    break
            if empty_r >= 0:
                _fill_column(st, ins, rem, placed, m, cost_c, pos_c, q_c, s_c, empty_r, noise_amp, cfg, cnt, wk)
    k = 0
    for i in range(m):
        if not placed[i]:
            unpl[k] = rem[i]
            k += 1
    return k


# ============================================================================ destroy operators
@njit(cache=True)
def _routed(st, n, cand):
    where = st[6]
    m = 0
    for u in range(1, n + 1):
        if where[u] >= 0:
            cand[m] = u
            m += 1
    return m


@njit(cache=True)
def _remove_list(st, ins, rem, k, cfg, touched):
    for i in range(k):
        r = remove_cust(st, ins, rem[i], cfg)
        touched[r] = True


@njit(cache=True)
def d_random(st, ins, q, rem):
    n = ins[8]
    cand = np.empty(n, np.int32)
    m = _routed(st, n, cand)
    q = min(q, m)
    for i in range(q):
        j = i + int(np.random.random() * (m - i))
        cand[i], cand[j] = cand[j], cand[i]
        rem[i] = cand[i]
    return q


@njit(cache=True)
def _neighbours(st, r, p, n):
    """Previous and next node of position p (stations included, depot = 0)."""
    routes, rl = st[0], st[1]
    prev = routes[r, p - 1] if p > 0 else 0
    nxt = routes[r, p + 1] if p + 1 < rl[r] else 0
    return prev, nxt


@njit(cache=True)
def d_worst(st, ins, q, rem):
    routes, rl = st[0], st[1]
    d, n = ins[0], ins[8]
    sav = np.empty(n)
    cand = np.empty(n, np.int32)
    m = 0
    for r in range(rl.shape[0]):
        for p in range(rl[r]):
            c = routes[r, p]
            if c > n:
                continue
            prev, nxt = _neighbours(st, r, p, n)
            cand[m] = c
            sav[m] = d[prev, c] + d[c, nxt] - d[prev, nxt]
            m += 1
    q = min(q, m)
    order = np.argsort(-sav[:m])
    chosen = np.zeros(m, np.bool_)
    k = 0
    while k < q:
        j = int(np.random.random() ** 3.0 * m)
        while chosen[j]:
            j = (j + 1) % m
        chosen[j] = True
        rem[k] = cand[order[j]]
        k += 1
    return k


@njit(cache=True)
def d_shaw(st, ins, q, rem):
    routes, rl, bt, where = st[0], st[1], st[2], st[6]
    d, dem, l, dmax, n = ins[0], ins[1], ins[3], ins[7], ins[8]
    bs = np.zeros(n + 1)
    for r in range(rl.shape[0]):
        for p in range(rl[r]):
            c = routes[r, p]
            if c <= n:
                bs[c] = bt[r, p]
    cand = np.empty(n, np.int32)
    m0 = _routed(st, n, cand)
    if m0 == 0:
        return 0
    q = min(q, m0)
    H, dm = l[0], max(dem[1:n + 1].max(), 1.0)
    isrem = np.zeros(n + 1, np.bool_)
    rel = np.empty(n)
    tmp = np.empty(n, np.int32)
    seed = cand[int(np.random.random() * m0)]
    rem[0] = seed
    isrem[seed] = True
    k = 1
    while k < q:
        ref = rem[int(np.random.random() * k)]
        m = 0
        for u in range(1, n + 1):
            if where[u] >= 0 and not isrem[u]:
                tmp[m] = u
                rel[m] = (9.0 * d[ref, u] / dmax + 3.0 * abs(bs[ref] - bs[u]) / H
                          + 2.0 * abs(dem[ref] - dem[u]) / dm)
                m += 1
        if m == 0:
            break
        order = np.argsort(rel[:m])
        u = tmp[order[int(np.random.random() ** 6.0 * m)]]
        rem[k] = u
        isrem[u] = True
        k += 1
    return k


@njit(cache=True)
def d_string(st, ins, q, rem):
    """String removal (SISR): strings of consecutive customers (stations skipped) around the seed's neighbours."""
    routes, rl, where = st[0], st[1], st[6]
    adj, n = ins[6], ins[8]
    R = rl.shape[0]
    cand = np.empty(n, np.int32)
    m0 = _routed(st, n, cand)
    if m0 == 0:
        return 0
    ncu = np.zeros(R, np.int64)
    nr = 0
    for r in range(R):
        for p in range(rl[r]):
            if routes[r, p] <= n:
                ncu[r] += 1
        if ncu[r] > 0:
            nr += 1
    ls_max = min(10.0, m0 / nr)
    ks_max = max(1.0, 4.0 * q / (1.0 + ls_max) - 1.0)
    ks = int(1.0 + np.random.random() * ks_max)
    seed = cand[int(np.random.random() * m0)]
    done = np.zeros(R, np.bool_)
    custs = np.empty(routes.shape[1], np.int32)
    k, cnt = 0, 0
    for idx in range(-1, adj.shape[1]):
        c = seed if idx < 0 else adj[seed - 1, idx]
        r = where[c]
        if r < 0 or done[r]:
            continue
        nc = 0
        pc = 0
        for p in range(rl[r]):
            x = routes[r, p]
            if x <= n:
                if x == c:
                    pc = nc
                custs[nc] = x
                nc += 1
        lt = min(int(1.0 + np.random.random() * min(float(nc), ls_max)), nc)
        lo = max(0, pc - lt + 1)
        hi = min(pc, nc - lt)
        s0 = lo + int(np.random.random() * (hi - lo + 1))
        for j in range(lt):
            rem[k] = custs[s0 + j]
            k += 1
        done[r] = True
        cnt += 1
        if cnt >= ks:
            break
    return k


@njit(cache=True)
def d_route(st, ins, q, rem):
    routes, rl = st[0], st[1]
    n = ins[8]
    R = rl.shape[0]
    key = np.empty(R)
    for r in range(R):
        key[r] = rl[r] + 1.5 * np.random.random() if rl[r] > 0 else INF
    order = np.argsort(key)
    k = 0
    for oi in range(R):
        r = order[oi]
        if rl[r] == 0 or (k >= q and k > 0):
            break
        for p in range(rl[r]):
            c = routes[r, p]
            if c <= n:
                rem[k] = c
                k += 1
    return k


@njit(cache=True)
def d_wait(st, ins, q, rem):
    routes, rl, bt, dl = st[0], st[1], st[2], st[8]
    d, s, n, g, isst = ins[0], ins[4], ins[8], ins[10], ins[12]
    w = np.empty(n)
    cand = np.empty(n, np.int32)
    m = 0
    for r in range(rl.shape[0]):
        dep, prev = 0.0, 0
        for p in range(rl[r]):
            c = routes[r, p]
            if c <= n:
                cand[m] = c
                w[m] = bt[r, p] - (dep + d[prev, c])
                m += 1
            dep = bt[r, p] + (g * dl[r, p] if isst[c] else s[c])
            prev = c
    q = min(q, m)
    order = np.argsort(-w[:m])
    chosen = np.zeros(m, np.bool_)
    k = 0
    while k < q:
        j = int(np.random.random() ** 3.0 * m)
        while chosen[j]:
            j = (j + 1) % m
        chosen[j] = True
        rem[k] = cand[order[j]]
        k += 1
    return k


@njit(cache=True)
def destroy(op, st, ins, q, rem, cfg, wk):
    if op == 0:
        k = d_random(st, ins, q, rem)
    elif op == 1:
        k = d_worst(st, ins, q, rem)
    elif op == 2:
        k = d_shaw(st, ins, q, rem)
    elif op == 3:
        k = d_string(st, ins, q, rem)
    elif op == 4:
        k = d_route(st, ins, q, rem)
    else:
        k = d_wait(st, ins, q, rem)
    R = st[1].shape[0]
    touched = np.zeros(R, np.bool_)
    _remove_list(st, ins, rem, k, cfg, touched)
    for r in range(R):
        if touched[r] and st[1][r] > 0:
            clean_stations(st, ins, r, cfg, wk[0], wk[1], wk[2], wk[3])
    return k


# ============================================================================ local search (prereg-v3)
@njit(cache=True)
def _pos_of(routes, rl, r, u):
    for p in range(rl[r]):
        if routes[r, p] == u:
            return p
    return -1


@njit(cache=True)
def _write_route(st, ins, r, seq, m, cfg):
    routes, rl = st[0], st[1]
    for p in range(m):
        routes[r, p] = seq[p]
    for p in range(m, routes.shape[1]):
        routes[r, p] = 0
    rl[r] = m
    rebuild(st, ins, r, cfg)


@njit(cache=True)
def ls_relocate(st, ins, cfg, cnt, wk, kn):
    """Move each customer to its cheapest feasible position (stations inserted on demand) in a route that holds one
    of its kn nearest customers. Moving the last customer of a route removes the route."""
    routes, rl, rc, where = st[0], st[1], st[5], st[6]
    d, adj, n = ins[0], ins[6], ins[8]
    buf, bt, yy, dd, cp, cc = wk
    R = rl.shape[0]
    improved = False
    order = np.random.permutation(n) + 1
    cand = np.zeros(R, np.bool_)
    kk = min(kn, adj.shape[1])
    for ii in range(n):
        u = order[ii]
        r0 = where[u]
        if r0 < 0:
            continue
        p0 = _pos_of(routes, rl, r0, u)
        prev = routes[r0, p0 - 1] if p0 > 0 else 0
        nxt = routes[r0, p0 + 1] if p0 + 1 < rl[r0] else 0
        alone = True
        for p in range(rl[r0]):
            c = routes[r0, p]
            if c <= n and c != u:
                alone = False
                break
        gain = OMEGA + rc[r0] if alone else d[prev, u] + d[u, nxt] - d[prev, nxt]
        cand[:] = False
        for k in range(kk):
            rv = where[adj[u - 1, k]]
            if rv >= 0 and rv != r0:
                cand[rv] = True
        bc, br, bp, bq, bs = INF, -1, -1, -1, -1
        for r in range(R):
            if cand[r]:
                c, p, q, sn = best_in_route(st, ins, u, r, 0.0, cfg, cnt, buf, bt, yy, dd, cp, cc)
                if c < bc:
                    bc, br, bp, bq, bs = c, r, p, q, sn
        if br >= 0 and bc < gain - 1e-6:
            remove_cust(st, ins, u, cfg)
            insert_at(st, ins, br, bp, u, bq, bs, cfg)
            if rl[r0] > 0:
                clean_stations(st, ins, r0, cfg, buf, bt, yy, dd)
            improved = True
    return improved


@njit(cache=True)
def _junction_station(sa, la, jp, ins, cfg, sx, budget, bt2, y2, dl2):
    """sa[:la] is infeasible: put at position jp one of the 3 nearest stations of the arc entering jp whose detour
    is below budget, first feasible in order of detour. Returns (feasible, distance); the route is sx[:la + 1]."""
    d, isst, arcst = ins[0], ins[12], ins[13]
    u = sa[jp - 1] if jp > 0 else 0
    v = sa[jp] if jp < la else 0
    if isst[u] or isst[v]:
        return False, INF
    for z3 in range(3):
        sn = arcst[u, v, z3]
        if d[u, sn] + d[sn, v] - d[u, v] >= budget:
            break
        for p in range(jp):
            sx[p] = sa[p]
        sx[jp] = sn
        for p in range(jp, la):
            sx[p + 1] = sa[p]
        ok, c, _ = simulate(sx, la + 1, ins, cfg[0], cfg[1], bt2, y2, dl2)
        if ok:
            return True, c
    return False, INF


@njit(cache=True)
def ls_two_opt_star(st, ins, cfg, wk, kn, sa, sb, sx, sy, bt2, y2, dl2):
    """Exchange route tails: r1[:i+1] + r2[j:] and r2[:j] + r1[i+1:], for a = r1[i] and b = r2[j] among the kn
    nearest customers of a (stations travel with their tails). A new route that runs out of energy gets a station
    at its junction when the detour keeps the move improving. A tail exchange that leaves r2 without customers
    merges the two routes."""
    routes, rl, rc, where = st[0], st[1], st[5], st[6]
    d, adj, n = ins[0], ins[6], ins[8]
    buf, bt, yy, dd = wk[0], wk[1], wk[2], wk[3]
    Lw = routes.shape[1]
    improved = False
    order = np.random.permutation(n) + 1
    kk = min(kn, adj.shape[1])
    for ii in range(n):
        a = order[ii]
        for k in range(kk):
            r1 = where[a]
            b = adj[a - 1, k]
            r2 = where[b]
            if r1 < 0 or r2 < 0 or r2 == r1:
                continue
            i = _pos_of(routes, rl, r1, a)
            j = _pos_of(routes, rl, r2, b)
            m1, m2 = rl[r1], rl[r2]
            y = routes[r1, i + 1] if i + 1 < m1 else 0
            x = routes[r2, j - 1] if j > 0 else 0
            la = i + 1 + m2 - j
            lb = j + m1 - i - 1
            if la > Lw - 4 or lb > Lw - 4:
                continue
            bcust = False
            for p in range(j):
                if routes[r2, p] <= n:
                    bcust = True
                    break
            if not bcust:
                for p in range(i + 1, m1):
                    if routes[r1, p] <= n:
                        bcust = True
                        break
            delta = d[a, b] + d[x, y] - d[a, y] - d[x, b]
            if bcust and delta > -1e-6:
                continue
            for p in range(i + 1):
                sa[p] = routes[r1, p]
            for p in range(j, m2):
                sa[i + 1 + p - j] = routes[r2, p]
            oka, ca, _ = simulate(sa, la, ins, cfg[0], cfg[1], bt2, y2, dl2)
            ra, rb = False, False
            if not oka:
                if la + 1 > Lw - 4:
                    continue
                oka, ca = _junction_station(sa, la, i + 1, ins, cfg, sx, -delta - 1e-6 if bcust else INF, bt2, y2, dl2)
                if not oka:
                    continue
                ra = True
            if bcust:
                for p in range(j):
                    sb[p] = routes[r2, p]
                for p in range(i + 1, m1):
                    sb[j + p - i - 1] = routes[r1, p]
                okb, cb, _ = simulate(sb, lb, ins, cfg[0], cfg[1], bt2, y2, dl2)
                if not okb:
                    if lb + 1 > Lw - 4:
                        continue
                    okb, cb = _junction_station(sb, lb, j, ins, cfg, sy, rc[r1] + rc[r2] - ca - cb - 1e-6,
                                                bt2, y2, dl2)
                    rb = True
                if not okb or ca + cb >= rc[r1] + rc[r2] - 1e-6:
                    continue
            if ra:
                _write_route(st, ins, r1, sx, la + 1, cfg)
            else:
                _write_route(st, ins, r1, sa, la, cfg)
            if rb:
                _write_route(st, ins, r2, sy, lb + 1, cfg)
            else:
                _write_route(st, ins, r2, sb, lb if bcust else 0, cfg)
            clean_stations(st, ins, r1, cfg, buf, bt, yy, dd)
            if rl[r2] > 0:
                clean_stations(st, ins, r2, cfg, buf, bt, yy, dd)
            improved = True
    return improved


@njit(cache=True)
def ls_intra(st, ins, cfg, sa, sw, bt2, y2, dl2):
    """2-opt (segment reversal) and or-opt (move a segment of 1-3 nodes) inside each route, first improvement."""
    routes, rl, rc = st[0], st[1], st[5]
    d = ins[0]
    improved = False
    for r in range(rl.shape[0]):
        guard = 0
        again = True
        while again and guard < 100 and rl[r] >= 3:
            again = False
            guard += 1
            m = rl[r]
            for i in range(m - 1):
                P = routes[r, i - 1] if i > 0 else 0
                for j in range(i + 1, m):
                    N = routes[r, j + 1] if j + 1 < m else 0
                    vi, vj = routes[r, i], routes[r, j]
                    if d[P, vj] + d[vi, N] - d[P, vi] - d[vj, N] < -1e-6:
                        for p in range(m):
                            sa[p] = routes[r, p]
                        for p in range(i, j + 1):
                            sa[p] = routes[r, i + j - p]
                        ok, c, _ = simulate(sa, m, ins, cfg[0], cfg[1], bt2, y2, dl2)
                        if ok and c < rc[r] - 1e-6:
                            _write_route(st, ins, r, sa, m, cfg)
                            again = True
                            break
                if again:
                    break
            if again:
                improved = True
                continue
            for g in range(1, 4):
                if again:
                    break
                for i in range(m - g + 1):
                    P = routes[r, i - 1] if i > 0 else 0
                    N = routes[r, i + g] if i + g < m else 0
                    f0, f1 = routes[r, i], routes[r, i + g - 1]
                    gain = d[P, f0] + d[f1, N] - d[P, N]
                    if gain <= 1e-6:
                        continue
                    mw = 0
                    for p in range(m):
                        if p < i or p >= i + g:
                            sw[mw] = routes[r, p]
                            mw += 1
                    for k in range(mw + 1):
                        if k == i:
                            continue
                        A = sw[k - 1] if k > 0 else 0
                        Bn = sw[k] if k < mw else 0
                        if d[A, f0] + d[f1, Bn] - d[A, Bn] - gain < -1e-6:
                            z = 0
                            for p in range(k):
                                sa[z] = sw[p]
                                z += 1
                            for p in range(g):
                                sa[z] = routes[r, i + p]
                                z += 1
                            for p in range(k, mw):
                                sa[z] = sw[p]
                                z += 1
                            ok, c, _ = simulate(sa, m, ins, cfg[0], cfg[1], bt2, y2, dl2)
                            if ok and c < rc[r] - 1e-6:
                                _write_route(st, ins, r, sa, m, cfg)
                                again = True
                                break
                    if again:
                        break
            if again:
                improved = True
    return improved


@njit(cache=True)
def ls_exchange(st, ins, cfg, kn, sa, sb, bt2, y2, dl2):
    """Swap a customer u with one of its kn nearest customers in another route, first improvement."""
    routes, rl, ld, rc, where = st[0], st[1], st[4], st[5], st[6]
    d, dem, cap, adj, n = ins[0], ins[1], ins[5], ins[6], ins[8]
    improved = False
    order = np.random.permutation(n) + 1
    kk = min(kn, adj.shape[1])
    for ii in range(n):
        u = order[ii]
        for k in range(kk):
            v = adj[u - 1, k]
            r1, r2 = where[u], where[v]
            if r1 < 0 or r2 < 0 or r1 == r2:
                continue
            if ld[r1] - dem[u] + dem[v] > cap + EPS or ld[r2] - dem[v] + dem[u] > cap + EPS:
                continue
            i = _pos_of(routes, rl, r1, u)
            j = _pos_of(routes, rl, r2, v)
            m1, m2 = rl[r1], rl[r2]
            pu = routes[r1, i - 1] if i > 0 else 0
            nu = routes[r1, i + 1] if i + 1 < m1 else 0
            pv = routes[r2, j - 1] if j > 0 else 0
            nv = routes[r2, j + 1] if j + 1 < m2 else 0
            if d[pu, v] + d[v, nu] - d[pu, u] - d[u, nu] + d[pv, u] + d[u, nv] - d[pv, v] - d[v, nv] > -1e-6:
                continue
            for p in range(m1):
                sa[p] = routes[r1, p]
            sa[i] = v
            ok1, c1, _ = simulate(sa, m1, ins, cfg[0], cfg[1], bt2, y2, dl2)
            if not ok1:
                continue
            for p in range(m2):
                sb[p] = routes[r2, p]
            sb[j] = u
            ok2, c2, _ = simulate(sb, m2, ins, cfg[0], cfg[1], bt2, y2, dl2)
            if not ok2 or c1 + c2 >= rc[r1] + rc[r2] - 1e-6:
                continue
            _write_route(st, ins, r1, sa, m1, cfg)
            _write_route(st, ins, r2, sb, m2, cfg)
            improved = True
    return improved


@njit(cache=True)
def ls_station(st, ins, cfg, sa, sw, bt2, y2, dl2, max_sim):
    """Re-place each station visit: drop it, then insert the best station (3 cheapest per arc, energy pre-filter,
    exact simulation in order of detour) on any arc of the merged charge segment. First improvement."""
    routes, rl, rc = st[0], st[1], st[5]
    d, B, h, isst, arcst = ins[0], ins[9], ins[11], ins[12], ins[13]
    improved = False
    for r in range(rl.shape[0]):
        p = 0
        while p < rl[r]:
            m = rl[r]
            if not isst[routes[r, p]]:
                p += 1
                continue
            mw = 0
            for z in range(m):
                if z != p:
                    sw[mw] = routes[r, z]
                    mw += 1
            lo = p
            while lo > 0 and not isst[sw[lo - 1]]:
                lo -= 1
            hi = p
            while hi < mw and not isst[sw[hi]]:
                hi += 1
            na = hi - lo + 1
            vv = np.empty(na + 1, np.int64)
            for a in range(na + 1):
                if a == 0:
                    vv[a] = sw[lo - 1] if lo > 0 else 0
                else:
                    vv[a] = sw[lo + a - 1] if lo + a - 1 < mw else 0
            cum = np.zeros(na + 1)
            for a in range(1, na + 1):
                cum[a] = cum[a - 1] + h * d[vv[a - 1], vv[a]]
            etot = cum[na]
            det = np.full(3 * na, INF)
            for a in range(na):
                for z3 in range(3):
                    sn = arcst[vv[a], vv[a + 1], z3]
                    if cum[a] + h * d[vv[a], sn] <= B + EPS and h * d[sn, vv[a + 1]] + etot - cum[a + 1] <= B + EPS:
                        det[3 * a + z3] = d[vv[a], sn] + d[sn, vv[a + 1]] - d[vv[a], vv[a + 1]]
            oa = np.argsort(det)
            moved = False
            for t in range(min(3 * na, max_sim)):
                ia = oa[t]
                if det[ia] >= INF:
                    break
                q = lo + ia // 3
                sn = arcst[vv[ia // 3], vv[ia // 3 + 1], ia % 3]
                z = 0
                for x in range(mw + 1):
                    if x == q:
                        sa[z] = sn
                        z += 1
                    if x < mw:
                        sa[z] = sw[x]
                        z += 1
                ok, c, _ = simulate(sa, z, ins, cfg[0], cfg[1], bt2, y2, dl2)
                if ok:
                    if c < rc[r] - 1e-6:
                        _write_route(st, ins, r, sa, z, cfg)
                        moved = True
                    break                       # cheapest feasible re-placement found (better or not)
            if moved:
                improved = True
                p = 0                           # route changed: rescan it
            else:
                p += 1
    return improved


@njit(cache=True)
def local_search(st, ins, cfg, cnt, wk, kn, max_pass):
    L = st[0].shape[1]
    sa = np.zeros(L + 4, np.int32)
    sb = np.zeros(L + 4, np.int32)
    sw = np.zeros(L + 4, np.int32)
    sx = np.zeros(L + 5, np.int32)
    sy = np.zeros(L + 5, np.int32)
    bt2, y2, dl2 = np.zeros(L + 5), np.zeros(L + 5), np.zeros(L + 5)
    for _ in range(max_pass):
        imp = ls_two_opt_star(st, ins, cfg, wk, kn, sa, sb, sx, sy, bt2, y2, dl2)
        imp = ls_relocate(st, ins, cfg, cnt, wk, kn) or imp
        imp = ls_exchange(st, ins, cfg, kn, sa, sb, bt2, y2, dl2) or imp
        imp = ls_intra(st, ins, cfg, sa, sw, bt2, y2, dl2) or imp
        imp = ls_station(st, ins, cfg, sa, sw, bt2, y2, dl2, 8) or imp
        if not imp:
            break


# ============================================================================ ejection-pool route minimization
# (Nagata & Braysy 2009, adapted to recharging stations; prereg-v3)
@njit(cache=True)
def _sched_slack(ins, w, mw, bt, dl, dep, fsl):
    """Departure times and forward time slack of sequence w[:mw] from its schedule bt, dl (after simulate)."""
    d, l, s, g, isst = ins[0], ins[3], ins[4], ins[10], ins[12]
    fsl[mw] = l[0] - bt[mw]
    for p in range(mw - 1, -1, -1):
        c = w[p]
        nx = w[p + 1] if p + 1 < mw else 0
        dep[p] = bt[p] + (g * dl[p] if isst[c] else s[c])
        wait = max(0.0, bt[p + 1] - (dep[p] + d[c, nx]))
        fsl[p] = min(l[c] - bt[p], wait + fsl[p + 1])


@njit(cache=True)
def _cheapest_feasible_pos(ins, cfg, w, mw, v, seq, bt, y, dl, dep, fsl, det, okpos):
    """Cheapest position of v in w[:mw] that is feasible under the configured policy (no station added). O(1)
    time-window pre-filter from the schedule of w (a necessary condition), then exact simulation by detour."""
    d, e, l, s = ins[0], ins[2], ins[3], ins[4]
    ok, _, _ = simulate(w, mw, ins, cfg[0], cfg[1], bt, y, dl)
    if not ok:
        ok, _, _ = simulate(w, mw, ins, cfg[0], P_SLACK, bt, y, dl)
        if not ok:
            return INF, -1
    _sched_slack(ins, w, mw, bt, dl, dep, fsl)
    nn = 0
    for pos in range(mw + 1):
        prev = w[pos - 1] if pos > 0 else 0
        nx = w[pos] if pos < mw else 0
        depp = dep[pos - 1] if pos > 0 else 0.0
        bu = max(depp + d[prev, v], e[v])
        if bu > l[v] + EPS:
            continue
        bn = bu + s[v] + d[v, nx]
        if pos < mw:
            bn = max(bn, e[nx])
        if bn - bt[pos] > fsl[pos] + EPS:
            continue
        det[nn] = d[prev, v] + d[v, nx] - d[prev, nx]
        okpos[nn] = pos
        nn += 1
    if nn == 0:
        return INF, -1
    order = np.argsort(det[:nn])
    for t in range(nn):
        pos = okpos[order[t]]
        z = 0
        for x in range(mw + 1):
            if x == pos:
                seq[z] = v
                z += 1
            if x < mw:
                seq[z] = w[x]
                z += 1
        ok, c, _ = simulate(seq, z, ins, cfg[0], cfg[1], bt, y, dl)
        if ok:
            return c, pos
    return INF, -1


@njit(cache=True)
def _eject_search(st, ins, v, pen, kmax, kn, cfg, out_seq, out_ej):
    """Insert v into a route holding one of its kn nearest customers after ejecting at most kmax of that route's
    customers, minimising the sum of their penalty counters (ties: route distance). Returns (route, new length,
    number ejected), route = -1 if no such insertion; out_seq holds the new route, out_ej the ejected customers."""
    routes, rl, ld, where = st[0], st[1], st[4], st[6]
    dem, cap, adj, n = ins[1], ins[5], ins[6], ins[8]
    R = rl.shape[0]
    L = routes.shape[1]
    w = np.empty(L + 4, np.int32)
    seq = np.empty(L + 4, np.int32)
    bt, y, dl = np.empty(L + 5), np.empty(L + 5), np.empty(L + 5)
    dep, fsl, det = np.empty(L + 5), np.empty(L + 5), np.empty(L + 5)
    okpos = np.empty(L + 5, np.int64)
    cpos = np.empty(L, np.int64)
    skip = np.empty(kmax, np.int64)
    cand = np.zeros(R, np.bool_)
    for k in range(min(kn, adj.shape[1])):
        rv = where[adj[v - 1, k]]
        if rv >= 0:
            cand[rv] = True
    bestP, bestC, best_r, best_len, best_nej = INF, INF, -1, 0, 0
    for r in range(R):
        if not cand[r] or rl[r] == 0:
            continue
        m = rl[r]
        nc = 0
        for p in range(m):
            if routes[r, p] <= n:
                cpos[nc] = p
                nc += 1
        kr = kmax if nc <= EP_LONG else min(kmax, 2)    # triples only in short routes: C(nc, 3) explodes beyond
        for k in range(1, kr + 1):
            if k > nc:
                break
            idx = np.arange(k)
            while True:
                P, dsum = 0.0, 0.0
                for j in range(k):
                    u = routes[r, cpos[idx[j]]]
                    P += pen[u]
                    dsum += dem[u]
                if P <= bestP and ld[r] - dsum + dem[v] <= cap + EPS:
                    for j in range(k):
                        skip[j] = cpos[idx[j]]
                    mw, jj = 0, 0
                    for p in range(m):
                        if jj < k and p == skip[jj]:
                            jj += 1
                            continue
                        w[mw] = routes[r, p]
                        mw += 1
                    c, pos = _cheapest_feasible_pos(ins, cfg, w, mw, v, seq, bt, y, dl, dep, fsl, det, okpos)
                    if pos >= 0 and (P < bestP or c < bestC):
                        bestP, bestC, best_r, best_nej = P, c, r, k
                        z = 0
                        for x in range(mw + 1):
                            if x == pos:
                                out_seq[z] = v
                                z += 1
                            if x < mw:
                                out_seq[z] = w[x]
                                z += 1
                        best_len = z
                        for j in range(k):
                            out_ej[j] = routes[r, cpos[idx[j]]]
                j = k - 1
                while j >= 0 and idx[j] == nc - k + j:
                    j -= 1
                if j < 0:
                    break
                idx[j] += 1
                for jj in range(j + 1, k):
                    idx[jj] = idx[jj - 1] + 1
    return best_r, best_len, best_nej


@njit(cache=True)
def _perturb(st, ins, cfg, cnt, wk, irand, kn):
    """irand random feasible relocations (customer to a route of one of its kn nearest customers, cheapest feasible
    position, stations on demand), accepted whatever their cost: diversification between ejections."""
    rl, where = st[1], st[6]
    adj, n = ins[6], ins[8]
    buf, bt, yy, dd, cp, cc = wk
    kk = min(kn, adj.shape[1])
    for _ in range(irand):
        u = 1 + int(np.random.random() * n)
        r0 = where[u]
        if r0 < 0:
            continue
        r = where[adj[u - 1, int(np.random.random() * kk)]]
        if r < 0 or r == r0:
            continue
        c, p, q, sn = best_in_route(st, ins, u, r, 0.0, cfg, cnt, buf, bt, yy, dd, cp, cc)
        if c >= INF:
            continue
        remove_cust(st, ins, u, cfg)
        insert_at(st, ins, r, p, u, q, sn, cfg)
        if rl[r0] > 0:
            clean_stations(st, ins, r0, cfg, buf, bt, yy, dd)


@njit(cache=True)
def run_reduction_ep(st, bst, ins, n_iter, cfg, wk, kmax, irand, kn):
    """Route minimisation with an ejection pool: remove the shortest route, then reinsert the pooled customers
    one at a time (LIFO): a random feasible insertion if one exists, otherwise the insertion that ejects the
    customers with the smallest sum of penalty counters (the counter of a customer grows each time it cannot be
    inserted), followed by a perturbation. When the pool empties, the solution has one route fewer and the next
    route is removed. n_iter bounds the number of customers taken from the pool. On return st = bst = the best
    complete solution. Returns the size of the pool left (0 = the last attempt succeeded)."""
    n = ins[8]
    rl, where = st[1], st[6]
    R = rl.shape[0]
    L = st[0].shape[1]
    buf, bt, yy, dd, cp, cc = wk
    cnt = np.zeros(2, np.int64)
    ep = np.empty(n + 1, np.int32)
    pen = np.ones(n + 1)
    bank = np.empty(n, np.int32)
    out_seq = np.empty(L + 4, np.int32)
    out_ej = np.empty(max(kmax, 1), np.int32)
    copy_state(bst, st)
    ne = _bank_route(st, ins, bank, cfg)
    for i in range(ne):
        ep[i] = bank[i]
    it = 0
    while it < n_iter:
        if ne == 0:
            copy_state(bst, st)
            pen[:] = 1.0
            ne = _bank_route(st, ins, bank, cfg)
            if ne == 0:
                break
            for i in range(ne):
                ep[i] = bank[i]
            continue
        it += 1
        ne -= 1
        v = ep[ne]
        nf, pr, pc, pp, pq, ps = 0, -1, INF, -1, -1, -1
        for r in range(R):
            if rl[r] == 0:
                continue
            c, p, q, sn = best_in_route(st, ins, v, r, 0.0, cfg, cnt, buf, bt, yy, dd, cp, cc)
            if c < INF:
                nf += 1
                if np.random.random() * nf < 1.0:
                    pr, pc, pp, pq, ps = r, c, p, q, sn
        if pr >= 0:
            insert_at(st, ins, pr, pp, v, pq, ps, cfg)
            continue
        pen[v] += 1.0
        r, ln, nej = _eject_search(st, ins, v, pen, kmax, kn, cfg, out_seq, out_ej)
        if r >= 0:
            _write_route(st, ins, r, out_seq, ln, cfg)
            for j in range(nej):
                where[out_ej[j]] = -1
                ep[ne] = out_ej[j]
                ne += 1
            clean_stations(st, ins, r, cfg, buf, bt, yy, dd)
        else:
            for j in range(ne, 0, -1):
                ep[j] = ep[j - 1]
            ep[0] = v
            ne += 1
        _perturb(st, ins, cfg, cnt, wk, irand, kn)
    if ne > 0:
        copy_state(st, bst)
    else:
        copy_state(bst, st)
    return ne


@njit(cache=True)
def squeeze(st, ins, nv_target, n_pops, kmax, kn, cfg, wk):
    """Bring a repaired candidate that needed extra routes back to nv_target routes: pool the customers of its
    shortest routes, then reinsert them one at a time (LIFO), at the cheapest feasible position if there is one,
    otherwise by the ejection-pool insertion (Nagata & Braysy 2009) that ejects at most kmax customers with the
    smallest penalty counters; no perturbation. At most n_pops pool removals. Returns True if st is complete with
    at most nv_target routes; otherwise st is incomplete and must be discarded."""
    n = ins[8]
    rl, where = st[1], st[6]
    R = rl.shape[0]
    L = st[0].shape[1]
    buf, bt, yy, dd, cp, cc = wk
    cnt = np.zeros(2, np.int64)
    ep = np.empty(n + 1, np.int32)
    pen = np.ones(n + 1)
    bank = np.empty(n, np.int32)
    out_seq = np.empty(L + 4, np.int32)
    out_ej = np.empty(max(kmax, 1), np.int32)
    ne = 0
    while nv_td(st)[0] > nv_target:
        nb = _bank_route(st, ins, bank, cfg)
        if nb == 0:
            break
        for i in range(nb):
            ep[ne] = bank[i]
            ne += 1
    it = 0
    while ne > 0 and it < n_pops:
        it += 1
        ne -= 1
        v = ep[ne]
        bc, br, bp, bq, bs = INF, -1, -1, -1, -1
        for r in range(R):
            if rl[r] == 0:
                continue
            c, p, q, sn = best_in_route(st, ins, v, r, 0.0, cfg, cnt, buf, bt, yy, dd, cp, cc)
            if c < bc:
                bc, br, bp, bq, bs = c, r, p, q, sn
        if br >= 0:
            insert_at(st, ins, br, bp, v, bq, bs, cfg)
            continue
        pen[v] += 1.0
        r, ln, nej = _eject_search(st, ins, v, pen, kmax, kn, cfg, out_seq, out_ej)
        if r >= 0:
            _write_route(st, ins, r, out_seq, ln, cfg)
            for j in range(nej):
                where[out_ej[j]] = -1
                ep[ne] = out_ej[j]
                ne += 1
            clean_stations(st, ins, r, cfg, buf, bt, yy, dd)
        else:
            for j in range(ne, 0, -1):
                ep[j] = ep[j - 1]
            ep[0] = v
            ne += 1
    return ne == 0


# ============================================================================ ALNS loops
@njit(cache=True)
def sample(p):
    u = np.random.random()
    c = 0.0
    for i in range(p.shape[0]):
        c += p[i]
        if u < c:
            return i
    return p.shape[0] - 1


@njit(cache=True)
def run_segment(st, bst, cst, ins, K, pD, pR, qmin, qmax, sc, uses, succ, scores, rem, unpl, eta, cfg, cnt, wk):
    tau, stag = sc[0], sc[2]
    cool = sc[1]
    f_cur = fval(st)
    f_best = fval(bst)
    # local search (prereg-v3): sc[5] mode (0 off, 1 new best, 2 within sc[6] * TD_best of the best, 3 all),
    # sc[7] neighbours, sc[8] passes
    ls_mode = int(sc[5]) if sc.shape[0] > 8 else 0
    # squeeze: sc[9] pool removals (0 off), sc[10] ejected customers at most
    sq_pops = int(sc[9]) if sc.shape[0] > 10 else 0
    sq_k = int(sc[10]) if sc.shape[0] > 10 else 1
    cnt_ls = np.zeros(2, np.int64)
    td_best = f_best - OMEGA * nv_td(bst)[0]
    nv_cur = nv_td(st)[0]
    for _ in range(K):
        copy_state(cst, st)
        di = sample(pD)
        ri = sample(pR)
        q = qmin + int(np.random.random() * (qmax - qmin + 1))
        k = destroy(di, cst, ins, q, rem, cfg, wk)
        nu = repair(cst, ins, rem, k, ri, True, eta, unpl, cfg, cnt, wk)
        uses[di] += 1
        uses[N_D + ri] += 1
        stag += 1.0
        if nu == 0 and sq_pops > 0 and nv_td(cst)[0] > nv_cur:
            if not squeeze(cst, ins, nv_cur, sq_pops, sq_k, int(sc[7]), cfg, wk):
                nu = 1                          # still needs an extra route: discarded (no local search)
        if nu == 0:
            f_new = fval(cst)
            if ls_mode == 3 or (ls_mode == 2 and f_new < f_best + sc[6] * td_best) or (ls_mode == 1 and f_new < f_best):
                local_search(cst, ins, cfg, cnt_ls, wk, int(sc[7]), int(sc[8]))
                f_new = fval(cst)
            score = 0.0
            acc = False
            if f_new < f_best - 1e-7:
                copy_state(bst, cst)
                f_best = f_new
                td_best = f_best - OMEGA * nv_td(bst)[0]
                score, stag, acc = SIG1, 0.0, True
            elif f_new < f_cur - 1e-7:
                score, acc = SIG2, True
            else:
                acc = np.random.random() < np.exp((f_cur - f_new) / tau)
                if acc and f_new > f_cur + 1e-7:
                    score = SIG3
            if f_new < f_cur - 1e-7:
                succ[di] += 1
                succ[N_D + ri] += 1
            scores[di] += score
            scores[N_D + ri] += score
            if acc:
                copy_state(st, cst)
                f_cur = f_new
                nv_cur = nv_td(st)[0]
        tau *= cool
    sc[0], sc[2], sc[3], sc[4] = tau, stag, f_cur, f_best


@njit(cache=True)
def _bank_route(st, ins, bank, cfg):
    routes, rl = st[0], st[1]
    n = ins[8]
    best, bk = -1, INF
    for r in range(rl.shape[0]):
        if rl[r] > 0:
            key = rl[r] + 0.5 * np.random.random()
            if key < bk:
                bk, best = key, r
    if best < 0:
        return 0
    nb = 0
    for i in range(rl[best]):
        c = routes[best, i]
        if c <= n:
            bank[nb] = c
            nb += 1
    rl[best] = 0
    for i in range(nb):
        st[6][bank[i]] = -1
    rebuild(st, ins, best, cfg)
    return nb


@njit(cache=True)
def run_reduction(st, bst, cst, ins, n_iter, qlo, qhi, rem, unpl, eta, tau, cfg, cnt, wk):
    n = ins[8]
    bank = np.empty(n, np.int32)
    copy_state(bst, st)
    nb = _bank_route(st, ins, bank, cfg)
    for _ in range(n_iter):
        if nb == 0:
            copy_state(bst, st)
            nb = _bank_route(st, ins, bank, cfg)
            if nb == 0:
                break
        copy_state(cst, st)
        di = int(np.random.random() * N_D)
        ri = int(np.random.random() * N_R)
        q = qlo + int(np.random.random() * (qhi - qlo + 1))
        k = destroy(di, cst, ins, q, rem, cfg, wk)
        for i in range(nb):
            rem[k + i] = bank[i]
        nu = repair(cst, ins, rem, k + nb, ri, False, eta, unpl, cfg, cnt, wk)
        if nu < nb:
            acc = True
        elif nu == nb:
            acc = np.random.random() < np.exp((nv_td(st)[1] - nv_td(cst)[1]) / tau)
        else:
            acc = False
        if acc:
            copy_state(st, cst)
            nb = nu
            for i in range(nu):
                bank[i] = unpl[i]
    if nb == 0:
        copy_state(bst, st)
    return nb


# ============================================================================ RL features
NODE_DYN = 9


@njit(cache=True)
def node_dyn(st, ins, out):
    """out[N, 9]: wait/H, slack/H, FTS/H, cumulative load ratio, position ratio, routed flag (customers);
    charge on arrival / B (customers and stations), energy slack (B - segment energy) / B, recharged amount / B
    (stations, summed over visits)."""
    routes, rl, bt, fs, y, dl, ae = st[0], st[1], st[2], st[3], st[7], st[8], st[9]
    d, dem, l, s, cap, n, B, g, isst = ins[0], ins[1], ins[3], ins[4], ins[5], ins[8], ins[9], ins[10], ins[12]
    H = l[0]
    out[:] = 0.0
    for r in range(rl.shape[0]):
        m = rl[r]
        dep, prev, cum = 0.0, 0, 0.0
        for p in range(m):
            c = routes[r, p]
            if c <= n:
                cum += dem[c]
                out[c, 0] = (bt[r, p] - (dep + d[prev, c])) / H
                out[c, 1] = (l[c] - bt[r, p]) / H
                out[c, 2] = fs[r, p] / H
                out[c, 3] = cum / cap
                out[c, 4] = (p + 1.0) / m
                out[c, 5] = 1.0
                dep = bt[r, p] + s[c]
            else:
                out[c, 5] = 1.0
                out[c, 8] += dl[r, p] / B
                dep = bt[r, p] + g * dl[r, p]
            out[c, 6] = y[r, p] / B
            out[c, 7] = (B - ae[r, p]) / B
            prev = c


@njit(cache=True)
def energy_globals(st, ins, out):
    """out[3]: share of routes with a station, station visits per route, mean charge at the depot return / B."""
    routes, rl, y = st[0], st[1], st[7]
    n, B = ins[8], ins[9]
    nr, ws, vis, ret = 0, 0, 0, 0.0
    for r in range(rl.shape[0]):
        m = rl[r]
        if m == 0:
            continue
        nr += 1
        k = 0
        for p in range(m):
            if routes[r, p] > n:
                k += 1
        vis += k
        if k > 0:
            ws += 1
        ret += y[r, m] / B
    nr = max(nr, 1)
    out[0] = ws / nr
    out[1] = vis / nr
    out[2] = ret / nr


@njit(cache=True)
def sol_edges(st, src, dst):
    routes, rl = st[0], st[1]
    k = 0
    for r in range(rl.shape[0]):
        m = rl[r]
        if m == 0:
            continue
        prev = 0
        for p in range(m + 1):
            c = routes[r, p] if p < m else 0
            src[k], dst[k] = prev, c
            src[k + 1], dst[k + 1] = c, prev
            k += 2
            prev = c
    return k
