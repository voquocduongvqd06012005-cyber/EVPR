"""Numba kernels for the EVRPTW ALNS (hard time windows + battery).

Full-recharge model: every station visit recharges the battery to *bcap*.
Charging time at a station = (bcap − batt_arrive) / crate.

Solution state  ``st = (routes, rl, bt, fs, ld, rc, where, batt, mbf)``:
    routes int32[R, L]      nodes visited (customers + stations), 0-padded
    rl     int32[R]          number of nodes per route
    bt     float64[R, L+1]   begin-of-service time; bt[r, rl[r]] = depot return
    fs     float64[R, L+1]   forward time slack (Savelsbergh 1992)
    ld     float64[R]        route cargo load (customer demand only)
    rc     float64[R]        route distance
    where  int32[N+1]        route of each node, −1 if unrouted
    batt   float64[R, L+1]   battery on departure (after charging); batt[r,rl[r]] = arrival at depot
    mbf    float64[R, L+1]   min battery forward within the recharge segment (for O(1) insertion check)

Instance  ``ins = (d, dem, e, l, s, cap, adj, dmax, erate, bcap, crate, is_sta, n_cust)``
"""
import numpy as np
from numba import njit

OMEGA = 1e4
INF = 1e18
EPS = 1e-9
BIG = 1e7
SIG1, SIG2, SIG3 = 33.0, 9.0, 13.0
N_D, N_R = 6, 3   # 6 destroy, 3 repair operators


# ======================================================================= rng
@njit(cache=True)
def seed_rng(s):
    np.random.seed(s)


# ======================================================================= state helpers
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


@njit(cache=True)
def rebuild(st, ins, r):
    """Recompute bt, fs, ld, rc, where, batt, mbf for route *r*."""
    routes, rl, bt, fs, ld, rc, where, batt, mbf = st
    d  = ins[0]
    dem = ins[1]
    e  = ins[2]
    l  = ins[3]
    s  = ins[4]
    # cap = ins[5]  (not needed here)
    # adj = ins[6], dmax = ins[7]
    erate = ins[8]
    bcap  = ins[9]
    crate = ins[10]
    is_sta = ins[11]
    # n_cust = ins[12]

    n = rl[r]
    if n == 0:
        bt[r, 0]  = 0.0
        fs[r, 0]  = l[0]
        ld[r]     = 0.0
        rc[r]     = 0.0
        batt[r, 0] = bcap
        mbf[r, 0]  = bcap
        return

    # ---- forward pass: bt, batt, ld, rc, where ----
    prev   = 0
    dep    = 0.0        # departure time from previous node
    load   = 0.0
    cost   = 0.0
    cur_b  = bcap       # battery when leaving depot

    for p in range(n):
        c = routes[r, p]
        travel = d[prev, c]
        arr    = dep + travel
        b_arr  = cur_b - erate * travel          # battery on arrival

        b_svc  = max(arr, e[c])                  # begin service / charging
        bt[r, p] = b_svc

        if is_sta[c]:
            chrg_t  = max(0.0, (bcap - b_arr) / crate)
            dep     = b_svc + chrg_t
            cur_b   = bcap
        else:
            dep   = b_svc + s[c]
            cur_b = b_arr
            load += dem[c]

        batt[r, p] = cur_b                       # battery on departure
        cost      += travel
        where[c]   = r
        prev       = c

    # depot return
    back_t    = d[prev, 0]
    bt[r, n]  = dep + back_t
    cost     += back_t
    ld[r]     = load
    rc[r]     = cost
    batt[r, n] = cur_b - erate * back_t          # battery arriving at depot

    # ---- backward pass: fs (time), mbf (battery) ----
    fs[r, n] = l[0] - bt[r, n]

    # mbf: minimum battery‐arrival from position p onward within the same
    # recharge segment.  A station at position p resets the segment.
    seg_min = batt[r, n]                          # depot-return battery
    mbf[r, n] = seg_min

    for p in range(n - 1, -1, -1):
        c   = routes[r, p]
        nxt = routes[r, p + 1] if p + 1 < n else 0

        # --- time slack ---
        if is_sta[c]:
            # effective service time at station  (must recompute arrival battery)
            if p == 0:
                b_arr_p = bcap - erate * d[0, c]
            else:
                b_arr_p = batt[r, p - 1] - erate * d[routes[r, p - 1], c]
            eff_s = max(0.0, (bcap - b_arr_p) / crate)
        else:
            eff_s = s[c]
        wait = bt[r, p + 1] - (bt[r, p] + eff_s + d[c, nxt])
        if wait < 0.0:
            wait = 0.0
        fs[r, p] = min(l[c] - bt[r, p], wait + fs[r, p + 1])

        # --- battery forward minimum ---
        # battery arriving at position (p+1) from p
        nxt_ba = batt[r, p] - erate * d[c, nxt]
        seg_min = min(nxt_ba, seg_min)
        mbf[r, p] = seg_min

        # if c is a station, the segment before it is independent
        if is_sta[c]:
            if p == 0:
                seg_min = bcap - erate * d[0, c]
            else:
                seg_min = batt[r, p - 1] - erate * d[routes[r, p - 1], c]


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


# ======================================================================= insert / remove
@njit(cache=True)
def insert_at(st, ins, r, p, u):
    routes, rl = st[0], st[1]
    n = rl[r]
    for k in range(n, p, -1):
        routes[r, k] = routes[r, k - 1]
    routes[r, p] = u
    rl[r] = n + 1
    rebuild(st, ins, r)


@njit(cache=True)
def remove_node(st, ins, u):
    """Remove any node (customer or station) from its route."""
    routes, rl, where = st[0], st[1], st[6]
    r = where[u]
    if r < 0:
        return
    n = rl[r]
    p = 0
    while routes[r, p] != u:
        p += 1
    for k in range(p, n - 1):
        routes[r, k] = routes[r, k + 1]
    routes[r, n - 1] = 0
    rl[r] = n - 1
    where[u] = -1

    # If route has no customers left (only stations), clear all remaining stations
    n_cust = ins[12]
    has_cust = False
    for k in range(rl[r]):
        if routes[r, k] <= n_cust:
            has_cust = True
            break
    if not has_cust and rl[r] > 0:
        for k in range(rl[r]):
            where[routes[r, k]] = -1
            routes[r, k] = 0
        rl[r] = 0

    rebuild(st, ins, r)


@njit(cache=True)
def load_routes(st, ins, rid, rcust):
    """Fill state from flat arrays: node rcust[i] is in route rid[i]."""
    routes, rl, where = st[0], st[1], st[6]
    routes[:] = 0
    rl[:] = 0
    where[:] = -1
    for i in range(rcust.shape[0]):
        r = rid[i]
        routes[r, rl[r]] = rcust[i]
        rl[r] += 1
    for r in range(rl.shape[0]):
        rebuild(st, ins, r)


# ======================================================================= insertion feasibility
@njit(cache=True)
def is_insert_feasible(routes, rl, r, p, u, ins):
    """Exact verification that inserting node u at position p in route r is feasible."""
    d, dem, e, l, s, cap, adj, dmax, erate, bcap, crate, is_sta, n_cust = ins
    n = rl[r]
    load = dem[u]
    for k in range(n):
        c = routes[r, k]
        if not is_sta[c]:
            load += dem[c]
    if load > cap + 1e-7:
        return False

    t = 0.0
    b = bcap
    prev = 0
    for k in range(n + 1):
        c = u if k == p else (routes[r, k] if k < p else routes[r, k - 1])
        dist = d[prev, c]
        b -= erate * dist
        if b < -1e-7:
            return False
        t = max(t + dist, e[c])
        if t > l[c] + 1e-7:
            return False
        if is_sta[c]:
            t += max(0.0, (bcap - b) / crate)
            b = bcap
        else:
            t += s[c]
        prev = c
    dist = d[prev, 0]
    if b - erate * dist < -1e-7 or t + dist > l[0] + 1e-7:
        return False
    return True


@njit(cache=True)
def best_in_route(st, ins, u, r, noise_amp):
    """Cheapest feasible position for customer *u* in route *r*.

    Checks capacity, time windows (via forward time slack) and battery
    (via minimum-battery-forward).  Returns ``(cost, position)`` or
    ``(INF, -1)``.
    """
    routes, rl, bt, fs, ld = st[0], st[1], st[2], st[3], st[4]
    batt_a, mbf_a = st[7], st[8]
    d   = ins[0]
    dem = ins[1]
    e   = ins[2]
    l   = ins[3]
    s   = ins[4]
    cap = ins[5]
    erate = ins[8]
    bcap  = ins[9]
    is_sta = ins[11]

    n = rl[r]
    if ld[r] + dem[u] > cap or n >= routes.shape[1] - 2:
        return INF, -1

    best, bp = INF, -1
    prev = 0
    dep  = 0.0

    for p in range(n + 1):
        if p > 0:
            prev = routes[r, p - 1]
            # departure time from prev (need effective service time)
            if is_sta[prev]:
                if p - 1 == 0:
                    ba_prev = bcap - erate * d[0, prev]
                else:
                    ba_prev = batt_a[r, p - 2] - erate * d[routes[r, p - 2], prev]
                eff_s = max(0.0, (bcap - ba_prev) / ins[10])
            else:
                eff_s = s[prev]
            dep = bt[r, p - 1] + eff_s

        nxt = routes[r, p] if p < n else 0

        # --- time-window feasibility (O(1) via forward slack) ---
        bu = max(dep + d[prev, u], e[u])
        if bu > l[u]:
            continue
        du = bu + s[u]                             # u is always a customer
        if p < n:
            bn = max(du + d[u, nxt], e[nxt])
        else:
            bn = du + d[u, 0]
        push = bn - (bt[r, p] if p < n else (dep + d[prev, 0]))
        if p < n and is_sta[nxt]:
            delta_e_chrg = erate * (d[prev, u] + d[u, nxt] - d[prev, nxt])
            if delta_e_chrg > 0.0:
                push += delta_e_chrg / ins[10]     # crate
        if p < n and push > fs[r, p] + EPS:
            continue

        # --- battery feasibility (O(1) via mbf) ---
        delta_e = erate * (d[prev, u] + d[u, nxt] - d[prev, nxt])
        if p < n:
            if not is_sta[nxt] and delta_e > mbf_a[r, p] + EPS:
                continue
        else:
            # inserting at the end: check depot return
            batt_depot_old = batt_a[r, n]          # current depot-return battery
            if batt_depot_old - delta_e < -EPS:
                continue
        # also check arrival battery at u
        if p == 0:
            batt_at_u = bcap - erate * d[0, u]
        else:
            batt_at_u = batt_a[r, p - 1] - erate * d[prev, u]
        if batt_at_u < -EPS:
            continue
        # check arrival battery at nxt
        batt_arr_nxt = batt_at_u - erate * d[u, nxt]
        if batt_arr_nxt < -EPS:
            continue

        # --- cost ---
        c = d[prev, u] + d[u, nxt] - d[prev, nxt]
        if noise_amp > 0.0:
            c += noise_amp * (2.0 * np.random.random() - 1.0)
        if c < best:
            if is_insert_feasible(routes, rl, r, p, u, ins):
                best, bp = c, p

    return best, bp


@njit(cache=True)
def _fill_column(st, ins, rem, placed, m, cost_c, pos_c, r, noise_amp):
    pen = OMEGA if st[1][r] == 0 else 0.0
    for i in range(m):
        if placed[i]:
            continue
        c, p = best_in_route(st, ins, rem[i], r, noise_amp)
        cost_c[i, r] = c + pen if c < INF else c
        pos_c[i, r] = p


@njit(cache=True)
def repair(st, ins, rem, m, mode, allow_new, eta, unpl):
    """Insert rem[:m] customers.  mode 0=greedy, 1=regret-3, 2=noisy greedy.

    Returns the number of customers that could not be inserted.
    """
    rl = st[1]
    R = rl.shape[0]
    noise_amp = eta * ins[7] if mode == 2 else 0.0
    cost_c = np.full((m, R), INF)
    pos_c  = np.full((m, R), -1, np.int32)
    placed = np.zeros(m, np.bool_)
    empty_r = -1
    if allow_new:
        for r in range(R):
            if rl[r] == 0:
                empty_r = r
                break
    for r in range(R):
        if rl[r] > 0 or r == empty_r:
            _fill_column(st, ins, rem, placed, m, cost_c, pos_c, r, noise_amp)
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
        insert_at(st, ins, br, pos_c[bi, br], rem[bi])
        placed[bi] = True
        nleft -= 1
        _fill_column(st, ins, rem, placed, m, cost_c, pos_c, br, noise_amp)
        if allow_new and br == empty_r:
            empty_r = -1
            for r in range(R):
                if rl[r] == 0:
                    empty_r = r
                    break
            if empty_r >= 0:
                _fill_column(st, ins, rem, placed, m, cost_c, pos_c,
                             empty_r, noise_amp)
    k = 0
    for i in range(m):
        if not placed[i]:
            unpl[k] = rem[i]
            k += 1
    return k


# ======================================================================= destroy operators
@njit(cache=True)
def _routed_customers(st, n_cust, cand):
    """Collect routed *customers* only (not stations)."""
    where = st[6]
    m = 0
    for u in range(1, n_cust + 1):
        if where[u] >= 0:
            cand[m] = u
            m += 1
    return m


@njit(cache=True)
def d_random(st, ins, q, rem):
    n_cust = ins[12]
    cand = np.empty(n_cust, np.int32)
    m = _routed_customers(st, n_cust, cand)
    q = min(q, m)
    for i in range(q):
        j = i + int(np.random.random() * (m - i))
        cand[i], cand[j] = cand[j], cand[i]
        rem[i] = cand[i]
        remove_node(st, ins, cand[i])
    return q


@njit(cache=True)
def d_worst(st, ins, q, rem):
    routes, rl = st[0], st[1]
    d = ins[0]
    n_cust = ins[12]
    sav  = np.empty(n_cust)
    cand = np.empty(n_cust, np.int32)
    k = 0
    while k < q:
        mc = 0
        for r in range(rl.shape[0]):
            nr = rl[r]
            for p in range(nr):
                c = routes[r, p]
                if c > n_cust:
                    continue                     # skip stations
                prev = routes[r, p - 1] if p > 0 else 0
                nxt  = routes[r, p + 1] if p + 1 < nr else 0
                cand[mc] = c
                sav[mc]  = d[prev, c] + d[c, nxt] - d[prev, nxt]
                mc += 1
        if mc == 0:
            break
        order = np.argsort(-sav[:mc])
        c = cand[order[int(np.random.random() ** 3.0 * mc)]]
        rem[k] = c
        k += 1
        remove_node(st, ins, c)
    return k


@njit(cache=True)
def d_shaw(st, ins, q, rem):
    routes, rl, bt, where = st[0], st[1], st[2], st[6]
    d, dem, l_arr, dmax = ins[0], ins[1], ins[3], ins[7]
    n_cust = ins[12]
    bs = np.zeros(n_cust + 1)
    for r in range(rl.shape[0]):
        for p in range(rl[r]):
            c = routes[r, p]
            if c <= n_cust:
                bs[c] = bt[r, p]
    cand = np.empty(n_cust, np.int32)
    m0 = _routed_customers(st, n_cust, cand)
    if m0 == 0:
        return 0
    q = min(q, m0)
    H  = l_arr[0]
    dm = dem[1:n_cust + 1].max() if n_cust > 0 else 1.0
    isrem = np.zeros(n_cust + 1, np.bool_)
    rel = np.empty(n_cust)
    tmp = np.empty(n_cust, np.int32)
    seed = cand[int(np.random.random() * m0)]
    rem[0] = seed
    isrem[seed] = True
    k = 1
    while k < q:
        ref = rem[int(np.random.random() * k)]
        mc = 0
        for u in range(1, n_cust + 1):
            if where[u] >= 0 and not isrem[u]:
                tmp[mc] = u
                rel[mc] = (9.0 * d[ref, u] / dmax
                           + 3.0 * abs(bs[ref] - bs[u]) / H
                           + 2.0 * abs(dem[ref] - dem[u]) / dm)
                mc += 1
        if mc == 0:
            break
        order = np.argsort(rel[:mc])
        u = tmp[order[int(np.random.random() ** 6.0 * mc)]]
        rem[k] = u
        isrem[u] = True
        k += 1
    for i in range(k):
        remove_node(st, ins, rem[i])
    return k


@njit(cache=True)
def d_string(st, ins, q, rem):
    routes, rl, where = st[0], st[1], st[6]
    adj = ins[6]
    n_cust = ins[12]
    cand = np.empty(n_cust, np.int32)
    m0 = _routed_customers(st, n_cust, cand)
    if m0 == 0:
        return 0
    R = rl.shape[0]
    nr_a = 0
    for r in range(R):
        if rl[r] > 0:
            nr_a += 1
    ls_max = min(10.0, m0 / max(nr_a, 1))
    ks_max = max(1.0, 4.0 * q / (1.0 + ls_max) - 1.0)
    ks   = int(1.0 + np.random.random() * ks_max)
    seed = cand[int(np.random.random() * m0)]
    done = np.zeros(R, np.bool_)
    buf  = np.empty(n_cust, np.int32)
    k, cnt = 0, 0
    for idx in range(-1, adj.shape[1]):
        c = seed if idx < 0 else adj[seed - 1, idx]
        if c > n_cust:
            continue                              # skip stations in adj
        r = where[c]
        if r < 0 or done[r]:
            continue
        # pick a string of customers only
        cust_pos = np.empty(rl[r], np.int32)
        nc = 0
        for pp in range(rl[r]):
            if routes[r, pp] <= n_cust:
                cust_pos[nc] = pp
                nc += 1
        lt = min(int(1.0 + np.random.random() * min(float(nc), ls_max)), nc)
        # find position of c among customer positions
        ci = 0
        while ci < nc and routes[r, cust_pos[ci]] != c:
            ci += 1
        lo = max(0, ci - lt + 1)
        hi = min(ci, nc - lt)
        s0 = lo + int(np.random.random() * (hi - lo + 1))
        for j in range(lt):
            buf[j] = routes[r, cust_pos[s0 + j]]
        for j in range(lt):
            rem[k] = buf[j]
            k += 1
            remove_node(st, ins, buf[j])
        done[r] = True
        cnt += 1
        if cnt >= ks:
            break
    return k


@njit(cache=True)
def d_route(st, ins, q, rem):
    routes, rl = st[0], st[1]
    n_cust = ins[12]
    R = rl.shape[0]
    key = np.empty(R)
    for r in range(R):
        # count customers in route
        nc = 0
        for p in range(rl[r]):
            if routes[r, p] <= n_cust:
                nc += 1
        key[r] = nc + 1.5 * np.random.random() if nc > 0 else INF
    order = np.argsort(key)
    k = 0
    for oi in range(R):
        r = order[oi]
        if rl[r] == 0 or (k >= q and k > 0):
            break
        # remove customers (and stations) from route
        buf = np.empty(rl[r], np.int32)
        nb = 0
        for p in range(rl[r]):
            buf[nb] = routes[r, p]
            nb += 1
        for j in range(nb - 1, -1, -1):
            c = buf[j]
            if c <= n_cust:
                rem[k] = c
                k += 1
            remove_node(st, ins, c)
    return k


@njit(cache=True)
def d_wait(st, ins, q, rem):
    routes, rl, bt = st[0], st[1], st[2]
    d, s_arr = ins[0], ins[4]
    n_cust = ins[12]
    w    = np.empty(n_cust)
    cand = np.empty(n_cust, np.int32)
    mc   = 0
    for r in range(rl.shape[0]):
        dep, prev = 0.0, 0
        for p in range(rl[r]):
            c = routes[r, p]
            if c <= n_cust:
                cand[mc] = c
                w[mc] = bt[r, p] - (dep + d[prev, c])
                mc += 1
            # update dep
            if c <= n_cust:
                dep = bt[r, p] + s_arr[c]
            else:
                dep = bt[r, p]                    # station: charging time handled by rebuild
            prev = c
    q = min(q, mc)
    order  = np.argsort(-w[:mc])
    chosen = np.zeros(mc, np.bool_)
    k = 0
    while k < q:
        j = order[int(np.random.random() ** 3.0 * mc)]
        if chosen[j]:
            for t in range(mc):
                if not chosen[order[t]]:
                    j = order[t]
                    break
        chosen[j] = True
        rem[k] = cand[j]
        k += 1
    for i in range(k):
        remove_node(st, ins, rem[i])
    return k


@njit(cache=True)
def destroy(op, st, ins, q, rem):
    if op == 0:
        return d_random(st, ins, q, rem)
    if op == 1:
        return d_worst(st, ins, q, rem)
    if op == 2:
        return d_shaw(st, ins, q, rem)
    if op == 3:
        return d_string(st, ins, q, rem)
    if op == 4:
        return d_route(st, ins, q, rem)
    return d_wait(st, ins, q, rem)


# ======================================================================= station helpers

@njit(cache=True)
def _nearest_reachable_station(ins, prev_node, batt_at_prev, rule=0):
    """Return reachable station from *prev_node* according to station rule:
    0: min detour to depot (dist + d[sid, 0])
    1: nearest to prev_node (dist)
    2: nearest to depot (d[sid, 0])
    """
    d     = ins[0]
    erate = ins[8]
    is_sta = ins[11]
    n_cust = ins[12]
    N      = is_sta.shape[0] - 1
    best_d, best_s = INF, -1
    for sid in range(n_cust + 1, N + 1):
        dist = d[prev_node, sid]
        if erate * dist <= batt_at_prev + EPS:
            if rule == 0:
                score = dist + d[sid, 0]
            elif rule == 1:
                score = dist
            else:
                score = d[sid, 0]
            if score < best_d:
                best_d, best_s = score, sid
    return best_s


@njit(cache=True)
def fix_stations(st, ins, r, rule=0):
    """Remove all stations from route *r*, then greedily insert stations
    where needed to ensure battery feasibility (full-recharge model).
    """
    routes, rl, where = st[0], st[1], st[6]
    n_cust = ins[12]
    d     = ins[0]
    erate = ins[8]
    bcap  = ins[9]

    # 1) remove all stations from the route
    buf = np.empty(rl[r], np.int32)
    nc = 0
    for p in range(rl[r]):
        c = routes[r, p]
        if c <= n_cust:
            buf[nc] = c
            nc += 1
        else:
            where[c] = -1
    # rewrite route with customers only
    for p in range(nc):
        routes[r, p] = buf[p]
    for p in range(nc, rl[r]):
        routes[r, p] = 0
    rl[r] = nc
    rebuild(st, ins, r)

    # 2) scan forward and insert stations where needed
    changed = True
    while changed:
        changed = False
        n = rl[r]
        prev = 0
        cur_b = bcap
        for p in range(n + 1):
            nxt = routes[r, p] if p < n else 0
            travel = d[prev, nxt]
            b_arr  = cur_b - erate * travel
            if b_arr < -EPS:
                # need a station before position p
                sid = _nearest_reachable_station(ins, prev, cur_b, rule)
                if sid < 0:
                    break                         # cannot fix: no reachable station
                insert_at(st, ins, r, p, sid)
                changed = True
                break                             # restart scan after structural change
            if p < n:
                c = routes[r, p]
                if ins[11][c]:                    # is_sta
                    cur_b = bcap
                else:
                    cur_b = b_arr
                prev = c


@njit(cache=True)
def is_route_feasible(routes, rl, r, ins):
    """Verify 100% feasibility of route r in capacity, battery and time windows."""
    d, dem, e, l, s, cap, adj, dmax, erate, bcap, crate, is_sta, n_cust = ins
    n = rl[r]
    if n == 0:
        return True
    load = 0.0
    for p in range(n):
        c = routes[r, p]
        if not is_sta[c]:
            load += dem[c]
    if load > cap + 1e-7:
        return False
    t = 0.0
    b = bcap
    prev = 0
    for p in range(n):
        c = routes[r, p]
        dist = d[prev, c]
        b -= erate * dist
        if b < -1e-7:
            return False
        t = max(t + dist, e[c])
        if t > l[c] + 1e-7:
            return False
        if is_sta[c]:
            t += max(0.0, (bcap - b) / crate)
            b = bcap
        else:
            t += s[c]
        prev = c
    dist = d[prev, 0]
    if b - erate * dist < -1e-7 or t + dist > l[0] + 1e-7:
        return False
    return True


@njit(cache=True)
def is_solution_feasible(st, ins):
    """Verify that all active routes in state st are 100% feasible."""
    routes, rl = st[0], st[1]
    for r in range(rl.shape[0]):
        if rl[r] > 0 and not is_route_feasible(routes, rl, r, ins):
            return False
    return True


@njit(cache=True)
def is_route_feasible_without(routes, rl, r, skip_p, ins):
    """Verify if route r remains 100% feasible without node at skip_p."""
    d, dem, e, l, s, cap, adj, dmax, erate, bcap, crate, is_sta, n_cust = ins
    n = rl[r]
    t = 0.0
    b = bcap
    prev = 0
    for p in range(n):
        if p == skip_p:
            continue
        c = routes[r, p]
        dist = d[prev, c]
        b -= erate * dist
        if b < -1e-7:
            return False
        t = max(t + dist, e[c])
        if t > l[c] + 1e-7:
            return False
        if is_sta[c]:
            t += max(0.0, (bcap - b) / crate)
            b = bcap
        else:
            t += s[c]
        prev = c
    dist = d[prev, 0]
    if b - erate * dist < -1e-7 or t + dist > l[0] + 1e-7:
        return False
    return True


@njit(cache=True)
def remove_station_at(st, ins, r, p):
    """Directly remove charging station at index p in route r."""
    routes, rl = st[0], st[1]
    n = rl[r]
    for k in range(p, n - 1):
        routes[r, k] = routes[r, k + 1]
    routes[r, n - 1] = 0
    rl[r] = n - 1

    # If route has no customers left (only stations), clear route
    n_cust = ins[12]
    has_cust = False
    for k in range(rl[r]):
        if routes[r, k] <= n_cust:
            has_cust = True
            break
    if not has_cust and rl[r] > 0:
        for k in range(rl[r]):
            routes[r, k] = 0
        rl[r] = 0

    rebuild(st, ins, r)


@njit(cache=True)
def remove_redundant_stations(st, ins):
    """Scan all active routes and remove any charging station whose removal
    leaves the route completely feasible in battery and time windows."""
    routes, rl = st[0], st[1]
    is_sta = ins[11]
    cnt = 0
    for r in range(rl.shape[0]):
        if rl[r] == 0:
            continue
        p = 0
        while p < rl[r]:
            c = routes[r, p]
            if is_sta[c] and is_route_feasible_without(routes, rl, r, p, ins):
                remove_station_at(st, ins, r, p)
                cnt += 1
            else:
                p += 1
    return cnt


# ======================================================================= ALNS loops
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
def run_segment(st, bst, cst, ins, K,
                pD, pR, qmin, qmax, sc, uses, succ, scores,
                rem, unpl, eta, c_strat=0, s_rule=0):
    """K ALNS iterations with SA acceptance and learned charging strategy / station rules.

    sc = [tau, cool, stag, f_cur, f_best]  (updated in place).
    """
    tau, cool, stag = sc[0], sc[1], sc[2]
    f_cur  = fval(st)
    f_best = fval(bst)
    for _ in range(K):
        copy_state(cst, st)
        di = sample(pD)
        ri = sample(pR)
        q  = qmin + int(np.random.random() * (qmax - qmin + 1))
        k  = destroy(di, cst, ins, q, rem)
        nu = repair(cst, ins, rem, k, ri, True, eta, unpl)

        uses[di] += 1
        uses[N_D + ri] += 1
        stag += 1.0
        if nu == 0 and is_solution_feasible(cst, ins):
            # Under MIN strategy (c_strat == 1), prune any stations rendered redundant
            if c_strat == 1:
                remove_redundant_stations(cst, ins)
            f_new = fval(cst)
            score = 0.0
            if f_new < f_best - 1e-7:
                # Always prune redundant stations on new best solution
                remove_redundant_stations(cst, ins)
                f_new = fval(cst)
                copy_state(bst, cst)
                f_best = f_new
                score, stag = SIG1, 0.0
                acc = True
            elif f_new < f_cur - 1e-7:
                score = SIG2
                acc = True
            else:
                acc = np.random.random() < np.exp((f_cur - f_new) / max(tau, 1e-30))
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
        tau *= cool
    sc[0], sc[2], sc[3], sc[4] = tau, stag, f_cur, f_best


@njit(cache=True)
def _bank_route(st, ins, bank):
    """Move the customers of a (randomised) shortest route into the bank."""
    routes, rl = st[0], st[1]
    n_cust = ins[12]
    best, bk = -1, INF
    for r in range(rl.shape[0]):
        if rl[r] > 0:
            # count customers only
            nc = 0
            for p in range(rl[r]):
                if routes[r, p] <= n_cust:
                    nc += 1
            if nc > 0:
                key = nc + 0.5 * np.random.random()
                if key < bk:
                    bk, best = key, r
    if best < 0:
        return 0
    # collect customers, remove all nodes
    nb = 0
    buf = np.empty(rl[best], np.int32)
    for p in range(rl[best]):
        buf[p] = routes[best, p]
    for i in range(len(buf)):
        if buf[i] <= n_cust:
            bank[nb] = buf[i]
            nb += 1
    # remove in reverse order
    for i in range(len(buf) - 1, -1, -1):
        remove_node(st, ins, buf[i])
    return nb


@njit(cache=True)
def run_reduction(st, bst, cst, ins, n_iter, qlo, qhi,
                  rem, unpl, eta, tau):
    """Vehicle-reduction phase with a request bank."""
    n_cust = ins[12]
    bank = np.empty(n_cust, np.int32)
    copy_state(bst, st)
    nb = _bank_route(st, ins, bank)
    for _ in range(n_iter):
        if nb == 0:
            if is_solution_feasible(st, ins):
                copy_state(bst, st)
            nb = _bank_route(st, ins, bank)
            if nb == 0:
                break
        copy_state(cst, st)
        di = int(np.random.random() * N_D)
        ri = int(np.random.random() * N_R)
        q  = qlo + int(np.random.random() * (qhi - qlo + 1))
        k  = destroy(di, cst, ins, q, rem)
        for i in range(nb):
            rem[k + i] = bank[i]
        nu = repair(cst, ins, rem, k + nb, ri, False, eta, unpl)
        if nu < nb:
            acc = is_solution_feasible(cst, ins)
        elif nu == nb:
            acc = is_solution_feasible(cst, ins) and (np.random.random() < np.exp(
                (nv_td(st)[1] - nv_td(cst)[1]) / max(tau, 1e-30)))
        else:
            acc = False
        if acc:
            copy_state(st, cst)
            nb = nu
            for i in range(nu):
                bank[i] = unpl[i]
    if nb == 0 and is_solution_feasible(st, ins):
        copy_state(bst, st)
    return nb


# ======================================================================= RL features
@njit(cache=True)
def node_dyn(st, ins, out):
    """Dynamic node features → out[N+1, 10].

    Columns 0-5 (same as VRPTW): wait/H, slack/H, FTS/H,
        cumulative-load ratio, position ratio, routed flag.
    Columns 6-9 (EVRP-specific): SoC (batt/bcap), energy-to-depot/bcap,
        nearest-station distance / dmax, is_station flag.
    """
    routes, rl, bt, fs = st[0], st[1], st[2], st[3]
    batt_a = st[7]
    d   = ins[0]
    dem = ins[1]
    l   = ins[3]
    s   = ins[4]
    cap = ins[5]
    dmax  = ins[7]
    erate = ins[8]
    bcap  = ins[9]
    is_sta = ins[11]
    n_cust = ins[12]
    N = is_sta.shape[0] - 1

    H = l[0]
    out[:] = 0.0
    for r in range(rl.shape[0]):
        n = rl[r]
        dep, prev, cum = 0.0, 0, 0.0
        for p in range(n):
            c = routes[r, p]
            if c <= n_cust:
                cum += dem[c]
            out[c, 0] = (bt[r, p] - (dep + d[prev, c])) / H
            out[c, 1] = (l[c] - bt[r, p]) / H
            out[c, 2] = fs[r, p] / H
            out[c, 3] = cum / cap
            out[c, 4] = (p + 1.0) / n
            out[c, 5] = 1.0
            # battery features
            out[c, 6] = batt_a[r, p] / bcap                    # SoC
            out[c, 7] = erate * d[c, 0] / bcap                 # energy to depot
            # nearest station distance
            mn = dmax
            for sid in range(n_cust + 1, N + 1):
                if d[c, sid] < mn:
                    mn = d[c, sid]
            out[c, 8] = mn / dmax
            out[c, 9] = 1.0 if is_sta[c] else 0.0

            # update departure
            if is_sta[c]:
                if p == 0:
                    ba = bcap - erate * d[0, c]
                else:
                    ba = batt_a[r, p - 1] - erate * d[routes[r, p - 1], c]
                dep = bt[r, p] + max(0.0, (bcap - ba) / ins[10])
            else:
                dep = bt[r, p] + s[c]
            prev = c


@njit(cache=True)
def sol_edges(st, src, dst):
    """Undirected edges of the current routes (depot legs included).
    Returns the number of edge slots filled."""
    routes, rl = st[0], st[1]
    k = 0
    for r in range(rl.shape[0]):
        n = rl[r]
        if n == 0:
            continue
        prev = 0
        for p in range(n + 1):
            c = routes[r, p] if p < n else 0
            src[k], dst[k] = prev, c
            src[k + 1], dst[k + 1] = c, prev
            k += 2
            prev = c
    return k
