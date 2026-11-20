"""Segment-level MDP for EVRPTW: action space (a1, a2, a3, a4, a5), graph + global state,
reward, and CPU-parallel environments.
This module never imports torch, so spawned workers stay light.
"""
import multiprocessing as mp
import numpy as np
from . import core as C
from .alns import Engine, N_OPS
from .instance import random_instance

# ---------------------------------------------------------------------------------------------- actions
Q_RATIOS = (0.05, 0.10, 0.20, 0.30, None)   # a2: fixed destroy fraction, or None = default U[5%, 30%]
TEMP_MULT = (0.3, 1.0, 3.0)                 # a3: multiplier on scheduled temperature
CHARGE_STRATEGIES = (0, 1, 2, 3)            # a4: 0: FULL, 1: MIN, 2: BUFFER, 3: SLACK
STATION_RULES = (0, 1, 2)                   # a5: 0: min detour, 1: nearest, 2: min waiting

N_A1 = C.N_D * C.N_R + 1                    # 6 * 3 + 1 = 19
N_A2 = len(Q_RATIOS)                        # 5
N_A3 = len(TEMP_MULT)                       # 3
N_A4 = len(CHARGE_STRATEGIES)               # 4
N_A5 = len(STATION_RULES)                   # 3

RW_A1 = N_A1 - 1                            # a1 = 18: keep roulette-wheel distribution
FIXED_A2 = 4                                # default destroy range U[5%, 30%]
FIXED_A3 = 1                                # default scheduled temperature (multiplier 1.0)
FIXED_A4 = 0                                # default charging strategy (FULL recharge)
FIXED_A5 = 0                                # default station insertion rule (min detour)

# Node features: 6 static + 10 dynamic = 16
# Edge features: 2 (distance / dmax, in-solution flag)
# Global features: 6 base + N_OPS (9) + 4 EVRP stats = 19
NODE_DIM = 16
EDGE_DIM = 2
G_DIM = 6 + N_OPS + 4
CTX_DIM = 2                                 # optional context: n / 200 and T / 5000


def action_to_probs(a1, p_main=0.7, eng=None):
    """a1 < 18: lead (destroy, repair) pair, each sampled w.p. p_main, others share the rest uniformly.
    a1 == 18: the engine's roulette-wheel distribution."""
    if int(a1) == RW_A1:
        return eng.rw_probs()
    dm, rm = divmod(int(a1), C.N_R)
    pD = np.full(C.N_D, (1.0 - p_main) / (C.N_D - 1))
    pD[dm] = p_main
    pR = np.full(C.N_R, (1.0 - p_main) / (C.N_R - 1))
    pR[rm] = p_main
    return pD, pR


def decode_action(a, eng, cfg):
    """(a1, a2, a3, [a4, a5]) -> (pD, pR, qmin, qmax, tau_multiplier, charge_strategy, station_rule);
    ablated components use the expert value."""
    a1 = int(a[0]) if cfg.get("use_a1", True) else RW_A1
    a2 = int(a[1]) if cfg.get("use_a2", True) else FIXED_A2
    a3 = int(a[2]) if cfg.get("use_a3", True) else FIXED_A3
    a4 = int(a[3]) if len(a) > 3 and cfg.get("use_a4", True) else FIXED_A4
    a5 = int(a[4]) if len(a) > 4 and cfg.get("use_a5", True) else FIXED_A5

    pD, pR = action_to_probs(a1, cfg.get("p_main", 0.7), eng)
    qmin, qmax = eng.q_range(Q_RATIOS[a2])
    return pD, pR, qmin, qmax, TEMP_MULT[a3], a4, a5


# ---------------------------------------------------------------------------------------------- state
def _static_features(inst):
    if not hasattr(inst, "_static"):
        H = inst.l[0]
        inst._static = np.stack([
            inst.xy[:, 0] / 100.0,
            inst.xy[:, 1] / 100.0,
            inst.dem / inst.cap,
            inst.e / H,
            inst.l / H,
            inst.s / H,
        ], 1).astype(np.float32)

        ke = inst.knn_edges
        inst._knn_attr = np.stack([
            inst.d[ke[0], ke[1]] / inst.dmax,
            np.zeros(ke.shape[1], dtype=np.float32)
        ], 1).astype(np.float32)
    return inst._static


def build_obs(eng, dyn=True, ctx=False):
    """Graph = sparse k-NN edges (flag 0) + current solution edges (flag 1);
    nodes = 6 static + 10 dynamic features (including battery SoC, distance to nearest station, etc.);
    global = progress, temperature, stagnation, gaps, fleet ratio, per-operator success rates, and 4 EVRP stats."""
    inst = eng.inst
    n = inst.n
    stat = _static_features(inst)

    dynf = np.empty((n + 1, 10), dtype=np.float64)
    C.node_dyn(eng.st, inst.ins, dynf)
    if not dyn:
        dynf[:, :3] = 0.0                       # ablation: no wait / slack / FTS

    x = np.concatenate([stat, dynf.astype(np.float32)], 1)

    # solution edges: allocate based on actual sum of nodes across all active routes
    total_visited = int(eng.st[1].sum())
    src = np.empty(2 * (total_visited + eng.st[1].shape[0] + 4), np.int64)
    dst = np.empty_like(src)
    k = C.sol_edges(eng.st, src, dst)
    src, dst = src[:k], dst[:k]

    ei = np.concatenate([inst.knn_edges, np.stack([src, dst])], 1)
    ea = np.concatenate([
        inst._knn_attr,
        np.stack([inst.d[src, dst] / inst.dmax, np.ones(k, dtype=np.float32)], 1).astype(np.float32)
    ], 0)

    f_best, f_cur = eng.f_best, eng.f_cur
    rate = np.where(eng.uses > 0, eng.succ / np.maximum(eng.uses, 1), 0.0)

    # EVRP 4 global features:
    # 1) share of routes that visit at least one station
    # 2) mean number of station visits per route
    # 3) mean residual state of charge
    # 4) fleet ratio
    batt_a = eng.st[7]
    rl = eng.st[1]
    active_routes = rl > 0
    n_active = max(1, int(active_routes.sum()))

    routes_arr = eng.st[0]
    n_sta_routes = 0
    total_sta_visits = 0
    for r in range(len(rl)):
        if rl[r] > 0:
            sta_in_r = 0
            for p in range(rl[r]):
                if inst.is_sta[routes_arr[r, p]]:
                    sta_in_r += 1
            if sta_in_r > 0:
                n_sta_routes += 1
            total_sta_visits += sta_in_r

    sta_route_share = float(n_sta_routes / n_active)
    mean_sta_per_route = float(total_sta_visits / n_active)
    mean_soc = float(np.mean([batt_a[r, rl[r] - 1] / inst.bcap for r in range(len(rl)) if rl[r] > 0])) if n_active > 0 else 1.0

    g = [
        eng.iter / eng.T,
        eng.tau / eng.tau0,
        min(eng.sc[2] / (0.2 * eng.T), 1.0),
        (f_cur - f_best) / max(f_best, 1.0),
        (eng.f_start - f_best) / max(eng.f_start, 1.0),
        n_active / max(1, eng.nv_init),
        sta_route_share,
        mean_sta_per_route,
        mean_soc,
        0.0                          # energy reject share placeholder
    ]

    if ctx:
        rate = np.concatenate([rate, [n / 200.0, eng.T / 5000.0]])

    return {
        "x": x,
        "ei": ei,
        "ea": ea,
        "g": np.concatenate([g, rate]).astype(np.float32)
    }


# ---------------------------------------------------------------------------------------------- environment
class SegmentEnv:
    """One episode = one ALNS run of T main iterations in T/K segments;
    one decision (a1, a2, a3, a4, a5) per segment.
    Reward (reward='td'): 100 * dTD_best / TD_init + lam_nv * dNV_best
    (reward='f'): with f instead of TD."""

    def __init__(self, cfg, seed=0):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.eng = None

    def reset(self, inst=None, seed=None):
        cfg = self.cfg
        if inst is None:
            inst = random_instance(self.rng, tuple(cfg.get("sizes", (50, 100))))
        seed = int(self.rng.integers(1 << 30)) if seed is None else seed
        self.T, self.K = int(cfg.get("T", 2500)), int(cfg.get("K", 50))
        self.eng = Engine(inst, seed, self.T, cfg.get("red_iters"))
        self.f_init, self.td_init = self.eng.f_best, self.eng.td_best
        return build_obs(self.eng, cfg.get("dyn", True), cfg.get("ctx", False)), {}

    def step(self, action):
        eng, cfg = self.eng, self.cfg
        pD, pR, qmin, qmax, tm, c_strat, s_rule = decode_action(action, eng, cfg)
        f_prev, nv_prev, td_prev = eng.f_best, eng.nv_best, eng.td_best
        eng.segment(min(self.K, self.T - eng.iter), pD, pR, qmin, qmax, tm,
                    c_strat=c_strat, s_rule=s_rule)

        lam = cfg.get("lam_nv", 5.0)
        if cfg.get("reward", "td") == "f":
            r = 100.0 * (f_prev - eng.f_best) / max(self.f_init, 1.0) + lam * (nv_prev - eng.nv_best)
        else:
            r = 100.0 * (td_prev - eng.td_best) / max(self.td_init, 1.0) + lam * (nv_prev - eng.nv_best)

        done = eng.iter >= self.T
        info = {"f_best": eng.f_best, "nv": eng.nv_best, "td": eng.td_best} if done else {}
        return build_obs(eng, cfg.get("dyn", True), cfg.get("ctx", False)), float(r), done, False, info


def _worker(conn, cfg, seed):
    env = SegmentEnv(cfg, seed)
    try:
        while True:
            cmd, data = conn.recv()
            if cmd == "reset":
                conn.send(env.reset()[0])
            elif cmd == "cfg":
                env.cfg.update(data)
            elif cmd == "step":
                obs, r, done, trunc, info = env.step(data)
                conn.send((obs, r, done, trunc, info))
            else:
                break
    finally:
        conn.close()


class VecEnv:
    """N SegmentEnv instances in spawned processes, stepped in lock-step."""

    def __init__(self, cfg, n, seed):
        ctx = mp.get_context("spawn")
        self.pipes, self.procs = [], []
        for i in range(n):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b, cfg, seed * 1000 + i), daemon=True)
            p.start()
            b.close()
            self.pipes.append(a)
            self.procs.append(p)

    def set_cfg(self, **kw):
        for p in self.pipes:
            p.send(("cfg", kw))

    def reset(self):
        for p in self.pipes:
            p.send(("reset", None))
        return [p.recv() for p in self.pipes]

    def step(self, actions):
        for p, a in zip(self.pipes, actions):
            p.send(("step", a))
        out = [p.recv() for p in self.pipes]
        return (
            [o[0] for o in out],
            np.array([o[1] for o in out]),
            np.array([o[2] for o in out]),
            np.array([o[3] for o in out]),
            [o[4] for o in out]
        )

    def close(self):
        for p in self.pipes:
            try:
                p.send(("close", None))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=2)
