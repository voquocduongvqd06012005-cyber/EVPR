"""Segment-level MDP of E-CARL: factorised action (a1..a5, plus a placebo head a6), graph + global state,
hierarchical reward, CPU-parallel environments. Never imports torch."""
import multiprocessing as mp
import time
import numpy as np
from . import core as C
from .alns import Engine, N_OPS
from .instance import random_instance
LAM_NV = 100.0                                   # weight of one vehicle in reward and scores (N1)

Q_RATIOS = (0.05, 0.10, 0.20, 0.30, None)
TEMP_MULT = (0.3, 1.0, 3.0)
POLICIES = ("FULL", "MIN", "BUFFER", "SLACK")
RULES = ("detour", "earliest", "latest")
N_A1, N_A2, N_A3, N_A4, N_A5, N_A6 = C.N_D * C.N_R + 1, len(Q_RATIOS), len(TEMP_MULT), 4, 3, 3
HEADS = (N_A1, N_A2, N_A3, N_A4, N_A5, N_A6)
RW_A1 = N_A1 - 1
EXPERT = (RW_A1, 4, 1, C.P_MIN, 0, 0)         # ALNS-KC: RW, U[5,30] %, m = 1, MIN recharging, min-detour station

NODE_STATIC = 9                                 # x, y, demand, e, l, service, one-hot type (depot, customer, station)
NODE_DIM = NODE_STATIC + C.NODE_DYN
EDGE_DIM = 2
G_BASE = 6 + N_OPS
G_ENERGY = 4                                    # routes with a station, visits per route, charge at return, energy rejections
G_DIM = G_BASE + G_ENERGY


def action_to_probs(a1, p_main=0.7, eng=None):
    if int(a1) == RW_A1:
        return eng.rw_probs()
    dm, rm = divmod(int(a1), C.N_R)
    pD = np.full(C.N_D, (1 - p_main) / (C.N_D - 1))
    pD[dm] = p_main
    pR = np.full(C.N_R, (1 - p_main) / (C.N_R - 1))
    pR[rm] = p_main
    return pD, pR


def decode_action(a, eng, cfg):
    """(a1..a6) -> segment arguments. Heads switched off in cfg (use_aK = False) take the expert value; under FR
    the recharging head is masked (FULL). The placebo head a6 is ignored by the ALNS."""
    a = [int(x) for x in a] + [0] * (6 - len(a))
    for k in range(5):
        if not cfg.get(f"use_a{k + 1}", True):
            a[k] = EXPERT[k]
    if "fix" in cfg:                              # heads fixed to given values (e.g. tuned static), dict head->value
        for k, v in cfg["fix"].items():
            a[int(k)] = int(v)
    pD, pR = action_to_probs(a[0], cfg.get("p_main", 0.7), eng)
    qmin, qmax = eng.q_range(Q_RATIOS[a[1]])
    return dict(pD=pD, pR=pR, qmin=qmin, qmax=qmax, tau_mult=TEMP_MULT[a[2]], pol=a[3], rule=a[4])


def _static_features(inst):
    if not hasattr(inst, "_static"):
        H = inst.l[0]
        typ = np.zeros((inst.N, 3), np.float32)
        typ[0, 0] = 1
        typ[1:inst.n + 1, 1] = 1
        typ[inst.n + 1:, 2] = 1
        inst._static = np.concatenate([np.stack([inst.xy[:, 0] / 100.0, inst.xy[:, 1] / 100.0, inst.dem / inst.cap,
                                                 inst.e / H, inst.l / H, inst.s / H], 1).astype(np.float32), typ], 1)
        ke = inst.knn_edges
        inst._knn_attr = np.stack([inst.d[ke[0], ke[1]] / inst.dmax, np.zeros(ke.shape[1])], 1).astype(np.float32)
    return inst._static


def build_obs(eng, energy=True):
    """Graph = k-NN edges over all nodes (flag 0) + current solution edges (flag 1). energy=False zeroes the
    energy node features (charge, energy slack, amount) and the energy global features (ablation)."""
    inst = eng.inst
    stat = _static_features(inst)
    dynf = np.empty((inst.N, C.NODE_DYN))
    C.node_dyn(eng.st, inst.ins, dynf)
    eg = np.zeros(3)
    C.energy_globals(eng.st, inst.ins, eg)
    if not energy:
        dynf[:, 6:] = 0.0
    x = np.concatenate([stat, dynf.astype(np.float32)], 1)
    R = eng.st[1].shape[0]
    src = np.empty(2 * (inst.L + 2) * R, np.int64)
    dst = np.empty_like(src)
    k = C.sol_edges(eng.st, src, dst)
    src, dst = src[:k], dst[:k]
    ei = np.concatenate([inst.knn_edges, np.stack([src, dst])], 1)
    ea = np.concatenate([inst._knn_attr,
                         np.stack([inst.d[src, dst] / inst.dmax, np.ones(k)], 1).astype(np.float32)], 0)
    return {"x": x, "ei": ei, "ea": ea, "g": _globals(eng, eg, energy)}


G_NAMES = (["t/T", "temperature", "stagnation", "gap_cur", "gap_start", "fleet"]
           + [f"rate_d{i}" for i in range(C.N_D)] + [f"rate_r{i}" for i in range(C.N_R)]
           + ["routes_with_station", "visits_per_route", "charge_at_return", "energy_rejections"])


def _globals(eng, eg, energy):
    f_best, f_cur = eng.f_best, eng.f_cur
    rate = np.where(eng.uses > 0, eng.succ / np.maximum(eng.uses, 1), 0.0)
    g = [eng.iter / eng.T, eng.tau / eng.tau0, min(eng.sc[2] / (0.2 * eng.T), 1.0),
         (f_cur - f_best) / f_best, (eng.f_start - f_best) / eng.f_start, (eng.st[1] > 0).sum() / eng.nv_init]
    ge = [eg[0], min(eg[1] / 3.0, 1.0), eg[2], eng.energy_rej] if energy else [0.0, 0.0, 0.0, 0.0]
    return np.concatenate([g, rate, ge]).astype(np.float32)


def global_features(eng, energy=True):
    """The global part of the state (names in G_NAMES), without building the graph: used by distilled trees (N3)."""
    eg = np.zeros(3)
    C.energy_globals(eng.st, eng.inst.ins, eg)
    return _globals(eng, eg, energy)



def train_red(cfg, inst):
    """Vehicle reduction in training episodes and in validation (prereg-v2.1, kept in prereg-v3): 10n reduction
    iterations (ejection-pool removals since prereg-v3), no periodic reduction. Evaluation runs use the solver default
    (alns.RED_INIT, RED_PERIOD, RED_MAIN), which would make a training episode several times more expensive. The
    reduction is outside the policy's control."""
    ri = cfg.get("red_iters")
    return dict(red_iters=int(10 * inst.n) if ri is None else int(ri), red_period=float(cfg.get("red_period", 0.0)),
                red_main=float(cfg.get("red_main", 0)))

class SegmentEnv:
    """One episode = one ALNS run (T main iterations, T/K decisions). Reward:
    100 * dTD_best / TD_init + lam_nv * dNV_best, lam_nv = 100: one vehicle outweighs any distance change of a run."""

    def __init__(self, cfg, seed=0):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.eng = None

    def reset(self, inst=None, seed=None):
        cfg = self.cfg
        if inst is None:
            inst = random_instance(self.rng, tuple(cfg.get("sizes", (50, 100))), cfg.get("battery_scale", 1.0),
                                   cfg.get("classes"))
        seed = int(self.rng.integers(1 << 30)) if seed is None else seed
        self.T, self.K = int(cfg.get("T", 2500)), int(cfg.get("K", 50))
        self.eng = Engine(inst, seed, self.T, variant=cfg.get("variant", 1), **train_red(cfg, inst))
        self.td_init = self.eng.td_best
        return build_obs(self.eng, cfg.get("energy", True)), {}

    def step(self, action):
        eng, cfg = self.eng, self.cfg
        kw = decode_action(action, eng, cfg)
        nv_prev, td_prev = eng.nv_best, eng.td_best
        eng.segment(min(self.K, self.T - eng.iter), kw["pD"], kw["pR"], kw["qmin"], kw["qmax"], kw["tau_mult"],
                    pol=kw["pol"], rule=kw["rule"])
        r = 100.0 * (td_prev - eng.td_best) / self.td_init + cfg.get("lam_nv", LAM_NV) * (nv_prev - eng.nv_best)
        done = eng.iter >= self.T
        info = {"nv": eng.nv_best, "td": eng.td_best} if done else {}
        return build_obs(eng, cfg.get("energy", True)), float(r), done, False, info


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
                obs, r, done, _, info = env.step(data)
                conn.send((obs, r, done, info))
            elif cmd == "cpu":
                conn.send(time.process_time())
            else:
                break
    finally:
        conn.close()


class VecEnv:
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
        return [o[0] for o in out], np.array([o[1] for o in out]), np.array([o[2] for o in out]), [o[3] for o in out]

    def cpu_time(self):
        """CPU seconds used so far by the environment processes (user + system)."""
        for p in self.pipes:
            p.send(("cpu", None))
        return float(sum(p.recv() for p in self.pipes))

    def close(self):
        for p in self.pipes:
            try:
                p.send(("close", None))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=2)
