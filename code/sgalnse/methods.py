"""Run one method on one instance and return a checked result record.

Method specs (all share the ALNS of alns.py; variant FR = 0 / PR = 1 is an argument):
    kc                             ALNS-KC: roulette wheel, MIN recharging, minimum-detour station (expert action)
    kcr:<sched>                    ALNS-KC with the reduction schedule alns.RED_SCHEDS[sched] (E5r: early, late, none)
    rwp:<pol>-<rule>               roulette wheel with another recharging policy / station rule (rwp:3-0 = ALNS-OptC)
    rwt:K-rho-qhi-m                tuned roulette wheel (update period, reaction, max destroy fraction, temperature)
    static:a1-a2-a3-a4-a5          constant action of the E-CARL action space
    sched:A/B                      action A in the first half of the main phase, B in the second half
    rule:a1-a2-a3-a4-a5:r-t        state-dependent rule (N2): the static action, except a4 = SLACK when the share of
                                   insertions rejected for energy in the previous segment exceeds r or t_k/T > t,
                                   and a4 = MIN otherwise (the a4 value of the static action is ignored)
    sg:<name> | sgs:<name>         trained policy, greedy | sampled actions
    tree:<name>                    decision trees distilled from policy <name> (N3), one per head, on the global state
    shuf:<name>:<k>                trained policy whose head k is drawn from its marginal action distribution
"""
import time
import numpy as np
from .alns import run_baseline, Engine, RED_SCHEDS
from .env import build_obs, decode_action, global_features, EXPERT
from .instance import check_solution
from .core import P_SLACK, P_MIN


class ConstPolicy:
    def __init__(self, a):
        self.a = np.array(a)

    def action(self, eng, obs_fn, greedy):
        return self.a


class SchedPolicy:
    def __init__(self, a, b):
        self.a, self.b = np.array(a), np.array(b)

    def action(self, eng, obs_fn, greedy):
        return self.a if eng.iter < eng.T // 2 else self.b


class RulePolicy:
    """Hand-written two-threshold controller of the recharging head (no learning)."""

    def __init__(self, a, th_rej, th_t):
        self.a, self.th_rej, self.th_t = np.array(a), float(th_rej), float(th_t)

    def action(self, eng, obs_fn, greedy):
        a = self.a.copy()
        a[3] = P_SLACK if (eng.energy_rej > self.th_rej or eng.iter / eng.T > self.th_t) else P_MIN
        return a


def tree_predict(node, g):
    while "a" not in node:
        node = node["l"] if g[node["f"]] <= node["t"] else node["r"]
    return node["a"]


class TreePolicy:
    """Distilled controller (N3): head k takes the action of tree k on the global state features."""

    def __init__(self, trees, energy=True):
        self.trees, self.energy = trees, energy

    def action(self, eng, obs_fn, greedy):
        g = global_features(eng, self.energy)
        return np.array([tree_predict(t, g) for t in self.trees] + [0])


class NetPolicy:
    def __init__(self, net):
        self.net = net

    def action(self, eng, obs_fn, greedy):
        return self.net.act([obs_fn()], greedy=greedy)[0][0]


class ShufflePolicy:
    """Greedy policy, except head k drawn from probabilities `marg` independently of the state."""

    def __init__(self, net, k, marg, rng):
        self.net, self.k, self.marg, self.rng = net, k, np.asarray(marg, float), rng

    def action(self, eng, obs_fn, greedy):
        a = self.net.act([obs_fn()], greedy=True)[0][0].copy()
        a[self.k] = self.rng.choice(len(self.marg), p=self.marg / self.marg.sum())
        return a


def run_policy(inst, policy, cfg, T, seed, variant, greedy=True, red_iters=None, time_limit=None, red_period=None,
               red_main=None):
    t0 = time.perf_counter()
    eng = Engine(inst, seed, T, red_iters, variant, red_period=red_period, red_main=red_main)
    K = int(cfg.get("K", 50))
    obs_fn = lambda: build_obs(eng, cfg.get("energy", True))
    eng.actions, eng.t_pol = [], 0.0
    while (eng.iter < T) if time_limit is None else (time.perf_counter() - t0 < time_limit):
        tp = time.perf_counter()
        a = policy.action(eng, obs_fn, greedy)
        eng.t_pol += time.perf_counter() - tp
        kw = decode_action(a, eng, cfg)
        if variant == 0:
            kw["pol"] = 0
        eng.actions.append([int(eng.iter)] + [int(x) for x in a[:5]])
        k = min(K, T - eng.iter) if time_limit is None else K
        eng.segment(k, kw["pD"], kw["pR"], kw["qmin"], kw["qmax"], kw["tau_mult"], pol=kw["pol"], rule=kw["rule"])
        eng.trace[-1] = (eng.iter, time.perf_counter() - t0, eng.f_best)
    eng.wall = time.perf_counter() - t0
    return eng


def record(method, inst, eng, seed, T, variant):
    R, A = eng.best_routes()
    ok, nv, td, msg = check_solution(inst, R, A, variant == 0)
    assert ok, f"infeasible solution from {method} on {inst.name}: {msg}"
    tr = eng.trace
    return dict(method=method, instance=inst.name, variant="FR" if variant == 0 else "PR", seed=seed, T=T, NV=nv,
                TD=td, f=eng.f_best, time_s=getattr(eng, "wall", eng.time_total()), iters=eng.iter,
                nv_init=eng.nv_init,
                trace=[(int(i), round(float(t), 4), float(f)) for i, t, f in tr[::max(1, len(tr) // 100)]] + [tuple(tr[-1])],
                actions=getattr(eng, "actions", []), t_red=eng.t_red, t_alns=eng.t_run,
                t_pol=getattr(eng, "t_pol", 0.0), routes=R)


def run_method(spec, inst, T, seed, variant, policies, time_limit=None):
    kind, _, arg = spec.partition(":")
    tl = time_limit
    if spec == "kc":
        eng = run_baseline(inst, "rw", T, seed, variant, pol=EXPERT[3], rule=EXPERT[4], time_limit=tl)
    elif kind == "kcr":
        eng = run_baseline(inst, "rw", T, seed, variant, pol=EXPERT[3], rule=EXPERT[4], time_limit=tl,
                           red_at=RED_SCHEDS[arg])
    elif kind == "rwp":
        pol, rule = (int(x) for x in arg.split("-"))
        eng = run_baseline(inst, "rw", T, seed, variant, pol=pol, rule=rule, time_limit=tl)
    elif kind == "rwt":
        K, rho, qhi, m = arg.split("-")
        eng = run_baseline(inst, "rw", T, seed, variant, K=int(K), rho=float(rho), qhi=float(qhi), tau_mult=float(m),
                           pol=EXPERT[3], rule=EXPERT[4], time_limit=tl)
    elif kind == "static":
        eng = run_policy(inst, ConstPolicy([int(x) for x in arg.split("-")]), {"K": 50}, T, seed, variant,
                         time_limit=tl)
    elif kind == "sched":
        A, B = ([int(x) for x in part.split("-")] for part in arg.split("/"))
        eng = run_policy(inst, SchedPolicy(A, B), {"K": 50}, T, seed, variant, time_limit=tl)
    elif kind == "rule":
        a, th = arg.split(":")
        th_rej, th_t = th.split("-")
        eng = run_policy(inst, RulePolicy([int(x) for x in a.split("-")], th_rej, th_t), {"K": 50}, T, seed, variant,
                         time_limit=tl)
    elif kind == "tree":
        tr = policies[spec]
        eng = run_policy(inst, TreePolicy(tr["trees"], tr["cfg"].get("energy", True)), tr["cfg"], T, seed, variant,
                         time_limit=tl)
    elif kind in ("sg", "sgs"):
        net, cfg = policies[arg][:2]
        if kind == "sgs":
            import torch
            torch.manual_seed(seed)
        eng = run_policy(inst, NetPolicy(net), cfg, T, seed, variant, greedy=(kind == "sg"), time_limit=tl)
    elif kind == "shuf":
        name, k = arg.rsplit(":", 1)
        net, cfg, marg = policies[name]
        rng = np.random.default_rng(seed)
        eng = run_policy(inst, ShufflePolicy(net, int(k), marg[int(k)], rng), cfg, T, seed, variant, time_limit=tl)
    else:
        raise ValueError(f"unknown method {spec}")
    return record(spec, inst, eng, seed, T, variant)
