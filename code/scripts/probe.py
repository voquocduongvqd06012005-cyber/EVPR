"""E2 / E8: does each head of a trained policy react to its state?

For each policy, greedy E-CARL runs on 12 benchmark instances (two per class, seed 0, T = 5000) and records every
state. At each state, one feature group is replaced by its value in another state of the same run (16 draws), or the
whole graph by a state of another instance (4 draws); we record, per head, whether the greedy action changes and the
total-variation distance between the action distributions. Groups: energy (node charge, energy slack, amount and the
4 energy globals), time (node wait, slack, forward slack), progress (t/T, temperature, stagnation, gaps, fleet),
rates (operator success rates), other (another instance). E8: the same per single feature for the charging heads.

python scripts/probe.py --models pr_s0=results/models/pr_s0/last.pt:PR ... --out results/probe.csv
"""
import argparse, glob, os, sys
import numpy as np
import pandas as pd
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sgalnse.instance import read_schneider
from sgalnse.alns import Engine
from sgalnse.env import build_obs, decode_action, NODE_STATIC, G_BASE, N_OPS
from sgalnse.policy import load_policy

ND0 = NODE_STATIC                          # first dynamic node column
GROUPS = {
    "energy": dict(node=[ND0 + 6, ND0 + 7, ND0 + 8], glob=list(range(G_BASE, G_BASE + 4))),
    "time": dict(node=[ND0 + 0, ND0 + 1, ND0 + 2], glob=[]),
    "progress": dict(node=[], glob=[0, 1, 2, 3, 4, 5]),
    "rates": dict(node=[], glob=list(range(6, 6 + N_OPS))),
}
FEATS = {"soc": ([ND0 + 6], []), "energy_slack": ([ND0 + 7], []), "amount": ([ND0 + 8], []),
         "wait": ([ND0 + 0], []), "tw_slack": ([ND0 + 1], []), "fts": ([ND0 + 2], []),
         "load": ([ND0 + 3], []), "t/T": ([], [0]), "temperature": ([], [1]), "stagnation": ([], [2]),
         "gap_cur": ([], [3]), "gap_start": ([], [4]), "fleet": ([], [5]),
         "routes_with_station": ([], [G_BASE]), "visits_per_route": ([], [G_BASE + 1]),
         "charge_at_return": ([], [G_BASE + 2]), "energy_rejections": ([], [G_BASE + 3])}


def probs(net, obs):
    return [p for p in net.probs(obs)]


def swap(o, src, node, glob):
    q = dict(o)
    if node:
        x = o["x"].copy()
        x[:, node] = src["x"][:, node]
        q["x"] = x
    if glob:
        g = o["g"].copy()
        g[glob] = src["g"][glob]
        q["g"] = g
    return q


def run_states(net, cfg, inst, variant, T=5000, K=None):
    K = int(cfg.get("K", 50)) if K is None else K
    eng = Engine(inst, 0, T, None, variant)
    states = []
    while eng.iter < T:
        o = build_obs(eng, cfg.get("energy", True))
        states.append(o)
        a = net.act([o], greedy=True)[0][0]
        kw = decode_action(a, eng, cfg)
        if variant == 0:
            kw["pol"] = 0
        eng.segment(min(K, T - eng.iter), kw["pD"], kw["pR"], kw["qmin"], kw["qmax"], kw["tau_mult"],
                    pol=kw["pol"], rule=kw["rule"])
    return states


def compare(P, Q, rows, model, inst, probe):
    for k in range(6):
        ch = (Q[k].argmax(-1) != P[k].argmax()).astype(float)
        tv = 0.5 * np.abs(Q[k] - P[k][None]).sum(-1)
        for c, t in zip(ch, tv):
            rows.append((model, inst, probe, k, c, t))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--data", default="../data/schneider")
    ap.add_argument("--out", required=True)
    ap.add_argument("--features", action="store_true", help="E8: single-feature counterfactuals")
    a = ap.parse_args()
    torch.set_num_threads(4)
    rng = np.random.default_rng(0)
    paths = sorted(glob.glob(os.path.join(a.data, "*_21.txt")))
    pick = []
    for cls in ("c1", "c2", "r1", "r2", "rc1", "rc2"):
        cand = [p for p in paths if os.path.basename(p).startswith(cls) and
                (cls.startswith("rc") or not os.path.basename(p).startswith("rc"))]
        pick += cand[:2]
    insts = [read_schneider(p) for p in pick]
    rows, frows = [], []
    for spec in a.models:
        name, rest = spec.split("=", 1)
        path, var = rest.rsplit(":", 1)
        variant = 0 if var == "FR" else 1
        net, cfg = load_policy(path)
        S = {inst.name: run_states(net, cfg, inst, variant) for inst in insts}
        for inst in insts:
            st = S[inst.name]
            others = [s for nm, ss in S.items() if nm != inst.name for s in ss]
            for o in st:
                P = [p[0] for p in probs(net, [o])]
                for g, spec_g in GROUPS.items():
                    cf = [swap(o, st[rng.integers(len(st))], spec_g["node"], spec_g["glob"]) for _ in range(16)]
                    compare(P, probs(net, cf), rows, name, inst.name, g)
                cf = []
                for _ in range(4):
                    q = dict(others[rng.integers(len(others))])
                    cf.append(q)
                compare(P, probs(net, cf), rows, name, inst.name, "other")
                if a.features:
                    for f, (node, glob) in FEATS.items():
                        cf = [swap(o, st[rng.integers(len(st))], node, glob) for _ in range(8)]
                        Q = probs(net, cf)
                        for k in (3, 4):
                            ch = (Q[k].argmax(-1) != P[k].argmax()).mean()
                            tv = (0.5 * np.abs(Q[k] - P[k][None]).sum(-1)).mean()
                            frows.append((name, inst.name, f, k, ch, tv))
        print(name, "done", flush=True)
    df = pd.DataFrame(rows, columns=["model", "instance", "probe", "head", "changed", "tv"])
    df.to_csv(a.out, index=False)
    print(df.groupby(["model", "head"])[["changed", "tv"]].mean().round(4).to_string())
    if a.features:
        fd = pd.DataFrame(frows, columns=["model", "instance", "feature", "head", "changed", "tv"])
        fd.to_csv(a.out.replace(".csv", "_features.csv"), index=False)
