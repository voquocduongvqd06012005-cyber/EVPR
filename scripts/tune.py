"""Offline hyperparameter tuning on 24 generated n=100 EVRPTW tuning instances (3 seeds, T=5000).
Score vs ALNS-RW on the same instance and seed: 5 * dNV + 100 * dTD / TD_rw.

python scripts/tune.py static      # static configurations of the SG-ALNS-E action space -> tune_static.csv
python scripts/tune.py rw          # roulette-wheel configurations                      -> tune_rw.csv
python scripts/tune.py dynamic     # two-phase schedules over best statics              -> dyn_headroom.csv
"""
import itertools
import os
import sys
import time
import multiprocessing as mp
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
OUT = "results"


def job(args):
    spec, inst_seed, seed, T = args
    from evrpalns.instance import random_instance
    from evrpalns.methods import run_method
    t0 = time.process_time()
    inst = random_instance(np.random.default_rng(inst_seed), (100,))
    r = run_method(spec, inst, T, seed, {})
    return spec, inst_seed, seed, r["NV"], r["TD"], time.process_time() - t0


def run_grid(specs, inst_base=90000, T=5000, n_inst=24, n_seeds=3):
    tasks = [(s, inst_base + i, sd, T) for s in ["rw"] + specs for i in range(n_inst) for sd in range(n_seeds)]
    t0 = time.time()
    with mp.get_context("spawn").Pool(min(8, os.cpu_count())) as p:
        res = p.map(job, tasks, chunksize=2)
    df = pd.DataFrame(res, columns=["spec", "inst", "seed", "NV", "TD", "cpu_s"])
    print(f"{len(tasks)} runs: {df.cpu_s.sum() / 60:.1f} CPU-minutes, {(time.time() - t0) / 60:.1f} wall-minutes", flush=True)
    ref = df[df.spec == "rw"].set_index(["inst", "seed"])
    df = df.join(ref[["NV", "TD"]], on=["inst", "seed"], rsuffix="_rw")
    df["score"] = 5 * (df.NV_rw - df.NV) + 100 * (df.TD_rw - df.TD) / df.TD_rw
    return df


def summary(df):
    return df.groupby("spec").agg(score=("score", "mean"), NV=("NV", "sum")).sort_values("score", ascending=False)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "static"
    os.makedirs(OUT, exist_ok=True)
    if mode == "static":
        # grid of a1 in (18, 10), a2 in 0..4, a3 in 0..2, a4 in 0..3 (charging strategy)
        specs = [f"static:{a1}-{a2}-{a3}-{a4}"
                 for a1 in (18, 10) for a2 in (1, 2, 4) for a3 in (0, 1) for a4 in (0, 1, 2)]
        df = run_grid(specs)
        df.to_csv(f"{OUT}/tune_static.csv", index=False)
        g = summary(df[df.spec != "rw"])
        print("Top 5 tuned static configurations:")
        print(g.head(5))
    elif mode == "rw":
        # 36 RW configurations: K-rho-qhi-m
        specs = [f"rwt:{K}-{rho}-{qhi}-{m}"
                 for K in (25, 50, 100)
                 for rho in (0.05, 0.1, 0.2)
                 for qhi in (0.2, 0.3)
                 for m in (0.5, 1.0)]
        df = run_grid(specs)
        df.to_csv(f"{OUT}/tune_rw.csv", index=False)
        g = summary(df[df.spec != "rw"])
        print("Top 5 tuned RW configurations:")
        print(g.head(5))
