"""E5 (iv), last sentence: for each constant recharging policy a4, the share of candidate insertions that the policy
rejects although they are feasible for the exact evaluation (SLACK, which decides route feasibility exactly).

On the 24 generated tuning instances (PR, never the benchmark), ALNS-KC with the policy runs for T = 5000 iterations
(run seeds 0-2); on its final solution, every customer is tried at every position of every other route (capacity
respected), and both the policy and SLACK schedule the resulting sequence exactly.

python scripts/rejections.py            -> results/tune/rejections_PR.csv and a summary on stdout
"""
import os, sys
import multiprocessing as mp
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from provenance import git_hash, n_workers

POL = ("FULL", "MIN", "BUFFER", "SLACK")


def job(args):
    i, pol, seed = args
    from tune import make_inst
    from sgalnse import core as C
    from sgalnse.alns import run_baseline
    inst = make_inst(i)
    e = run_baseline(inst, "rw", 5000, seed, variant=1, pol=pol, rule=0)
    st = e.bst
    L = st[0].shape[1] + 2
    bt, yy, dd = np.zeros(L), np.zeros(L), np.zeros(L)
    feas_exact = rej = 0
    for r in range(st[1].shape[0]):
        m = int(st[1][r])
        if m == 0:
            continue
        base = [int(x) for x in st[0][r, :m]]
        for u in range(1, inst.n + 1):
            if st[6][u] == r or st[4][r] + inst.dem[u] > inst.cap + 1e-9:
                continue
            for p in range(m + 1):
                seq = np.array(base[:p] + [u] + base[p:], np.int32)
                if not C.simulate(seq, m + 1, inst.ins, 1, C.P_SLACK, bt, yy, dd)[0]:
                    continue
                feas_exact += 1
                if not C.simulate(seq, m + 1, inst.ins, 1, pol, bt, yy, dd)[0]:
                    rej += 1
    return i, inst.name.split("_")[-1], POL[pol], seed, feas_exact, rej


if __name__ == "__main__":
    tasks = [(i, pol, sd) for i in range(24) for pol in range(4) for sd in range(3)]
    with mp.get_context("spawn").Pool(n_workers(os.cpu_count())) as p:
        res = p.map(job, tasks, chunksize=1)
    df = pd.DataFrame(res, columns=["inst", "cls", "policy", "seed", "feasible_exact", "rejected"])
    df["git_hash"] = git_hash()
    os.makedirs("results/tune", exist_ok=True)
    df.to_csv("results/tune/rejections_PR.csv", index=False)
    g = df.groupby("policy")[["feasible_exact", "rejected"]].sum()
    g["share_pct"] = 100 * g.rejected / g.feasible_exact
    print(g.round(3).to_string())
