"""Prototype benchmark (branch alns-v2, not part of the pre-registered pipeline).

Runs ALNS-KC (roulette wheel, MIN recharging, minimum-detour station) on the 56 Schneider instances and compares
with the BKS using the Gate-1 statistics: instances whose mean NV reaches the BKS fleet, and the mean TD gap over
the runs at the BKS fleet. Every solution is verified with the independent checker.

    python bench_alns.py --name base --seeds 0 1
    python bench_alns.py --name ls --seeds 0 1 --set ls_mode=2 ls_delta=0.02
    python bench_alns.py --tune --name v31_ls3 --seeds 0 1 --set ls_mode=3    # 24 tuning instances (review 10)
"""
import argparse
import glob
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sgalnse.instance import read_schneider, check_solution  # noqa: E402
from sgalnse import alns as A, core as C  # noqa: E402

DATA = os.path.join(HERE, "..", "data", "schneider")
OUT = os.path.join(HERE, "results_proto")


def load(src):
    """A benchmark file, or ("tune", i): generated tuning instance i of scripts/tune.py (review 10: solver choices
    are made on the 24 tuning instances, not on the benchmark)."""
    if isinstance(src, tuple):
        sys.path.insert(0, os.path.join(HERE, "scripts"))
        from tune import make_inst
        return make_inst(src[1])
    return read_schneider(src)


def job(a):
    path, variant, seed, T, kw = a
    inst = load(path)
    t0, c0 = time.perf_counter(), time.process_time()
    kw = dict(kw)
    pol = int(kw.pop("pol", C.P_MIN))                 # KC recharges the minimum amount; --set pol=3 for SLACK
    eng = A.run_baseline(inst, "rw", T, seed, variant, pol=pol, rule=0, **kw)
    R, Am = eng.best_routes()
    ok, nv, td, msg = check_solution(inst, R, Am, variant == 0)
    # iteration at which the final fleet was first reached (0 = by the initial reduction phase)
    it_fleet = min((int(i) for i, _, f in eng.trace if f < C.OMEGA * (nv + 1)), default=-1)
    cls = inst.name.split("_")[1] if isinstance(path, tuple) else inst.name.split("_")[0][:-2].upper()
    return dict(instance=inst.name, cls=cls, variant="FR" if variant == 0 else "PR",
                seed=seed, NV=nv, TD=td, ok=ok, msg=msg, time_s=time.perf_counter() - t0,
                cpu_s=time.process_time() - c0, t_red=eng.t_red, nv_init=eng.nv_init,
                nv_start=int(eng.f_start // C.OMEGA), n_red_main=eng.n_red_main, it_fleet=it_fleet)


def summary(df, label):
    rows = []
    for v, x in df.groupby("variant"):
        b = pd.read_csv(os.path.join(HERE, "..", "data", f"bks_{v.lower()}.csv")).set_index("instance")
        x = x.copy()
        x["dNV"] = x.NV - x.instance.map(b.NV)
        x["gap"] = 100 * (x.TD / x.instance.map(b.TD) - 1)
        m = x.groupby("instance").dNV.mean()
        at = x[x.dNV == 0]
        per = at.groupby("cls").gap.mean().round(2).to_dict()
        rows.append(dict(label=label, variant=v, runs=len(x), CNV=round(x.groupby("instance").NV.mean().sum(), 1),
                         inst_at_bks=int((m == 0).sum()), gap_at_bks=round(at.gap.mean(), 2),
                         runs_at_bks=f"{len(at)}/{len(x)}", time_s=round(x.time_s.mean(), 1), **per))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--variants", nargs="+", default=["FR", "PR"])
    ap.add_argument("--T", type=int, default=5000)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--only", nargs="*", default=None, help="instance names (default: all 56 *_21)")
    ap.add_argument("--set", nargs="*", default=[], help="key=value passed to run_baseline")
    ap.add_argument("--tune", action="store_true", help="the 24 generated tuning instances instead of the benchmark")
    a = ap.parse_args()
    kw = {}
    for s in a.set:
        k, v = s.split("=")
        kw[k] = float(v) if "." in v else int(v)
    if a.tune:
        jobs = [(("tune", i), 0 if v == "FR" else 1, s, a.T, kw) for i in range(24) for v in a.variants
                for s in a.seeds]
    else:
        files = sorted(glob.glob(os.path.join(DATA, "*_21.txt")))
        if a.only:
            files = [f for f in files if os.path.splitext(os.path.basename(f))[0] in a.only]
        jobs = [(f, 0 if v == "FR" else 1, s, a.T, kw) for f in files for v in a.variants for s in a.seeds]
        jobs.sort(key=lambda j: -os.path.getsize(j[0]) - (1e6 if os.path.basename(j[0])[1] == "2" or
                                                         os.path.basename(j[0])[2] == "2" else 0))
    t0 = time.time()
    with Pool(a.workers) as p:
        res = p.map(job, jobs, chunksize=1)
    df = pd.DataFrame(res)
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, f"{a.name}.csv"), index=False)
    bad = df[~df.ok]
    if len(bad):
        print("INFEASIBLE:", bad[["instance", "variant", "seed", "msg"]].to_string())
    if a.tune:                                        # no BKS on generated instances: compare runs with each other
        print(df.groupby("variant")[["NV", "TD", "time_s", "t_red", "n_red_main"]].mean().round(3).to_string())
        print(f"wall {time.time() - t0:.0f} s, {len(df)} runs, feasible {int(df.ok.sum())}")
        return
    # reference: E1 of the prereg-v2.1 solver (archived in results_prereg_v2_1 since prereg-v3), same seeds if any
    refs = [os.path.join(HERE, d, "e1.csv") for d in ("results_prereg_v2_1", "results")]
    ref = pd.read_csv(next(f for f in refs if os.path.exists(f))) if any(map(os.path.exists, refs)) else None
    parts = [summary(df, a.name)]
    if ref is not None:
        ref = ref[(ref.method == "kc") & ref.seed.isin(a.seeds) & ref.variant.isin(a.variants)
                  & ref.instance.isin(df.instance.unique())].rename(columns={"class": "cls"})
        if len(ref):
            parts.insert(0, summary(ref, "prereg-v2.1 (e1.csv)"))
    out = pd.concat(parts)
    print(out.to_string(index=False))
    print(f"wall {time.time() - t0:.0f} s, {len(df)} runs, feasible {int(df.ok.sum())}")


if __name__ == "__main__":
    main()
