"""Evaluate methods on benchmark files in parallel; CSV output is appended to and resumable.

python scripts/evaluate.py --data ../data/schneider --variants PR FR --methods kc rwp:3-0 sg:pr_s0=results/pr_s0/last.pt \
       --T 5000 --seeds 5 --out results/e4.csv
Policy specs (sg:, sgs:, shuf:) take =<path to last.pt>; shuf:<name>:<k> also reads <model dir>/marginals.json.
tree:<name>=<path to tree.json> runs the decision trees distilled by scripts/distill.py (N3).
--seed-offset shifts run seeds (A/A test). --time-from <csv>:<method> sets a per-(instance, variant) wall-clock limit
equal to the mean time of that method in that CSV (equal-time comparison, E6).
"""
import argparse, csv, glob, json, os, re, sys
import multiprocessing as mp
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from provenance import git_hash, n_workers

FIELDS = ["method", "instance", "class", "variant", "seed", "T", "NV", "TD", "f", "time_s", "iters", "nv_init",
          "trace", "actions", "t_red", "t_alns", "t_pol", "routes", "git_hash"]
_POL, _INST = {}, {}


def cls_of(name):
    m = re.match(r"(RC|R|C)(\d)", name.upper())
    return m.group(1) + m.group(2) if m else "NA"


def _init(policy_specs):
    import numpy as np
    from sgalnse.instance import read_schneider
    from sgalnse.alns import run_baseline
    here = os.path.join(os.path.dirname(__file__), "..", "..", "data", "schneider", "c101C5.txt")
    run_baseline(read_schneider(here), "rw", 100, 0)            # JIT warm-up, excluded from timings
    if policy_specs:
        import torch
        torch.set_num_threads(1)
        from sgalnse.policy import load_policy
        for spec in policy_specs:
            key, path = spec.split("=", 1)
            if path.endswith(".json"):                          # distilled trees
                _POL[key] = json.load(open(path))
                continue
            net, cfg = load_policy(path)
            mf = os.path.join(os.path.dirname(path), "marginals.json")
            marg = {int(k): v for k, v in json.load(open(mf)).items()} if os.path.exists(mf) else None
            _POL[key] = (net, cfg, marg)


def _task(t):
    from sgalnse.instance import read_schneider
    from sgalnse.methods import run_method
    spec, path, T, seed, variant, tl = t
    if path not in _INST:
        _INST[path] = read_schneider(path)
    inst = _INST[path]
    rec = run_method(spec, inst, T, seed, variant, _POL, tl)
    rec["class"] = cls_of(inst.name)
    for k in ("trace", "actions", "routes"):
        rec[k] = json.dumps(rec[k])
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--pattern", default="*_21.txt")
    ap.add_argument("--variants", nargs="+", default=["PR", "FR"])
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--T", nargs="+", type=int, default=[5000])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--time-from", default=None)
    ap.add_argument("--workers", type=int, default=n_workers(8))   # fixed load: run times are compared
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(a.data, a.pattern)))
    pol_specs = sorted({m.split("=")[0].split(":")[1] + "=" + m.split("=", 1)[1]
                        for m in a.methods if m.startswith(("sg:", "sgs:", "shuf:")) and "=" in m}
                       | {m for m in a.methods if m.startswith("tree:") and "=" in m})
    methods = [m.split("=")[0] for m in a.methods]
    limits = {}
    if a.time_from:
        import pandas as pd
        f, ref = a.time_from.split(":", 1)
        df = pd.read_csv(f)
        df = df[df.method == ref]
        limits = df.groupby(["instance", "variant"]).time_s.mean().to_dict()
    done = set()
    if os.path.exists(a.out):
        done = {(r["method"], r["instance"], r["variant"], int(r["seed"]), int(r["T"]))
                for r in csv.DictReader(open(a.out, encoding="utf-8"))}
    tasks = []
    for T in a.T:
        for p in paths:
            nm = os.path.splitext(os.path.basename(p))[0]
            for v in a.variants:
                for sd in range(a.seed_offset, a.seed_offset + a.seeds):
                    for m in methods:
                        if (m, nm, v, sd, T) in done:
                            continue
                        if m.startswith("rwp:") and v == "FR" and not m.endswith(("0-0", "0-1", "0-2")):
                            continue
                        tasks.append((m, p, T, sd, 0 if v == "FR" else 1, limits.get((nm, v)) if limits else None))
    tasks.sort(key=lambda t: -t[2])
    print(f"{len(tasks)} runs on {a.workers} workers", flush=True)
    if not tasks:
        sys.exit(0)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    new = not os.path.exists(a.out)
    # appending to a CSV written before the git_hash column existed: keep its header so that rows stay aligned
    fields = FIELDS if new else next(csv.reader(open(a.out, encoding="utf-8")))
    version = git_hash()
    print(f"code version: {version}" + ("" if "git_hash" in fields else " (not recorded: old CSV header)"), flush=True)
    with open(a.out, "a", newline="", encoding="utf-8") as fh, \
            mp.get_context("spawn").Pool(a.workers, _init, (pol_specs,)) as pool:
        w = csv.DictWriter(fh, fields, extrasaction="ignore")
        if new:
            w.writeheader()
        for i, rec in enumerate(pool.imap_unordered(_task, tasks, chunksize=1)):
            rec["git_hash"] = version
            w.writerow(rec)
            fh.flush()
            if i % 50 == 0:
                print(f"  {i + 1}/{len(tasks)}", flush=True)
