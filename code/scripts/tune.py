"""Headroom analysis and tuning of the baselines, on generated instances with 100 customers (never on the benchmark).
Score of a configuration against ALNS-KC on the same instance and seed: 100 * dNV + 100 * dTD / TD_kc (positive = better
than ALNS-KC; one vehicle outweighs any distance change). Columns nvg = NV_kc - NV and tdg = 100 dTD / TD_kc keep the
two components. A head is a control lever a1..a5; the expert action is the one that reproduces ALNS-KC.

python scripts/tune.py head PR         # every value of every head, the other heads at the expert action
python scripts/tune.py twophase PR     # two-phase schedules (switch at T/2) of every head; a1 over its 4 best values in
                                       # `head` and the expert roulette wheel (25 schedules)
python scripts/tune.py static2 PR      # tuned static action: full factorial of the 2 best values per head
python scripts/tune.py rw PR           # tuned roulette wheel (12 configurations)
python scripts/tune.py rule PR         # tuned rule: thresholds of the state-dependent rule on the tuned static action
python scripts/tune.py holdout PR      # the selected constants and schedules again, on the held-out seeds 3-4
python scripts/tune.py battery PR <s>  # the constant values of a4 on instances with battery scale s
python scripts/tune.py redsched PR     # timing of the route minimisation: ALNS-KC with alns.RED_SCHEDS (early, late,
                                       # none), seeds 0-4; oracle by class chosen on seeds 0-2, scored on 3-4
Instances: 24 = 4 per class (R1, R2, C1, C2, RC1, RC2), generator seeds 90000+i; run seeds 0-2.
"""
import itertools, json, os, sys, time
import multiprocessing as mp
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from provenance import git_hash, n_workers
OUT = "results/tune"
CLASSES = ["R1", "R2", "C1", "C2", "RC1", "RC2"]
EXPERT = (18, 4, 1, 1, 0)
HEAD_N = (19, 5, 3, 4, 3)
LAM_NV = 100.0


def rank_desc(s, order):
    """Scores sorted best first; ties keep the grid order (smaller thresholds / values first), so that the selection
    does not depend on an unstable sort."""
    pos = {sp: i for i, sp in enumerate(order)}
    return s.iloc[np.lexsort((s.index.map(lambda x: pos.get(x, len(pos))).values, -s.values))]


def make_inst(i, scale=1.0):
    from ecarl.instance import generate
    c = CLASSES[i % 6]
    rng = np.random.default_rng(90000 + i)
    return generate(100, c[:-1], c[-1] == "2", rng, name=f"tune{i}_{c}", battery_scale=scale)


def feasible(i, scale=1.0):
    """Same rule as the training draws (instance.random_instance): an instance on which the greedy start cannot insert
    every customer is dropped. Checked under FR and under every PR recharging policy, since the specs vary a4. Only the
    battery runs (scale < 1) lose instances; at scale 1 all 24 pass."""
    from ecarl.alns import greedy_start, make_cfg
    from ecarl import core as C
    inst = make_inst(i, scale)
    try:
        greedy_start(inst, make_cfg(0, C.P_FULL, 0))
        for p in range(4):
            greedy_start(inst, make_cfg(1, p, 0))
    except RuntimeError:
        return False
    return True


_IC = {}


def job(args):
    spec, i, seed, variant, scale = args
    from ecarl.methods import run_method
    key = (i, scale)
    if key not in _IC:
        _IC[key] = make_inst(i, scale)
    t0 = time.process_time()
    r = run_method(spec, _IC[key], 5000, seed, variant, {})
    return spec, i, CLASSES[i % 6], seed, r["NV"], r["TD"], time.process_time() - t0


def run_grid(specs, variant, seeds=(0, 1, 2), n_inst=24, scale=1.0, workers=None):
    specs = ["kc"] + [s for s in specs if s != "kc"]
    insts = [i for i in range(n_inst) if feasible(i, scale)]
    if len(insts) < n_inst:
        print(f"scale {scale}: dropped instances {sorted(set(range(n_inst)) - set(insts))} (greedy start infeasible)",
              flush=True)
    tasks = [(s, i, sd, variant, scale) for s in specs for i in insts for sd in seeds]
    workers = workers or n_workers(os.cpu_count())   # scores do not depend on run time
    t0 = time.time()
    with mp.get_context("spawn").Pool(workers) as p:
        res = p.map(job, tasks, chunksize=1)
    df = pd.DataFrame(res, columns=["spec", "inst", "cls", "seed", "NV", "TD", "cpu_s"])
    df["git_hash"] = git_hash()
    print(f"{len(tasks)} runs: {df.cpu_s.sum() / 3600:.2f} CPU-h, {(time.time() - t0) / 60:.1f} wall-min", flush=True)
    ref = df[df.spec == "kc"].set_index(["inst", "seed"])
    df = df.join(ref[["NV", "TD"]], on=["inst", "seed"], rsuffix="_kc")
    df["nvg"] = df.NV_kc - df.NV
    df["tdg"] = 100 * (df.TD_kc - df.TD) / df.TD_kc
    df["score"] = LAM_NV * df.nvg + df.tdg
    return df


def static(a):
    return "static:" + "-".join(str(x) for x in a)


def head_specs(variant):
    out = []
    for k, nk in enumerate(HEAD_N):
        if variant == 0 and k == 3:
            continue
        for v in range(nk):
            a = list(EXPERT)
            a[k] = v
            out.append((k, v, static(a)))
    return out


if __name__ == "__main__":
    mode, var = sys.argv[1], sys.argv[2]
    variant = 0 if var == "FR" else 1
    os.makedirs(OUT, exist_ok=True)
    f = lambda name: f"{OUT}/{name}_{var}.csv"
    if mode == "head":
        hs = head_specs(variant)
        df = run_grid(sorted({s for _, _, s in hs}), variant)
        df.to_csv(f("head"), index=False)
        s = df.groupby("spec").score.mean()
        best = {}
        for k in range(5):
            vals = [(v, s[sp]) for kk, v, sp in hs if kk == k]
            if vals:
                vals.sort(key=lambda x: -x[1])
                best[k] = [v for v, _ in vals[:2]]
                print(f"head a{k + 1}: " + ", ".join(f"{v}:{sc:+.3f}" for v, sc in vals))
        json.dump(best, open(f"{OUT}/head_top2_{var}.json", "w"))
    elif mode == "twophase":
        specs = []
        h = pd.read_csv(f("head"))
        s1 = h[h.spec.isin([static([v] + list(EXPERT[1:])) for v in range(HEAD_N[0])])].groupby("spec").score.mean()
        a1_vals = sorted({int(sp.split(":")[1].split("-")[0]) for sp in s1.sort_values(ascending=False).index[:4]} | {EXPERT[0]})
        for k in range(5):
            if variant == 0 and k == 3:
                continue
            vals = a1_vals if k == 0 else range(HEAD_N[k])
            for u, v in itertools.product(vals, repeat=2):
                A, B = list(EXPERT), list(EXPERT)
                A[k], B[k] = u, v
                specs.append("sched:" + "-".join(map(str, A)) + "/" + "-".join(map(str, B)))
        df = run_grid(specs, variant)
        df.to_csv(f("twophase"), index=False)
    elif mode == "static2":
        top = {int(k): v for k, v in json.load(open(f"{OUT}/head_top2_{var}.json")).items()}
        lists = [top.get(k, [EXPERT[k]]) for k in range(5)]
        if variant == 0:
            lists[3] = [0]
        specs = [static(a) for a in itertools.product(*lists)]
        df = run_grid(specs, variant)
        df.to_csv(f("static2"), index=False)
        s = rank_desc(df[df.spec != "kc"].groupby("spec").score.mean(), specs)
        print(s.head(8).round(3).to_string())
        open(f"{OUT}/tuned_static_{var}.txt", "w").write(s.index[0])
    elif mode == "rw":
        specs = [f"rwt:{K}-{rho}-{qhi}-{m}" for K, rho, qhi, m in
                 itertools.product((100,), (0.1, 0.3), (0.3, 0.4), (0.3, 1.0, 3.0))]
        df = run_grid(specs, variant)
        df.to_csv(f("rw"), index=False)
        s = rank_desc(df[df.spec != "kc"].groupby("spec").score.mean(), specs)
        print(s.head(5).round(3).to_string())
        open(f"{OUT}/tuned_rw_{var}.txt", "w").write(s.index[0])
    elif mode == "rule":
        if variant == 0:
            sys.exit("the rule controls a4, which is fixed to FULL under FR")
        base = open(f"{OUT}/tuned_static_{var}.txt").read().strip().split(":")[1]
        specs = [f"rule:{base}:{r}-{t}" for r, t in itertools.product((0.05, 0.1, 0.2), (0.3, 0.5, 1.0))]
        df = run_grid(specs, variant)
        df.to_csv(f("rule"), index=False)
        s = rank_desc(df[df.spec != "kc"].groupby("spec").score.mean(), specs)
        print(s.round(3).to_string())
        open(f"{OUT}/tuned_rule_{var}.txt", "w").write(s.index[0])
    elif mode == "holdout":
        specs = [l.strip() for l in open(f"{OUT}/holdout_specs_{var}.txt") if l.strip()]
        df = run_grid(specs, variant, seeds=(3, 4))
        df.to_csv(f("holdout"), index=False)
    elif mode == "battery":
        scale = float(sys.argv[3])
        specs = [static([18, 4, 1, p, 0]) for p in range(4)]
        df = run_grid(specs, variant, scale=scale)
        df.to_csv(f"{OUT}/battery_{scale}_{var}.csv", index=False)
    elif mode == "redsched":
        specs = [f"kcr:{s}" for s in ("early", "late", "none")]
        df = run_grid(specs, variant, seeds=(0, 1, 2, 3, 4))
        df.to_csv(f("redsched"), index=False)
        print(df.groupby("spec")[["nvg", "tdg", "score"]].mean().round(3).to_string())
        sel, ho = df[df.seed <= 2], df[df.seed >= 3]
        pick = sel.groupby(["cls", "spec"]).score.mean().unstack().idxmax(axis=1)   # ties: kc (listed first)
        orc = ho[ho.spec == ho.cls.map(pick)]
        out = dict(pick=pick.to_dict(), runs=int(len(orc)), dnv=float(orc.nvg.mean()), dtd=float(orc.tdg.mean()),
                   score=float(orc.score.mean()),
                   none_dnv=float(ho[ho.spec == "kcr:none"].nvg.mean()),
                   none_dtd=float(ho[ho.spec == "kcr:none"].tdg.mean()))
        out["large"] = bool(out["dnv"] >= 0.1 or (out["dnv"] >= 0 and out["dtd"] >= 0.5))   # TOST margins
        json.dump(out, open(f"{OUT}/redsched_{var}.json", "w"), indent=1)
        print(f"schedule chosen by class on seeds 0-2: {out['pick']}")
        print(f"hold-out seeds 3-4, oracle by class vs the even schedule (KC): {out['dnv']:+.3f} vehicles/run, "
              f"{out['dtd']:+.3f} % TD; no periodic reduction: {out['none_dnv']:+.3f} vehicles/run, "
              f"{out['none_dtd']:+.3f} % TD; headroom {'LARGE' if out['large'] else 'small'} "
              f"(margins 0.1 vehicle, 0.5 % TD)")
    else:
        sys.exit(f"unknown mode {mode}")
