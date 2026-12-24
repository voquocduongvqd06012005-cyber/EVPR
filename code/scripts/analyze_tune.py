"""Headroom of every control lever and Gate 2, from results/tune/*. Score = 100 dNV + 100 dTD / TD against ALNS-KC per
(instance, seed), so that one vehicle outweighs any distance change; it ranks the configurations. Gate 2 is
hierarchical, with the margins of the equivalence tests: the held-out headroom of a4 (PR) passes if it saves at least 0.1
vehicle per instance, or if it stays within 0.1 vehicle and saves at least td_margin % distance (from the A/A test).
Writes results/e5_summary.json."""
import json, os
import numpy as np
import pandas as pd
D = "results/tune"
EXPERT = (18, 4, 1, 1, 0)
HEADS = ("a1 operators", "a2 destroy scale", "a3 temperature", "a4 recharging", "a5 station rule")


def parse(sp):
    return [int(x) for x in sp.split(":")[1].split("-")]


def head_of(sp):
    a = parse(sp)
    diff = [k for k in range(5) if a[k] != EXPERT[k]]
    return diff[0] if len(diff) == 1 else (-1 if not diff else None)


def schedule_head(sp):
    A, B = (list(map(int, x.split("-"))) for x in sp.split(":")[1].split("/"))
    diff = [k for k in range(5) if A[k] != EXPERT[k] or B[k] != EXPERT[k]]
    return (diff[0] if len(diff) == 1 else None), A, B


out = {}
gates = json.load(open("results/gates.json")) if os.path.exists("results/gates.json") else {}
margin = float(gates.get("td_margin", 0.5))
NV_MARGIN = 0.1


def gate_pass(h_nv, h_td):
    return bool(h_nv >= NV_MARGIN or (h_nv > -NV_MARGIN and h_td >= margin))


for V in ("PR", "FR"):
    if not os.path.exists(f"{D}/head_{V}.csv"):
        continue
    h = pd.read_csv(f"{D}/head_{V}.csv")
    h = h[h.spec != "kc"]
    h["head"] = h.spec.map(head_of)
    res = {}
    for k in range(5):
        x = h[(h["head"] == k) | (h["head"] == -1)]
        if V == "FR" and k == 3:
            continue
        val = x.spec.map(lambda s: parse(s)[k])
        x = x.assign(val=val)
        sc = x.groupby("val").score.mean()
        nv = x.groupby("val").NV.mean()
        best = int(sc.idxmax())
        cls = x.groupby(["cls", "val"]).score.mean().unstack()
        oracle_choice = cls.idxmax(1)
        oracle_score = float(x[x.val == x.cls.map(oracle_choice)].score.mean())
        # per-instance vehicles of the constant vs the class-oracle choice
        nv_const = x[x.val == best].groupby("inst").NV.mean()
        nv_or = pd.concat([x[(x.cls == c) & (x.val == oracle_choice[c])].groupby("inst").NV.mean() for c in cls.index])
        res[k] = dict(head=HEADS[k], scores={int(a): float(b) for a, b in sc.items()},
                      nv_per_inst={int(a): float(b) for a, b in nv.items()}, best_const=best, best_score=float(sc.max()),
                      expert_score=float(sc.get(EXPERT[k], 0.0)), spread=float(sc.max() - sc.min()),
                      class_choice={c: int(v) for c, v in oracle_choice.items()}, class_oracle_score=oracle_score,
                      class_headroom=oracle_score - float(sc.max()),
                      class_headroom_nv=float(nv_const.sum() - nv_or.reindex(nv_const.index).sum()))
    if os.path.exists(f"{D}/twophase_{V}.csv"):
        t = pd.read_csv(f"{D}/twophase_{V}.csv")
        t = t[t.spec != "kc"]
        sc = t.groupby("spec").score.mean()
        for sp, v in sc.items():
            k, A, B = schedule_head(sp)
            if k is None or k not in res:
                continue
            if A[k] != B[k] and v > res[k].get("best_sched_score", -1e9):
                res[k]["best_sched"], res[k]["best_sched_score"] = sp, float(v)
        for k in res:
            if "best_sched_score" in res[k]:
                res[k]["sched_headroom"] = res[k]["best_sched_score"] - res[k]["best_score"]
    if os.path.exists(f"{D}/holdout_{V}.csv"):
        ho = pd.read_csv(f"{D}/holdout_{V}.csv")
        hs = ho[ho.spec != "kc"].groupby("spec").score.mean()
        hcls = ho[ho.spec != "kc"].groupby(["cls", "spec"]).score.mean()
        hc = ho[ho.spec != "kc"].groupby("spec")[["nvg", "tdg"]].mean()
        hcc = ho[ho.spec != "kc"].groupby(["cls", "spec"])[["nvg", "tdg"]].mean()
        for k in res:
            r = res[k]
            a = list(EXPERT); a[k] = r["best_const"]
            bc = "static:" + "-".join(map(str, a))
            if bc in hs:
                r["holdout_const"] = float(hs[bc])
                ors, orc = [], []
                for c, v in r["class_choice"].items():
                    a = list(EXPERT); a[k] = v
                    sp = "static:" + "-".join(map(str, a))
                    if (c, sp) in hcls:
                        ors.append(hcls[(c, sp)]); orc.append(hcc.loc[(c, sp)].values)
                cand = {}
                if len(ors) == len(r["class_choice"]):
                    r["holdout_class_headroom"] = float(np.mean(ors) - hs[bc])
                    cand["class"] = (r["holdout_class_headroom"], *(np.mean(orc, 0) - hc.loc[bc].values))
                if r.get("best_sched") in hs:
                    r["holdout_sched_headroom"] = float(hs[r["best_sched"]] - hs[bc])
                    cand["sched"] = (r["holdout_sched_headroom"], *(hc.loc[r["best_sched"]].values - hc.loc[bc].values))
                if cand:
                    src = max(cand, key=lambda x: cand[x][0])
                    r["holdout_headroom"], r["holdout_headroom_nv"], r["holdout_headroom_td"] = map(float, cand[src])
                    r["holdout_headroom_source"] = src
    out[V] = res
    if V == "PR" and 3 in res:
        r4, r1 = res[3], res[0]
        hh = r4.get("holdout_headroom")
        ok = hh is not None and gate_pass(r4["holdout_headroom_nv"], r4["holdout_headroom_td"])
        out["gate2"] = dict(nv_margin=NV_MARGIN, td_margin=margin, a4_holdout_headroom=hh,
                            a4_holdout_headroom_nv=r4.get("holdout_headroom_nv"),
                            a4_holdout_headroom_td=r4.get("holdout_headroom_td"),
                            a1_holdout_headroom=r1.get("holdout_headroom"),
                            H2=bool(ok and hh > (r1.get("holdout_headroom") if r1.get("holdout_headroom") is not None else -1e9)),
                            outcome="A" if ok else "B")
    if V == "PR" and os.path.exists(f"{D}/rule_{V}.csv"):
        ru = pd.read_csv(f"{D}/rule_{V}.csv")
        out["rule_PR"] = ru[ru.spec != "kc"].groupby("spec")[["score", "nvg", "tdg"]].mean().round(4).to_dict("index")
    # tuned configurations re-scored on held-out seeds 3-4 (selected and scored on seeds 0-2: winner's curse)
    if os.path.exists(f"{D}/holdout_{V}.csv"):
        ho = pd.read_csv(f"{D}/holdout_{V}.csv")
        hm = ho[ho.spec != "kc"].groupby("spec")[["score", "nvg", "tdg"]].mean()
        tuned = {}
        for name, src in (("static", "static2"), ("rw", "rw"), ("rule", "rule")):
            fn = f"{D}/tuned_{name}_{V}.txt"
            if not os.path.exists(fn) or not os.path.exists(f"{D}/{src}_{V}.csv"):
                continue
            sp = open(fn).read().strip()
            t = pd.read_csv(f"{D}/{src}_{V}.csv")
            tuned[name] = dict(spec=sp, score_tune=float(t[t.spec == sp].score.mean()),
                               **({f"{c}_holdout": float(hm.loc[sp, c]) for c in hm.columns} if sp in hm.index else {}))
        if "static" in tuned and V == "PR":
            a = tuned["static"]["spec"].split(":")[1].split("-")
            A, B = list(a), list(a)
            A[3], B[3] = "1", "3"
            sp = "sched:" + "-".join(A) + "/" + "-".join(B)
            if sp in hm.index:
                tuned["min_then_slack"] = dict(spec=sp, **{f"{c}_holdout": float(hm.loc[sp, c]) for c in hm.columns})
        out[f"tuned_holdout_{V}"] = tuned
json.dump(out, open("results/e5_summary.json", "w"), indent=1)
for V in ("PR", "FR"):
    for k, r in out.get(V, {}).items():
        print(V, r["head"], "best", r["best_const"], f"{r['best_score']:+.3f}", "spread", f"{r['spread']:.3f}",
              "class-hr", f"{r['class_headroom']:+.3f}", "sched-hr", f"{r.get('sched_headroom', float('nan')):+.3f}",
              "holdout-hr", f"{r.get('holdout_headroom', float('nan')):+.3f}")
print(out.get("gate2"))
