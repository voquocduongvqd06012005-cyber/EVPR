"""N3: distil a trained policy into one shallow decision tree per head (readable controller).

python scripts/distill.py results/models/pr_s0          -> results/models/pr_s0/tree.json

Data: the greedy policy runs on the 24 tuning instances (generator seeds 90000+i, never the benchmark), run seeds 0-2,
T = 5000; every segment gives one pair (global state features, greedy action a1..a5). The trees see only the
global features (env.G_NAMES), not the graph. Trees are fitted on tuning instances 0-17 (CART, Gini, depth <= 3, at
least 20 pairs per leaf) and their agreement with the policy is measured on the unseen instances 18-23 (one per class
C1, C2, R1, R2, RC1, RC2, since the class is i mod 6). The tree controller is then
evaluated on the benchmark like any method (spec tree:<name>=<dir>/tree.json, see methods.py).
"""
import json, os, sys
import multiprocessing as mp
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from provenance import git_hash, n_workers

DEPTH, MIN_LEAF, N_THR = 3, 20, 64
_NET = {}


TEST = set(range(18, 24))                                # held-out tuning instances, one per class


def _collect(args):
    path, i, seed = args
    from tune import make_inst
    from sgalnse.policy import load_policy
    from sgalnse.methods import run_policy, NetPolicy
    from sgalnse.env import global_features
    if path not in _NET:
        import torch
        torch.set_num_threads(1)
        _NET[path] = load_policy(path)
    net, cfg = _NET[path]
    rows = []

    class Rec(NetPolicy):
        def action(self, eng, obs_fn, greedy):
            a = super().action(eng, obs_fn, greedy)
            rows.append((global_features(eng, cfg.get("energy", True)).tolist(), [int(x) for x in a[:5]]))
            return a

    run_policy(make_inst(i), Rec(net), cfg, 5000, seed, cfg.get("variant", 1))
    return i, rows


def gini(y, n_cls):
    p = np.bincount(y, minlength=n_cls) / len(y)
    return 1.0 - (p * p).sum()


def fit(X, y, n_cls, depth=DEPTH):
    """CART with Gini impurity; returns a nested dict {f, t, l, r} or a leaf {a, n}."""
    leaf = {"a": int(np.bincount(y, minlength=n_cls).argmax()), "n": int(len(y))}
    if depth == 0 or len(y) < 2 * MIN_LEAF or len(np.unique(y)) == 1:
        return leaf
    best, g0 = None, gini(y, n_cls)
    for f in range(X.shape[1]):
        xs = X[:, f]
        cand = np.unique(np.quantile(xs, np.linspace(0, 1, N_THR + 2)[1:-1]))
        for t in cand:
            m = xs <= t
            nl = int(m.sum())
            if nl < MIN_LEAF or len(y) - nl < MIN_LEAF:
                continue
            g = (nl * gini(y[m], n_cls) + (len(y) - nl) * gini(y[~m], n_cls)) / len(y)
            if g < g0 - 1e-12 and (best is None or g < best[0]):
                best = (g, f, float(t))
    if best is None:
        return leaf
    _, f, t = best
    m = X[:, f] <= t
    node = {"f": f, "t": t, "l": fit(X[m], y[m], n_cls, depth - 1), "r": fit(X[~m], y[~m], n_cls, depth - 1)}
    if "a" in node["l"] and "a" in node["r"] and node["l"]["a"] == node["r"]["a"]:
        return leaf                                     # both sides give the same action: no split
    return node


def predict(node, g):
    while "a" not in node:
        node = node["l"] if g[node["f"]] <= node["t"] else node["r"]
    return node["a"]


def to_text(node, names, labels=None, ind=""):
    if "a" in node:
        a = labels[node["a"]] if labels else node["a"]
        return f"{ind}-> {a}  ({node['n']} pairs)\n"
    return (f"{ind}if {names[node['f']]} <= {node['t']:.4g}:\n" + to_text(node["l"], names, labels, ind + "  ")
            + f"{ind}else:\n" + to_text(node["r"], names, labels, ind + "  "))


if __name__ == "__main__":
    mdir = sys.argv[1].rstrip("/")
    path = os.path.join(mdir, "last.pt")
    from sgalnse.env import G_NAMES
    tasks = [(path, i, s) for i in range(24) for s in (0, 1, 2)]
    with mp.get_context("spawn").Pool(n_workers(os.cpu_count())) as p:
        res = p.map(_collect, tasks, chunksize=1)
    tr = [r for i, rows in res if i not in TEST for r in rows]
    te = [r for i, rows in res if i in TEST for r in rows]
    Xtr, Ytr = np.array([g for g, _ in tr]), np.array([a for _, a in tr])
    Xte, Yte = np.array([g for g, _ in te]), np.array([a for _, a in te])
    n_cls = (19, 5, 3, 4, 3)
    trees, agree, agree_tr, majority = [], {}, {}, {}
    for k in range(5):
        t = fit(Xtr, Ytr[:, k], n_cls[k])
        trees.append(t)
        agree[k] = float(np.mean([predict(t, g) == a for g, a in zip(Xte, Yte[:, k])]))
        agree_tr[k] = float(np.mean([predict(t, g) == a for g, a in zip(Xtr, Ytr[:, k])]))
        majority[k] = float(np.bincount(Yte[:, k], minlength=n_cls[k]).max() / len(Yte))
    from sgalnse.policy import load_policy
    cfg = load_policy(path)[1]
    rec4 = ["FULL", "MIN", "BUFFER", "SLACK"]
    out = dict(trees=trees, cfg=json.loads(json.dumps(cfg, default=str)), features=G_NAMES,
               agree_holdout=agree, agree_train=agree_tr, majority_holdout=majority,
               n_train=len(tr), n_holdout=len(te), holdout_instances=sorted(TEST), depth=DEPTH, min_leaf=MIN_LEAF, git_hash=git_hash(),
               text={k: to_text(trees[k], G_NAMES, rec4 if k == 3 else None) for k in range(5)})
    json.dump(out, open(os.path.join(mdir, "tree.json"), "w"), indent=1)
    print(f"{mdir}: {len(tr)} training pairs, {len(te)} held-out pairs")
    for k in range(5):
        print(f"a{k + 1}: agreement {agree[k]:.3f} (train {agree_tr[k]:.3f}, majority {majority[k]:.3f})")
    print(out["text"][3])
