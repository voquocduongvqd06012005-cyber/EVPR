"""Train a policy:  python scripts/train.py --name pr_s0 [--set env.variant=0 seed=1 ppo.gamma=0.99 ...]"""
import argparse, os, sys
import yaml
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def set_path(cfg, dotted, value):
    *keys, last = dotted.split(".")
    d = cfg
    for k in keys:
        d = d.setdefault(k, {})
    d[last] = yaml.safe_load(value)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--name", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--out", default="results/models")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    for s in a.set:
        set_path(cfg, *s.split("=", 1))
    from sgalnse.ppo import train
    from provenance import git_hash
    out = os.path.join(a.out, a.name)
    os.makedirs(out, exist_ok=True)
    cfg["git_hash"] = git_hash()
    yaml.safe_dump(cfg, open(os.path.join(out, "config.yaml"), "w", encoding="utf-8"))
    env = cfg["env"]
    env["use_a1"], env["use_a2"], env["use_a3"], env["use_a4"], env["use_a5"] = env["use_heads"]
    model = dict(cfg["model"], use_heads=env["use_heads"], variant=env["variant"])
    train(env, cfg["ppo"], model, out, seed=cfg.get("seed", 0), log=lambda m: print(m, flush=True))
