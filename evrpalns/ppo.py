"""PPO (clipped surrogate, GAE) for segment-level ALNS MDP in EVRPTW with CPU-parallel environments.

Each update collects N complete episodes (one ALNS run each), normalises rewards by a running std,
runs `epochs` passes of minibatch PPO across all 4 action heads, and every `val_every` updates
validates the greedy policy against ALNS-RW on fixed generated EVRP instances.
"""
import csv
import os
import time
import numpy as np
import torch
import torch.nn as nn

from .alns import run_baseline
from .env import VecEnv
from .instance import random_instance
from .methods import run_policy, NetPolicy
from .policy import Policy, collate, save_policy


class RunningStd:
    def __init__(self):
        self.n, self.mean, self.m2 = 0, 0.0, 0.0

    def update(self, x):
        for v in np.asarray(x).ravel():               # Welford
            self.n += 1
            d = v - self.mean
            self.mean += d / self.n
            self.m2 += d * (v - self.mean)

    @property
    def std(self):
        return max(np.sqrt(self.m2 / max(self.n - 1, 1)), 1e-3)


def validation_set(env_cfg, n_inst=24, size=100, seed=12345):
    rng = np.random.default_rng(seed)
    insts = [random_instance(rng, (size,)) for _ in range(n_inst)]
    ref = [(e.nv_best, e.td_best) for e in (run_baseline(inst, "rw", env_cfg["T"], 777 + i) for i, inst in enumerate(insts))]
    return insts, np.array(ref)


def validate(policy, env_cfg, insts, ref):
    """Score vs ALNS-RW with reward weighting: 5 per vehicle saved + % distance saved (mean over instances)."""
    policy.eval()
    out = np.array([(e.nv_best, e.td_best) for e in
                    (run_policy(inst, NetPolicy(policy), env_cfg, env_cfg["T"], 777 + i) for i, inst in enumerate(insts))])
    policy.train()
    score = 5.0 * (ref[:, 0] - out[:, 0]) + 100.0 * (ref[:, 1] - out[:, 1]) / ref[:, 1]
    return float(score.mean()), float(np.mean(1e4 * out[:, 0] + out[:, 1]))


def gae(rewards, values, gamma, lam):
    """Advantages for one complete episode (terminal value 0)."""
    H = len(rewards)
    adv = np.zeros(H)
    last = 0.0
    for t in reversed(range(H)):
        nxt = values[t + 1] if t + 1 < H else 0.0
        last = rewards[t] + gamma * nxt - values[t] + gamma * lam * last
        adv[t] = last
    return adv


def train(env_cfg, ppo_cfg, model_cfg, out_dir, seed=0, log=print):
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(max(1, ppo_cfg.get("torch_threads", 2)))
    N, K = ppo_cfg["n_envs"], env_cfg["K"]
    H = env_cfg["T"] // K
    n_updates = max(1, ppo_cfg["episodes"] // N)
    max_sec = 60.0 * ppo_cfg.get("max_minutes", 0) or float("inf")

    policy = Policy(**model_cfg)
    opt = torch.optim.Adam(policy.parameters(), lr=ppo_cfg["lr"])
    log(f"EVRPTW parameters: {sum(p.numel() for p in policy.parameters()):,} | {N} envs x {H} decisions | {n_updates} updates")

    val_insts, val_ref = validation_set(env_cfg, ppo_cfg.get("val_instances", 24), ppo_cfg.get("val_size", 100))
    sizes = list(env_cfg.get("sizes", [50, 100]))
    curriculum = ppo_cfg.get("curriculum", True) and len(sizes) > 1

    venv = VecEnv({**env_cfg, "sizes": sizes[:1] if curriculum else sizes}, N, seed + 1)
    rstd = RunningStd()
    t_rng = np.random.default_rng(seed + 7)
    best, t0 = -1e9, time.time()

    with open(os.path.join(out_dir, "train_log.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["update", "episodes", "mean_return", "loss_pi", "loss_v", "entropy",
                    "val_impr_vs_rw_pct", "val_f", "time_s", "top_action_share", "n_actions"])

        try:
            for u in range(n_updates):
                if curriculum and u == int(ppo_cfg.get("curriculum_switch", 0.4) * n_updates):
                    venv.set_cfg(sizes=sizes)
                    log(f"curriculum: sizes -> {sizes}")

                if env_cfg.get("T_choices"):                   # budget randomisation: one T per update
                    Tu = int(t_rng.choice(env_cfg["T_choices"]))
                    venv.set_cfg(T=Tu)
                    H = Tu // K

                # ---- rollout: N complete episodes of H decisions
                obs = venv.reset()
                O, A, LP, V, R = ([[] for _ in range(N)] for _ in range(5))

                for _ in range(H):
                    a, lp, v = policy.act(obs)
                    nobs, r, _, _, _ = venv.step(a)
                    for i in range(N):
                        O[i].append(obs[i])
                        A[i].append(a[i])
                        LP[i].append(lp[i])
                        V[i].append(v[i])
                        R[i].append(r[i])
                    obs = nobs

                ep_ret = np.array([sum(R[i]) for i in range(N)])

                # action diversity
                flat_acts = np.array([x for Ai in A for x in Ai])
                _, cnt = np.unique(flat_acts, axis=0, return_counts=True)
                top_share, n_act = cnt.max() / cnt.sum(), len(cnt)

                rstd.update(np.concatenate([np.array(R[i]) for i in range(N)]))
                advs = [gae(np.array(R[i]) / rstd.std, np.array(V[i]), ppo_cfg["gamma"], ppo_cfg["lam"]) for i in range(N)]
                rets = [advs[i] + np.array(V[i]) for i in range(N)]

                obs_f = [o for Oi in O for o in Oi]
                act = torch.as_tensor(flat_acts, dtype=torch.long)
                old_lp = torch.as_tensor(np.array([x for Li in LP for x in Li]), dtype=torch.float32)
                adv = torch.as_tensor(np.concatenate(advs), dtype=torch.float32)
                ret = torch.as_tensor(np.concatenate(rets), dtype=torch.float32)
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)

                # ---- PPO minibatch updates
                clip = ppo_cfg["clip"]
                ent_w = ppo_cfg["ent_start"] + (u / max(n_updates - 1, 1)) * (ppo_cfg["ent_end"] - ppo_cfg["ent_start"])
                mb_size = min(ppo_cfg.get("minibatch", 256), len(obs_f))
                idx = np.arange(len(obs_f))

                losses_pi, losses_v, ents = [], [], []

                for _ in range(ppo_cfg["epochs"]):
                    np.random.shuffle(idx)
                    for s in range(0, len(idx), mb_size):
                        mb = idx[s:s + mb_size]
                        bt = collate([obs_f[i] for i in mb])
                        new_lp, ent, v = policy.evaluate(bt, act[mb])
                        ratio = torch.exp(new_lp - old_lp[mb])
                        surr1 = ratio * adv[mb]
                        surr2 = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * adv[mb]
                        loss_pi = -torch.min(surr1, surr2).mean()
                        loss_v = 0.5 * ((v - ret[mb]) ** 2).mean()
                        loss = loss_pi + loss_v - ent_w * ent.mean()

                        opt.zero_grad()
                        loss.backward()
                        nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                        opt.step()

                        losses_pi.append(float(loss_pi.detach()))
                        losses_v.append(float(loss_v.detach()))
                        ents.append(float(ent.mean().detach()))

                # ---- validation against ALNS-RW
                val_score, val_f = float("nan"), float("nan")
                if (u + 1) % ppo_cfg.get("val_every", 5) == 0 or u == n_updates - 1:
                    val_score, val_f = validate(policy, env_cfg, val_insts, val_ref)
                    if val_score > best:
                        best = val_score
                        save_policy(policy, os.path.join(out_dir, "best.pt"))

                t_now = time.time() - t0
                w.writerow([
                    u + 1, (u + 1) * N, f"{float(ep_ret.mean()):.3f}",
                    f"{float(np.mean(losses_pi)):.4f}", f"{float(np.mean(losses_v)):.4f}",
                    f"{float(np.mean(ents)):.3f}", f"{val_score:.2f}",
                    f"{val_f:.1f}" if not np.isnan(val_f) else "",
                    f"{t_now:.1f}", f"{top_share:.3f}", n_act
                ])
                fh.flush()

                if (u + 1) % ppo_cfg.get("val_every", 5) == 0 or u == n_updates - 1:
                    log(f"update {u + 1:4d}/{n_updates} | return {ep_ret.mean():6.2f} | "
                        f"val vs RW {val_score:+5.2f}% (f={val_f:.1f}) | {t_now / 60:.1f}m")

                save_policy(policy, os.path.join(out_dir, "last.pt"))
                if t_now >= max_sec:
                    log(f"reached time cap {ppo_cfg['max_minutes']} minutes; stopping")
                    break

        finally:
            venv.close()
