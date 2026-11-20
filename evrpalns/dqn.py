"""Segment-level value-based agent for EVRPTW:
Branching Dueling Double DQN (BDQ, Tavakoli et al. 2018) with the same GINE encoder as PPO policy.
One Q-branch per action component (a1: 19, a2: 5, a3: 3, a4: 4, a5: 3) on a shared state value.
"""
import csv
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .env import VecEnv, N_A1, N_A2, N_A3, N_A4, N_A5
from .policy import Policy, collate, save_policy
from .ppo import RunningStd, validation_set, validate

N_BRANCH = (N_A1, N_A2, N_A3, N_A4, N_A5)


class QPolicy(nn.Module):
    """Dueling branching Q-network on top of Policy encoder."""

    def __init__(self, h=64, layers=3, encoder="gnn", ctx=False, **_):
        super().__init__()
        self.cfg = dict(h=h, layers=layers, encoder=encoder, ctx=ctx, kind="bdq")
        self.enc = Policy(h=h, layers=layers, encoder=encoder, ctx=ctx, prior=False)
        z = 2 * h + 64
        self.trunk = nn.Sequential(nn.Linear(z, 128), nn.ReLU())
        self.value = nn.Linear(128, 1)
        self.adv = nn.ModuleList([nn.Linear(128, k) for k in N_BRANCH])

    def forward(self, bt):
        t = self.trunk(self.enc.embed(bt))
        v = self.value(t)
        return [v + a - a.mean(-1, keepdim=True) for a in (head(t) for head in self.adv)]

    @torch.no_grad()
    def act(self, obs_list, greedy=True, eps=0.0, rng=None):
        qs = self(collate(obs_list))
        a = torch.stack([q.argmax(-1) for q in qs], -1).cpu().numpy()
        if not greedy and eps > 0:
            rng = rng or np.random
            for i in range(len(obs_list)):
                for d, k in enumerate(N_BRANCH):
                    if rng.random() < eps:
                        a[i, d] = rng.integers(k) if hasattr(rng, "integers") else rng.randint(k)
        return a, None, None


def _compact(o):
    return {"x": o["x"], "ei": o["ei"].astype(np.int32), "ea": o["ea"], "g": o["g"]}


def _expand(o):
    return {"x": o["x"], "ei": o["ei"].astype(np.int64), "ea": o["ea"], "g": o["g"]}


def train_bdq(env_cfg, cfg, model_cfg, out_dir, seed=0, log=print):
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    torch.set_num_threads(max(1, cfg.get("torch_threads", 2)))
    N, H = cfg["n_envs"], env_cfg["T"] // env_cfg["K"]
    rounds = max(1, cfg["episodes"] // N)

    q, q_tgt = QPolicy(**model_cfg), QPolicy(**model_cfg)
    q_tgt.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=cfg["lr"])
    log(f"BDQ parameters: {sum(p.numel() for p in q.parameters()):,} | {N} envs x {H} decisions | {rounds} rounds")

    val_insts, val_ref = validation_set(env_cfg, cfg.get("val_instances", 24), cfg.get("val_size", 100))
    sizes = list(env_cfg.get("sizes", [50, 100]))
    curriculum = cfg.get("curriculum", True) and len(sizes) > 1

    venv = VecEnv({**env_cfg, "sizes": sizes[:1] if curriculum else sizes}, N, seed + 1)
    rstd = RunningStd()
    cap = cfg["buffer"]
    S, A, R, S2, D = [None] * cap, np.zeros((cap, len(N_BRANCH)), np.int64), np.zeros(cap, np.float32), [None] * cap, np.zeros(cap, np.float32)
    ptr = size = n_grad = 0
    total_steps = rounds * H
    best, t0, step = -1e9, time.time(), 0

    fh = open(os.path.join(out_dir, "train_log.csv"), "w", newline="")
    w = csv.writer(fh)
    w.writerow(["update", "episodes", "mean_return", "loss_pi", "loss_v", "entropy", "val_impr_vs_rw_pct", "val_f", "time_s"])

    try:
        for u in range(rounds):
            if curriculum and u == int(cfg.get("curriculum_switch", 0.4) * rounds):
                venv.set_cfg(sizes=sizes)
                log(f"curriculum: sizes -> {sizes}")

            obs = venv.reset()
            ep_ret = np.zeros(N)
            losses = []

            for h in range(H):
                frac = min(1.0, step / (cfg["eps_frac"] * total_steps))
                eps = cfg["eps_start"] + frac * (cfg["eps_end"] - cfg["eps_start"])
                a, _, _ = q.act(obs, greedy=False, eps=eps, rng=rng)
                nobs, r, done, _, _ = venv.step(a)
                rstd.update(r)
                ep_ret += r

                for i in range(N):
                    S[ptr], A[ptr], R[ptr], S2[ptr], D[ptr] = _compact(obs[i]), a[i], r[i], _compact(nobs[i]), float(done[i])
                    ptr = (ptr + 1) % cap
                    size = min(size + 1, cap)

                obs = nobs
                step += 1

                if size >= cfg["batch"]:
                    for _ in range(cfg.get("updates_per_step", 1)):
                        idx = rng.choice(size, cfg["batch"], replace=False)
                        b_s = collate([_expand(S[j]) for j in idx])
                        b_s2 = collate([_expand(S2[j]) for j in idx])
                        b_a = torch.as_tensor(A[idx])
                        b_r = torch.as_tensor(R[idx] / rstd.std)
                        b_d = torch.as_tensor(D[idx])

                        with torch.no_grad():
                            next_qs = q(b_s2)
                            next_acts = [qi.argmax(-1) for qi in next_qs]
                            tgt_qs = q_tgt(b_s2)
                            target = b_r[:, None] + (1.0 - b_d[:, None]) * cfg["gamma"] * torch.stack(
                                [ti.gather(1, ai[:, None]).squeeze(1) for ti, ai in zip(tgt_qs, next_acts)], 1
                            )

                        cur_qs = q(b_s)
                        loss = sum(
                            F.smooth_l1_loss(qi.gather(1, b_a[:, d, None]).squeeze(1), target[:, d])
                            for d, qi in enumerate(cur_qs)
                        )

                        opt.zero_grad()
                        loss.backward()
                        nn.utils.clip_grad_norm_(q.parameters(), 10.0)
                        opt.step()
                        losses.append(float(loss))
                        n_grad += 1

                        if n_grad % cfg["target_every"] == 0:
                            q_tgt.load_state_dict(q.state_dict())

            # Validation
            val_score, val_f = float("nan"), float("nan")
            if (u + 1) % cfg.get("val_every", 5) == 0 or u == rounds - 1:
                val_score, val_f = validate(q, env_cfg, val_insts, val_ref)
                if val_score > best:
                    best = val_score
                    save_policy(q, os.path.join(out_dir, "best.pt"))

            t_now = time.time() - t0
            mean_loss = float(np.mean(losses)) if losses else 0.0
            w.writerow([
                u + 1, (u + 1) * N, f"{float(ep_ret.mean()):.3f}",
                "", f"{mean_loss:.4f}", "", f"{val_score:.2f}",
                f"{val_f:.1f}" if not np.isnan(val_f) else "", f"{t_now:.1f}"
            ])
            fh.flush()

            if (u + 1) % cfg.get("val_every", 5) == 0 or u == rounds - 1:
                log(f"round {u + 1:4d}/{rounds} | return {ep_ret.mean():6.2f} | "
                    f"val vs RW {val_score:+5.2f}% (f={val_f:.1f}) | {t_now / 60:.1f}m")

            save_policy(q, os.path.join(out_dir, "last.pt"))

    finally:
        venv.close()
        fh.close()
