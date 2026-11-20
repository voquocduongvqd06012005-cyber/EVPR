"""Unit tests for GNN policy, collate, and gradient flow in EVRPTW (SG-ALNS-E)."""
import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from evrpalns.env import SegmentEnv, N_A1, N_A2, N_A3, N_A4, N_A5
from evrpalns.policy import Policy, collate, save_policy, load_policy

if __name__ == "__main__":
    torch.manual_seed(42)
    policy = Policy(h=64, layers=3, encoder="gnn")

    env = SegmentEnv(dict(T=200, K=50, sizes=(50,)), seed=1)
    obs1, _ = env.reset()
    obs2, _ = env.reset()
    obs_list = [obs1, obs2]

    # Test collate
    bt = collate(obs_list)
    assert bt["B"] == 2
    assert bt["x"].ndim == 2
    assert bt["ei"].shape[0] == 2
    assert bt["ea"].ndim == 2

    # Test forward
    logits, v = policy(bt)
    l1, l2, l3, l4, l5 = logits
    assert l1.shape == (2, N_A1)
    assert l2.shape == (2, N_A2)
    assert l3.shape == (2, N_A3)
    assert l4.shape == (2, N_A4)
    assert l5.shape == (2, N_A5)
    assert v.shape == (2,)

    # Test act
    a, lp, val = policy.act(obs_list, greedy=False)
    assert a.shape == (2, 5)
    assert lp.shape == (2,)
    assert val.shape == (2,)

    # Test evaluate
    act_tensor = torch.as_tensor(a, dtype=torch.long)
    log_prob, entropy, val_eval = policy.evaluate(bt, act_tensor)
    assert log_prob.shape == (2,)
    assert entropy.shape == (2,)

    # Test backward pass
    loss = -log_prob.mean() + 0.5 * (val_eval ** 2).mean() - 0.01 * entropy.mean()
    loss.backward()
    for name, p in policy.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"Zero gradient in parameter {name}"

    # Test save and load
    tmp_path = "tests/tmp_policy.pt"
    save_policy(policy, tmp_path)
    loaded = load_policy(tmp_path)
    a_loaded, _, _ = loaded.act(obs_list, greedy=True)
    a_orig, _, _ = policy.act(obs_list, greedy=True)
    assert (a_loaded == a_orig).all()
    if os.path.exists(tmp_path):
        os.remove(tmp_path)

    print("Policy and GNN tests PASSED successfully!")
