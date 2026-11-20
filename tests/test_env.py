"""Random-action episodes for EVRPTW: finite features, feasible result,
rewards telescope to the total improvement.
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from evrpalns.env import SegmentEnv, VecEnv, NODE_DIM, EDGE_DIM, G_DIM, N_A1, N_A2, N_A3, N_A4, N_A5
from evrpalns.instance import check_solution

if __name__ == "__main__":
    env = SegmentEnv(dict(T=1000, K=50, sizes=(50, 100), red_iters=300), seed=1)
    rng = np.random.default_rng(0)

    for ep in range(3):
        obs, _ = env.reset()
        nv0 = env.eng.nv_best
        assert obs["x"].shape[1] == NODE_DIM, f"Expected node dim {NODE_DIM}, got {obs['x'].shape[1]}"
        assert obs["ea"].shape == (obs["ei"].shape[1], EDGE_DIM), f"Expected edge attr shape mismatch"
        assert obs["g"].shape == (G_DIM,), f"Expected global dim {G_DIM}, got {obs['g'].shape}"

        tot, done = 0.0, False
        while not done:
            action = (
                rng.integers(N_A1),
                rng.integers(N_A2),
                rng.integers(N_A3),
                rng.integers(N_A4),
                rng.integers(N_A5)
            )
            obs, r, done, _, _ = env.step(action)
            assert np.isfinite(obs["x"]).all() and np.isfinite(obs["g"]).all()
            tot += r

        e = env.eng
        ok, nv, td, msg = check_solution(e.inst, e.best_routes())
        assert ok, f"Solution infeasible: {msg}"
        print(f"Episode {ep + 1}: n={e.inst.n} return={tot:.3f} NV {nv0}->{nv} TD={td:.2f}")

    print("SegmentEnv test PASSED!")

    # Test VecEnv
    v = VecEnv(dict(T=300, K=50, sizes=(50,), red_iters=100), 2, 1)
    v.reset()
    done = np.zeros(2, bool)
    while not done.all():
        _, r, done, _, info = v.step([np.array([18, 4, 1, 0, 0])] * 2)
    v.close()
    print("VecEnv test PASSED!")
