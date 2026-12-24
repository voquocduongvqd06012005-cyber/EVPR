"""Write the 24 generated test instances (seeds 70000+i, 4 per class, n = 100) at a battery scale, in the Schneider
format, for E10:  python scripts/write_gen.py 0.8 -> ../data/gen_b0.8/"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sgalnse.instance import generate
from sgalnse.alns import greedy_start, make_cfg
from sgalnse import core as C


def feasible(inst):
    """Drop an instance on which the greedy start cannot insert every customer (FR, or PR under any charging policy):
    the same rule as the training draws (docs/08 §8.10). Only tight batteries (scale < 1) lose instances."""
    try:
        greedy_start(inst, make_cfg(0, C.P_FULL, 0))
        for p in range(4):
            greedy_start(inst, make_cfg(1, p, 0))
    except RuntimeError:
        return False
    return True

CLASSES = ["R1", "R2", "C1", "C2", "RC1", "RC2"]
scale = float(sys.argv[1])
out = f"../data/gen_b{scale}"
os.makedirs(out, exist_ok=True)
for i in range(24):
    c = CLASSES[i % 6]
    inst = generate(100, c[:-1], c[-1] == "2", np.random.default_rng(70000 + i), battery_scale=scale)
    nm = f"{c.lower()}g{i:02d}_21"
    if not feasible(inst):
        print(f"skip {nm}: greedy start infeasible at battery scale {scale}")
        continue
    with open(os.path.join(out, nm + ".txt"), "w") as f:
        f.write("StringID   Type       x          y          demand     ReadyTime  DueDate    ServiceTime\n")
        for k in range(inst.N):
            t = "d" if k == 0 else ("c" if k <= inst.n else "f")
            f.write(f"{t.upper()}{k:<9d} {t:<10s} {inst.xy[k,0]:<10.4f} {inst.xy[k,1]:<10.4f} {inst.dem[k]:<10.1f} "
                    f"{inst.e[k]:<10.4f} {inst.l[k]:<10.4f} {inst.s[k]:<10.4f}\n")
        f.write(f"\nQ Vehicle fuel tank capacity /{inst.B:.6f}/\nC Vehicle load capacity /{inst.cap:.1f}/\n"
                f"r fuel consumption rate /1.0/\ng inverse refueling rate /{inst.g:.6f}/\nv average Velocity /1.0/\n")
print(out)
