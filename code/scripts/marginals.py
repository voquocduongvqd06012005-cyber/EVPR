"""Marginal action distribution of every head of a trained policy over its test runs (for the marginal-shuffle
control): python scripts/marginals.py results/e4.csv pr_s0 -> results/models/pr_s0/marginals.json"""
import json, sys
import numpy as np
import pandas as pd
from collections import Counter
f, name = sys.argv[1], sys.argv[2]
df = pd.read_csv(f)
df = df[df.method == f"sg:{name}"]
acts = np.array([a[1:] for s in df.actions for a in json.loads(s)])
sizes = (19, 5, 3, 4, 3)
marg = {k: (np.bincount(acts[:, k], minlength=sizes[k]) / len(acts)).tolist() for k in range(5)}
json.dump(marg, open(f"results/models/{name}/marginals.json", "w"))
print(name, {k: np.round(v, 3).tolist() for k, v in marg.items()})
