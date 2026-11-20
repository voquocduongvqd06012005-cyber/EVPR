import sys
import os
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, REPO_ROOT)
import time
import pandas as pd
from evrpalns.instance import read_evrp, check_solution
from evrpalns.alns import run_baseline

bks_path = os.path.join(REPO_ROOT, 'data', 'bks.csv')
bks_df = pd.read_csv(bks_path).set_index('instance')
test_instances = ['C101_21', 'C201_21', 'R101_21', 'R201_21', 'RC101_21', 'RC201_21']

print(f"{'Instance':<10} | {'Our NV':<6} | {'BKS NV':<6} | {'Gap NV':<6} | {'Our TD':<10} | {'BKS TD':<10} | {'Gap TD %':<8} | {'Time (s)':<8} | {'Feasible'}", flush=True)
print("-" * 90, flush=True)

for name in test_instances:
    path = os.path.join(REPO_ROOT, 'data', 'evrp_benchmark', f'{name}.txt')
    if not os.path.exists(path):
        continue
    inst = read_evrp(path)
    bks = bks_df.loc[name]
    
    t0 = time.perf_counter()
    eng = run_baseline(inst, 'rw', 1500, seed=42)
    elapsed = time.perf_counter() - t0
    
    routes = eng.best_routes()
    ok, nv, td, msg = check_solution(inst, routes)
    
    bks_nv = int(bks['NV_bks_FR'])
    bks_td = float(bks['TD_bks_FR'])
    gap_td = ((td - bks_td) / bks_td) * 100.0
    gap_nv = nv - bks_nv
    
    print(f"{name:<10} | {nv:<6} | {bks_nv:<6} | {gap_nv:<6} | {td:<10.2f} | {bks_td:<10.2f} | {gap_td:<8.2f} | {elapsed:<8.2f} | {ok}", flush=True)
