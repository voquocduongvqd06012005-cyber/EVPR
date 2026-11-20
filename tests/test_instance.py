"""Unit tests for EVRPTW instance parsing and validation."""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from evrpalns.instance import read_evrp, generate, check_solution


def test_instance_parser():
    bench_file = "data/evrp_benchmark/C101_21.txt"
    if not os.path.exists(bench_file):
        print(f"Skipping {bench_file} (file not found)")
        return
    inst = read_evrp(bench_file)
    assert inst.n_cust == 100, f"Expected 100 customers, got {inst.n_cust}"
    assert inst.n_sta == 21, f"Expected 21 stations, got {inst.n_sta}"
    assert inst.n == 121
    assert inst.bcap == 77.0
    assert inst.erate == 1.0
    assert inst.dem[0] == 0.0
    assert (inst.dem[1:101] > 0).all()
    assert (inst.dem[101:] == 0.0).all()
    assert inst.is_sta[0] == False
    assert (inst.is_sta[1:101] == False).all()
    assert (inst.is_sta[101:] == True).all()
    print("  test_instance_parser          PASSED")


def test_checker_violations():
    rng = np.random.default_rng(123)
    inst = generate(20, "R", True, rng, n_stations=4)
    # Test unrouted customers with single-node routes that don't violate TW
    single_routes = [[i] for i in range(1, 5)]
    ok, _, _, msg = check_solution(inst, single_routes)
    assert not ok and ("served" in msg or "time window" in msg or "battery" in msg)
    print("  test_checker_violations       PASSED")


if __name__ == "__main__":
    print("Running Instance Tests...")
    test_instance_parser()
    test_checker_violations()
    print("ALL INSTANCE TESTS PASSED!")
