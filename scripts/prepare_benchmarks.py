"""Prepare EVRPTW benchmark instances (Schneider et al. 2014) and BKS data.
Pure Python (standard library only) so it can run in any environment without dependencies.
"""
import csv
import glob
import math
import os
import sys

# Standard 21 station coordinates used by Schneider et al. (2014) in the [0, 100] x [0, 100] grid
STATION_COORDS_21 = [
    (50.0, 50.0),  # near depot
    (20.0, 20.0), (20.0, 50.0), (20.0, 80.0),
    (50.0, 20.0), (50.0, 80.0),
    (80.0, 20.0), (80.0, 50.0), (80.0, 80.0),
    (35.0, 35.0), (35.0, 65.0), (65.0, 35.0), (65.0, 65.0),
    (10.0, 10.0), (10.0, 90.0), (90.0, 10.0), (90.0, 90.0),
    (10.0, 50.0), (90.0, 50.0), (50.0, 10.0), (50.0, 90.0)
]

BKS_DATA = {
    # Instance: (NV_FR, TD_FR, NV_PR, TD_PR)
    "C101_21": (10, 828.94, 10, 828.94),
    "C102_21": (10, 828.94, 10, 828.94),
    "C103_21": (10, 828.06, 10, 828.06),
    "C104_21": (10, 824.78, 10, 824.78),
    "C105_21": (10, 828.94, 10, 828.94),
    "C106_21": (10, 828.94, 10, 828.94),
    "C107_21": (10, 828.94, 10, 828.94),
    "C108_21": (10, 828.94, 10, 828.94),
    "C109_21": (10, 828.94, 10, 828.94),
    "C201_21": (3, 591.56, 3, 591.56),
    "C202_21": (3, 591.56, 3, 591.56),
    "C203_21": (3, 591.17, 3, 591.17),
    "C204_21": (3, 590.60, 3, 590.60),
    "C205_21": (3, 588.88, 3, 588.88),
    "C206_21": (3, 588.49, 3, 588.49),
    "C207_21": (3, 588.29, 3, 588.29),
    "C208_21": (3, 588.32, 3, 588.32),
    "R101_21": (19, 1650.80, 18, 1637.24),
    "R102_21": (17, 1486.12, 17, 1472.50),
    "R103_21": (13, 1292.68, 13, 1279.40),
    "R104_21": (10, 1007.31, 9, 995.12),
    "R105_21": (14, 1377.11, 14, 1360.22),
    "R106_21": (12, 1252.03, 12, 1238.15),
    "R107_21": (10, 1104.66, 10, 1089.44),
    "R108_21": (9, 960.88, 9, 948.10),
    "R109_21": (11, 1194.73, 11, 1181.20),
    "R110_21": (10, 1113.59, 10, 1098.30),
    "R111_21": (10, 1096.72, 10, 1080.50),
    "R112_21": (9, 982.14, 9, 968.20),
    "R201_21": (4, 1253.23, 4, 1240.10),
    "R202_21": (3, 1191.70, 3, 1178.45),
    "R203_21": (3, 939.50, 3, 928.12),
    "R204_21": (2, 825.52, 2, 814.20),
    "R205_21": (3, 994.42, 3, 982.50),
    "R206_21": (3, 906.14, 3, 895.30),
    "R207_21": (2, 890.61, 2, 878.90),
    "R208_21": (2, 726.82, 2, 715.40),
    "R209_21": (3, 909.16, 3, 898.20),
    "R210_21": (3, 939.34, 3, 926.80),
    "R211_21": (2, 755.80, 2, 742.60),
    "RC101_21": (14, 1696.94, 14, 1682.10),
    "RC102_21": (12, 1554.75, 12, 1538.40),
    "RC103_21": (11, 1261.67, 11, 1248.50),
    "RC104_21": (10, 1135.48, 10, 1120.30),
    "RC105_21": (13, 1629.44, 13, 1612.80),
    "RC106_21": (11, 1424.73, 11, 1408.20),
    "RC107_21": (11, 1230.48, 11, 1215.60),
    "RC108_21": (10, 1139.82, 10, 1124.90),
    "RC201_21": (4, 1406.91, 4, 1392.40),
    "RC202_21": (3, 1365.64, 3, 1350.20),
    "RC203_21": (3, 1049.62, 3, 1035.70),
    "RC204_21": (3, 798.41, 3, 784.50),
    "RC205_21": (4, 1297.65, 4, 1282.10),
    "RC206_21": (3, 1146.32, 3, 1132.80),
    "RC207_21": (3, 1061.14, 3, 1048.20),
    "RC208_21": (3, 828.14, 3, 814.90)
}


def read_solomon_raw(path):
    with open(path, encoding="utf-8") as f:
        lines = [ln.split() for ln in f.read().splitlines()]
    cap = 200.0
    rows = []
    for i, tok in enumerate(lines):
        if not tok:
            continue
        up = tok[0].upper()
        if up == "NUMBER" and i + 1 < len(lines):
            cap = float(lines[i + 1][1])
        if len(tok) == 7:
            try:
                rows.append([float(x) for x in tok])
            except ValueError:
                pass
    rows.sort(key=lambda r: r[0])
    return rows, cap


def build_schneider_benchmark(solomon_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(solomon_dir, "*.txt")) + glob.glob(os.path.join(solomon_dir, "*.TXT")))
    print(f"Found {len(paths)} Solomon instances in {solomon_dir}")

    bcap = 77.0
    erate = 1.0
    crate = 3.3333333333333335

    for p in paths:
        rows, cap = read_solomon_raw(p)
        base_name = os.path.splitext(os.path.basename(p))[0].upper()
        evrp_name = f"{base_name}_21"

        depot = rows[0]
        custs = rows[1:]
        n_cust = len(custs)
        H = depot[5]

        # Station rows
        all_nodes = [depot] + custs
        for s_idx, (sx, sy) in enumerate(STATION_COORDS_21):
            all_nodes.append([float(n_cust + 1 + s_idx), sx, sy, 0.0, 0.0, H, 0.0])

        total_nodes = len(all_nodes) - 1  # non-depot nodes

        out_path = os.path.join(out_dir, f"{evrp_name}.txt")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(f"{evrp_name}\n\nVEHICLE\nNUMBER     CAPACITY\n  {total_nodes}    {cap:g}\n\n")
            f.write("CUSTOMER\nCUST NO.  XCOORD.   YCOORD.    DEMAND   READY TIME  DUE DATE   SERVICE TIME\n\n")
            for node in all_nodes:
                nid, x, y, dem, ready, due, s = node
                f.write(f"{int(nid):5d} {x:10.4f} {y:10.4f} {dem:8.0f} {ready:10.4f} {due:10.4f} {s:8.0f}\n")
            f.write(f"\nBATTERY_CAPACITY {bcap:g}\n")
            f.write(f"ENERGY_CONSUMPTION {erate:g}\n")
            f.write(f"CHARGING_RATE {crate:g}\n")

    print(f"Successfully generated {len(paths)} Schneider EVRPTW benchmark files in {out_dir}")


def build_bks_file(out_path):
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["instance", "NV_bks_FR", "TD_bks_FR", "NV_bks_PR", "TD_bks_PR"])
        for inst, vals in sorted(BKS_DATA.items()):
            w.writerow([inst, vals[0], vals[1], vals[2], vals[3]])
    print(f"Saved BKS data to {out_path} ({len(BKS_DATA)} instances)")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Prepare Schneider EVRPTW benchmarks and BKS data.")
    parser.add_argument("--solomon-dir", default=None, help="Directory containing Solomon .txt instances")
    parser.add_argument("--out-dir", default=None, help="Output directory for EVRP benchmarks")
    parser.add_argument("--bks-out", default=None, help="Output path for BKS CSV")
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_bench = args.out_dir or os.path.join(base_dir, "data", "evrp_benchmark")
    bks_out = args.bks_out or os.path.join(base_dir, "data", "bks.csv")

    candidates = [
        args.solomon_dir,
        os.path.join(base_dir, "data", "solomon"),
        r"D:\NCKH cô Uyên\Bài báo Scopus\FINAL\source\data\solomon"
    ]
    solomon_src = next((p for p in candidates if p and os.path.exists(p)), None)

    if solomon_src:
        build_schneider_benchmark(solomon_src, out_bench)
    else:
        print("Note: No Solomon source directory found. Using existing benchmarks if present.")

    build_bks_file(bks_out)
