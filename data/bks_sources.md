# BKS sources for the Schneider, Stenger & Goeke (2014) E-VRPTW benchmark (56 instances, 100 customers, 21 stations)

Compiled 2026-10-22. Every number below was read from the source listed with it (PDF/CSV text extraction, then checked against the source's own summary rows). Nothing was estimated. Instance names are lowercased with the `_21` suffix added (sources write `c101`, `C101`, ...).

## Summary

| Variant | Complete (56/56)? | Best primary source found | CSV |
|---|---|---|---|
| FR (full recharge) | yes | Erdelic & Caric (2022), Table 4 (BKS column + their ALNS), cross-checked with Keskin thesis Table 2.2, Schneider dissertation Table 5.4, DRL-LS repo CSV | `data/bks_fr.csv` |
| PR (partial recharge) | yes | Erdelic & Caric (2022), Table 3 (BKS column + their ALNS), cross-checked with Keskin thesis Table 2.4 and Yu et al. (2023) Tables A2-A7 | `data/bks_pr.csv` |

How the CSVs were built: for each instance, take every (NV, TD) pair read in the FR (or PR) sources below, and keep the lexicographic minimum (NV first, then TD). `source` lists the methods/papers that report that exact value (ties within 0.005). Totals: FR = 440 vehicles / 59,758.38; PR = 426 vehicles / 58,579.57.

Sanity checks:
- Parsing Erdelic Table 4 reproduces the paper's stated "9 new BKS" for FR (c109, r104, r108, r211, rc105, rc107, rc201, rc205, rc206) and BKS sum K = 440.
- Parsing Erdelic Table 3 reproduces "29 of 56 better, 9 vehicles fewer" for PR (BKS sum 435, ALNS 426).

## Caveats

1. **FR rc102_21.** Erdelic & Caric list the BKS as `HIE1 14 1659.53`. The Keskin thesis (Table 2.2) lists `14 1552.08` as the BKS (attributed to HPH), and the DRL-LS CSV gives `GS 14 1552.08` and `HPH 14 1659.53`. The CSV uses 14 / 1552.08, the better value read; its attribution (Goeke & Schneider 2015 vs Hiermann 2016) differs between sources.
2. **PR rc102_21.** Erdelic (BKS column, KESK) and the Keskin thesis (Table 2.4, q free) both print `14 1155.50`. Yu et al. (2023) print KC rc102 = `1555.5`, and Erdelic's own reported gap (30.69%) only makes sense if the true figure is 1555.50. So 1155.50 is treated as a typo and left out. The CSV uses Erdelic's ALNS value, 14 / 1510.16.
3. **Schiffer & Walther (2018) PR values.** Erdelic & Caric warn that some of SW's vehicle counts may be wrong and say they "tried to correct" them. Treat the SW-sourced PR rows with some caution, especially c107 (10 / 1010.91), whose SW entry Yu et al. drop as a "different number of vehicles".
4. **Schneider 2014 rc107 (FR).** The Schneider dissertation's Table 5.4 gives VNS/TS 12 / 1275.89 and "BKS" 12 / 1279.08. The Keskin thesis cites the SSG BKS as 12 / 1274.89. Both are superseded by Erdelic's 12 / 1274.25, so this has no effect on the CSV.
5. **Not obtained:** the Desaulniers, Errico, Irnich & Schneider (2016, Operations Research) per-instance optimal values (GERAD G-2014-110 PDF was not downloadable; journal is paywalled). Also not obtained: Hiermann et al. 2016/2019, Schiffer & Walther 2018 and Goeke & Schneider 2015 primary tables (paywalled). Their values are included only as quoted by the secondary sources above.
6. **Newer PR candidates without NV:** Yu et al. (2023) report new PR distances for c107 (1036.17) and r109 (1184.68) but no vehicle counts, and their BKS column does not include Erdelic 2022 (whose r109 is 12 / 1176.69). They are not used in the CSV.

## Objective conventions per source

| Source | Variant(s) | Objective | Fleet limit |
|---|---|---|---|
| Schneider et al. 2014 (TS) / Schneider diss. 2012 | FR | hierarchical: NV, then TD | none (NV minimized) |
| Goeke & Schneider 2015, Hiermann et al. 2016/2019 (as quoted) | FR (+PR for Hiermann 2019) | NV then TD (as compared by Keskin/Erdelic) | none |
| Keskin & Catay 2016 / Keskin PhD thesis | FR & PR | "primary objective is minimizing the fleet size and the secondary objective is minimizing the total distance" | none |
| Erdelic & Caric 2022 | FR & PR | hierarchical: vehicle number (Eq. 2), then total traveled distance (Eq. 3); distance gaps computed only when NV equal | none |
| Yu, Anh & Chen 2023 | PR | model minimizes total travel distance; comparisons ignore solutions with a different NV; NV not reported | n/a |
| DRL-LS-EVRPTW repo | FR | "hierarchical: number of vehicles first, then total distance" | none |
| Desaulniers et al. 2016 (not obtained) | FR & PR, single/multiple recharges | exact BPC; objective not verified here (source not obtained) | - |

## Source URLs

- **[ER] Erdelic, T., Caric, T. (2022). Goods Delivery with Electric Vehicles: EVRPTW with Partial or Full Recharge. Energies 15(1):285.** https://doi.org/10.3390/en15010285, PDF: https://mdpi-res.com/d_attachment/energies/energies-15-00285/article_deploy/energies-15-00285.pdf (Table 3 = PR, Table 4 = FR). BKS source codes: SCHN = Schneider et al. 2014; GOEK = Goeke & Schneider 2015 (EJOR 245); HIE1 = Hiermann et al. 2016 (EJOR 252, E-FSMFTW); HIE2/HIER = Hiermann, Hartl, Puchinger, Vidal 2019 (EJOR 272); KESK = Keskin & Catay 2016 (TR-C 65); SCHI = Schiffer & Walther 2018 (Transp. Sci. 52). Their solution files: https://www.fpz.unizg.hr/zits/?page_id=1424
- **[KC] Merve Keskin Ozel, PhD thesis, Sabanci University** (chapter 2 = Keskin & Catay 2016, TR-C "Partial recharge strategies for the EVRPTW"): https://research.sabanciuniv.edu/id/eprint/36831/1/10227071_MerveKeskinOzel.pdf (Table 2.2 FR BKS vs KC; Table 2.4 PR results). Codes: SSG = Schneider et al. 2014, GS = Goeke & Schneider 2015, HPH = Hiermann et al. (2015/2016).
- **[SD] Michael Schneider, Dr. rer. pol. dissertation "New Challenges in Time-Definite Vehicle Routing", TU Kaiserslautern 2012** (E-VRPTW chapter = basis of Schneider, Stenger & Goeke 2014): https://d-nb.info/1027515819/34 (Table 5.4). Values may differ slightly from the published TS 2014 table.
- **[DRL] GitHub miladfaramarzzadeh/DRL-LS-EVRPTW**, `results/schneider_benchmark_results.csv`: https://github.com/miladfaramarzzadeh/DRL-LS-EVRPTW/blob/main/results/schneider_benchmark_results.csv (secondary compilation of SSG/GS/HPH/KC FR results plus a "bks" column; the bks column ignores Hiermann 2019, Schiffer & Walther and Erdelic 2022).
- **[YU] Yu, V.F., Anh, P.T., Chen, Y.-W. (2023). The EVRPTW, Partial Recharges, and Parcel Lockers. Applied Sciences 13(16):9190.** https://doi.org/10.3390/app13169190, PDF: https://mdpi-res.com/d_attachment/applsci/applsci-13-09190/article_deploy/applsci-13-09190.pdf (Tables A2-A7; "-" = solution with a different NV, ignored).
- Instances: Mendeley Data https://data.mendeley.com/datasets/h3mrm5dhxw/1

## Tables (verbatim values from each source)

### T-ER-FR. Erdelic & Caric (2022), Table 4 "EVRPTW-FR distance - results"

| instance | BKS src | BKS NV | BKS TD | ALNS Kbest | ALNS dbest |
|---|---|---|---|---|---|
| c101_21 | SCHN | 12 | 1053.83 | 12 | 1053.83 |
| c102_21 | GOEK | 11 | 1051.38 | 11 | 1051.38 |
| c103_21 | GOEK | 10 | 1034.86 | 10 | 1034.86 |
| c104_21 | KESK | 10 | 951.57 | 10 | 951.57 |
| c105_21 | SCHN | 11 | 1075.37 | 11 | 1075.37 |
| c106_21 | GOEK | 11 | 1057.65 | 11 | 1057.65 |
| c107_21 | SCHN | 11 | 1031.56 | 11 | 1031.56 |
| c108_21 | GOEK | 10 | 1095.66 | 10 | 1125.95 |
| c109_21 | GOEK | 10 | 1033.67 | 10 | 1027.10 |
| c201_21 | SCHN | 4 | 645.16 | 4 | 645.16 |
| c202_21 | SCHN | 4 | 645.16 | 4 | 645.16 |
| c203_21 | SCHN | 4 | 644.98 | 4 | 644.98 |
| c204_21 | SCHN | 4 | 636.43 | 4 | 636.43 |
| c205_21 | SCHN | 4 | 641.13 | 4 | 641.13 |
| c206_21 | SCHN | 4 | 638.17 | 4 | 638.17 |
| c207_21 | SCHN | 4 | 638.17 | 4 | 638.17 |
| c208_21 | SCHN | 4 | 638.17 | 4 | 638.17 |
| r101_21 | HIE2 | 18 | 1663.04 | 18 | 1663.04 |
| r102_21 | HIE2 | 16 | 1484.57 | 16 | 1490.40 |
| r103_21 | HIE2 | 13 | 1268.88 | 13 | 1279.53 |
| r104_21 | SCHN | 11 | 1088.43 | 11 | 1088.09 |
| r105_21 | GOEK | 14 | 1442.35 | 15 | 1383.29 |
| r106_21 | GOEK | 13 | 1324.10 | 14 | 1280.14 |
| r107_21 | HIE2 | 12 | 1148.38 | 12 | 1148.38 |
| r108_21 | HIE2 | 11 | 1049.12 | 11 | 1042.63 |
| r109_21 | GOEK | 12 | 1261.31 | 12 | 1281.07 |
| r110_21 | GOEK | 11 | 1119.50 | 12 | 1094.35 |
| r111_21 | HIE2 | 12 | 1099.53 | 12 | 1102.18 |
| r112_21 | GOEK | 11 | 1016.63 | 11 | 1016.63 |
| r201_21 | SCHI | 3 | 1264.32 | 3 | 1264.37 |
| r202_21 | SCHN | 3 | 1052.32 | 3 | 1052.32 |
| r203_21 | GOEK | 3 | 895.54 | 3 | 895.54 |
| r204_21 | GOEK | 2 | 779.49 | 2 | 779.49 |
| r205_21 | GOEK | 3 | 987.36 | 3 | 989.03 |
| r206_21 | GOEK | 3 | 922.19 | 3 | 922.19 |
| r207_21 | SCHI | 2 | 843.20 | 2 | 848.67 |
| r208_21 | GOEK | 2 | 736.12 | 2 | 736.12 |
| r209_21 | GOEK | 3 | 867.05 | 3 | 871.23 |
| r210_21 | KESK | 3 | 843.65 | 3 | 845.83 |
| r211_21 | GOEK | 2 | 827.89 | 2 | 827.29 |
| rc101_21 | HIE2 | 16 | 1723.79 | 16 | 1723.79 |
| rc102_21 | HIE1 | 14 | 1659.53 | 15 | 1552.55 |
| rc103_21 | GOEK | 13 | 1350.09 | 13 | 1350.55 |
| rc104_21 | GOEK | 11 | 1227.25 | 11 | 1228.69 |
| rc105_21 | HIE2 | 14 | 1473.24 | 14 | 1471.87 |
| rc106_21 | HIE2 | 13 | 1423.27 | 13 | 1423.27 |
| rc107_21 | HIE2 | 12 | 1274.41 | 12 | 1274.25 |
| rc108_21 | HIE2 | 11 | 1197.41 | 11 | 1197.41 |
| rc201_21 | SCHN | 4 | 1444.94 | 4 | 1441.47 |
| rc202_21 | SCHI | 3 | 1408.16 | 3 | 1414.97 |
| rc203_21 | GOEK | 3 | 1055.19 | 3 | 1055.19 |
| rc204_21 | SCHI | 3 | 884.53 | 3 | 884.75 |
| rc205_21 | SCHI | 3 | 1262.38 | 3 | 1256.09 |
| rc206_21 | GOEK | 3 | 1188.63 | 3 | 1187.72 |
| rc207_21 | GOEK | 3 | 985.03 | 3 | 985.03 |
| rc208_21 | GOEK | 3 | 836.29 | 3 | 836.29 |

### T-ER-PR. Erdelic & Caric (2022), Table 3 "EVRPTW-PR distance - results"

| instance | BKS src | BKS NV | BKS TD | ALNS Kbest | ALNS dbest |
|---|---|---|---|---|---|
| c101_21 | SCHI | 12 | 1043.38 | 12 | 1043.38 |
| c102_21 | SCHI | 11 | 1029.44 | 10 | 1058.67 |
| c103_21 | SCHI | 10 | 971.86 | 10 | 971.19 |
| c104_21 | SCHI | 10 | 884.38 | 10 | 884.38 |
| c105_21 | KESK | 11 | 1037.78 | 10 | 1064.66 |
| c106_21 | SCHI | 11 | 1010.56 | 10 | 1061.61 |
| c107_21 | SCHI | 10 | 1010.91 | 10 | 1046.50 |
| c108_21 | SCHI | 10 | 1031.85 | 10 | 1022.93 |
| c109_21 | SCHI | 10 | 940.38 | 10 | 940.38 |
| c201_21 | KESK | 4 | 629.95 | 4 | 629.95 |
| c202_21 | KESK | 4 | 629.95 | 4 | 629.95 |
| c203_21 | KESK | 4 | 629.95 | 4 | 629.95 |
| c204_21 | SCHI | 4 | 628.91 | 4 | 628.91 |
| c205_21 | KESK | 4 | 629.95 | 4 | 629.95 |
| c206_21 | KESK | 4 | 629.95 | 4 | 629.95 |
| c207_21 | KESK | 4 | 629.95 | 4 | 629.95 |
| c208_21 | KESK | 4 | 629.95 | 4 | 629.95 |
| r101_21 | SCHI | 18 | 1615.50 | 17 | 1624.89 |
| r102_21 | HIER | 15 | 1521.32 | 15 | 1454.53 |
| r103_21 | SCHI | 13 | 1244.15 | 12 | 1304.24 |
| r104_21 | SCHI | 11 | 1056.87 | 11 | 1051.41 |
| r105_21 | SCHI | 14 | 1347.80 | 14 | 1347.80 |
| r106_21 | SCHI | 13 | 1268.25 | 13 | 1263.13 |
| r107_21 | SCHI | 12 | 1110.95 | 11 | 1104.51 |
| r108_21 | SCHI | 11 | 1020.52 | 10 | 1030.44 |
| r109_21 | SCHI | 12 | 1186.99 | 12 | 1176.69 |
| r110_21 | SCHI | 11 | 1070.99 | 11 | 1067.11 |
| r111_21 | HIER | 11 | 1147.22 | 11 | 1076.15 |
| r112_21 | SCHI | 11 | 1001.79 | 11 | 1001.79 |
| r201_21 | SCHI | 3 | 1255.81 | 3 | 1255.81 |
| r202_21 | HIER | 3 | 1051.46 | 3 | 1052.52 |
| r203_21 | KESK | 3 | 895.54 | 3 | 895.54 |
| r204_21 | SCHI | 2 | 779.49 | 2 | 779.49 |
| r205_21 | KESK | 3 | 987.36 | 3 | 987.22 |
| r206_21 | KESK | 3 | 922.70 | 3 | 922.08 |
| r207_21 | SCHI | 2 | 843.20 | 2 | 845.19 |
| r208_21 | KESK | 2 | 736.12 | 2 | 736.46 |
| r209_21 | SCHI | 3 | 863.36 | 3 | 863.17 |
| r210_21 | KESK | 3 | 843.36 | 3 | 844.71 |
| r211_21 | SCHI | 2 | 827.29 | 2 | 825.25 |
| rc101_21 | HIER | 15 | 1725.73 | 15 | 1661.53 |
| rc102_21 | KESK | 14 | 1155.50 | 14 | 1510.16 |
| rc103_21 | HIER | 12 | 1388.72 | 12 | 1359.34 |
| rc104_21 | SCHI | 11 | 1175.06 | 11 | 1174.32 |
| rc105_21 | SCHI | 14 | 1450.82 | 13 | 1471.80 |
| rc106_21 | SCHI | 13 | 1385.96 | 13 | 1391.23 |
| rc107_21 | SCHI | 12 | 1250.30 | 11 | 1244.37 |
| rc108_21 | SCHI | 11 | 1154.14 | 11 | 1154.14 |
| rc201_21 | SCHI | 4 | 1445.17 | 4 | 1433.57 |
| rc202_21 | SCHI | 3 | 1408.08 | 3 | 1403.67 |
| rc203_21 | SCHI | 3 | 1060.32 | 3 | 1054.91 |
| rc204_21 | SCHI | 3 | 884.75 | 3 | 884.75 |
| rc205_21 | SCHI | 3 | 1259.69 | 3 | 1238.46 |
| rc206_21 | SCHI | 3 | 1189.11 | 3 | 1197.60 |
| rc207_21 | HIER | 3 | 985.67 | 3 | 978.30 |
| rc208_21 | SCHI | 3 | 833.12 | 3 | 833.12 |

### T-KC22. Keskin PhD thesis, Table 2.2 "Comparison with the best-known solutions of the EVRPTW instances" (FR)

| instance | BKS NV | BKS TD | BKS ref | KC NV | KC TD |
|---|---|---|---|---|---|
| c101_21 | 12 | 1053.83 | SSG | 12 | 1053.83 |
| c102_21 | 11 | 1051.38 | GS | 11 | 1056.12 |
| c103_21 | 10 | 1034.86 | GS | 11 | 1001.81 |
| c104_21 | 10 | 961.88 | GS | 10 | 951.57 |
| c105_21 | 11 | 1075.37 | SSG | 11 | 1075.37 |
| c106_21 | 11 | 1057.65 | HPH | 11 | 1057.65 |
| c107_21 | 11 | 1031.56 | SSG | 11 | 1031.56 |
| c108_21 | 10 | 1095.66 | GS | 11 | 1015.68 |
| c109_21 | 10 | 1033.67 | GS | 10 | 1069.16 |
| c201_21 | 4 | 645.16 | SSG | 4 | 645.16 |
| c202_21 | 4 | 645.16 | SSG | 4 | 645.16 |
| c203_21 | 4 | 644.98 | SSG | 4 | 644.98 |
| c204_21 | 4 | 636.43 | SSG | 4 | 636.43 |
| c205_21 | 4 | 641.13 | SSG | 4 | 641.13 |
| c206_21 | 4 | 638.17 | SSG | 4 | 638.17 |
| c207_21 | 4 | 638.17 | SSG | 4 | 638.17 |
| c208_21 | 4 | 638.17 | SSG | 4 | 638.17 |
| r101_21 | 18 | 1663.04 | HPH | 18 | 1679.06 |
| r102_21 | 16 | 1487.41 | GS | 16 | 1519.80 |
| r103_21 | 13 | 1271.35 | GS | 13 | 1312.50 |
| r104_21 | 11 | 1088.43 | SSG | 12 | 1071.89 |
| r105_21 | 14 | 1442.35 | GS | 15 | 1383.29 |
| r106_21 | 13 | 1324.10 | GS | 14 | 1276.15 |
| r107_21 | 12 | 1150.95 | GS | 12 | 1148.43 |
| r108_21 | 11 | 1050.04 | SSG | 11 | 1051.59 |
| r109_21 | 12 | 1261.31 | GS | 13 | 1214.72 |
| r110_21 | 11 | 1119.50 | GS | 12 | 1097.89 |
| r111_21 | 12 | 1106.19 | SSG | 12 | 1109.14 |
| r112_21 | 11 | 1016.63 | GS | 11 | 1038.74 |
| r201_21 | 3 | 1264.82 | SSG | 3 | 1265.67 |
| r202_21 | 3 | 1052.32 | SSG | 3 | 1052.32 |
| r203_21 | 3 | 895.54 | GS | 3 | 895.54 |
| r204_21 | 2 | 779.49 | GS | 2 | 780.98 |
| r205_21 | 3 | 987.36 | GS | 3 | 987.36 |
| r206_21 | 3 | 922.19 | GS | 3 | 922.70 |
| r207_21 | 2 | 845.26 | GS | 2 | 847.14 |
| r208_21 | 2 | 736.12 | GS | 2 | 736.12 |
| r209_21 | 3 | 867.05 | GS | 3 | 871.22 |
| r210_21 | 3 | 846.20 | GS | 3 | 843.65 |
| r211_21 | 2 | 827.89 | GS | 3 | 761.56 |
| rc101_21 | 16 | 1726.91 | HPH | 16 | 1731.07 |
| rc102_21 | 14 | 1552.08 | HPH | 15 | 1551.69 |
| rc103_21 | 13 | 1350.09 | GS | 13 | 1351.73 |
| rc104_21 | 11 | 1227.25 | GS | 11 | 1232.45 |
| rc105_21 | 14 | 1475.31 | HPH | 14 | 1473.24 |
| rc106_21 | 13 | 1427.21 | GS | 14 | 1414.99 |
| rc107_21 | 12 | 1274.89 | SSG | 12 | 1283.05 |
| rc108_21 | 11 | 1197.83 | GS | 11 | 1209.11 |
| rc201_21 | 4 | 1444.94 | SSG | 4 | 1446.84 |
| rc202_21 | 3 | 1410.74 | GS | 3 | 1450.34 |
| rc203_21 | 3 | 1055.19 | GS | 3 | 1069.27 |
| rc204_21 | 3 | 884.80 | GS | 3 | 887.45 |
| rc205_21 | 3 | 1273.55 | GS | 3 | 1277.60 |
| rc206_21 | 3 | 1188.63 | GS | 3 | 1207.64 |
| rc207_21 | 3 | 985.03 | GS | 3 | 994.48 |
| rc208_21 | 3 | 836.29 | GS | 3 | 841.34 |

### T-KC24. Keskin PhD thesis, Table 2.4 "EVRPTW-PR results for different recharge strategies" (FR column = KC own FR result, not BKS)

| instance | FR NV | FR TD | PR q-free NV | PR q-free TD | q=0.3 NV | q=0.3 TD | q=0.4 NV | q=0.4 TD | q=0.5 NV | q=0.5 TD |
|---|---|---|---|---|---|---|---|---|---|---|
| c101_21 | 12 | 1053.83 | 12 | 1051.23 | 12 | 1043.38 | 12 | 1045.98 | 12 | 1053.82 |
| c102_21 | 11 | 1056.12 | 11 | 1034.24 | 11 | 1034.48 | 11 | 1032.49 | 11 | 1040.34 |
| c103_21 | 11 | 1001.81 | 10 | 973.39 | 10 | 981.16 | 10 | 1028.32 | 10 | 1030.42 |
| c104_21 | 10 | 951.57 | 10 | 886.72 | 10 | 891.05 | 10 | 892.84 | 10 | 894.03 |
| c105_21 | 11 | 1075.37 | 11 | 1037.78 | 11 | 1051.98 | 11 | 1051.98 | 11 | 1054.36 |
| c106_21 | 11 | 1057.65 | 11 | 1024.18 | 11 | 1030.41 | 11 | 1036.88 | 11 | 1046.57 |
| c107_21 | 11 | 1031.56 | 10 | 1058.11 | 11 | 1014.45 | 11 | 1013.63 | 11 | 1013.63 |
| c108_21 | 11 | 1015.68 | 10 | 1033.50 | 11 | 999.55 | 11 | 1002.54 | 11 | 1000.62 |
| c109_21 | 10 | 1069.16 | 10 | 960.03 | 10 | 990.53 | 10 | 947.20 | 10 | 946.84 |
| c201_21 | 4 | 645.16 | 4 | 629.95 | 4 | 642.84 | 4 | 642.84 | 4 | 641.13 |
| c202_21 | 4 | 645.16 | 4 | 629.95 | 4 | 641.07 | 4 | 641.07 | 4 | 641.07 |
| c203_21 | 4 | 644.98 | 4 | 629.95 | 4 | 641.07 | 4 | 641.07 | 4 | 641.07 |
| c204_21 | 4 | 636.43 | 4 | 629.95 | 4 | 635.80 | 4 | 636.43 | 4 | 636.43 |
| c205_21 | 4 | 641.13 | 4 | 629.95 | 4 | 638.17 | 4 | 631.26 | 4 | 638.17 |
| c206_21 | 4 | 638.17 | 4 | 629.95 | 4 | 641.13 | 4 | 631.26 | 4 | 638.17 |
| c207_21 | 4 | 638.17 | 4 | 629.95 | 4 | 641.13 | 4 | 638.17 | 4 | 638.17 |
| c208_21 | 4 | 638.17 | 4 | 629.95 | 4 | 634.19 | 4 | 631.26 | 4 | 638.17 |
| r101_21 | 18 | 1679.06 | 18 | 1661.33 | 18 | 1636.69 | 18 | 1651.80 | 18 | 1679.27 |
| r102_21 | 16 | 1519.80 | 16 | 1461.48 | 16 | 1466.58 | 16 | 1461.38 | 16 | 1467.92 |
| r103_21 | 13 | 1312.50 | 13 | 1262.75 | 14 | 1254.22 | 13 | 1265.90 | 13 | 1276.80 |
| r104_21 | 12 | 1071.89 | 11 | 1078.99 | 11 | 1131.39 | 12 | 1065.14 | 12 | 1065.17 |
| r105_21 | 15 | 1383.29 | 15 | 1373.94 | 15 | 1380.62 | 15 | 1380.44 | 15 | 1396.79 |
| r106_21 | 14 | 1276.15 | 13 | 1310.46 | 14 | 1288.90 | 14 | 1295.60 | 14 | 1284.19 |
| r107_21 | 12 | 1148.43 | 12 | 1118.91 | 12 | 1132.35 | 12 | 1131.01 | 12 | 1126.42 |
| r108_21 | 11 | 1051.59 | 11 | 1031.14 | 11 | 1045.97 | 11 | 1044.82 | 11 | 1048.49 |
| r109_21 | 13 | 1214.72 | 13 | 1201.04 | 13 | 1193.76 | 13 | 1209.30 | 13 | 1194.80 |
| r110_21 | 12 | 1097.89 | 11 | 1112.80 | 11 | 1090.92 | 12 | 1095.98 | 12 | 1093.73 |
| r111_21 | 12 | 1109.14 | 12 | 1084.13 | 12 | 1102.07 | 12 | 1096.22 | 12 | 1101.27 |
| r112_21 | 11 | 1038.74 | 11 | 1017.31 | 11 | 1035.16 | 11 | 1017.52 | 11 | 1037.90 |
| r201_21 | 3 | 1265.67 | 3 | 1266.06 | 3 | 1266.54 | 3 | 1274.00 | 3 | 1262.10 |
| r202_21 | 3 | 1052.32 | 3 | 1052.32 | 3 | 1054.70 | 3 | 1053.57 | 3 | 1055.48 |
| r203_21 | 3 | 895.54 | 3 | 895.54 | 3 | 896.71 | 3 | 895.83 | 3 | 895.70 |
| r204_21 | 2 | 780.98 | 2 | 780.14 | 3 | 720.15 | 3 | 723.08 | 2 | 801.29 |
| r205_21 | 3 | 987.36 | 3 | 987.36 | 3 | 989.03 | 3 | 995.03 | 3 | 991.52 |
| r206_21 | 3 | 922.70 | 3 | 922.70 | 3 | 925.40 | 3 | 934.88 | 3 | 925.67 |
| r207_21 | 2 | 847.14 | 2 | 846.59 | 2 | 853.12 | 3 | 811.63 | 2 | 849.49 |
| r208_21 | 2 | 736.12 | 2 | 736.12 | 2 | 736.75 | 2 | 736.75 | 2 | 737.40 |
| r209_21 | 3 | 871.22 | 3 | 868.95 | 3 | 871.31 | 3 | 872.03 | 3 | 871.55 |
| r210_21 | 3 | 843.65 | 3 | 843.36 | 3 | 850.84 | 3 | 849.15 | 3 | 850.16 |
| r211_21 | 3 | 761.56 | 2 | 862.56 | 3 | 761.56 | 3 | 766.56 | 3 | 766.56 |
| rc101_21 | 16 | 1731.07 | 16 | 1684.84 | 15 | 1743.90 | 16 | 1689.40 | 16 | 1704.19 |
| rc102_21 | 15 | 1551.69 | 14 | 1155.50 | 14 | 1566.40 | 14 | 1555.90 | 14 | 1558.51 |
| rc103_21 | 13 | 1351.73 | 13 | 1329.58 | 13 | 1351.51 | 13 | 1342.49 | 13 | 1345.04 |
| rc104_21 | 11 | 1232.45 | 11 | 1202.93 | 11 | 1226.33 | 11 | 1229.38 | 11 | 1223.79 |
| rc105_21 | 14 | 1473.24 | 14 | 1458.49 | 14 | 1458.28 | 14 | 1467.44 | 14 | 1470.40 |
| rc106_21 | 14 | 1414.99 | 13 | 1422.96 | 13 | 1440.45 | 13 | 1455.21 | 13 | 1417.40 |
| rc107_21 | 12 | 1283.05 | 12 | 1261.03 | 12 | 1272.09 | 12 | 1265.16 | 12 | 1261.44 |
| rc108_21 | 11 | 1209.11 | 11 | 1185.68 | 11 | 1184.06 | 11 | 1235.85 | 11 | 1209.64 |
| rc201_21 | 4 | 1446.84 | 4 | 1446.84 | 4 | 1454.11 | 4 | 1463.70 | 4 | 1456.02 |
| rc202_21 | 3 | 1450.34 | 3 | 1416.96 | 4 | 1244.76 | 4 | 1245.10 | 4 | 1242.59 |
| rc203_21 | 3 | 1069.27 | 3 | 1069.27 | 3 | 1089.74 | 3 | 1092.22 | 3 | 1084.06 |
| rc204_21 | 3 | 887.45 | 3 | 887.76 | 3 | 887.29 | 3 | 892.25 | 3 | 886.23 |
| rc205_21 | 3 | 1277.60 | 3 | 1262.22 | 4 | 1162.16 | 4 | 1145.34 | 4 | 1151.93 |
| rc206_21 | 3 | 1207.64 | 3 | 1213.89 | 3 | 1206.09 | 3 | 1208.36 | 3 | 1209.42 |
| rc207_21 | 3 | 994.48 | 3 | 993.49 | 3 | 996.35 | 3 | 992.14 | 3 | 993.26 |
| rc208_21 | 3 | 841.34 | 3 | 839.71 | 3 | 847.82 | 3 | 843.98 | 3 | 844.76 |

### T-SD. M. Schneider dissertation (2012), Table 5.4 (FR; precursor of Schneider et al. 2014)

| instance | BKS NV | BKS TD | VNS/TS NV | VNS/TS TD |
|---|---|---|---|---|
| c101_21 | 12 | 1053.83 | 12 | 1053.83 |
| c102_21 | 11 | 1056.47 | 11 | 1057.16 |
| c103_21 | 10 | 1041.55 | 10 | 1041.55 |
| c104_21 | 10 | 979.51 | 10 | 980.82 |
| c105_21 | 11 | 1075.37 | 11 | 1075.37 |
| c106_21 | 11 | 1057.87 | 11 | 1057.87 |
| c107_21 | 11 | 1031.56 | 11 | 1031.56 |
| c108_21 | 10 | 1100.32 | 10 | 1100.32 |
| c109_21 | 10 | 1036.64 | 10 | 1051.84 |
| c201_21 | 4 | 645.16 | 4 | 645.16 |
| c202_21 | 4 | 645.16 | 4 | 645.16 |
| c203_21 | 4 | 644.98 | 4 | 644.98 |
| c204_21 | 4 | 636.43 | 4 | 636.43 |
| c205_21 | 4 | 641.13 | 4 | 641.13 |
| c206_21 | 4 | 638.17 | 4 | 638.17 |
| c207_21 | 4 | 638.17 | 4 | 638.17 |
| c208_21 | 4 | 638.17 | 4 | 638.17 |
| r101_21 | 18 | 1670.80 | 18 | 1672.55 |
| r102_21 | 16 | 1495.31 | 16 | 1535.81 |
| r103_21 | 13 | 1299.17 | 13 | 1299.64 |
| r104_21 | 11 | 1088.43 | 11 | 1088.43 |
| r105_21 | 14 | 1461.25 | 14 | 1473.59 |
| r106_21 | 13 | 1344.66 | 13 | 1344.66 |
| r107_21 | 12 | 1154.52 | 12 | 1154.52 |
| r108_21 | 11 | 1050.04 | 11 | 1065.89 |
| r109_21 | 12 | 1294.05 | 12 | 1294.05 |
| r110_21 | 11 | 1126.74 | 11 | 1143.52 |
| r111_21 | 12 | 1106.19 | 12 | 1124.06 |
| r112_21 | 11 | 1026.52 | 11 | 1026.52 |
| r201_21 | 3 | 1264.82 | 3 | 1264.82 |
| r202_21 | 3 | 1052.32 | 3 | 1052.32 |
| r203_21 | 3 | 895.91 | 3 | 912.86 |
| r204_21 | 2 | 790.57 | 2 | 790.57 |
| r205_21 | 3 | 988.67 | 3 | 988.67 |
| r206_21 | 3 | 925.20 | 3 | 925.20 |
| r207_21 | 2 | 848.53 | 2 | 852.73 |
| r208_21 | 2 | 736.60 | 2 | 736.60 |
| r209_21 | 3 | 872.36 | 3 | 872.36 |
| r210_21 | 3 | 847.06 | 3 | 847.06 |
| r211_21 | 2 | 847.45 | 2 | 866.21 |
| rc101_21 | 16 | 1731.07 | 16 | 1731.07 |
| rc102_21 | 15 | 1554.61 | 15 | 1554.61 |
| rc103_21 | 13 | 1351.15 | 13 | 1353.55 |
| rc104_21 | 11 | 1238.56 | 11 | 1249.23 |
| rc105_21 | 14 | 1475.31 | 14 | 1483.38 |
| rc106_21 | 13 | 1437.96 | 13 | 1440.19 |
| rc107_21 | 12 | 1279.08 | 12 | 1275.89 |
| rc108_21 | 11 | 1209.61 | 11 | 1238.81 |
| rc201_21 | 4 | 1444.94 | 4 | 1447.20 |
| rc202_21 | 3 | 1418.79 | 3 | 1412.91 |
| rc203_21 | 3 | 1073.98 | 3 | 1078.28 |
| rc204_21 | 3 | 885.35 | 3 | 889.22 |
| rc205_21 | 3 | 1330.53 | 3 | 1321.75 |
| rc206_21 | 3 | 1190.75 | 3 | 1191.13 |
| rc207_21 | 3 | 1004.38 | 3 | 995.52 |
| rc208_21 | 3 | 837.82 | 3 | 838.03 |

### T-DRL. DRL-LS-EVRPTW repo, results/schneider_benchmark_results.csv (FR, secondary compilation)

| instance | bks NV | bks TD | SSG | GS | HPH | KC |
|---|---|---|---|---|---|---|
| c101_21 | 12 | 1053.83 | 12/1053.83 | 12/1053.83 | 12/1053.83 | 12/1053.83 |
| c102_21 | 11 | 1051.38 | 11/1057.16 | 11/1051.38 | 11/1057.21 | 11/1056.12 |
| c103_21 | 10 | 1034.86 | 10/1041.55 | 10/1034.86 | 10/1044.15 | 11/1001.81 |
| c104_21 | 10 | 951.57 | 10/980.82 | 10/961.88 | 10/984.6 | 10/951.57 |
| c105_21 | 11 | 1075.37 | 11/1075.37 | 11/1075.37 | 11/1075.37 | 11/1075.37 |
| c106_21 | 11 | 1057.65 | 11/1057.87 | 11/1057.65 | 11/1057.65 | 11/1057.65 |
| c107_21 | 11 | 1031.56 | 11/1031.56 | 11/1031.56 | 11/1031.56 | 11/1031.56 |
| c108_21 | 10 | 1095.66 | 10/1100.32 | 10/1095.66 | 10/1109.45 | 11/1015.68 |
| c109_21 | 10 | 1033.67 | 10/1051.84 | 10/1033.67 | 10/1051.46 | 10/1069.16 |
| c201_21 | 4 | 645.16 | 4/645.16 | 4/645.16 | 4/645.16 | 4/645.16 |
| c202_21 | 4 | 645.16 | 4/645.16 | 4/645.16 | 4/646.51 | 4/645.16 |
| c203_21 | 4 | 644.98 | 4/644.98 | 4/644.98 | 4/644.98 | 4/644.98 |
| c204_21 | 4 | 636.43 | 4/636.43 | 4/636.43 | 4/638.34 | 4/636.43 |
| c205_21 | 4 | 641.13 | 4/641.13 | 4/641.13 | 4/641.13 | 4/641.13 |
| c206_21 | 4 | 638.17 | 4/638.17 | 4/638.17 | 4/638.17 | 4/638.17 |
| c207_21 | 4 | 638.17 | 4/638.17 | 4/638.17 | 4/638.17 | 4/638.17 |
| c208_21 | 4 | 638.17 | 4/638.17 | 4/638.17 | 4/638.17 | 4/638.17 |
| r101_21 | 18 | 1663.04 | 18/1672.55 | 18/1665.62 | 18/1663.04 | 18/1679.06 |
| r102_21 | 16 | 1487.41 | 16/1535.81 | 16/1487.41 | 16/1488.97 | 16/1519.8 |
| r103_21 | 13 | 1271.35 | 13/1299.64 | 13/1271.35 | 13/1285.96 | 13/1312.5 |
| r104_21 | 11 | 1088.43 | 11/1088.43 | 11/1088.43 | 11/1097.79 | 12/1071.89 |
| r105_21 | 14 | 1442.35 | 14/1473.59 | 14/1442.35 | 15/1433.92 | 15/1383.29 |
| r106_21 | 13 | 1324.1 | 13/1344.66 | 13/1324.1 | 13/1363.22 | 14/1276.15 |
| r107_21 | 12 | 1148.43 | 12/1154.52 | 12/1150.95 | 12/1165.37 | 12/1148.43 |
| r108_21 | 11 | 1050.04 | 11/1065.89 | 11/1050.04 | 11/1067.47 | 11/1051.59 |
| r109_21 | 12 | 1261.31 | 12/1294.05 | 12/1261.31 | 13/1245.91 | 13/1214.72 |
| r110_21 | 11 | 1119.5 | 11/1143.52 | 11/1119.5 | 11/1155.58 | 12/1097.89 |
| r111_21 | 12 | 1106.19 | 12/1124.06 | 12/1106.19 | 12/1120.46 | 12/1109.14 |
| r112_21 | 11 | 1016.63 | 11/1026.52 | 11/1016.63 | 11/1043.77 | 11/1038.74 |
| r201_21 | 3 | 1264.82 | 3/1264.82 | 3/1264.82 | 3/1269.5 | 3/1265.67 |
| r202_21 | 3 | 1052.32 | 3/1052.32 | 3/1052.32 | 3/1053.9 | 3/1052.32 |
| r203_21 | 3 | 895.54 | 3/912.86 | 3/895.54 | 3/897.16 | 3/895.54 |
| r204_21 | 2 | 779.49 | 2/790.57 | 2/779.49 | 2/788.67 | 2/780.98 |
| r205_21 | 3 | 987.36 | 3/988.67 | 3/987.36 | 3/1002.02 | 3/987.36 |
| r206_21 | 3 | 922.19 | 3/925.2 | 3/922.19 | 3/922.7 | 3/922.7 |
| r207_21 | 2 | 845.26 | 2/852.73 | 2/845.26 | 2/859.82 | 2/847.14 |
| r208_21 | 2 | 736.12 | 2/736.6 | 2/736.12 | 2/740.21 | 2/736.12 |
| r209_21 | 3 | 867.05 | 3/872.36 | 3/867.05 | 3/890.68 | 3/871.22 |
| r210_21 | 3 | 843.65 | 3/847.06 | 3/846.2 | 3/863.49 | 3/843.65 |
| r211_21 | 2 | 827.89 | 2/866.21 | 2/827.89 | 2/873.64 | 3/761.56 |
| rc101_21 | 16 | 1726.91 | 16/1731.07 | 16/1726.91 | 16/1726.91 | 16/1731.07 |
| rc102_21 | 14 | 1552.08 | 15/1554.61 | 14/1552.08 | 14/1659.53 | 15/1551.69 |
| rc103_21 | 13 | 1350.09 | 13/1353.55 | 13/1350.09 | 13/1369.39 | 13/1351.73 |
| rc104_21 | 11 | 1227.25 | 11/1249.23 | 11/1227.25 | 11/1229.82 | 11/1232.45 |
| rc105_21 | 14 | 1473.24 | 14/1483.38 | 14/1475.31 | 14/1478.7 | 14/1473.24 |
| rc106_21 | 13 | 1427.21 | 13/1440.19 | 13/1427.21 | 13/1436.61 | 14/1414.99 |
| rc107_21 | 12 | 1275.89 | 12/1275.89 | 12/1274.89 | 12/1283.55 | 12/1283.05 |
| rc108_21 | 11 | 1197.83 | 11/1238.81 | 11/1197.83 | 11/1204.87 | 11/1209.11 |
| rc201_21 | 4 | 1444.94 | 4/1447.2 | 4/1444.94 | 4/1464.3 | 4/1446.84 |
| rc202_21 | 3 | 1410.74 | 3/1412.91 | 3/1410.74 | 3/1437.07 | 3/1450.34 |
| rc203_21 | 3 | 1055.19 | 3/1078.28 | 3/1055.19 | 3/1084.72 | 3/1069.27 |
| rc204_21 | 3 | 884.8 | 3/889.22 | 3/884.8 | 3/902.7 | 3/887.45 |
| rc205_21 | 3 | 1273.55 | 3/1321.75 | 3/1273.55 | 3/1282.58 | 3/1277.6 |
| rc206_21 | 3 | 1188.63 | 3/1191.13 | 3/1188.63 | 3/1218.73 | 3/1207.64 |
| rc207_21 | 3 | 985.03 | 3/995.52 | 3/985.03 | 3/1016.13 | 3/994.48 |
| rc208_21 | 3 | 836.29 | 3/838.03 | 3/836.29 | 3/847.87 | 3/841.34 |

### T-YU. Yu, Anh & Chen (2023), Tables A2-A7 (PR, distance only, NV not reported)

| instance | BKS TD | KC | SW | HGA | ALNS (Yu) |
|---|---|---|---|---|---|
| c101_21 | 1043.38 | 1043.38 | 1043.38 | 1044.51 | 1043.38 |
| c102_21 | 1017.7 | 1032.49 | 1029.44 | 1033.8 | 1029.48 |
| c103_21 | 971.19 | 973.39 | 971.86 | 1001.13 | 989.53 |
| c104_21 | 884.38 | 886.72 | 884.38 | 893.04 | 924.20 |
| c105_21 | 1015.79 | 1037.78 | 1048.06 | 1052.95 | 1033.95 |
| c106_21 | 1009.33 | 1024.18 | 1010.56 | 1043.5 | 1028.04 |
| c107_21 | 1046.5 | 1058.11 | - | - | 1036.17 |
| c108_21 | 1022.48 | 1033.5 | 1031.85 | - | 1025.48 |
| c109_21 | 940.38 | 946.84 | 940.38 | 946.84 | 940.38 |
| c201_21 | 629.95 | 629.95 | 629.95 | 658.11 | 629.95 |
| c202_21 | 629.95 | 629.95 | 629.95 | 645.39 | 629.95 |
| c203_21 | 629.95 | 629.95 | 629.95 | 643.45 | 629.95 |
| c204_21 | 628.91 | 629.95 | 628.91 | 636.43 | 628.91 |
| c205_21 | 629.95 | 629.95 | 629.95 | 638.17 | 629.95 |
| c206_21 | 629.95 | 629.95 | 629.95 | 635.38 | 629.95 |
| c207_21 | 629.95 | 629.95 | 629.95 | 632.8 | 629.95 |
| c208_21 | 629.95 | 629.95 | 629.95 | 638.17 | 629.95 |
| r101_21 | 1606.98 | 1636.69 | 1615.5 | 1630.14 | 1642.86 |
| r102_21 | 1461.23 | 1461.38 | 1429.8 | 1521.33 | 1471.88 |
| r103_21 | 1212.37 | 1262.75 | 1244.15 | 1264.81 | 1261.76 |
| r104_21 | 1051.41 | 1078.99 | 1056.87 | 1089.92 | 1081.43 |
| r105_21 | 1347.8 | 1373.94 | 1347.8 | 1396.8 | 1375.04 |
| r106_21 | 1256.19 | 1310.46 | 1268.25 | 1281.09 | 1294.95 |
| r107_21 | 1108.47 | 1118.91 | 1110.95 | 1127.71 | 1127.02 |
| r108_21 | 1020.52 | 1031.14 | 1020.52 | 1042.8 | 1039.59 |
| r109_21 | 1185.77 | 1193.76 | 1186.99 | 1265.82 | 1184.68 |
| r110_21 | 1070.99 | 1090.92 | 1070.99 | 1095 | 1092.22 |
| r111_21 | 1072.46 | 1084.13 | - | 1147.23 | 1102.33 |
| r112_21 | 1001.79 | 1017.31 | 1001.79 | 1013.95 | 1001.79 |
| r201_21 | 1255.81 | 1262.1 | 1255.81 | 1261.64 | 1280.65 |
| r202_21 | 1051.46 | 1052.32 | 1051.48 | 1051.46 | 1058.61 |
| r203_21 | 895.54 | 895.54 | 895.96 | 900.6 | 904.09 |
| r204_21 | 780.91 | - | - | 783.53 | 793.88 |
| r205_21 | 987.22 | 987.36 | 988.55 | 987.36 | 987.18 |
| r206_21 | 922.7 | 922.7 | 922.83 | 924.48 | 927.36 |
| r207_21 | 843.2 | 846.59 | 843.2 | 846.53 | 853.23 |
| r208_21 | 736.12 | 736.12 | 736.12 | 736.64 | 740.12 |
| r209_21 | 863.36 | 868.95 | 863.36 | 867.8 | 880.45 |
| r210_21 | 843.36 | 843.36 | 846.33 | 845.27 | 849.69 |
| r211_21 | 826.88 | 862.56 | 827.29 | 857.1 | 832.60 |
| rc101_21 | 1661.53 | 1743.9 | - | 1725.73 | 1727.07 |
| rc102_21 | 1510.16 | 1555.5 | 1510.16 | 1540.26 | 1557.11 |
| rc103_21 | 1346.83 | - | - | 1388.72 | 1358.88 |
| rc104_21 | 1175.06 | 1202.93 | 1175.06 | 1181.26 | 1175.06 |
| rc105_21 | 1446.3 | 1458.49 | 1450.82 | 1463.49 | 1494.69 |
| rc106_21 | 1383.14 | 1417.4 | 1385.96 | 1397.55 | 1438.59 |
| rc107_21 | 1244.83 | 1261.03 | 1250.3 | 1255.03 | 1275.38 |
| rc108_21 | 1154.14 | 1184.06 | 1154.14 | 1165.6 | 1206.96 |
| rc201_21 | 1443.07 | 1446.84 | 1445.17 | 1446.03 | 1448.78 |
| rc202_21 | 1403.32 | 1416.96 | 1408.08 | 1434.18 | 1431.88 |
| rc203_21 | 1060.32 | 1069.27 | 1060.32 | 1061.12 | 1069.12 |
| rc204_21 | 884.75 | 886.23 | 884.75 | 887.1 | 904.66 |
| rc205_21 | 1249.56 | 1262.22 | 1259.69 | 1289.08 | 1263.53 |
| rc206_21 | 1187.4 | 1206.09 | 1189.11 | 1200.74 | 1194.28 |
| rc207_21 | 985.67 | 993.26 | 997.04 | 985.67 | 987.93 |
| rc208_21 | 833.12 | 839.71 | 833.12 | 836.93 | 837.69 |

### Derived: combined FR BKS (= data/bks_fr.csv)

| instance | NV | TD | source(s) |
|---|---|---|---|
| c101_21 | 12 | 1053.83 | Schneider2014 / Erdelic&Caric2022 ALNS / Keskin&Catay2016 / Goeke&Schneider2015 / Hiermann2016 |
| c102_21 | 11 | 1051.38 | Goeke&Schneider2015 / Erdelic&Caric2022 ALNS |
| c103_21 | 10 | 1034.86 | Goeke&Schneider2015 / Erdelic&Caric2022 ALNS |
| c104_21 | 10 | 951.57 | Keskin&Catay2016 / Erdelic&Caric2022 ALNS |
| c105_21 | 11 | 1075.37 | Schneider2014 / Erdelic&Caric2022 ALNS / Keskin&Catay2016 / Goeke&Schneider2015 / Hiermann2016 |
| c106_21 | 11 | 1057.65 | Goeke&Schneider2015 / Erdelic&Caric2022 ALNS / Hiermann2016 / Keskin&Catay2016 |
| c107_21 | 11 | 1031.56 | Schneider2014 / Erdelic&Caric2022 ALNS / Keskin&Catay2016 / Goeke&Schneider2015 / Hiermann2016 |
| c108_21 | 10 | 1095.66 | Goeke&Schneider2015 |
| c109_21 | 10 | 1027.10 | Erdelic&Caric2022 ALNS |
| c201_21 | 4 | 645.16 | Schneider2014 / Erdelic&Caric2022 ALNS / Keskin&Catay2016 / Goeke&Schneider2015 / Hiermann2016 |
| c202_21 | 4 | 645.16 | Schneider2014 / Erdelic&Caric2022 ALNS / Keskin&Catay2016 / Goeke&Schneider2015 |
| c203_21 | 4 | 644.98 | Schneider2014 / Erdelic&Caric2022 ALNS / Keskin&Catay2016 / Goeke&Schneider2015 / Hiermann2016 |
| c204_21 | 4 | 636.43 | Schneider2014 / Erdelic&Caric2022 ALNS / Keskin&Catay2016 / Goeke&Schneider2015 |
| c205_21 | 4 | 641.13 | Schneider2014 / Erdelic&Caric2022 ALNS / Keskin&Catay2016 / Goeke&Schneider2015 / Hiermann2016 |
| c206_21 | 4 | 638.17 | Schneider2014 / Erdelic&Caric2022 ALNS / Keskin&Catay2016 / Goeke&Schneider2015 / Hiermann2016 |
| c207_21 | 4 | 638.17 | Schneider2014 / Erdelic&Caric2022 ALNS / Keskin&Catay2016 / Goeke&Schneider2015 / Hiermann2016 |
| c208_21 | 4 | 638.17 | Schneider2014 / Erdelic&Caric2022 ALNS / Keskin&Catay2016 / Goeke&Schneider2015 / Hiermann2016 |
| r101_21 | 18 | 1663.04 | Hiermann2019 / Erdelic&Caric2022 ALNS / Hiermann2016 |
| r102_21 | 16 | 1484.57 | Hiermann2019 |
| r103_21 | 13 | 1268.88 | Hiermann2019 |
| r104_21 | 11 | 1088.09 | Erdelic&Caric2022 ALNS |
| r105_21 | 14 | 1442.35 | Goeke&Schneider2015 |
| r106_21 | 13 | 1324.10 | Goeke&Schneider2015 |
| r107_21 | 12 | 1148.38 | Hiermann2019 / Erdelic&Caric2022 ALNS |
| r108_21 | 11 | 1042.63 | Erdelic&Caric2022 ALNS |
| r109_21 | 12 | 1261.31 | Goeke&Schneider2015 |
| r110_21 | 11 | 1119.50 | Goeke&Schneider2015 |
| r111_21 | 12 | 1099.53 | Hiermann2019 |
| r112_21 | 11 | 1016.63 | Goeke&Schneider2015 / Erdelic&Caric2022 ALNS |
| r201_21 | 3 | 1264.32 | Schiffer&Walther2018 |
| r202_21 | 3 | 1052.32 | Schneider2014 / Erdelic&Caric2022 ALNS / Keskin&Catay2016 / Goeke&Schneider2015 |
| r203_21 | 3 | 895.54 | Goeke&Schneider2015 / Erdelic&Caric2022 ALNS / Keskin&Catay2016 |
| r204_21 | 2 | 779.49 | Goeke&Schneider2015 / Erdelic&Caric2022 ALNS |
| r205_21 | 3 | 987.36 | Goeke&Schneider2015 / Keskin&Catay2016 |
| r206_21 | 3 | 922.19 | Goeke&Schneider2015 / Erdelic&Caric2022 ALNS |
| r207_21 | 2 | 843.20 | Schiffer&Walther2018 |
| r208_21 | 2 | 736.12 | Goeke&Schneider2015 / Erdelic&Caric2022 ALNS / Keskin&Catay2016 |
| r209_21 | 3 | 867.05 | Goeke&Schneider2015 |
| r210_21 | 3 | 843.65 | Keskin&Catay2016 |
| r211_21 | 2 | 827.29 | Erdelic&Caric2022 ALNS |
| rc101_21 | 16 | 1723.79 | Hiermann2019 / Erdelic&Caric2022 ALNS |
| rc102_21 | 14 | 1552.08 | Hiermann2016 / Goeke&Schneider2015 |
| rc103_21 | 13 | 1350.09 | Goeke&Schneider2015 |
| rc104_21 | 11 | 1227.25 | Goeke&Schneider2015 |
| rc105_21 | 14 | 1471.87 | Erdelic&Caric2022 ALNS |
| rc106_21 | 13 | 1423.27 | Hiermann2019 / Erdelic&Caric2022 ALNS |
| rc107_21 | 12 | 1274.25 | Erdelic&Caric2022 ALNS |
| rc108_21 | 11 | 1197.41 | Hiermann2019 / Erdelic&Caric2022 ALNS |
| rc201_21 | 4 | 1441.47 | Erdelic&Caric2022 ALNS |
| rc202_21 | 3 | 1408.16 | Schiffer&Walther2018 |
| rc203_21 | 3 | 1055.19 | Goeke&Schneider2015 / Erdelic&Caric2022 ALNS |
| rc204_21 | 3 | 884.53 | Schiffer&Walther2018 |
| rc205_21 | 3 | 1256.09 | Erdelic&Caric2022 ALNS |
| rc206_21 | 3 | 1187.72 | Erdelic&Caric2022 ALNS |
| rc207_21 | 3 | 985.03 | Goeke&Schneider2015 / Erdelic&Caric2022 ALNS |
| rc208_21 | 3 | 836.29 | Goeke&Schneider2015 / Erdelic&Caric2022 ALNS |

### Derived: combined PR BKS (= data/bks_pr.csv)

| instance | NV | TD | source(s) |
|---|---|---|---|
| c101_21 | 12 | 1043.38 | Schiffer&Walther2018 / Erdelic&Caric2022 ALNS |
| c102_21 | 10 | 1058.67 | Erdelic&Caric2022 ALNS |
| c103_21 | 10 | 971.19 | Erdelic&Caric2022 ALNS |
| c104_21 | 10 | 884.38 | Schiffer&Walther2018 / Erdelic&Caric2022 ALNS |
| c105_21 | 10 | 1064.66 | Erdelic&Caric2022 ALNS |
| c106_21 | 10 | 1061.61 | Erdelic&Caric2022 ALNS |
| c107_21 | 10 | 1010.91 | Schiffer&Walther2018 |
| c108_21 | 10 | 1022.93 | Erdelic&Caric2022 ALNS |
| c109_21 | 10 | 940.38 | Schiffer&Walther2018 / Erdelic&Caric2022 ALNS |
| c201_21 | 4 | 629.95 | Keskin&Catay2016 / Erdelic&Caric2022 ALNS |
| c202_21 | 4 | 629.95 | Keskin&Catay2016 / Erdelic&Caric2022 ALNS |
| c203_21 | 4 | 629.95 | Keskin&Catay2016 / Erdelic&Caric2022 ALNS |
| c204_21 | 4 | 628.91 | Schiffer&Walther2018 / Erdelic&Caric2022 ALNS |
| c205_21 | 4 | 629.95 | Keskin&Catay2016 / Erdelic&Caric2022 ALNS |
| c206_21 | 4 | 629.95 | Keskin&Catay2016 / Erdelic&Caric2022 ALNS |
| c207_21 | 4 | 629.95 | Keskin&Catay2016 / Erdelic&Caric2022 ALNS |
| c208_21 | 4 | 629.95 | Keskin&Catay2016 / Erdelic&Caric2022 ALNS |
| r101_21 | 17 | 1624.89 | Erdelic&Caric2022 ALNS |
| r102_21 | 15 | 1454.53 | Erdelic&Caric2022 ALNS |
| r103_21 | 12 | 1304.24 | Erdelic&Caric2022 ALNS |
| r104_21 | 11 | 1051.41 | Erdelic&Caric2022 ALNS |
| r105_21 | 14 | 1347.80 | Schiffer&Walther2018 / Erdelic&Caric2022 ALNS |
| r106_21 | 13 | 1263.13 | Erdelic&Caric2022 ALNS |
| r107_21 | 11 | 1104.51 | Erdelic&Caric2022 ALNS |
| r108_21 | 10 | 1030.44 | Erdelic&Caric2022 ALNS |
| r109_21 | 12 | 1176.69 | Erdelic&Caric2022 ALNS |
| r110_21 | 11 | 1067.11 | Erdelic&Caric2022 ALNS |
| r111_21 | 11 | 1076.15 | Erdelic&Caric2022 ALNS |
| r112_21 | 11 | 1001.79 | Schiffer&Walther2018 / Erdelic&Caric2022 ALNS |
| r201_21 | 3 | 1255.81 | Schiffer&Walther2018 / Erdelic&Caric2022 ALNS |
| r202_21 | 3 | 1051.46 | Hiermann2019 |
| r203_21 | 3 | 895.54 | Keskin&Catay2016 / Erdelic&Caric2022 ALNS |
| r204_21 | 2 | 779.49 | Schiffer&Walther2018 / Erdelic&Caric2022 ALNS |
| r205_21 | 3 | 987.22 | Erdelic&Caric2022 ALNS |
| r206_21 | 3 | 922.08 | Erdelic&Caric2022 ALNS |
| r207_21 | 2 | 843.20 | Schiffer&Walther2018 |
| r208_21 | 2 | 736.12 | Keskin&Catay2016 |
| r209_21 | 3 | 863.17 | Erdelic&Caric2022 ALNS |
| r210_21 | 3 | 843.36 | Keskin&Catay2016 |
| r211_21 | 2 | 825.25 | Erdelic&Caric2022 ALNS |
| rc101_21 | 15 | 1661.53 | Erdelic&Caric2022 ALNS |
| rc102_21 | 14 | 1510.16 | Erdelic&Caric2022 ALNS |
| rc103_21 | 12 | 1359.34 | Erdelic&Caric2022 ALNS |
| rc104_21 | 11 | 1174.32 | Erdelic&Caric2022 ALNS |
| rc105_21 | 13 | 1471.80 | Erdelic&Caric2022 ALNS |
| rc106_21 | 13 | 1385.96 | Schiffer&Walther2018 |
| rc107_21 | 11 | 1244.37 | Erdelic&Caric2022 ALNS |
| rc108_21 | 11 | 1154.14 | Schiffer&Walther2018 / Erdelic&Caric2022 ALNS |
| rc201_21 | 4 | 1433.57 | Erdelic&Caric2022 ALNS |
| rc202_21 | 3 | 1403.67 | Erdelic&Caric2022 ALNS |
| rc203_21 | 3 | 1054.91 | Erdelic&Caric2022 ALNS |
| rc204_21 | 3 | 884.75 | Schiffer&Walther2018 / Erdelic&Caric2022 ALNS |
| rc205_21 | 3 | 1238.46 | Erdelic&Caric2022 ALNS |
| rc206_21 | 3 | 1189.11 | Schiffer&Walther2018 |
| rc207_21 | 3 | 978.30 | Erdelic&Caric2022 ALNS |
| rc208_21 | 3 | 833.12 | Schiffer&Walther2018 / Erdelic&Caric2022 ALNS |
