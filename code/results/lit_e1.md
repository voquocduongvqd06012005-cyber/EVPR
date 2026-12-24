## FR: comparison with the BKS and published methods (56 instances)

| Method | Solutions | CNV | ΔCNV | CTD | #NV=BKS | #NV<BKS | #≤BKS | Gap % | Time s |
|---|---|---|---|---|---|---|---|---|---|
| BKS | best known | 440 | +0 | 59,758.38 | 56 | 0 | 56 | 0.000 | – |
| Schneider et al. (2014) | best reported | 441 | +1 | 60,411.10 | 55 | 0 | 12 | 1.038 | – |
| Goeke & Schneider (2015) | best reported | 440 | +0 | 59,842.09 | 56 | 0 | 33 | 0.128 | – |
| Hiermann et al. (2016) | best reported | 442 | +2 | 60,532.64 | 54 | 0 | 11 | 1.336 | – |
| Keskin & Çatay (2016) | best reported | 450 | +10 | 59,729.87 | 46 | 0 | 18 | 0.636 | – |
| Erdelić & Carić (2022) | best reported | 444 | +4 | 59,722.34 | 52 | 0 | 38 | 0.154 | – |
| ALNS-KC (ours) | best of 5 seeds | 448 | +8 | 59,760.91 | 48 | 0 | 17 | 0.488 | – |
| ALNS-KC (ours) | mean ± sd over seeds | 451.2 ± 1.5 | +11.2 | 60,091.17 ± 101.10 | 224/280 runs | | | 1.116 | 28.4 |
| ALNS-KC, 25k iterations (ours) | best of 2 seeds | 446 | +6 | 59,724.73 | 50 | 0 | 23 | 0.333 | – |
| ALNS-KC, 25k iterations (ours) | mean ± sd over seeds | 446.5 ± 0.7 | +6.5 | 59,908.51 ± 27.68 | 99/112 runs | | | 0.629 | 115.8 |

Gap = mean TD gap to the BKS over the instances (best) or runs (mean) with the BKS fleet. #≤BKS = instances where the solution matches or beats the BKS (NV first, then TD within 0.01).

**W/T/L of ALNS-KC (ours) (best of seeds) against each reference** (lexicographic NV, TD; sign test)

| Reference | W | T | L | p | p (Holm) |
|---|---|---|---|---|---|
| BKS | 2 | 15 | 39 | 7.84e-10 | – |
| Schneider et al. (2014) | 23 | 12 | 21 | 0.88 | 0.880 |
| Goeke & Schneider (2015) | 7 | 14 | 35 | 1.51e-05 | 0.000 |
| Hiermann et al. (2016) | 32 | 11 | 13 | 0.00661 | 0.020 |
| Keskin & Çatay (2016) | 16 | 17 | 23 | 0.337 | 0.674 |
| Erdelić & Carić (2022) | 5 | 15 | 36 | 7.84e-07 | 0.000 |

**W/T/L of ALNS-KC, 25k iterations (ours) (best of seeds) against each reference** (lexicographic NV, TD; sign test)

| Reference | W | T | L | p | p (Holm) |
|---|---|---|---|---|---|
| BKS | 3 | 20 | 33 | 2.27e-07 | – |
| Schneider et al. (2014) | 30 | 12 | 14 | 0.0226 | 0.045 |
| Goeke & Schneider (2015) | 8 | 18 | 30 | 0.000472 | 0.002 |
| Hiermann et al. (2016) | 39 | 10 | 7 | 1.83e-06 | 0.000 |
| Keskin & Çatay (2016) | 23 | 19 | 14 | 0.188 | 0.188 |
| Erdelić & Carić (2022) | 9 | 18 | 29 | 0.00166 | 0.005 |

**FR: CNV / CTD per instance class**

| Method | C1 | C2 | R1 | R2 | RC1 | RC2 |
|---|---|---|---|---|---|---|
| BKS | 96 / 9,379.0 | 32 / 5,127.4 | 154 / 14,959.0 | 29 / 10,018.5 | 104 / 11,220.0 | 25 / 9,054.5 |
| Schneider et al. (2014) | 96 / 9,450.3 | 32 / 5,127.4 | 154 / 15,223.2 | 29 / 10,109.4 | 105 / 11,326.7 | 25 / 9,174.0 |
| Goeke & Schneider (2015) | 96 / 9,395.9 | 32 / 5,127.4 | 154 / 14,983.9 | 29 / 10,024.2 | 104 / 11,231.6 | 25 / 9,079.2 |
| Hiermann et al. (2016) | 96 / 9,465.3 | 32 / 5,130.6 | 156 / 15,131.5 | 29 / 10,161.8 | 104 / 11,389.4 | 25 / 9,254.1 |
| Keskin & Çatay (2016) | 98 / 9,312.8 | 32 / 5,127.4 | 159 / 14,903.2 | 30 / 9,964.3 | 106 / 11,247.3 | 25 / 9,175.0 |
| Erdelić & Carić (2022) | 96 / 9,409.3 | 32 / 5,127.4 | 157 / 14,869.7 | 29 / 10,032.1 | 105 / 11,222.4 | 25 / 9,061.5 |
| ALNS-KC (ours) | 97 / 9,321.0 | 32 / 5,127.4 | 159 / 14,855.2 | 29 / 10,033.0 | 106 / 11,262.2 | 25 / 9,162.1 |
| ALNS-KC, 25k iterations (ours) | 97 / 9,323.5 | 32 / 5,127.4 | 158 / 14,858.2 | 29 / 10,032.9 | 105 / 11,242.9 | 25 / 9,139.9 |

## PR: comparison with the BKS and published methods (56 instances)

| Method | Solutions | CNV | ΔCNV | CTD | #NV=BKS | #NV<BKS | #≤BKS | Gap % | Time s |
|---|---|---|---|---|---|---|---|---|---|
| BKS | best known | 426 | +0 | 58,579.57 | 56 | 0 | 56 | 0.000 | – |
| Keskin & Çatay (2016) | best reported | 441 | +15 | 59,105.91 | 41 | 0 | 10 | 1.191 | – |
| Erdelić & Carić (2022) | best reported | 426 | +0 | 58,633.66 | 56 | 0 | 49 | 0.092 | – |
| ALNS-KC (ours) | best of 5 seeds | 428 | +2 | 59,159.35 | 54 | 0 | 10 | 1.005 | – |
| ALNS-KC (ours) | mean ± sd over seeds | 432.0 ± 0.7 | +6.0 | 59,409.65 ± 159.59 | 250/280 runs | | | 1.623 | 27.4 |
| ALNS-KC, 25k iterations (ours) | best of 2 seeds | 428 | +2 | 58,966.80 | 54 | 0 | 15 | 0.720 | – |
| ALNS-KC, 25k iterations (ours) | mean ± sd over seeds | 428.0 ± 0.0 | +2.0 | 59,122.45 ± 36.39 | 108/112 runs | | | 0.955 | 112.6 |

Gap = mean TD gap to the BKS over the instances (best) or runs (mean) with the BKS fleet. #≤BKS = instances where the solution matches or beats the BKS (NV first, then TD within 0.01).

**W/T/L of ALNS-KC (ours) (best of seeds) against each reference** (lexicographic NV, TD; sign test)

| Reference | W | T | L | p | p (Holm) |
|---|---|---|---|---|---|
| BKS | 0 | 10 | 46 | 2.84e-14 | – |
| Keskin & Çatay (2016) | 34 | 8 | 14 | 0.00552 | 0.006 |
| Erdelić & Carić (2022) | 2 | 9 | 45 | 1.6e-11 | 0.000 |

**W/T/L of ALNS-KC, 25k iterations (ours) (best of seeds) against each reference** (lexicographic NV, TD; sign test)

| Reference | W | T | L | p | p (Holm) |
|---|---|---|---|---|---|
| BKS | 1 | 14 | 41 | 1.96e-11 | – |
| Keskin & Çatay (2016) | 35 | 10 | 11 | 0.000536 | 0.001 |
| Erdelić & Carić (2022) | 2 | 13 | 41 | 2.15e-10 | 0.000 |

**PR: CNV / CTD per instance class**

| Method | C1 | C2 | R1 | R2 | RC1 | RC2 |
|---|---|---|---|---|---|---|
| BKS | 92 / 9,058.1 | 32 / 5,038.6 | 148 / 14,502.7 | 29 / 10,002.7 | 100 / 10,961.6 | 25 / 9,015.9 |
| Keskin & Çatay (2016) | 95 / 9,059.2 | 32 / 5,039.6 | 156 / 14,714.3 | 29 / 10,061.7 | 104 / 11,101.0 | 25 / 9,130.1 |
| Erdelić & Carić (2022) | 92 / 9,093.7 | 32 / 5,038.6 | 148 / 14,502.7 | 29 / 10,007.4 | 100 / 10,966.9 | 25 / 9,024.4 |
| ALNS-KC (ours) | 92 / 9,170.1 | 32 / 5,038.6 | 150 / 14,629.3 | 29 / 10,041.6 | 100 / 11,156.3 | 25 / 9,123.5 |
| ALNS-KC, 25k iterations (ours) | 92 / 9,159.8 | 32 / 5,038.6 | 150 / 14,546.5 | 29 / 10,030.7 | 100 / 11,077.7 | 25 / 9,113.5 |

