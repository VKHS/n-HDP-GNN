# tuned_final

Sweep `configs/tuned_final.toml`: 1130 runs expected, 860 completed, 4 failed (4 time), 266 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Failed runs are counted per cell by reason: *time*: training provably needed more than the time limit (or the run exceeded the wall-clock limit).

Code commit(s) of the runs: 18dd5a61846d48cb40f508d6a0102e6504c02b23

## test (accuracy in %)

**citeseer** -- test

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 78.40 ± 1.59 (n=7) | 78.28 ± 1.55 (n=8) | 78.68 ± 1.61 (n=7) |
| arma | 77.26 ± 1.45 (n=9) | 72.08 ± 1.77 (n=8) | 46.17 ± 10.33 (n=9) |
| dropedge | 76.86 ± 1.99 (n=9) | 72.74 ± 1.70 (n=8) | 70.06 ± 1.85 (n=9) |
| gat | 76.64 ± 1.82 (n=7) | 72.85 ± 1.52 (n=7) | 55.52 ± 8.43 (n=8) |
| gcn | 77.16 ± 2.72 (n=6) | 71.94 ± 1.34 (n=6) | 68.37 ± 2.92 (n=7) |
| gcnii | 75.55 ± 2.44 (n=6) | 77.58 ± 1.34 (n=8) | 78.38 ± 1.60 (n=7) |
| graphunet | 75.98 ± 1.68 (n=8) | 75.02 ± 1.92 (n=9) |  |
| nhdp | 71.08 ± 2.47 (n=8) | 73.43 ± 1.48 (n=9) | 71.71 ± 1.39 (n=8) |
| pairnorm | 75.66 ± 1.43 (n=8) | 71.07 ± 1.46 (n=8) | 66.16 ± 2.15 (n=7) |
| sgc | 76.25 ± 1.97 (n=7) | 73.74 ± 1.48 (n=8) | 71.89 ± 1.92 (n=6) |

**cora** -- test

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 88.31 ± 0.59 (n=7) | 88.10 ± 0.80 (n=8) | 88.15 ± 1.05 (n=7) |
| arma | 88.44 ± 0.71 (n=9) | 85.35 ± 1.77 (n=8) | 64.88 ± 4.29 (n=9) |
| dropedge | 88.15 ± 0.87 (n=9) | 86.34 ± 1.50 (n=8) | 78.50 ± 1.81 (n=9) |
| gat | 88.28 ± 0.94 (n=7) | 86.93 ± 1.67 (n=7) | 83.87 ± 0.58 (n=8) |
| gcn | 88.02 ± 1.29 (n=6) | 85.65 ± 1.78 (n=6) | 80.03 ± 3.50 (n=7) |
| gcnii | 87.38 ± 0.69 (n=6) | 88.75 ± 0.58 (n=8) | 88.17 ± 0.97 (n=7) |
| graphunet | 87.20 ± 1.00 (n=8) | 87.37 ± 0.98 (n=9) |  |
| nhdp | 82.38 ± 2.08 (n=8) | 83.33 ± 0.97 (n=9) | 81.27 ± 6.38 (n=7) |
| pairnorm | 87.70 ± 0.84 (n=7) | 85.30 ± 1.41 (n=8) | 83.83 ± 2.07 (n=6) |
| sgc | 87.84 ± 1.39 (n=6) | 85.29 ± 1.53 (n=7) | 80.06 ± 2.47 (n=6) |

**photo** -- test

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 94.87 ± 0.37 (n=8) | 94.79 ± 0.49 (n=7) | 94.87 ± 0.42 (n=8) |
| arma | 95.39 ± 0.35 (n=9) | 94.28 ± 0.98 (n=8) | 83.53 ± 2.36 (n=9) |
| dropedge | 93.76 ± 0.62 (n=8) | 88.91 ± 0.97 (n=8) | 68.67 ± 9.05 (n=8) |
| gat | 94.13 ± 0.57 (n=7) | 90.31 ± 0.45 (n=7) | 51.71 ± 8.58 (n=8) |
| gcn | 93.93 ± 0.60 (n=6) | 87.01 ± 2.78 (n=7) | 68.03 ± 9.14 (n=8) |
| gcnii | 94.99 ± 0.51 (n=7) | 95.11 ± 0.44 (n=9) | 94.91 ± 0.39 (n=8) |
| nhdp | 83.82 ± 4.85 (n=9) | 78.49 ± 6.57 (n=9) | 25.38 ± 0.00 (n=8) |
| pairnorm | 94.08 ± 0.38 (n=9) | 92.97 ± 0.76 (n=7) | 87.33 ± 8.10 (n=7) |
| sgc | 86.46 ± 0.62 (n=8) | 69.39 ± 0.62 (n=5; failed: 1 time) | 26.25 ± 2.67 (n=5; failed: 1 time) |

**pubmed** -- test

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 89.95 ± 0.27 (n=7) | 90.01 ± 0.43 (n=6) | 89.98 ± 0.34 (n=8) |
| arma | 89.50 ± 0.47 (n=7) | 89.24 ± 0.43 (n=8) | 74.53 ± 12.04 (n=9) |
| dropedge | 89.30 ± 0.42 (n=8) | 84.80 ± 0.63 (n=9) | 82.03 ± 0.59 (n=8) |
| gat | 87.72 ± 0.47 (n=8) | 85.08 ± 0.48 (n=8) | 82.73 ± 0.61 (n=7) |
| gcn | 88.87 ± 0.55 (n=7) | 84.03 ± 0.33 (n=8) | 73.48 ± 6.25 (n=6) |
| gcnii | 90.20 ± 0.45 (n=7) | 90.36 ± 0.31 (n=8) | 90.35 ± 0.36 (n=7) |
| graphunet | 88.61 ± 0.44 (n=9) |  |  |
| nhdp | 88.02 ± 0.58 (n=8) | 87.76 ± 0.40 (n=9) | 87.43 ± 0.44 (n=9) |
| pairnorm | 88.13 ± 0.27 (n=8) | 86.48 ± 0.48 (n=9) | 84.04 ± 0.52 (n=7) |
| sgc | 85.60 ± 0.46 (n=7) | 81.56 ± 0.57 (n=8) | 79.63 ± 0.57 (n=4; failed: 2 time) |

**Paired comparison with nhdp** -- test

Row minus nhdp, in points, over the seeds both completed: mean difference [95% t-interval], Cohen's d_z, seeds above / equal / below. Then the p-values: paired t-test, Holm-adjusted over the 101 comparisons of this table, and the raw two-sided Wilcoxon signed-rank test. With 9 pairs the smallest possible Wilcoxon p-value is 0.0039.

*citeseer*

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | +6.81 [+4.44, +9.17], d +3.57, 5/0/0 ‡ | +4.91 [+3.54, +6.27], d +3.33, 7/0/0 ‡ | +6.72 [+4.64, +8.79], d +4.02, 5/0/0 ‡ |
| arma | +5.19 [+3.79, +6.58], d +3.45, 7/0/0 ‡ | -1.94 [-3.57, -0.31], d -1.10, 1/0/6 ‡ | -27.50 [-40.53, -14.46], d -1.95, 0/0/7 ‡ |
| dropedge | +5.59 [+3.53, +7.66], d +2.51, 7/0/0 ‡ | -1.01 [-3.00, +0.97], d -0.47, 2/1/4 ‡ | -2.30 [-3.85, -0.75], d -1.37, 0/1/6 ‡ |
| gat | +4.52 [+2.47, +6.56], d +2.32, 6/0/0 ‡ | -0.65 [-1.92, +0.63], d -0.47, 2/0/5 ‡ | -14.08 [-24.93, -3.23], d -1.36, 0/0/6 ‡ |
| gcn | +5.05 [+2.70, +7.39], d +2.25, 6/0/0 ‡ | -1.66 [-3.71, +0.39], d -0.85, 1/1/4 ‡ | -4.14 [-8.30, +0.01], d -1.05, 0/0/6 ‡ |
| gcnii | +3.44 [+0.70, +6.18], d +1.32, 5/0/1 ‡ | +3.79 [+2.48, +5.09], d +2.68, 7/0/0 ‡ | +6.28 [+4.83, +7.73], d +4.01, 7/0/0 ‡ |
| graphunet | +3.81 [+2.30, +5.32], d +2.33, 7/0/0 ‡ | +1.59 [+0.20, +2.98], d +0.88, 8/0/1 |  |
| pairnorm | +4.57 [+2.82, +6.32], d +2.19, 8/0/0 | -2.43 [-4.44, -0.42], d -1.01, 1/0/7 ‡ | -5.68 [-8.72, -2.64], d -1.73, 0/0/7 ‡ |
| sgc | +5.08 [+3.22, +6.94], d +2.53, 7/0/0 ‡ | +0.24 [-0.96, +1.45], d +0.17, 4/0/4 ‡ | +0.23 [-1.95, +2.40], d +0.11, 3/0/3 ‡ |

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 0.0827 / 0.0625 ‡ | 0.00969 / 0.0156 ‡ | 0.0578 / 0.0625 ‡ |
| arma | 0.00798 / 0.0156 ‡ | 0.733 / 0.0469 ‡ | 0.117 / 0.0156 ‡ |
| dropedge | 0.0409 / 0.0156 ‡ | 1 / 0.25 ‡ | 0.385 / 0.0312 ‡ |
| gat | 0.125 / 0.0312 ‡ | 1 / 0.234 ‡ | 0.62 / 0.0312 ‡ |
| gcn | 0.133 / 0.0312 ‡ | 1 / 0.188 ‡ | 1 / 0.0312 ‡ |
| gcnii | 0.673 / 0.0625 ‡ | 0.0298 / 0.0156 ‡ | 0.00351 / 0.0156 ‡ |
| graphunet | 0.0575 / 0.0156 ‡ | 0.733 / 0.0312 |  |
| pairnorm | 0.0335 / 0.00781 | 0.685 / 0.0234 ‡ | 0.17 / 0.0156 ‡ |
| sgc | 0.0396 / 0.0156 ‡ | 1 / 0.672 ‡ | 1 / 0.688 ‡ |

*cora*

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | +6.81 [+3.57, +10.06], d +2.60, 5/0/0 ‡ | +5.19 [+3.70, +6.67], d +3.23, 7/0/0 ‡ | +5.14 [-2.52, +12.80], d +1.07, 4/0/0 ‡ |
| arma | +6.08 [+3.54, +8.63], d +2.21, 7/0/0 ‡ | +2.43 [+0.35, +4.52], d +1.08, 6/0/1 ‡ | -19.04 [-25.93, -12.15], d -2.90, 0/0/6 ‡ |
| dropedge | +5.87 [+3.52, +8.22], d +2.31, 7/0/0 ‡ | +3.02 [+0.82, +5.21], d +1.27, 6/0/1 ‡ | -4.88 [-10.42, +0.67], d -0.92, 1/0/5 ‡ |
| gat | +6.17 [+3.16, +9.18], d +2.15, 6/0/0 ‡ | +3.65 [+1.94, +5.36], d +1.98, 6/0/1 ‡ | +0.52 [-4.51, +5.55], d +0.13, 2/0/3 ‡ |
| gcn | +6.11 [+2.83, +9.40], d +1.95, 6/0/0 ‡ | +2.62 [+0.44, +4.81], d +1.26, 5/0/1 ‡ | -3.19 [-11.08, +4.71], d -0.50, 1/0/4 ‡ |
| gcnii | +5.46 [+2.86, +8.07], d +2.20, 6/0/0 ‡ | +5.50 [+3.89, +7.11], d +3.16, 7/0/0 ‡ | +7.47 [-0.39, +15.33], d +1.00, 6/0/0 ‡ |
| graphunet | +5.03 [+2.58, +7.48], d +1.90, 7/0/0 ‡ | +4.03 [+2.79, +5.27], d +2.50, 9/0/0 |  |
| pairnorm | +5.40 [+2.99, +7.80], d +2.08, 7/0/0 ‡ | +2.15 [+0.80, +3.50], d +1.33, 7/0/1 ‡ | +2.90 [-6.12, +11.92], d +0.34, 2/0/4 ‡ |
| sgc | +4.88 [+2.14, +7.61], d +1.87, 6/0/0 ‡ | +2.14 [+0.05, +4.23], d +0.95, 6/0/1 ‡ | -0.86 [-8.87, +7.14], d -0.11, 2/0/4 ‡ |

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 0.178 / 0.0625 ‡ | 0.0113 / 0.0156 ‡ | 1 / 0.125 ‡ |
| arma | 0.071 / 0.0156 ‡ | 0.733 / 0.0469 ‡ | 0.0578 / 0.0312 ‡ |
| dropedge | 0.0578 / 0.0156 ‡ | 0.503 / 0.0312 ‡ | 1 / 0.0938 ‡ |
| gat | 0.15 / 0.0312 ‡ | 0.113 / 0.0312 ‡ | 1 / 1 ‡ |
| gcn | 0.198 / 0.0312 ‡ | 0.733 / 0.0625 ‡ | 1 / 0.312 ‡ |
| gcnii | 0.142 / 0.0312 ‡ | 0.0125 / 0.0156 ‡ | 1 / 0.0312 ‡ |
| graphunet | 0.125 / 0.0156 ‡ | 0.00584 / 0.00391 |  |
| pairnorm | 0.0916 / 0.0156 ‡ | 0.26 / 0.0156 ‡ | 1 / 1 ‡ |
| sgc | 0.232 / 0.0312 ‡ | 1 / 0.0781 ‡ | 1 / 0.688 ‡ |

*photo*

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | +9.93 [+5.55, +14.32], d +2.09, 7/0/0 ‡ | +19.26 [+10.68, +27.85], d +2.35, 6/0/0 ‡ | +69.45 [+68.96, +69.93], d +150.52, 6/0/0 ‡ |
| arma | +12.29 [+7.11, +17.46], d +1.99, 8/0/0 ‡ | +16.65 [+7.63, +25.67], d +1.71, 7/0/0 ‡ | +57.20 [+54.62, +59.78], d +20.50, 7/0/0 ‡ |
| dropedge | +9.11 [+5.21, +13.01], d +2.16, 7/0/0 ‡ | +11.59 [+2.88, +20.29], d +1.23, 6/0/1 ‡ | +42.01 [+28.90, +55.12], d +3.36, 6/0/0 ‡ |
| gat | +8.82 [+3.71, +13.92], d +1.81, 6/0/0 ‡ | +12.63 [+4.34, +20.92], d +1.41, 6/0/1 ‡ | +26.18 [+14.10, +38.26], d +2.27, 6/0/0 ‡ |
| gcn | +8.72 [+4.29, +13.16], d +2.06, 6/0/0 ‡ | +7.83 [-0.89, +16.55], d +0.83, 6/0/1 ‡ | +46.36 [+43.21, +49.51], d +13.60, 7/0/0 ‡ |
| gcnii | +9.03 [+4.48, +13.59], d +1.83, 7/0/0 ‡ | +14.99 [+8.83, +21.16], d +2.03, 8/0/0 ‡ | +69.54 [+69.15, +69.92], d +150.91, 8/0/0 |
| pairnorm | +9.90 [+4.29, +15.51], d +1.47, 8/0/0 ‡ | +13.59 [+6.58, +20.61], d +1.79, 7/0/0 ‡ | +61.95 [+53.86, +70.05], d +7.08, 7/0/0 ‡ |
| sgc | +2.27 [-3.06, +7.61], d +0.36, 4/0/4 ‡ | -10.60 [-18.41, -2.78], d -1.68, 0/0/5 ‡ | +0.88 [-1.79, +3.54], d +0.41, 1/3/1 ‡ |

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 0.089 / 0.0156 ‡ | 0.119 / 0.0312 ‡ | 2.79e-10 / 0.0312 ‡ |
| arma | 0.0562 / 0.00781 ‡ | 0.173 / 0.0156 ‡ | 2.61e-07 / 0.0156 ‡ |
| dropedge | 0.0786 / 0.0156 ‡ | 0.554 / 0.0312 ‡ | 0.0322 / 0.0312 ‡ |
| gat | 0.257 / 0.0312 ‡ | 0.351 / 0.0312 ‡ | 0.131 / 0.0312 ‡ |
| gcn | 0.172 / 0.0312 ‡ | 1 / 0.0781 ‡ | 2.98e-06 / 0.0156 ‡ |
| gcnii | 0.139 / 0.0156 ‡ | 0.0497 / 0.00781 ‡ | 1.03e-14 / 0.00781 |
| pairnorm | 0.176 / 0.00781 ‡ | 0.15 / 0.0156 ‡ | 0.000139 / 0.0156 ‡ |
| sgc | 1 / 0.547 ‡ | 0.611 / 0.0625 ‡ | 1 / 1 ‡ |

*pubmed*

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | +1.91 [+1.17, +2.64], d +3.23, 5/0/0 ‡ | +1.99 [+1.66, +2.32], d +7.50, 5/0/0 ‡ | +2.47 [+1.91, +3.03], d +4.09, 7/0/0 ‡ |
| arma | +1.48 [+0.55, +2.41], d +1.97, 5/0/0 ‡ | +1.46 [+1.27, +1.65], d +7.13, 7/0/0 ‡ | -12.28 [-26.38, +1.83], d -0.73, 2/0/6 ‡ |
| dropedge | +1.33 [+0.21, +2.45], d +1.24, 6/0/0 ‡ | -2.89 [-3.63, -2.15], d -3.26, 0/0/8 ‡ | -5.37 [-6.18, -4.56], d -6.13, 0/0/7 ‡ |
| gat | -0.12 [-1.04, +0.79], d -0.14, 3/0/3 ‡ | -2.79 [-3.64, -1.94], d -3.03, 0/0/7 ‡ | -4.62 [-5.15, -4.08], d -7.94, 0/0/7 ‡ |
| gcn | +1.06 [-0.20, +2.31], d +0.89, 4/0/2 ‡ | -3.75 [-4.17, -3.32], d -8.14, 0/0/7 ‡ | -13.99 [-20.02, -7.95], d -2.43, 0/0/6 ‡ |
| gcnii | +2.18 [+1.31, +3.05], d +2.32, 7/0/0 ‡ | +2.67 [+2.13, +3.20], d +4.61, 7/0/0 ‡ | +2.80 [+2.19, +3.41], d +4.27, 7/0/0 ‡ |
| graphunet | +0.51 [-0.37, +1.39], d +0.48, 6/0/2 ‡ |  |  |
| pairnorm | +0.11 [-0.53, +0.74], d +0.14, 4/0/4 | -1.16 [-1.74, -0.58], d -1.68, 0/0/8 ‡ | -3.53 [-4.29, -2.77], d -4.31, 0/0/7 ‡ |
| sgc | -2.46 [-3.23, -1.69], d -2.95, 0/0/7 ‡ | -6.14 [-6.68, -5.60], d -9.55, 0/0/8 ‡ | -8.26 [-8.84, -7.67], d -22.48, 0/0/4 ‡ |

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 0.113 / 0.0625 ‡ | 0.00615 / 0.0625 ‡ | 0.00318 / 0.0156 ‡ |
| arma | 0.397 / 0.0625 ‡ | 0.000135 / 0.0156 ‡ | 1 / 0.0781 ‡ |
| dropedge | 0.733 / 0.0312 ‡ | 0.00316 / 0.00781 ‡ | 0.000322 / 0.0156 ‡ |
| gat | 1 / 0.844 ‡ | 0.0156 / 0.0156 ‡ | 7.2e-05 / 0.0156 ‡ |
| gcn | 1 / 0.156 ‡ | 6.29e-05 / 0.0156 ‡ | 0.113 / 0.0312 ‡ |
| gcnii | 0.0578 / 0.0156 ‡ | 0.00169 / 0.0156 ‡ | 0.00252 / 0.0156 ‡ |
| graphunet | 1 / 0.148 ‡ |  |  |
| pairnorm | 1 / 0.773 | 0.117 / 0.00781 ‡ | 0.00244 / 0.0156 ‡ |
| sgc | 0.018 / 0.0156 ‡ | 2.39e-06 / 0.00781 ‡ | 0.00218 / 0.125 ‡ |

‡ Seeds left out of the pair because one of the two runs failed or is missing. *Shift*: the mean over the paired seeds minus the mean over all completed seeds, for the row and for nhdp; a large shift means the comparison rests on unrepresentative seeds.

| group | row | column | pairs | seeds only the row has | seeds only the reference has | failed (row; reference) | shift of the row | shift of the reference |
|---|---|---|---|---|---|---|---|---|
| citeseer | appnp | 2 | 5 | 2 | 3 | -; - | +0.22 | +0.72 |
| citeseer | appnp | 10 | 7 | 1 | 2 | -; - | -0.24 | -0.30 |
| citeseer | appnp | 30 | 5 | 2 | 3 | -; - | +0.06 | +0.31 |
| citeseer | arma | 2 | 7 | 2 | 1 | -; - | -0.13 | +0.86 |
| citeseer | arma | 10 | 7 | 1 | 2 | -; - | -0.52 | +0.07 |
| citeseer | arma | 30 | 7 | 2 | 1 | -; - | -1.57 | +0.39 |
| citeseer | dropedge | 2 | 7 | 2 | 1 | -; - | -0.16 | +0.02 |
| citeseer | dropedge | 10 | 7 | 1 | 2 | -; - | -0.26 | +0.07 |
| citeseer | dropedge | 30 | 7 | 2 | 1 | -; - | -0.61 | +0.05 |
| citeseer | gat | 2 | 6 | 1 | 2 | -; - | -0.00 | +1.03 |
| citeseer | gat | 10 | 7 | 0 | 2 | -; - | +0.00 | +0.07 |
| citeseer | gat | 30 | 6 | 2 | 2 | -; - | +2.62 | +0.51 |
| citeseer | gcn | 2 | 6 | 0 | 2 | -; - | +0.00 | +1.03 |
| citeseer | gcn | 10 | 6 | 0 | 3 | -; - | +0.00 | +0.17 |
| citeseer | gcn | 30 | 6 | 1 | 2 | -; - | -0.30 | +0.51 |
| citeseer | gcnii | 2 | 6 | 0 | 2 | -; - | +0.00 | +1.03 |
| citeseer | gcnii | 10 | 7 | 1 | 2 | -; - | -0.02 | +0.35 |
| citeseer | gcnii | 30 | 7 | 0 | 1 | -; - | +0.00 | +0.39 |
| citeseer | graphunet | 2 | 7 | 1 | 1 | -; - | -0.23 | +0.86 |
| citeseer | pairnorm | 10 | 8 | 0 | 1 | -; - | +0.00 | +0.07 |
| citeseer | pairnorm | 30 | 7 | 0 | 1 | -; - | +0.00 | +0.13 |
| citeseer | sgc | 2 | 7 | 0 | 1 | -; - | +0.00 | +0.09 |
| citeseer | sgc | 10 | 8 | 0 | 1 | -; - | +0.00 | +0.07 |
| citeseer | sgc | 30 | 6 | 0 | 2 | -; - | +0.00 | -0.04 |
| cora | appnp | 2 | 5 | 2 | 3 | -; - | -0.12 | -1.01 |
| cora | appnp | 10 | 7 | 1 | 2 | -; - | +0.18 | -0.24 |
| cora | appnp | 30 | 4 | 3 | 3 | -; - | -0.19 | +1.55 |
| cora | arma | 2 | 7 | 2 | 1 | -; - | -0.10 | -0.14 |
| cora | arma | 10 | 7 | 1 | 2 | -; - | +0.37 | -0.05 |
| cora | arma | 30 | 6 | 3 | 1 | -; - | -3.27 | -0.62 |
| cora | dropedge | 2 | 7 | 2 | 1 | -; - | -0.16 | -0.27 |
| cora | dropedge | 10 | 7 | 1 | 2 | -; - | -0.05 | -0.05 |
| cora | dropedge | 30 | 6 | 3 | 1 | -; - | +0.21 | +2.31 |
| cora | gat | 2 | 6 | 1 | 2 | -; - | -0.19 | -0.47 |
| cora | gat | 10 | 7 | 0 | 2 | -; - | +0.00 | -0.05 |
| cora | gat | 30 | 5 | 3 | 2 | -; - | -0.05 | +2.03 |
| cora | gcn | 2 | 6 | 0 | 2 | -; - | +0.00 | -0.47 |
| cora | gcn | 10 | 6 | 0 | 3 | -; - | +0.00 | -0.31 |
| cora | gcn | 30 | 5 | 2 | 2 | -; - | +0.08 | +2.03 |
| cora | gcnii | 2 | 6 | 0 | 2 | -; - | +0.00 | -0.47 |
| cora | gcnii | 10 | 7 | 1 | 2 | -; - | -0.07 | -0.16 |
| cora | gcnii | 30 | 6 | 1 | 1 | -; - | -0.06 | -0.62 |
| cora | graphunet | 2 | 7 | 1 | 1 | -; - | +0.08 | -0.14 |
| cora | pairnorm | 2 | 7 | 0 | 1 | -; - | +0.00 | -0.08 |
| cora | pairnorm | 10 | 8 | 0 | 1 | -; - | +0.00 | -0.19 |
| cora | pairnorm | 30 | 6 | 0 | 1 | -; - | +0.00 | -0.34 |
| cora | sgc | 2 | 6 | 0 | 2 | -; - | +0.00 | +0.58 |
| cora | sgc | 10 | 7 | 0 | 2 | -; - | +0.00 | -0.19 |
| cora | sgc | 30 | 6 | 0 | 1 | -; - | +0.00 | -0.34 |
| photo | appnp | 2 | 7 | 1 | 2 | -; - | -0.09 | +1.04 |
| photo | appnp | 10 | 6 | 1 | 3 | -; - | +0.06 | -2.91 |
| photo | appnp | 30 | 6 | 2 | 2 | -; - | -0.04 | +0.00 |
| photo | arma | 2 | 8 | 1 | 1 | -; - | -0.11 | -0.83 |
| photo | arma | 10 | 7 | 1 | 2 | -; - | +0.05 | -0.81 |
| photo | arma | 30 | 7 | 2 | 1 | -; - | -0.95 | +0.00 |
| photo | dropedge | 2 | 7 | 1 | 2 | -; - | -0.07 | +0.77 |
| photo | dropedge | 10 | 7 | 1 | 2 | -; - | +0.35 | -0.81 |
| photo | dropedge | 30 | 6 | 2 | 2 | -; - | -1.29 | +0.00 |
| photo | gat | 2 | 6 | 1 | 3 | -; - | -0.11 | +1.39 |
| photo | gat | 10 | 7 | 0 | 2 | -; - | +0.00 | -0.81 |
| photo | gat | 30 | 6 | 2 | 2 | -; - | -0.15 | +0.00 |
| photo | gcn | 2 | 6 | 0 | 3 | -; - | +0.00 | +1.39 |
| photo | gcn | 10 | 7 | 0 | 2 | -; - | +0.00 | +0.69 |
| photo | gcn | 30 | 7 | 1 | 1 | -; - | +3.70 | +0.00 |
| photo | gcnii | 2 | 7 | 0 | 2 | -; - | +0.00 | +2.14 |
| photo | gcnii | 10 | 8 | 1 | 1 | -; - | +0.06 | +1.69 |
| photo | pairnorm | 2 | 8 | 1 | 1 | -; - | +0.01 | +0.37 |
| photo | pairnorm | 10 | 7 | 0 | 2 | -; - | +0.00 | +0.89 |
| photo | pairnorm | 30 | 7 | 0 | 1 | -; - | +0.00 | +0.00 |
| photo | sgc | 2 | 8 | 0 | 1 | -; - | +0.00 | +0.37 |
| photo | sgc | 10 | 5 | 0 | 4 | 1 time; - | +0.00 | +1.50 |
| photo | sgc | 30 | 5 | 0 | 3 | 1 time; - | +0.00 | +0.00 |
| pubmed | appnp | 2 | 5 | 2 | 3 | -; - | -0.07 | -0.04 |
| pubmed | appnp | 10 | 5 | 1 | 4 | -; - | -0.07 | +0.19 |
| pubmed | appnp | 30 | 7 | 1 | 2 | -; - | -0.04 | +0.03 |
| pubmed | arma | 2 | 5 | 2 | 3 | -; - | +0.09 | +0.10 |
| pubmed | arma | 10 | 7 | 1 | 2 | -; - | +0.11 | +0.12 |
| pubmed | arma | 30 | 8 | 1 | 1 | -; - | +0.54 | -0.08 |
| pubmed | dropedge | 2 | 6 | 2 | 2 | -; - | -0.02 | -0.07 |
| pubmed | dropedge | 10 | 8 | 1 | 1 | -; - | +0.13 | +0.05 |
| pubmed | dropedge | 30 | 7 | 1 | 2 | -; - | -0.06 | -0.09 |
| pubmed | gat | 2 | 6 | 2 | 2 | -; - | +0.10 | -0.07 |
| pubmed | gat | 10 | 7 | 1 | 2 | -; - | -0.01 | +0.11 |
| pubmed | gat | 30 | 7 | 0 | 2 | -; - | +0.00 | -0.09 |
| pubmed | gcn | 2 | 6 | 1 | 2 | -; - | +0.14 | -0.07 |
| pubmed | gcn | 10 | 7 | 1 | 2 | -; - | +0.09 | +0.11 |
| pubmed | gcn | 30 | 6 | 0 | 3 | -; - | +0.00 | +0.03 |
| pubmed | gcnii | 2 | 7 | 0 | 1 | -; - | +0.00 | -0.01 |
| pubmed | gcnii | 10 | 7 | 1 | 2 | -; - | +0.05 | -0.02 |
| pubmed | gcnii | 30 | 7 | 0 | 2 | -; - | +0.00 | +0.12 |
| pubmed | graphunet | 2 | 8 | 1 | 0 | -; - | -0.07 | +0.00 |
| pubmed | pairnorm | 10 | 8 | 1 | 1 | -; - | +0.06 | -0.06 |
| pubmed | pairnorm | 30 | 7 | 0 | 2 | -; - | +0.00 | +0.14 |
| pubmed | sgc | 2 | 7 | 0 | 1 | -; - | +0.00 | +0.03 |
| pubmed | sgc | 10 | 8 | 0 | 1 | -; - | +0.00 | -0.06 |
| pubmed | sgc | 30 | 4 | 0 | 5 | 2 time; - | +0.00 | +0.45 |

## val

**citeseer** -- val

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 78.64 ± 1.47 (n=7) | 78.58 ± 1.24 (n=8) | 78.64 ± 1.48 (n=7) |
| arma | 77.36 ± 0.76 (n=9) | 72.67 ± 1.19 (n=8) | 46.21 ± 10.47 (n=9) |
| dropedge | 77.68 ± 0.81 (n=9) | 72.88 ± 1.55 (n=8) | 70.74 ± 1.24 (n=9) |
| gat | 77.26 ± 1.06 (n=7) | 74.26 ± 1.26 (n=7) | 55.91 ± 10.10 (n=8) |
| gcn | 77.43 ± 1.27 (n=6) | 73.52 ± 1.41 (n=6) | 68.90 ± 2.54 (n=7) |
| gcnii | 76.63 ± 1.68 (n=6) | 77.50 ± 1.31 (n=8) | 78.34 ± 1.12 (n=7) |
| graphunet | 76.52 ± 0.82 (n=8) | 76.74 ± 0.85 (n=9) |  |
| nhdp | 72.11 ± 2.04 (n=8) | 74.04 ± 1.04 (n=9) | 71.94 ± 1.42 (n=8) |
| pairnorm | 75.84 ± 1.11 (n=8) | 71.58 ± 2.02 (n=8) | 68.17 ± 1.78 (n=7) |
| sgc | 76.60 ± 0.74 (n=7) | 74.29 ± 1.37 (n=8) | 73.07 ± 1.75 (n=6) |

**cora** -- val

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 88.75 ± 0.99 (n=7) | 89.55 ± 1.03 (n=8) | 89.43 ± 0.95 (n=7) |
| arma | 89.03 ± 0.68 (n=9) | 86.62 ± 0.91 (n=8) | 64.64 ± 4.24 (n=9) |
| dropedge | 89.38 ± 0.75 (n=9) | 87.22 ± 1.25 (n=8) | 79.13 ± 1.56 (n=9) |
| gat | 88.98 ± 1.03 (n=7) | 87.51 ± 1.43 (n=7) | 85.36 ± 1.41 (n=8) |
| gcn | 89.27 ± 1.19 (n=6) | 87.15 ± 1.36 (n=6) | 80.31 ± 2.72 (n=7) |
| gcnii | 87.95 ± 0.76 (n=6) | 89.23 ± 0.83 (n=8) | 89.17 ± 1.21 (n=7) |
| graphunet | 88.56 ± 0.94 (n=8) | 88.19 ± 1.07 (n=9) |  |
| nhdp | 84.13 ± 1.00 (n=8) | 84.38 ± 0.89 (n=9) | 82.84 ± 6.99 (n=7) |
| pairnorm | 88.56 ± 1.03 (n=7) | 86.30 ± 0.84 (n=8) | 85.12 ± 2.21 (n=6) |
| sgc | 88.47 ± 1.51 (n=6) | 85.98 ± 1.38 (n=7) | 79.37 ± 1.35 (n=6) |

**photo** -- val

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 95.42 ± 0.31 (n=8) | 95.46 ± 0.29 (n=7) | 95.34 ± 0.44 (n=8) |
| arma | 95.85 ± 0.24 (n=9) | 95.09 ± 0.51 (n=8) | 84.10 ± 2.67 (n=9) |
| dropedge | 94.58 ± 0.34 (n=8) | 89.49 ± 0.85 (n=8) | 68.90 ± 8.91 (n=8) |
| gat | 94.41 ± 0.35 (n=7) | 91.09 ± 1.15 (n=7) | 52.36 ± 9.62 (n=8) |
| gcn | 94.66 ± 0.46 (n=6) | 87.86 ± 3.19 (n=7) | 68.75 ± 9.36 (n=8) |
| gcnii | 95.54 ± 0.45 (n=7) | 95.53 ± 0.41 (n=9) | 95.44 ± 0.36 (n=8) |
| nhdp | 84.51 ± 4.57 (n=9) | 78.97 ± 6.54 (n=9) | 25.36 ± 0.00 (n=8) |
| pairnorm | 94.77 ± 0.32 (n=9) | 94.17 ± 0.70 (n=7) | 88.32 ± 8.04 (n=7) |
| sgc | 86.58 ± 0.72 (n=8) | 69.75 ± 0.95 (n=5; failed: 1 time) | 26.46 ± 2.82 (n=5; failed: 1 time) |

**pubmed** -- val

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 90.02 ± 0.41 (n=7) | 89.98 ± 0.59 (n=6) | 90.06 ± 0.47 (n=8) |
| arma | 89.46 ± 0.34 (n=7) | 89.44 ± 0.43 (n=8) | 74.66 ± 12.02 (n=9) |
| dropedge | 89.32 ± 0.40 (n=8) | 85.00 ± 0.44 (n=9) | 82.10 ± 0.55 (n=8) |
| gat | 87.98 ± 0.54 (n=8) | 85.27 ± 0.94 (n=8) | 82.86 ± 0.49 (n=7) |
| gcn | 88.98 ± 0.58 (n=7) | 84.44 ± 0.57 (n=8) | 73.55 ± 5.72 (n=6) |
| gcnii | 90.50 ± 0.26 (n=7) | 90.43 ± 0.38 (n=8) | 90.47 ± 0.42 (n=7) |
| graphunet | 88.67 ± 0.46 (n=9) |  |  |
| nhdp | 88.24 ± 0.32 (n=8) | 87.64 ± 0.35 (n=9) | 87.79 ± 0.56 (n=9) |
| pairnorm | 88.33 ± 0.21 (n=8) | 86.85 ± 0.28 (n=9) | 83.97 ± 0.43 (n=7) |
| sgc | 85.17 ± 0.38 (n=7) | 81.46 ± 0.52 (n=8) | 79.26 ± 1.55 (n=4; failed: 2 time) |

## timings.epoch_s_mean (seconds per training epoch (one thread))

**citeseer** -- timings.epoch_s_mean

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 0.34 ± 0.06 (n=7) | 0.33 ± 0.06 (n=8) | 0.33 ± 0.05 (n=7) |
| arma | 0.48 ± 0.04 (n=9) | 0.48 ± 0.07 (n=8) | 0.86 ± 0.08 (n=9) |
| dropedge | 0.35 ± 0.03 (n=9) | 0.45 ± 0.05 (n=8) | 0.42 ± 0.03 (n=9) |
| gat | 0.30 ± 0.04 (n=7) | 0.28 ± 0.03 (n=7) | 0.62 ± 0.12 (n=8) |
| gcn | 0.28 ± 0.06 (n=6) | 0.49 ± 0.08 (n=6) | 0.40 ± 0.09 (n=7) |
| gcnii | 0.20 ± 0.04 (n=6) | 0.55 ± 0.04 (n=8) | 0.88 ± 0.12 (n=7) |
| graphunet | 0.26 ± 0.03 (n=8) | 0.41 ± 0.03 (n=9) |  |
| nhdp | 0.27 ± 0.03 (n=8) | 0.72 ± 0.05 (n=9) | 0.81 ± 0.11 (n=8) |
| pairnorm | 0.24 ± 0.03 (n=8) | 0.39 ± 0.04 (n=8) | 0.48 ± 0.09 (n=7) |
| sgc | 0.53 ± 0.08 (n=7) | 2.73 ± 0.33 (n=8) | 7.61 ± 1.09 (n=6) |

**cora** -- timings.epoch_s_mean

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 0.06 ± 0.01 (n=7) | 0.06 ± 0.01 (n=8) | 0.09 ± 0.02 (n=7) |
| arma | 0.24 ± 0.01 (n=9) | 0.26 ± 0.05 (n=8) | 0.31 ± 0.02 (n=9) |
| dropedge | 0.07 ± 0.01 (n=9) | 0.10 ± 0.01 (n=8) | 0.22 ± 0.02 (n=9) |
| gat | 0.11 ± 0.02 (n=7) | 0.16 ± 0.02 (n=7) | 0.38 ± 0.07 (n=8) |
| gcn | 0.07 ± 0.02 (n=6) | 0.14 ± 0.02 (n=6) | 0.21 ± 0.05 (n=7) |
| gcnii | 0.12 ± 0.02 (n=6) | 0.26 ± 0.02 (n=8) | 0.26 ± 0.03 (n=7) |
| graphunet | 0.10 ± 0.01 (n=8) | 0.32 ± 0.10 (n=9) |  |
| nhdp | 0.10 ± 0.01 (n=8) | 0.16 ± 0.01 (n=9) | 0.99 ± 0.17 (n=7) |
| pairnorm | 0.10 ± 0.01 (n=7) | 0.11 ± 0.01 (n=8) | 0.28 ± 0.07 (n=6) |
| sgc | 0.21 ± 0.04 (n=6) | 1.02 ± 0.11 (n=7) | 3.06 ± 0.55 (n=6) |

**photo** -- timings.epoch_s_mean

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 0.22 ± 0.02 (n=8) | 0.35 ± 0.10 (n=7) | 0.76 ± 0.13 (n=8) |
| arma | 0.89 ± 0.06 (n=9) | 2.58 ± 0.49 (n=8) | 2.95 ± 0.36 (n=9) |
| dropedge | 0.32 ± 0.03 (n=8) | 1.36 ± 0.11 (n=8) | 4.02 ± 0.58 (n=8) |
| gat | 0.45 ± 0.08 (n=7) | 2.27 ± 0.46 (n=7) | 2.15 ± 0.38 (n=8) |
| gcn | 0.53 ± 0.10 (n=6) | 3.41 ± 0.36 (n=7) | 4.62 ± 0.64 (n=8) |
| gcnii | 0.88 ± 0.12 (n=7) | 3.54 ± 0.35 (n=9) | 9.34 ± 1.14 (n=8) |
| nhdp | 0.73 ± 0.06 (n=9) | 0.95 ± 0.18 (n=9) | 7.87 ± 0.58 (n=8) |
| pairnorm | 0.60 ± 0.05 (n=9) | 3.59 ± 0.72 (n=7) | 4.87 ± 0.69 (n=7) |
| sgc | 2.03 ± 0.30 (n=8) | 7.70 ± 1.09 (n=5; failed: 1 time) | 23.65 ± 5.18 (n=5; failed: 1 time) |

**pubmed** -- timings.epoch_s_mean

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 0.36 ± 0.06 (n=7) | 0.32 ± 0.07 (n=6) | 0.48 ± 0.05 (n=8) |
| arma | 0.45 ± 0.07 (n=7) | 1.40 ± 0.17 (n=8) | 1.80 ± 0.29 (n=9) |
| dropedge | 0.20 ± 0.03 (n=8) | 0.48 ± 0.03 (n=9) | 1.52 ± 0.20 (n=8) |
| gat | 0.35 ± 0.04 (n=8) | 0.62 ± 0.05 (n=8) | 2.49 ± 0.47 (n=7) |
| gcn | 0.32 ± 0.05 (n=7) | 2.39 ± 0.37 (n=8) | 1.43 ± 0.28 (n=6) |
| gcnii | 0.90 ± 0.11 (n=7) | 1.03 ± 0.16 (n=8) | 5.83 ± 1.14 (n=7) |
| graphunet | 0.48 ± 0.09 (n=9) |  |  |
| nhdp | 1.01 ± 0.12 (n=8) | 2.71 ± 0.24 (n=9) | 2.01 ± 0.37 (n=9) |
| pairnorm | 0.26 ± 0.03 (n=8) | 2.75 ± 0.26 (n=9) | 2.94 ± 0.51 (n=7) |
| sgc | 0.65 ± 0.09 (n=7) | 3.17 ± 0.39 (n=8) | 7.21 ± 1.10 (n=4; failed: 2 time) |

## peak_rss_mb (peak resident memory of the run's process in MB)

**citeseer** -- peak_rss_mb

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 754.15 ± 0.57 (n=7) | 759.70 ± 0.99 (n=8) | 759.24 ± 1.01 (n=7) |
| arma | 802.42 ± 0.90 (n=9) | 822.36 ± 2.53 (n=8) | 1034.22 ± 2.09 (n=9) |
| dropedge | 767.88 ± 0.79 (n=9) | 806.83 ± 10.20 (n=8) | 844.39 ± 15.98 (n=9) |
| gat | 750.18 ± 0.69 (n=7) | 804.80 ± 1.29 (n=7) | 947.34 ± 4.92 (n=8) |
| gcn | 742.82 ± 0.97 (n=6) | 802.40 ± 14.83 (n=6) | 857.41 ± 1.75 (n=7) |
| gcnii | 746.21 ± 1.08 (n=6) | 828.62 ± 10.66 (n=8) | 1024.30 ± 9.12 (n=7) |
| graphunet | 1090.01 ± 66.70 (n=8) | 1861.60 ± 180.33 (n=9) |  |
| nhdp | 801.98 ± 1.79 (n=8) | 1076.41 ± 4.66 (n=9) | 1206.05 ± 5.23 (n=8) |
| pairnorm | 743.64 ± 0.92 (n=8) | 805.69 ± 1.99 (n=8) | 954.72 ± 5.54 (n=7) |
| sgc | 1085.33 ± 0.62 (n=7) | 1085.09 ± 0.69 (n=8) | 1085.55 ± 0.79 (n=6) |

**cora** -- peak_rss_mb

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 631.02 ± 1.37 (n=7) | 630.27 ± 1.40 (n=8) | 633.02 ± 1.69 (n=7) |
| arma | 671.92 ± 7.91 (n=9) | 720.85 ± 8.58 (n=8) | 770.94 ± 5.38 (n=9) |
| dropedge | 631.89 ± 0.92 (n=9) | 650.87 ± 3.57 (n=8) | 701.01 ± 2.41 (n=9) |
| gat | 645.62 ± 6.85 (n=7) | 724.59 ± 9.97 (n=7) | 963.01 ± 4.57 (n=8) |
| gcn | 631.72 ± 1.29 (n=6) | 652.65 ± 4.45 (n=6) | 701.78 ± 3.43 (n=7) |
| gcnii | 645.34 ± 7.38 (n=6) | 692.92 ± 6.13 (n=8) | 730.30 ± 5.56 (n=7) |
| graphunet | 1173.76 ± 67.65 (n=8) | 4095.27 ± 735.74 (n=9) |  |
| nhdp | 661.99 ± 3.31 (n=8) | 706.28 ± 2.51 (n=9) | 1384.15 ± 12.21 (n=7) |
| pairnorm | 635.13 ± 0.95 (n=7) | 649.58 ± 4.25 (n=8) | 783.47 ± 8.75 (n=6) |
| sgc | 749.53 ± 1.83 (n=6) | 777.11 ± 0.65 (n=7) | 763.29 ± 1.44 (n=6) |

**photo** -- peak_rss_mb

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 757.83 ± 2.13 (n=8) | 765.34 ± 4.66 (n=7) | 834.42 ± 18.19 (n=8) |
| arma | 943.53 ± 11.78 (n=9) | 1032.90 ± 5.56 (n=8) | 1233.93 ± 30.19 (n=9) |
| dropedge | 782.74 ± 1.53 (n=8) | 864.09 ± 1.98 (n=8) | 1096.56 ± 5.89 (n=8) |
| gat | 966.69 ± 3.05 (n=7) | 1621.15 ± 1.96 (n=7) | 3094.74 ± 35.70 (n=8) |
| gcn | 919.65 ± 2.53 (n=6) | 1062.72 ± 6.09 (n=7) | 1157.28 ± 3.67 (n=8) |
| gcnii | 942.54 ± 2.66 (n=7) | 1149.66 ± 3.10 (n=9) | 1662.19 ± 6.55 (n=8) |
| nhdp | 1112.72 ± 5.88 (n=9) | 1468.79 ± 17.75 (n=9) | 3398.88 ± 13.66 (n=8) |
| pairnorm | 931.00 ± 3.05 (n=9) | 1200.22 ± 7.97 (n=7) | 1378.91 ± 5.38 (n=7) |
| sgc | 2056.40 ± 1.71 (n=8) | 2074.74 ± 2.32 (n=5; failed: 1 time) | 2074.26 ± 3.13 (n=5; failed: 1 time) |

**pubmed** -- peak_rss_mb

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 990.69 ± 3.45 (n=7) | 1006.06 ± 3.52 (n=6) | 1015.48 ± 11.30 (n=8) |
| arma | 993.60 ± 1.67 (n=7) | 1376.55 ± 23.72 (n=8) | 1650.32 ± 33.30 (n=9) |
| dropedge | 996.08 ± 2.78 (n=8) | 1050.08 ± 7.23 (n=9) | 1435.66 ± 37.89 (n=8) |
| gat | 1019.59 ± 4.76 (n=8) | 1327.13 ± 18.97 (n=8) | 3346.28 ± 52.33 (n=7) |
| gcn | 1001.69 ± 2.09 (n=7) | 1179.46 ± 23.63 (n=8) | 1233.44 ± 20.42 (n=6) |
| gcnii | 1036.56 ± 1.66 (n=7) | 1201.76 ± 25.20 (n=8) | 2598.94 ± 43.45 (n=7) |
| graphunet | 9989.37 ± 803.12 (n=9) |  |  |
| nhdp | 1231.85 ± 26.05 (n=8) | 2615.51 ± 25.79 (n=9) | 2412.07 ± 31.76 (n=9) |
| pairnorm | 994.66 ± 2.65 (n=8) | 1475.69 ± 29.44 (n=9) | 1998.51 ± 32.06 (n=7) |
| sgc | 1120.04 ± 2.61 (n=7) | 1118.49 ± 1.55 (n=8) | 1120.87 ± 3.49 (n=4; failed: 2 time) |

## Failed runs

| key | dataset | model | tag | depth | seed | reason | detail |
|---|---|---|---|---|---|---|---|
| c0473f06f4f0 | photo | sgc | tuned | 10 | 5 | time | stopped after 293 epochs (119.0 min): early stopping needs at least 100 more epochs at >= 18.8 s each, i.e. at least 150 min of training, more than the 150-minu... |
| 86585c82d440 | photo | sgc | tuned | 30 | 7 | time | stopped after 65 epochs (66.3 min): early stopping needs at least 100 more epochs at >= 50.8 s each, i.e. at least 151 min of training, more than the 150-minute... |
| 8f80c373e859 | pubmed | sgc | tuned | 30 | 0 | time | stopped after 375 epochs (125.8 min): early stopping needs at least 100 more epochs at >= 16.2 s each, i.e. at least 153 min of training, more than the 150-minu... |
| e95df209741f | pubmed | sgc | tuned | 30 | 6 | time | stopped after 329 epochs (122.6 min): early stopping needs at least 100 more epochs at >= 17.3 s each, i.e. at least 152 min of training, more than the 150-minu... |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 269ee1314f81 | cora | nhdp | tuned | 30 | 0 |
| 884eccf06ace | cora | pairnorm | tuned | 2 | 0 |
| f13f59fa55c9 | cora | pairnorm | tuned | 30 | 0 |
| 6bebbb29df54 | cora | sgc | tuned | 2 | 0 |
| 40959a52d414 | cora | sgc | tuned | 10 | 0 |
| f954cca3eac5 | cora | sgc | tuned | 30 | 0 |
| efcde0dcdaf0 | photo | appnp | tuned | 10 | 0 |
| 2a270f02929e | photo | arma | tuned | 2 | 0 |
| 000510223a19 | photo | arma | tuned | 10 | 0 |
| 4e7178d22686 | photo | arma | tuned | 30 | 0 |
| 3c03e584339c | photo | dropedge | tuned | 2 | 0 |
| 801861dff73a | photo | dropedge | tuned | 10 | 0 |
| fa5ff86487df | photo | dropedge | tuned | 30 | 0 |
| d7b53ef211bf | photo | gat | tuned | 2 | 0 |
| 18c738980080 | photo | gat | tuned | 10 | 0 |
| b41abae6927a | photo | gat | tuned | 30 | 0 |
| 1f817b68e5c9 | photo | gcn | tuned | 2 | 0 |
| 4303a90fdfcf | citeseer | gat | tuned | 2 | 1 |
| 01f27f944064 | citeseer | gat | tuned | 10 | 1 |
| daf4d831ccdd | citeseer | gcn | tuned | 2 | 1 |
| 00b08c37e5a8 | citeseer | gcn | tuned | 10 | 1 |
| f9451fed3db5 | citeseer | gcn | tuned | 30 | 1 |
| 79c005375410 | citeseer | gcnii | tuned | 2 | 1 |
| 556e8bf9e90a | citeseer | gcnii | tuned | 30 | 1 |
| 45d3d6c9dfbd | citeseer | graphunet | tuned | 10 | 1 |
| 1ec513d57cf7 | citeseer | nhdp | tuned | 2 | 1 |
| 01c0a6fa5460 | citeseer | nhdp | tuned | 10 | 1 |
| 86822e909868 | citeseer | nhdp | tuned | 30 | 1 |
| c1af6e7b7c51 | citeseer | pairnorm | tuned | 2 | 1 |
| e95d3b1c63a0 | citeseer | pairnorm | tuned | 10 | 1 |
| ed6bf4198d20 | citeseer | pairnorm | tuned | 30 | 1 |
| 3db67b30f5a0 | citeseer | sgc | tuned | 2 | 1 |
| f877c87d840a | citeseer | sgc | tuned | 10 | 1 |
| feacd3255a6c | citeseer | sgc | tuned | 30 | 1 |
| df6ac36ac98a | photo | pairnorm | tuned | 10 | 1 |
| 458dd285d959 | photo | pairnorm | tuned | 30 | 1 |
| c20d70da4529 | photo | sgc | tuned | 10 | 1 |
| 984e0150f86a | photo | sgc | tuned | 30 | 1 |
| 68d7274ca896 | pubmed | appnp | tuned | 2 | 1 |
| ca842d1e29de | pubmed | appnp | tuned | 10 | 1 |
| 7b6e45f4065c | pubmed | arma | tuned | 2 | 1 |
| e3da522f7422 | pubmed | arma | tuned | 30 | 1 |
| aaf568627bfb | pubmed | dropedge | tuned | 2 | 1 |
| 444ae01e6f54 | pubmed | dropedge | tuned | 10 | 1 |
| 32a6df5a3d1d | pubmed | dropedge | tuned | 30 | 1 |
| ac5754a0ccb8 | pubmed | gat | tuned | 2 | 1 |
| d9b0e71880ba | pubmed | gat | tuned | 10 | 1 |
| df3e442f8541 | pubmed | gat | tuned | 30 | 1 |
| 1a13d25cebac | pubmed | gcn | tuned | 2 | 1 |
| 4be6451bd821 | pubmed | gcn | tuned | 10 | 1 |
| 85cce4f3e5ac | pubmed | gcn | tuned | 30 | 1 |
| ef09ff41b161 | cora | gat | tuned | 2 | 2 |
| d856ea7ca2b6 | cora | gat | tuned | 10 | 2 |
| 8ff571dc4a61 | cora | gcn | tuned | 2 | 2 |
| b06a4ebbdcf9 | cora | gcn | tuned | 10 | 2 |
| fd517f7253ac | cora | gcn | tuned | 30 | 2 |
| e60279cecea0 | cora | gcnii | tuned | 2 | 2 |
| 5328d9a31bb9 | cora | gcnii | tuned | 30 | 2 |
| 945185532ccc | cora | graphunet | tuned | 10 | 2 |
| 5a8ab2a96bb2 | cora | nhdp | tuned | 2 | 2 |
| a54f255d41bb | cora | nhdp | tuned | 10 | 2 |
| fd759096dea8 | cora | nhdp | tuned | 30 | 2 |
| ddc51911071f | cora | pairnorm | tuned | 2 | 2 |
| 3b59e7d86d22 | cora | pairnorm | tuned | 10 | 2 |
| bd05f43bd217 | cora | pairnorm | tuned | 30 | 2 |
| 935d257d0abe | cora | sgc | tuned | 2 | 2 |
| 18cf2a243495 | cora | sgc | tuned | 10 | 2 |
| e6ce4cdb782b | cora | sgc | tuned | 30 | 2 |
| 4a707998bf56 | pubmed | pairnorm | tuned | 30 | 2 |
| 21a1f1a01053 | pubmed | sgc | tuned | 2 | 2 |
| 5d1fb7ec3ff3 | pubmed | sgc | tuned | 30 | 2 |
| afca03652ad2 | citeseer | appnp | tuned | 2 | 3 |
| 3b28b047f21e | citeseer | appnp | tuned | 10 | 3 |
| 7569f64e5eb6 | citeseer | appnp | tuned | 30 | 3 |
| f00d17abe0c5 | citeseer | arma | tuned | 10 | 3 |
| 6c875198d405 | citeseer | dropedge | tuned | 2 | 3 |
| dc3b7f11e373 | citeseer | dropedge | tuned | 10 | 3 |
| 53477f0cfda0 | citeseer | dropedge | tuned | 30 | 3 |
| 20383d35d6ca | citeseer | gat | tuned | 2 | 3 |
| 9c3608b5d8ed | citeseer | gat | tuned | 10 | 3 |
| e31333418fe1 | citeseer | gat | tuned | 30 | 3 |
| 3d67033d81c0 | citeseer | gcn | tuned | 2 | 3 |
| f9c09bdc50fe | citeseer | gcn | tuned | 10 | 3 |
| c5ded40ad41d | citeseer | gcn | tuned | 30 | 3 |
| 8473d15b9db6 | citeseer | gcnii | tuned | 2 | 3 |
| 27c0e4b62e99 | photo | gat | tuned | 2 | 3 |
| fddf18a2ac9c | photo | gat | tuned | 10 | 3 |
| da213549ef16 | photo | gcn | tuned | 2 | 3 |
| dc632f8b117b | photo | gcn | tuned | 10 | 3 |
| 33819c6edc0d | photo | gcn | tuned | 30 | 3 |
| b2f850e02e8c | photo | gcnii | tuned | 2 | 3 |
| ef6ca20308d1 | photo | gcnii | tuned | 30 | 3 |
| 536151ba1a8f | photo | nhdp | tuned | 10 | 3 |
| 3d98f5a6db04 | photo | nhdp | tuned | 30 | 3 |
| 57ac489991b0 | photo | pairnorm | tuned | 2 | 3 |
| e4db884fe2f6 | photo | pairnorm | tuned | 10 | 3 |
| 1ce07d96be65 | photo | pairnorm | tuned | 30 | 3 |
| 2463a04a8d27 | photo | sgc | tuned | 2 | 3 |
| 94dbdc13351b | photo | sgc | tuned | 10 | 3 |
| 97c535ddbe5e | photo | sgc | tuned | 30 | 3 |
| f296bcca3d6d | pubmed | appnp | tuned | 2 | 3 |
| 4115046a7bd4 | pubmed | appnp | tuned | 10 | 3 |
| 7139efb2baf8 | citeseer | pairnorm | tuned | 30 | 4 |
| e78cba582f73 | citeseer | sgc | tuned | 2 | 4 |
| 9dac7d4e454b | citeseer | sgc | tuned | 30 | 4 |
| 1048f84a00b5 | cora | appnp | tuned | 2 | 4 |
| c5fa2c0e5d88 | cora | appnp | tuned | 10 | 4 |
| 2e609b64b338 | cora | appnp | tuned | 30 | 4 |
| 5a86220d4c29 | cora | arma | tuned | 10 | 4 |
| b86a4e1d852f | cora | dropedge | tuned | 2 | 4 |
| 6bd00d6b09f6 | cora | dropedge | tuned | 10 | 4 |
| 8fdd4ae979d4 | cora | dropedge | tuned | 30 | 4 |
| 93673a5f60f2 | cora | gat | tuned | 2 | 4 |
| 62a813954c9e | cora | gat | tuned | 10 | 4 |
| 53ecdbb20440 | cora | gat | tuned | 30 | 4 |
| d2f8da2a4817 | cora | gcn | tuned | 2 | 4 |
| 20116e66fb2d | cora | gcn | tuned | 10 | 4 |
| a835fff36a2e | cora | gcn | tuned | 30 | 4 |
| abf2c7925988 | cora | gcnii | tuned | 2 | 4 |
| 16ee1cea7079 | pubmed | gat | tuned | 30 | 4 |
| 06263cffa537 | pubmed | gcn | tuned | 2 | 4 |
| 1f4aa41ea748 | pubmed | gcn | tuned | 30 | 4 |
| 1757165af8a2 | pubmed | gcnii | tuned | 2 | 4 |
| 219202b18d58 | pubmed | gcnii | tuned | 10 | 4 |
| 7829a17ab4bb | pubmed | gcnii | tuned | 30 | 4 |
| 9bac7bb1eb38 | pubmed | nhdp | tuned | 2 | 4 |
| 4e49b7cab309 | pubmed | nhdp | tuned | 30 | 4 |
| 75a704b149c1 | pubmed | pairnorm | tuned | 2 | 4 |
| d2387039a8cf | pubmed | pairnorm | tuned | 10 | 4 |
| e7596a0339ad | pubmed | pairnorm | tuned | 30 | 4 |
| 0386e9013eb9 | pubmed | sgc | tuned | 2 | 4 |
| cd5ba1da1a40 | pubmed | sgc | tuned | 10 | 4 |
| b93aeb186b2c | pubmed | sgc | tuned | 30 | 4 |
| b6047ee1f88d | citeseer | appnp | tuned | 2 | 5 |
| 0d97be73e810 | citeseer | appnp | tuned | 10 | 5 |
| 62400f5e595c | citeseer | appnp | tuned | 30 | 5 |
| 6a54a0d006bf | cora | pairnorm | tuned | 30 | 5 |
| 75a3e40aa4f1 | cora | sgc | tuned | 2 | 5 |
| 896de7623f04 | cora | sgc | tuned | 30 | 5 |
| 1acedcf4f1cc | photo | appnp | tuned | 2 | 5 |
| 351dc4153c5f | photo | appnp | tuned | 10 | 5 |
| 1dbba5605114 | photo | appnp | tuned | 30 | 5 |
| 16258250c0fb | photo | arma | tuned | 10 | 5 |
| 56275f47f395 | photo | dropedge | tuned | 2 | 5 |
| f0f25fb73689 | photo | dropedge | tuned | 10 | 5 |
| 004cd77764e5 | photo | dropedge | tuned | 30 | 5 |
| 34d04506aac5 | photo | gat | tuned | 2 | 5 |
| 150da5d6631c | photo | gat | tuned | 10 | 5 |
| 7e6bd7b375f3 | photo | gat | tuned | 30 | 5 |
| faa64175057f | photo | gcn | tuned | 2 | 5 |
| d804eda88ba0 | photo | gcn | tuned | 10 | 5 |
| 15a44edae7c9 | photo | gcn | tuned | 30 | 5 |
| 79602737f610 | photo | gcnii | tuned | 2 | 5 |
| 4f415e7b57eb | citeseer | gcn | tuned | 2 | 6 |
| 6f4eebd4e79b | citeseer | gcn | tuned | 10 | 6 |
| cd8da429e753 | citeseer | gcnii | tuned | 2 | 6 |
| c6ea836e89ff | citeseer | gcnii | tuned | 10 | 6 |
| 6ff6bfb8c7ab | citeseer | gcnii | tuned | 30 | 6 |
| 836af755d945 | citeseer | graphunet | tuned | 2 | 6 |
| 33a08fb21f7a | citeseer | nhdp | tuned | 2 | 6 |
| 75533c7bfaa5 | citeseer | nhdp | tuned | 30 | 6 |
| 96ea49cdaa8b | citeseer | pairnorm | tuned | 2 | 6 |
| 6f919d8de443 | citeseer | pairnorm | tuned | 10 | 6 |
| bd0b02b0eb2e | citeseer | pairnorm | tuned | 30 | 6 |
| 3a1d900ae709 | citeseer | sgc | tuned | 2 | 6 |
| fd76d4351366 | citeseer | sgc | tuned | 10 | 6 |
| 0f56075adc73 | citeseer | sgc | tuned | 30 | 6 |
| cb62da761009 | cora | appnp | tuned | 2 | 6 |
| 178717ac3d81 | cora | appnp | tuned | 10 | 6 |
| b0c0e334e3bd | cora | appnp | tuned | 30 | 6 |
| 4b4b5a255a02 | photo | sgc | tuned | 10 | 6 |
| a8e7ac7b7e05 | photo | sgc | tuned | 30 | 6 |
| 779677365df2 | pubmed | appnp | tuned | 10 | 6 |
| 5d0da4a833ef | pubmed | appnp | tuned | 30 | 6 |
| 267ef08814af | pubmed | arma | tuned | 2 | 6 |
| 29bc64ddc9e9 | pubmed | arma | tuned | 10 | 6 |
| 1eaea4d0bfb5 | pubmed | dropedge | tuned | 2 | 6 |
| 17155d170079 | pubmed | dropedge | tuned | 30 | 6 |
| 5eb1c81d9930 | pubmed | gat | tuned | 2 | 6 |
| 27f753790616 | pubmed | gat | tuned | 10 | 6 |
| 39c4e14a5e97 | pubmed | gat | tuned | 30 | 6 |
| 8ad3e7bbaf89 | pubmed | gcn | tuned | 2 | 6 |
| 4742bf67edfe | pubmed | gcn | tuned | 10 | 6 |
| 090d7993b8ed | pubmed | gcn | tuned | 30 | 6 |
| 5fd55d60be9d | pubmed | gcnii | tuned | 2 | 6 |
| 38fd258961a8 | pubmed | gcnii | tuned | 10 | 6 |
| ba47900eddf0 | pubmed | gcnii | tuned | 30 | 6 |
| 8af54bdabcf8 | cora | gcn | tuned | 2 | 7 |
| a096e1334059 | cora | gcn | tuned | 10 | 7 |
| 707c7f19dbc9 | cora | gcnii | tuned | 2 | 7 |
| a61823c3f0e0 | cora | gcnii | tuned | 10 | 7 |
| e0b7a8122a3d | cora | gcnii | tuned | 30 | 7 |
| b9a6ac600af5 | cora | graphunet | tuned | 2 | 7 |
| 094add625cab | cora | nhdp | tuned | 2 | 7 |
| 94aa21dd859e | cora | nhdp | tuned | 30 | 7 |
| 619b8c05c81a | cora | pairnorm | tuned | 2 | 7 |
| dbf7d9b090a8 | cora | pairnorm | tuned | 10 | 7 |
| 2f72f5ecfc83 | cora | pairnorm | tuned | 30 | 7 |
| 4e7271c3f271 | cora | sgc | tuned | 2 | 7 |
| 9375ac3d4003 | cora | sgc | tuned | 10 | 7 |
| 51109b9adac8 | cora | sgc | tuned | 30 | 7 |
| 92d7d6d4c033 | photo | appnp | tuned | 2 | 7 |
| 53e52d5b4ac5 | photo | appnp | tuned | 10 | 7 |
| 9f5d9d413d24 | photo | appnp | tuned | 30 | 7 |
| bd09f978219f | pubmed | sgc | tuned | 30 | 7 |
| a23c851c6634 | citeseer | appnp | tuned | 2 | 8 |
| c77ee63b3fb1 | citeseer | appnp | tuned | 30 | 8 |
| 7134322ebd2d | citeseer | arma | tuned | 2 | 8 |
| ece4b0545821 | citeseer | arma | tuned | 10 | 8 |
| 487a09bca3a2 | citeseer | arma | tuned | 30 | 8 |
| 8dd8fee3e541 | citeseer | dropedge | tuned | 10 | 8 |
| 1ac7334baca1 | citeseer | gat | tuned | 2 | 8 |
| 02d25daa53a4 | citeseer | gat | tuned | 10 | 8 |
| 3c7def741494 | citeseer | gat | tuned | 30 | 8 |
| ae6badc7a375 | citeseer | gcn | tuned | 2 | 8 |
| 888ce106f211 | citeseer | gcn | tuned | 10 | 8 |
| 13784dbabbfb | citeseer | gcn | tuned | 30 | 8 |
| 68c8eb5fdbeb | citeseer | gcnii | tuned | 2 | 8 |
| 263057a618d2 | citeseer | gcnii | tuned | 10 | 8 |
| 2195895a1027 | citeseer | gcnii | tuned | 30 | 8 |
| 61cfe31bcff6 | citeseer | graphunet | tuned | 2 | 8 |
| f2ee15fd10f2 | photo | gcn | tuned | 2 | 8 |
| 4372b623b6c7 | photo | gcn | tuned | 10 | 8 |
| eac55b6ac164 | photo | gcnii | tuned | 2 | 8 |
| 852c72763511 | photo | gcnii | tuned | 10 | 8 |
| 422309b0044b | photo | gcnii | tuned | 30 | 8 |
| 9bd557e75971 | photo | nhdp | tuned | 2 | 8 |
| a5fce3b7d566 | photo | nhdp | tuned | 30 | 8 |
| 9b1f1e3949b2 | photo | pairnorm | tuned | 10 | 8 |
| c32f8ecdb644 | photo | pairnorm | tuned | 30 | 8 |
| d883b720b940 | photo | sgc | tuned | 2 | 8 |
| 4bb4ca7fc6c3 | photo | sgc | tuned | 10 | 8 |
| 82426df2a43d | photo | sgc | tuned | 30 | 8 |
| c1c3a66183bc | pubmed | appnp | tuned | 2 | 8 |
| 6c15a3f58d09 | pubmed | appnp | tuned | 10 | 8 |
| 18f5c46c4229 | pubmed | appnp | tuned | 30 | 8 |
| 5d9d20d1fc22 | pubmed | arma | tuned | 2 | 8 |
| f86bbc4bd7a7 | pubmed | arma | tuned | 10 | 8 |
| 9c1dbae4c177 | citeseer | sgc | tuned | 30 | 9 |
| f1dbca05bffe | cora | appnp | tuned | 2 | 9 |
| 51fc8a715eb6 | cora | appnp | tuned | 30 | 9 |
| e3c2cff6e10d | cora | arma | tuned | 2 | 9 |
| e204370fbd11 | cora | arma | tuned | 10 | 9 |
| f7f4335fc882 | cora | arma | tuned | 30 | 9 |
| b928bf5c6dc2 | cora | dropedge | tuned | 10 | 9 |
| c3e16ec1aec4 | cora | gat | tuned | 2 | 9 |
| 7653473e70df | cora | gat | tuned | 10 | 9 |
| 83abe599e91e | cora | gat | tuned | 30 | 9 |
| 2514117b907e | cora | gcn | tuned | 2 | 9 |
| f3726e63a4bc | cora | gcn | tuned | 10 | 9 |
| 7fe74ee6a84e | cora | gcn | tuned | 30 | 9 |
| 10fa21fb3be6 | cora | gcnii | tuned | 2 | 9 |
| 2025d1946ac8 | cora | gcnii | tuned | 10 | 9 |
| 4e06a4d19836 | cora | gcnii | tuned | 30 | 9 |
| e47880e1a722 | cora | graphunet | tuned | 2 | 9 |
| 88a89b93ad1a | pubmed | gcn | tuned | 30 | 9 |
| 31ec91fa5ca7 | pubmed | gcnii | tuned | 2 | 9 |
| f4c00187a7c3 | pubmed | gcnii | tuned | 30 | 9 |
| eec17f845a8a | pubmed | graphunet | tuned | 2 | 9 |
| 06f01eb5bfd7 | pubmed | nhdp | tuned | 2 | 9 |
| 13af4d4e750e | pubmed | nhdp | tuned | 10 | 9 |
| 682fa5101a9f | pubmed | pairnorm | tuned | 2 | 9 |
| 4b92be487cc1 | pubmed | pairnorm | tuned | 30 | 9 |
| c6b30fb09e9a | pubmed | sgc | tuned | 2 | 9 |
| c6626b58ecb6 | pubmed | sgc | tuned | 10 | 9 |
| 1d413e9648c6 | pubmed | sgc | tuned | 30 | 9 |
