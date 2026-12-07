# tuned_final

Sweep `configs/tuned_final.toml`: 1130 runs expected, 349 completed, 3 failed (3 time), 778 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Failed runs are counted per cell by reason: *time*: training provably needed more than the time limit (or the run exceeded the wall-clock limit).

Code commit(s) of the runs: 18dd5a61846d48cb40f508d6a0102e6504c02b23

## test (accuracy in %)

**citeseer** -- test

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 78.61 ± 3.34 (n=4) | 78.11 ± 5.41 (n=3) | 78.11 ± 5.41 (n=3) |
| arma | 76.77 ± 4.05 (n=4) | 70.83 ± 5.09 (n=3) | 43.22 ± 25.66 (n=4) |
| dropedge | 76.73 ± 4.75 (n=4) | 70.73 ± 5.11 (n=3) | 69.35 ± 3.64 (n=4) |
| gat | 75.75 ± 7.45 (n=3) | 72.52 ± 3.37 (n=4) | 65.66 ± 10.69 (n=3) |
| gcn | 74.25 ± 24.88 (n=2) | 71.08 ± 3.20 (n=3) | 64.61 ± 40.19 (n=2) |
| gcnii | 72.67 ± 0.96 (n=2) | 76.10 ± 4.00 (n=3) | 77.56 ± 0.00 (n=2) |
| graphunet | 74.20 ± 4.87 (n=3) | 73.08 ± 4.10 (n=4) |  |
| nhdp | 68.57 ± 7.71 (n=3) | 72.78 ± 3.21 (n=4) | 71.18 ± 5.26 (n=3) |
| pairnorm | 74.51 ± 2.61 (n=4) | 72.39 ± 0.57 (n=3) | 65.74 ± 2.87 (n=2) |
| sgc | 76.00 ± 5.52 (n=3) | 73.64 ± 11.48 (n=2) | 72.36 ± 4.78 (n=2) |

**cora** -- test

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 88.21 ± 0.70 (n=3) | 87.72 ± 2.36 (n=3) | 87.72 ± 2.07 (n=3) |
| arma | 88.29 ± 1.97 (n=4) | 85.31 ± 8.05 (n=3) | 62.92 ± 2.86 (n=4) |
| dropedge | 88.24 ± 1.64 (n=4) | 86.30 ± 7.97 (n=3) | 77.96 ± 4.20 (n=4) |
| gat | 88.09 ± 3.72 (n=3) | 86.57 ± 2.85 (n=4) | 83.52 ± 1.66 (n=3) |
| gcn | 87.50 ± 20.00 (n=2) | 85.00 ± 5.12 (n=3) | 80.56 ± 44.71 (n=2) |
| gcnii | 87.50 ± 10.59 (n=2) | 88.52 ± 2.80 (n=3) | 89.07 ± 7.06 (n=2) |
| graphunet | 87.16 ± 3.91 (n=3) | 87.13 ± 2.91 (n=4) |  |
| nhdp | 83.95 ± 1.33 (n=3) | 83.89 ± 0.99 (n=4) | 79.20 ± 25.37 (n=3) |
| pairnorm | 87.92 ± 1.96 (n=4) | 86.17 ± 1.33 (n=3) | 83.98 ± 8.24 (n=2) |
| sgc | 88.70 ± 1.59 (n=3) | 85.74 ± 0.00 (n=2) | 80.37 ± 9.41 (n=2) |

**photo** -- test

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 94.86 ± 1.35 (n=3) | 94.79 ± 1.78 (n=3) | 94.94 ± 1.31 (n=3) |
| arma | 95.27 ± 0.45 (n=4) | 94.44 ± 2.60 (n=3) | 83.58 ± 3.45 (n=4) |
| dropedge | 93.98 ± 0.81 (n=4) | 89.25 ± 2.63 (n=3) | 64.75 ± 24.24 (n=4) |
| gat | 93.94 ± 1.72 (n=3) | 90.40 ± 0.85 (n=4) | 44.60 ± 18.95 (n=3) |
| gcn | 94.11 ± 0.83 (n=2) | 86.33 ± 6.33 (n=4) | 69.52 ± 7.57 (n=3) |
| gcnii | 94.66 ± 1.78 (n=3) | 95.21 ± 1.08 (n=4) | 94.86 ± 0.89 (n=3) |
| nhdp | 84.73 ± 13.80 (n=4) | 81.67 ± 13.10 (n=4) | 25.38 ± 0.00 (n=3) |
| pairnorm | 94.06 ± 0.73 (n=4) | 92.61 ± 1.44 (n=3) | 90.96 ± 0.72 (n=4) |
| sgc | 86.31 ± 1.60 (n=3) | 69.52 (n=1; failed: 1 time) | 25.21 ± 2.08 (n=2; failed: 1 time) |

**pubmed** -- test

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 90.12 ± 1.13 (n=2) | 90.01 ± 4.19 (n=2) | 89.96 ± 1.00 (n=3) |
| arma | 89.73 ± 7.73 (n=2) | 89.55 ± 0.55 (n=3) | 78.61 ± 26.87 (n=4) |
| dropedge | 89.31 ± 1.79 (n=3) | 85.44 ± 0.84 (n=4) | 82.10 ± 1.38 (n=3) |
| gat | 87.97 ± 0.71 (n=4) | 84.90 ± 0.80 (n=3) | 83.24 ± 6.44 (n=2) |
| gcn | 89.01 ± 1.33 (n=3) | 83.90 ± 2.90 (n=2) | 69.25 ± 28.84 (n=2) |
| gcnii | 90.13 ± 1.47 (n=3) | 90.35 ± 0.72 (n=3) | 90.25 ± 0.94 (n=3) |
| graphunet | 88.45 ± 1.18 (n=4) |  |  |
| nhdp | 87.86 ± 1.70 (n=3) | 87.52 ± 0.55 (n=4) | 87.71 ± 0.73 (n=4) |
| pairnorm | 88.02 ± 1.04 (n=3) | 86.32 ± 1.08 (n=4) | 84.34 ± 0.13 (n=3) |
| sgc | 85.58 ± 0.73 (n=4) | 81.78 ± 1.49 (n=3) | 79.89 (n=1; failed: 1 time) |

**Paired comparison with nhdp** -- test

Row minus nhdp, in points, over the seeds both completed: mean difference [95% t-interval], Cohen's d_z, seeds above / equal / below. Then the p-values: paired t-test, Holm-adjusted over the 61 comparisons of this table, and the raw two-sided Wilcoxon signed-rank test. With 4 pairs the smallest possible Wilcoxon p-value is 0.12.

*citeseer*

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | +5.87, 1/0/0 ‡ | +4.97, 1/0/0 ‡ | no pairs |
| arma | +3.77, 1/0/0 ‡ | -2.33 [-5.20, +0.54], d -7.31, 0/0/2 ‡ | -37.50, 0/0/1 ‡ |
| dropedge | +3.01, 1/0/0 ‡ | -1.81 [-5.63, +2.02], d -4.24, 0/0/2 ‡ | -3.77, 0/0/1 ‡ |
| gat | +2.56, 1/0/0 ‡ | -1.28 [-6.06, +3.50], d -2.40, 0/0/2 ‡ | -12.50, 0/0/1 ‡ |
| gcn | +2.56, 1/0/0 ‡ | -1.96 [-17.27, +13.35], d -1.15, 0/0/2 ‡ | -11.75, 0/0/1 ‡ |
| gcnii | +3.01, 1/0/0 ‡ | +2.91 [+1.22, +4.60], d +4.29, 3/0/0 ‡ | +5.27 [-6.21, +16.75], d +4.12, 2/0/0 ‡ |
| graphunet | +2.86 [-0.97, +6.69], d +6.72, 2/0/0 ‡ | +0.30 [-0.82, +1.43], d +0.43, 3/0/1 |  |
| pairnorm | +5.12 [-2.39, +12.63], d +1.69, 3/0/0 ‡ | -1.10 [-5.68, +3.47], d -0.60, 1/0/2 ‡ | -4.44 [-22.62, +13.74], d -2.20, 0/0/2 ‡ |
| sgc | +7.15 [-9.11, +23.42], d +3.95, 2/0/0 ‡ | +0.45 [-9.12, +10.02], d +0.42, 1/0/1 ‡ | +2.18 [-8.34, +12.71], d +1.86, 2/0/0 ‡ |

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | - / - ‡ | - / - ‡ | no pairs |
| arma | - / - ‡ | 1 / 0.5 ‡ | - / - ‡ |
| dropedge | - / - ‡ | 1 / 0.5 ‡ | - / - ‡ |
| gat | - / - ‡ | 1 / 0.5 ‡ | - / - ‡ |
| gcn | - / - ‡ | 1 / 0.5 ‡ | - / - ‡ |
| gcnii | - / - ‡ | 0.936 / 0.25 ‡ | 1 / 0.5 ‡ |
| graphunet | 1 / 0.5 ‡ | 1 / 0.75 |  |
| pairnorm | 1 / 0.25 ‡ | 1 / 0.5 ‡ | 1 / 0.5 ‡ |
| sgc | 1 / 0.5 ‡ | 1 / 1 ‡ | 1 / 0.5 ‡ |

*cora*

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | +3.70, 1/0/0 ‡ | +2.41, 1/0/0 ‡ | no pairs |
| arma | +2.22, 1/0/0 ‡ | +1.02 [-40.16, +42.20], d +0.22, 1/0/1 ‡ | -23.52, 0/0/1 ‡ |
| dropedge | +2.59, 1/0/0 ‡ | +1.11 [-34.18, +36.41], d +0.28, 1/0/1 ‡ | -10.19, 0/0/1 ‡ |
| gat | +2.22, 1/0/0 ‡ | +1.76 [-22.95, +26.47], d +0.64, 1/0/1 ‡ | -1.11, 0/0/1 ‡ |
| gcn | +1.67, 1/0/0 ‡ | +0.56 [-25.33, +26.44], d +0.19, 1/0/1 ‡ | -1.11, 0/0/1 ‡ |
| gcnii | +2.41, 1/0/0 ‡ | +4.32 [+1.36, +7.28], d +3.63, 3/0/0 ‡ | +12.78 [-93.11, +118.66], d +1.08, 2/0/0 ‡ |
| graphunet | +2.31 [-12.98, +17.61], d +1.36, 2/0/0 ‡ | +3.24 [+0.29, +6.19], d +1.75, 4/0/0 |  |
| pairnorm | +3.64 [-0.38, +7.66], d +2.25, 3/0/0 ‡ | +2.41 [+1.95, +2.87], d +13.00, 3/0/0 ‡ | +7.78 [-112.23, +127.78], d +0.58, 1/0/1 ‡ |
| sgc | +4.72 [+3.55, +5.90], d +36.06, 2/0/0 ‡ | +2.22 [-4.84, +9.28], d +2.83, 2/0/0 ‡ | +4.17 [-98.19, +106.52], d +0.37, 1/0/1 ‡ |

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | - / - ‡ | - / - ‡ | no pairs |
| arma | - / - ‡ | 1 / 1 ‡ | - / - ‡ |
| dropedge | - / - ‡ | 1 / 1 ‡ | - / - ‡ |
| gat | - / - ‡ | 1 / 1 ‡ | - / - ‡ |
| gcn | - / - ‡ | 1 / 1 ‡ | - / - ‡ |
| gcnii | - / - ‡ | 1 / 0.25 ‡ | 1 / 0.5 ‡ |
| graphunet | 1 / 0.5 ‡ | 1 / 0.125 |  |
| pairnorm | 1 / 0.25 ‡ | 0.118 / 0.25 ‡ | 1 / 1 ‡ |
| sgc | 0.674 / 0.5 ‡ | 1 / 0.5 ‡ | 1 / 1 ‡ |

*photo*

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | +6.93, 1/0/0 ‡ | +21.26, 1/0/0 ‡ | +69.65, 1/0/0 ‡ |
| arma | +6.83 [+6.42, +7.25], d +147.79, 2/0/0 ‡ | +11.90 [-99.45, +123.26], d +0.96, 2/0/0 ‡ | +58.40, 1/0/0 ‡ |
| dropedge | +5.69 [+3.20, +8.18], d +20.51, 2/0/0 ‡ | +7.72 [-105.30, +120.74], d +0.61, 1/0/1 ‡ | +16.55, 1/0/0 ‡ |
| gat | +5.30 [+2.80, +7.79], d +19.09, 2/0/0 ‡ | +8.60 [-101.51, +118.71], d +0.70, 1/0/1 ‡ | +25.64, 1/0/0 ‡ |
| gcn | +5.79 [+3.71, +7.87], d +25.03, 2/0/0 ‡ | +6.17 [-28.27, +40.61], d +0.45, 2/0/1 ‡ | +45.85 [+35.87, +55.82], d +41.31, 2/0/0 ‡ |
| gcnii | +5.62 [+0.74, +10.51], d +2.86, 3/0/0 ‡ | +13.54 [+0.54, +26.54], d +1.66, 4/0/0 | +69.36 [+65.62, +73.10], d +166.64, 2/0/0 ‡ |
| pairnorm | +9.34 [-5.06, +23.73], d +1.03, 4/0/0 | +8.31 [-9.64, +26.26], d +1.15, 3/0/0 ‡ | +65.51 [+64.20, +66.82], d +123.92, 3/0/0 ‡ |
| sgc | +2.70 [-22.00, +27.41], d +0.27, 1/0/2 ‡ | -6.02, 0/0/1 ‡ | -0.16 [-2.24, +1.91], d -0.71, 0/1/1 ‡ |

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | - / - ‡ | - / - ‡ | - / - ‡ |
| arma | 0.177 / 0.5 ‡ | 1 / 0.5 ‡ | - / - ‡ |
| dropedge | 1 / 0.5 ‡ | 1 / 1 ‡ | - / - ‡ |
| gat | 1 / 0.5 ‡ | 1 / 1 ‡ | - / - ‡ |
| gcn | 0.936 / 0.5 ‡ | 1 / 0.5 ‡ | 0.599 / 0.5 ‡ |
| gcnii | 1 / 0.25 ‡ | 1 / 0.125 | 0.159 / 0.5 ‡ |
| pairnorm | 1 / 0.125 | 1 / 0.25 ‡ | 0.00132 / 0.25 ‡ |
| sgc | 1 / 1 ‡ | - / - ‡ | 1 / 1 ‡ |

*pubmed*

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | no pairs | no pairs | +2.13, 1/0/0 ‡ |
| arma | no pairs | +1.39, 1/0/0 ‡ | -17.04 [-242.29, +208.21], d -0.68, 1/0/1 ‡ |
| dropedge | +3.04, 1/0/0 ‡ | -2.27 [-14.35, +9.81], d -1.69, 0/0/2 ‡ | -5.53 [-18.10, +7.04], d -3.95, 0/0/2 ‡ |
| gat | +1.27, 1/0/0 ‡ | -2.56 [-7.07, +1.95], d -5.10, 0/0/2 ‡ | -4.45 [-16.54, +7.63], d -3.31, 0/0/2 ‡ |
| gcn | +2.54, 1/0/0 ‡ | -3.75 [-5.69, -1.82], d -17.44, 0/0/2 ‡ | -18.44 [-41.64, +4.76], d -7.14, 0/0/2 ‡ |
| gcnii | +2.71 [-6.63, +12.06], d +2.61, 2/0/0 ‡ | +2.80 [+1.08, +4.52], d +4.04, 3/0/0 ‡ | +2.43 [+0.28, +4.59], d +2.81, 3/0/0 ‡ |
| graphunet | +0.93 [-1.49, +3.35], d +0.95, 3/0/0 ‡ |  |  |
| pairnorm | -0.16 [-3.23, +2.90], d -0.48, 1/0/1 ‡ | -1.20 [-2.74, +0.34], d -1.24, 0/0/4 | -3.23 [-4.40, -2.06], d -6.85, 0/0/3 ‡ |
| sgc | -2.24 [-5.30, +0.82], d -1.82, 0/0/3 ‡ | -5.57 [-7.26, -3.88], d -8.21, 0/0/3 ‡ | -8.19, 0/0/1 ‡ |

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | no pairs | no pairs | - / - ‡ |
| arma | no pairs | - / - ‡ | 1 / 1 ‡ |
| dropedge | - / - ‡ | 1 / 0.5 ‡ | 1 / 0.5 ‡ |
| gat | - / - ‡ | 1 / 0.5 ‡ | 1 / 0.5 ‡ |
| gcn | - / - ‡ | 1 / 0.5 ‡ | 1 / 0.5 ‡ |
| gcnii | 1 / 0.5 ‡ | 1 / 0.25 ‡ | 1 / 0.25 ‡ |
| graphunet | 1 / 0.25 ‡ |  |  |
| pairnorm | 1 / 1 ‡ | 1 / 0.125 | 0.393 / 0.25 ‡ |
| sgc | 1 / 0.25 ‡ | 0.28 / 0.25 ‡ | - / - ‡ |

‡ Seeds left out of the pair because one of the two runs failed or is missing. *Shift*: the mean over the paired seeds minus the mean over all completed seeds, for the row and for nhdp; a large shift means the comparison rests on unrepresentative seeds.

| group | row | column | pairs | seeds only the row has | seeds only the reference has | failed (row; reference) | shift of the row | shift of the reference |
|---|---|---|---|---|---|---|---|---|
| citeseer | appnp | 2 | 1 | 3 | 2 | -; - | -3.01 | +1.15 |
| citeseer | appnp | 10 | 1 | 2 | 3 | -; - | -2.51 | -2.15 |
| citeseer | appnp | 30 | 0 | 3 | 3 | -; - | +0.00 | +0.00 |
| citeseer | arma | 2 | 1 | 3 | 2 | -; - | -3.28 | +1.15 |
| citeseer | arma | 10 | 2 | 1 | 2 | -; - | -0.80 | -0.41 |
| citeseer | arma | 30 | 1 | 3 | 2 | -; - | -7.53 | +2.01 |
| citeseer | dropedge | 2 | 1 | 3 | 2 | -; - | -3.99 | +1.15 |
| citeseer | dropedge | 10 | 2 | 1 | 2 | -; - | -0.18 | -0.41 |
| citeseer | dropedge | 30 | 1 | 3 | 2 | -; - | +0.08 | +2.01 |
| citeseer | gat | 2 | 1 | 2 | 2 | -; - | -3.46 | +1.15 |
| citeseer | gat | 10 | 2 | 2 | 2 | -; - | -1.43 | -0.41 |
| citeseer | gat | 30 | 1 | 2 | 2 | -; - | -4.97 | +2.01 |
| citeseer | gcn | 2 | 1 | 1 | 2 | -; - | -1.96 | +1.15 |
| citeseer | gcn | 10 | 2 | 1 | 2 | -; - | -0.68 | -0.41 |
| citeseer | gcn | 30 | 1 | 1 | 2 | -; - | -3.16 | +2.01 |
| citeseer | gcnii | 2 | 1 | 1 | 2 | -; - | +0.08 | +1.15 |
| citeseer | gcnii | 10 | 3 | 0 | 1 | -; - | +0.00 | +0.41 |
| citeseer | gcnii | 30 | 2 | 0 | 1 | -; - | +0.00 | +1.10 |
| citeseer | graphunet | 2 | 2 | 1 | 1 | -; - | -1.00 | +1.76 |
| citeseer | pairnorm | 2 | 3 | 1 | 0 | -; - | -0.82 | +0.00 |
| citeseer | pairnorm | 10 | 3 | 0 | 1 | -; - | +0.00 | +0.72 |
| citeseer | pairnorm | 30 | 2 | 0 | 1 | -; - | +0.00 | -1.00 |
| citeseer | sgc | 2 | 2 | 1 | 1 | -; - | -0.85 | -0.58 |
| citeseer | sgc | 10 | 2 | 0 | 2 | -; - | +0.00 | +0.41 |
| citeseer | sgc | 30 | 2 | 0 | 1 | -; - | +0.00 | -1.00 |
| cora | appnp | 2 | 1 | 2 | 2 | -; - | -0.25 | +0.31 |
| cora | appnp | 10 | 1 | 2 | 3 | -; - | -1.05 | +0.37 |
| cora | appnp | 30 | 0 | 3 | 3 | -; - | +0.00 | +0.00 |
| cora | arma | 2 | 1 | 3 | 2 | -; - | -1.81 | +0.31 |
| cora | arma | 10 | 2 | 1 | 2 | -; - | -0.03 | +0.37 |
| cora | arma | 30 | 1 | 3 | 2 | -; - | -1.25 | +5.99 |
| cora | dropedge | 2 | 1 | 3 | 2 | -; - | -1.39 | +0.31 |
| cora | dropedge | 10 | 2 | 1 | 2 | -; - | -0.93 | +0.37 |
| cora | dropedge | 30 | 1 | 3 | 2 | -; - | -2.96 | +5.99 |
| cora | gat | 2 | 1 | 2 | 2 | -; - | -1.60 | +0.31 |
| cora | gat | 10 | 2 | 2 | 2 | -; - | -0.56 | +0.37 |
| cora | gat | 30 | 1 | 2 | 2 | -; - | +0.56 | +5.99 |
| cora | gcn | 2 | 1 | 1 | 2 | -; - | -1.57 | +0.31 |
| cora | gcn | 10 | 2 | 1 | 2 | -; - | -0.19 | +0.37 |
| cora | gcn | 30 | 1 | 1 | 2 | -; - | +3.52 | +5.99 |
| cora | gcnii | 2 | 1 | 1 | 2 | -; - | -0.83 | +0.31 |
| cora | gcnii | 10 | 3 | 0 | 1 | -; - | +0.00 | +0.31 |
| cora | gcnii | 30 | 2 | 0 | 1 | -; - | +0.00 | -2.90 |
| cora | graphunet | 2 | 2 | 1 | 1 | -; - | -0.59 | +0.31 |
| cora | pairnorm | 2 | 3 | 1 | 0 | -; - | -0.32 | +0.00 |
| cora | pairnorm | 10 | 3 | 0 | 1 | -; - | +0.00 | -0.12 |
| cora | pairnorm | 30 | 2 | 0 | 1 | -; - | +0.00 | -2.99 |
| cora | sgc | 2 | 2 | 1 | 1 | -; - | -0.19 | -0.15 |
| cora | sgc | 10 | 2 | 0 | 2 | -; - | +0.00 | -0.37 |
| cora | sgc | 30 | 2 | 0 | 1 | -; - | +0.00 | -2.99 |
| photo | appnp | 2 | 1 | 2 | 3 | -; - | +0.17 | +3.37 |
| photo | appnp | 10 | 1 | 2 | 3 | -; - | +0.24 | -7.90 |
| photo | appnp | 30 | 1 | 2 | 2 | -; - | +0.09 | +0.00 |
| photo | arma | 2 | 2 | 2 | 2 | -; - | -0.11 | +3.60 |
| photo | arma | 10 | 2 | 1 | 2 | -; - | -0.52 | +0.34 |
| photo | arma | 30 | 1 | 3 | 2 | -; - | +0.20 | +0.00 |
| photo | dropedge | 2 | 2 | 2 | 2 | -; - | +0.03 | +3.60 |
| photo | dropedge | 10 | 2 | 1 | 2 | -; - | +0.48 | +0.34 |
| photo | dropedge | 30 | 1 | 3 | 2 | -; - | -22.83 | +0.00 |
| photo | gat | 2 | 2 | 1 | 2 | -; - | -0.32 | +3.60 |
| photo | gat | 10 | 2 | 2 | 2 | -; - | +0.21 | +0.34 |
| photo | gat | 30 | 1 | 2 | 2 | -; - | +6.41 | +0.00 |
| photo | gcn | 2 | 2 | 0 | 2 | -; - | +0.00 | +3.60 |
| photo | gcn | 10 | 3 | 1 | 1 | -; - | -0.31 | -1.81 |
| photo | gcn | 30 | 2 | 1 | 1 | -; - | +1.70 | +0.00 |
| photo | gcnii | 2 | 3 | 0 | 1 | -; - | +0.00 | +4.31 |
| photo | gcnii | 30 | 2 | 1 | 1 | -; - | -0.12 | +0.00 |
| photo | pairnorm | 10 | 3 | 0 | 1 | -; - | +0.00 | +2.63 |
| photo | pairnorm | 30 | 3 | 1 | 0 | -; - | -0.07 | +0.00 |
| photo | sgc | 2 | 3 | 0 | 1 | -; - | +0.00 | -1.12 |
| photo | sgc | 10 | 1 | 0 | 3 | 1 time; - | +0.00 | -6.13 |
| photo | sgc | 30 | 2 | 0 | 1 | 1 time; - | +0.00 | +0.00 |
| pubmed | appnp | 2 | 0 | 2 | 3 | -; - | +0.00 | +0.00 |
| pubmed | appnp | 10 | 0 | 2 | 4 | -; - | +0.00 | +0.00 |
| pubmed | appnp | 30 | 1 | 2 | 3 | -; - | +0.30 | +0.42 |
| pubmed | arma | 2 | 0 | 2 | 3 | -; - | +0.00 | +0.00 |
| pubmed | arma | 10 | 1 | 2 | 3 | -; - | -0.13 | +0.51 |
| pubmed | arma | 30 | 2 | 2 | 2 | -; - | -7.97 | -0.03 |
| pubmed | dropedge | 2 | 1 | 2 | 2 | -; - | +0.83 | -0.77 |
| pubmed | dropedge | 10 | 2 | 2 | 2 | -; - | -0.06 | +0.13 |
| pubmed | dropedge | 30 | 2 | 1 | 2 | -; - | +0.05 | -0.03 |
| pubmed | gat | 2 | 1 | 3 | 2 | -; - | +0.39 | -0.77 |
| pubmed | gat | 10 | 2 | 1 | 2 | -; - | +0.19 | +0.13 |
| pubmed | gat | 30 | 2 | 0 | 2 | -; - | +0.00 | -0.03 |
| pubmed | gcn | 2 | 1 | 2 | 2 | -; - | +0.62 | -0.77 |
| pubmed | gcn | 10 | 2 | 0 | 2 | -; - | +0.00 | +0.13 |
| pubmed | gcn | 30 | 2 | 0 | 2 | -; - | +0.00 | -0.03 |
| pubmed | gcnii | 2 | 2 | 1 | 1 | -; - | +0.34 | -0.11 |
| pubmed | gcnii | 10 | 3 | 0 | 1 | -; - | +0.00 | +0.03 |
| pubmed | gcnii | 30 | 3 | 0 | 1 | -; - | +0.00 | +0.11 |
| pubmed | graphunet | 2 | 3 | 1 | 0 | -; - | +0.34 | +0.00 |
| pubmed | pairnorm | 2 | 2 | 1 | 1 | -; - | +0.06 | +0.38 |
| pubmed | pairnorm | 30 | 3 | 0 | 1 | -; - | +0.00 | -0.14 |
| pubmed | sgc | 2 | 3 | 1 | 0 | -; - | +0.04 | +0.00 |
| pubmed | sgc | 10 | 3 | 0 | 1 | -; - | +0.00 | -0.17 |
| pubmed | sgc | 30 | 1 | 0 | 3 | 1 time; - | +0.00 | +0.37 |

## val

**citeseer** -- val

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 78.72 ± 2.51 (n=4) | 78.88 ± 4.75 (n=3) | 78.88 ± 4.75 (n=3) |
| arma | 77.48 ± 1.77 (n=4) | 71.97 ± 4.60 (n=3) | 43.73 ± 28.17 (n=4) |
| dropedge | 77.93 ± 2.16 (n=4) | 73.17 ± 6.26 (n=3) | 71.10 ± 2.21 (n=4) |
| gat | 78.08 ± 1.94 (n=3) | 74.25 ± 1.30 (n=4) | 68.32 ± 14.17 (n=3) |
| gcn | 78.08 ± 3.82 (n=2) | 74.57 ± 1.08 (n=3) | 66.97 ± 47.70 (n=2) |
| gcnii | 77.48 ± 3.82 (n=2) | 78.33 ± 2.43 (n=3) | 78.75 ± 6.68 (n=2) |
| graphunet | 77.03 ± 1.97 (n=3) | 76.43 ± 1.09 (n=4) |  |
| nhdp | 71.52 ± 7.00 (n=3) | 73.91 ± 1.36 (n=4) | 71.37 ± 4.09 (n=3) |
| pairnorm | 76.58 ± 1.88 (n=4) | 72.62 ± 6.73 (n=3) | 67.19 ± 12.40 (n=2) |
| sgc | 77.03 ± 1.94 (n=3) | 74.17 ± 11.45 (n=2) | 72.15 ± 14.31 (n=2) |

**cora** -- val

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 89.11 ± 1.37 (n=3) | 89.54 ± 1.32 (n=3) | 89.73 ± 1.32 (n=3) |
| arma | 89.07 ± 1.00 (n=4) | 86.84 ± 4.26 (n=3) | 63.38 ± 2.51 (n=4) |
| dropedge | 89.35 ± 0.65 (n=4) | 88.44 ± 1.61 (n=3) | 79.61 ± 4.51 (n=4) |
| gat | 89.54 ± 1.91 (n=3) | 88.19 ± 2.08 (n=4) | 85.98 ± 3.01 (n=3) |
| gcn | 89.02 ± 5.86 (n=2) | 87.15 ± 4.13 (n=3) | 81.55 ± 0.00 (n=2) |
| gcnii | 88.10 ± 12.89 (n=2) | 88.87 ± 3.12 (n=3) | 88.75 ± 23.44 (n=2) |
| graphunet | 88.38 ± 4.42 (n=3) | 88.65 ± 2.81 (n=4) |  |
| nhdp | 83.76 ± 4.37 (n=3) | 84.41 ± 0.78 (n=4) | 81.24 ± 29.99 (n=3) |
| pairnorm | 88.61 ± 2.14 (n=4) | 86.72 ± 1.37 (n=3) | 85.98 ± 11.72 (n=2) |
| sgc | 88.13 ± 5.43 (n=3) | 85.70 ± 29.30 (n=2) | 78.87 ± 22.27 (n=2) |

**photo** -- val

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 95.36 ± 0.56 (n=3) | 95.49 ± 0.56 (n=3) | 95.56 ± 0.43 (n=3) |
| arma | 95.72 ± 0.42 (n=4) | 94.90 ± 1.30 (n=3) | 84.22 ± 4.06 (n=4) |
| dropedge | 94.66 ± 0.55 (n=4) | 89.87 ± 1.72 (n=3) | 65.64 ± 24.42 (n=4) |
| gat | 94.25 ± 0.71 (n=3) | 91.34 ± 1.58 (n=4) | 45.08 ± 19.92 (n=3) |
| gcn | 94.61 ± 2.08 (n=2) | 86.83 ± 6.77 (n=4) | 70.87 ± 7.10 (n=3) |
| gcnii | 95.21 ± 1.40 (n=3) | 95.36 ± 1.09 (n=4) | 95.29 ± 1.29 (n=3) |
| nhdp | 85.08 ± 12.90 (n=4) | 82.19 ± 14.11 (n=4) | 25.36 ± 0.00 (n=3) |
| pairnorm | 94.69 ± 0.76 (n=4) | 93.94 ± 2.32 (n=3) | 91.81 ± 0.59 (n=4) |
| sgc | 86.69 ± 0.66 (n=3) | 69.54 (n=1; failed: 1 time) | 25.49 ± 1.66 (n=2; failed: 1 time) |

**pubmed** -- val

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 89.92 ± 4.03 (n=2) | 89.71 ± 4.19 (n=2) | 89.95 ± 1.45 (n=3) |
| arma | 89.50 ± 1.93 (n=2) | 89.51 ± 1.58 (n=3) | 78.85 ± 26.14 (n=4) |
| dropedge | 89.62 ± 0.24 (n=3) | 84.94 ± 1.03 (n=4) | 81.68 ± 1.97 (n=3) |
| gat | 88.06 ± 1.04 (n=4) | 84.51 ± 2.65 (n=3) | 83.16 ± 1.93 (n=2) |
| gcn | 89.02 ± 1.97 (n=3) | 84.51 ± 4.19 (n=2) | 69.75 ± 19.01 (n=2) |
| gcnii | 90.75 ± 0.29 (n=3) | 90.86 ± 0.87 (n=3) | 90.87 ± 0.23 (n=3) |
| graphunet | 88.91 ± 0.60 (n=4) |  |  |
| nhdp | 88.56 ± 0.95 (n=3) | 87.86 ± 0.90 (n=4) | 88.25 ± 0.59 (n=4) |
| pairnorm | 88.36 ± 0.66 (n=3) | 86.87 ± 0.36 (n=4) | 84.20 ± 0.25 (n=3) |
| sgc | 85.30 ± 0.74 (n=4) | 81.67 ± 1.57 (n=3) | 79.13 (n=1; failed: 1 time) |

## timings.epoch_s_mean (seconds per training epoch (one thread))

**citeseer** -- timings.epoch_s_mean

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 0.35 ± 0.10 (n=4) | 0.31 ± 0.24 (n=3) | 0.29 ± 0.01 (n=3) |
| arma | 0.51 ± 0.07 (n=4) | 0.48 ± 0.33 (n=3) | 0.80 ± 0.09 (n=4) |
| dropedge | 0.35 ± 0.09 (n=4) | 0.47 ± 0.20 (n=3) | 0.43 ± 0.07 (n=4) |
| gat | 0.31 ± 0.16 (n=3) | 0.28 ± 0.07 (n=4) | 0.63 ± 0.48 (n=3) |
| gcn | 0.30 ± 0.78 (n=2) | 0.51 ± 0.23 (n=3) | 0.38 ± 1.41 (n=2) |
| gcnii | 0.19 ± 0.09 (n=2) | 0.56 ± 0.10 (n=3) | 0.86 ± 2.17 (n=2) |
| graphunet | 0.23 ± 0.03 (n=3) | 0.42 ± 0.10 (n=4) |  |
| nhdp | 0.26 ± 0.14 (n=3) | 0.70 ± 0.13 (n=4) | 0.85 ± 0.55 (n=3) |
| pairnorm | 0.25 ± 0.07 (n=4) | 0.40 ± 0.14 (n=3) | 0.56 ± 0.02 (n=2) |
| sgc | 0.54 ± 0.24 (n=3) | 2.65 ± 5.23 (n=2) | 7.79 ± 15.08 (n=2) |

**cora** -- timings.epoch_s_mean

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 0.06 ± 0.03 (n=3) | 0.05 ± 0.05 (n=3) | 0.07 ± 0.00 (n=3) |
| arma | 0.25 ± 0.03 (n=4) | 0.27 ± 0.23 (n=3) | 0.30 ± 0.03 (n=4) |
| dropedge | 0.07 ± 0.02 (n=4) | 0.10 ± 0.03 (n=3) | 0.23 ± 0.04 (n=4) |
| gat | 0.12 ± 0.06 (n=3) | 0.16 ± 0.04 (n=4) | 0.38 ± 0.31 (n=3) |
| gcn | 0.08 ± 0.22 (n=2) | 0.14 ± 0.05 (n=3) | 0.20 ± 0.79 (n=2) |
| gcnii | 0.11 ± 0.07 (n=2) | 0.26 ± 0.06 (n=3) | 0.25 ± 0.70 (n=2) |
| graphunet | 0.09 ± 0.02 (n=3) | 0.30 ± 0.17 (n=4) |  |
| nhdp | 0.10 ± 0.06 (n=3) | 0.17 ± 0.03 (n=4) | 1.03 ± 0.66 (n=3) |
| pairnorm | 0.11 ± 0.02 (n=4) | 0.11 ± 0.03 (n=3) | 0.33 ± 0.08 (n=2) |
| sgc | 0.21 ± 0.10 (n=3) | 0.96 ± 1.13 (n=2) | 3.16 ± 7.95 (n=2) |

**photo** -- timings.epoch_s_mean

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 0.22 ± 0.10 (n=3) | 0.32 ± 0.36 (n=3) | 0.63 ± 0.01 (n=3) |
| arma | 0.93 ± 0.19 (n=4) | 2.81 ± 2.21 (n=3) | 2.66 ± 0.71 (n=4) |
| dropedge | 0.31 ± 0.07 (n=4) | 1.41 ± 0.53 (n=3) | 4.12 ± 1.26 (n=4) |
| gat | 0.47 ± 0.28 (n=3) | 2.22 ± 0.87 (n=4) | 2.08 ± 1.46 (n=3) |
| gcn | 0.57 ± 1.35 (n=2) | 3.56 ± 0.59 (n=4) | 4.51 ± 2.81 (n=3) |
| gcnii | 0.79 ± 0.03 (n=3) | 3.78 ± 0.74 (n=4) | 9.91 ± 4.65 (n=3) |
| nhdp | 0.68 ± 0.08 (n=4) | 0.99 ± 0.49 (n=4) | 8.16 ± 2.15 (n=3) |
| pairnorm | 0.62 ± 0.10 (n=4) | 3.76 ± 2.80 (n=3) | 4.90 ± 1.64 (n=4) |
| sgc | 2.14 ± 1.03 (n=3) | 7.65 (n=1; failed: 1 time) | 25.30 ± 38.99 (n=2; failed: 1 time) |

**pubmed** -- timings.epoch_s_mean

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 0.35 ± 1.04 (n=2) | 0.31 ± 0.06 (n=2) | 0.49 ± 0.16 (n=3) |
| arma | 0.44 ± 1.28 (n=2) | 1.24 ± 0.24 (n=3) | 1.77 ± 0.77 (n=4) |
| dropedge | 0.20 ± 0.12 (n=3) | 0.47 ± 0.08 (n=4) | 1.61 ± 0.84 (n=3) |
| gat | 0.38 ± 0.08 (n=4) | 0.64 ± 0.18 (n=3) | 2.91 ± 2.01 (n=2) |
| gcn | 0.32 ± 0.15 (n=3) | 2.25 ± 5.47 (n=2) | 1.51 ± 3.50 (n=2) |
| gcnii | 0.91 ± 0.33 (n=3) | 1.02 ± 0.64 (n=3) | 4.65 ± 0.65 (n=3) |
| graphunet | 0.48 ± 0.17 (n=4) |  |  |
| nhdp | 1.02 ± 0.60 (n=3) | 2.69 ± 0.48 (n=4) | 2.07 ± 0.91 (n=4) |
| pairnorm | 0.26 ± 0.12 (n=3) | 2.93 ± 0.60 (n=4) | 2.90 ± 2.12 (n=3) |
| sgc | 0.64 ± 0.16 (n=4) | 3.22 ± 1.20 (n=3) | 7.47 (n=1; failed: 1 time) |

## peak_rss_mb (peak resident memory of the run's process in MB)

**citeseer** -- peak_rss_mb

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 754.46 ± 1.03 (n=4) | 758.81 ± 1.58 (n=3) | 758.64 ± 1.89 (n=3) |
| arma | 801.67 ± 2.09 (n=4) | 821.32 ± 3.74 (n=3) | 1033.57 ± 5.32 (n=4) |
| dropedge | 767.83 ± 1.88 (n=4) | 805.61 ± 41.55 (n=3) | 841.25 ± 36.08 (n=4) |
| gat | 749.86 ± 2.51 (n=3) | 803.82 ± 0.58 (n=4) | 943.26 ± 3.96 (n=3) |
| gcn | 742.78 ± 11.44 (n=2) | 798.12 ± 43.26 (n=3) | 859.43 ± 7.54 (n=2) |
| gcnii | 747.05 ± 2.90 (n=2) | 819.51 ± 16.12 (n=3) | 1025.74 ± 110.86 (n=2) |
| graphunet | 1069.02 ± 243.45 (n=3) | 1846.85 ± 565.66 (n=4) |  |
| nhdp | 801.59 ± 5.34 (n=3) | 1074.96 ± 11.77 (n=4) | 1208.99 ± 19.14 (n=3) |
| pairnorm | 743.44 ± 2.39 (n=4) | 805.05 ± 5.39 (n=3) | 955.00 ± 29.80 (n=2) |
| sgc | 1085.31 ± 2.00 (n=3) | 1084.90 ± 10.75 (n=2) | 1085.39 ± 12.11 (n=2) |

**cora** -- peak_rss_mb

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 630.73 ± 3.61 (n=3) | 629.69 ± 4.48 (n=3) | 634.51 ± 2.40 (n=3) |
| arma | 675.19 ± 17.24 (n=4) | 722.32 ± 36.31 (n=3) | 766.65 ± 8.77 (n=4) |
| dropedge | 632.05 ± 1.86 (n=4) | 650.95 ± 14.71 (n=3) | 701.57 ± 4.34 (n=4) |
| gat | 641.62 ± 5.70 (n=3) | 721.22 ± 15.33 (n=4) | 960.90 ± 9.00 (n=3) |
| gcn | 632.10 ± 15.76 (n=2) | 654.70 ± 9.53 (n=3) | 705.00 ± 28.32 (n=2) |
| gcnii | 654.29 ± 21.96 (n=2) | 688.81 ± 4.34 (n=3) | 728.18 ± 55.89 (n=2) |
| graphunet | 1132.84 ± 202.99 (n=3) | 4561.06 ± 1817.26 (n=4) |  |
| nhdp | 659.30 ± 11.94 (n=3) | 704.70 ± 6.64 (n=4) | 1383.18 ± 38.03 (n=3) |
| pairnorm | 635.04 ± 2.20 (n=4) | 648.02 ± 17.65 (n=3) | 774.59 ± 11.19 (n=2) |
| sgc | 749.81 ± 4.95 (n=3) | 776.98 ± 10.30 (n=2) | 763.57 ± 23.75 (n=2) |

**photo** -- peak_rss_mb

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 758.05 ± 9.95 (n=3) | 767.18 ± 18.38 (n=3) | 824.95 ± 18.88 (n=3) |
| arma | 937.69 ± 34.07 (n=4) | 1027.27 ± 13.19 (n=3) | 1225.27 ± 91.13 (n=4) |
| dropedge | 782.94 ± 2.88 (n=4) | 863.30 ± 4.03 (n=3) | 1096.48 ± 10.47 (n=4) |
| gat | 967.81 ± 12.81 (n=3) | 1621.31 ± 2.61 (n=4) | 3113.52 ± 60.51 (n=3) |
| gcn | 920.60 ± 27.03 (n=2) | 1060.14 ± 6.96 (n=4) | 1157.64 ± 6.31 (n=3) |
| gcnii | 943.96 ± 8.68 (n=3) | 1150.02 ± 8.03 (n=4) | 1663.35 ± 29.95 (n=3) |
| nhdp | 1117.65 ± 6.55 (n=4) | 1469.33 ± 28.65 (n=4) | 3395.91 ± 28.19 (n=3) |
| pairnorm | 931.77 ± 8.89 (n=4) | 1196.29 ± 28.04 (n=3) | 1382.33 ± 8.79 (n=4) |
| sgc | 2055.58 ± 2.23 (n=3) | 2076.66 (n=1; failed: 1 time) | 2073.78 ± 36.63 (n=2; failed: 1 time) |

**pubmed** -- peak_rss_mb

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 988.49 ± 3.82 (n=2) | 1004.97 ± 62.66 (n=2) | 1015.05 ± 47.75 (n=3) |
| arma | 991.98 ± 8.56 (n=2) | 1367.04 ± 101.91 (n=3) | 1638.51 ± 50.87 (n=4) |
| dropedge | 994.81 ± 6.99 (n=3) | 1048.28 ± 14.10 (n=4) | 1458.45 ± 25.30 (n=3) |
| gat | 1015.77 ± 8.40 (n=4) | 1314.17 ± 78.33 (n=3) | 3330.98 ± 1101.42 (n=2) |
| gcn | 1002.35 ± 4.99 (n=3) | 1198.31 ± 6.15 (n=2) | 1250.72 ± 257.82 (n=2) |
| gcnii | 1036.32 ± 5.20 (n=3) | 1207.04 ± 43.71 (n=3) | 2634.05 ± 54.44 (n=3) |
| graphunet | 9627.13 ± 2217.21 (n=4) |  |  |
| nhdp | 1244.92 ± 130.88 (n=3) | 2588.75 ± 26.67 (n=4) | 2394.32 ± 53.75 (n=4) |
| pairnorm | 995.37 ± 8.48 (n=3) | 1487.79 ± 63.48 (n=4) | 1977.47 ± 24.08 (n=3) |
| sgc | 1120.53 ± 4.51 (n=4) | 1117.77 ± 0.43 (n=3) | 1122.42 (n=1; failed: 1 time) |

## Failed runs

| key | dataset | model | tag | depth | seed | reason | detail |
|---|---|---|---|---|---|---|---|
| c0473f06f4f0 | photo | sgc | tuned | 10 | 5 | time | stopped after 293 epochs (119.0 min): early stopping needs at least 100 more epochs at >= 18.8 s each, i.e. at least 150 min of training, more than the 150-minu... |
| 86585c82d440 | photo | sgc | tuned | 30 | 7 | time | stopped after 65 epochs (66.3 min): early stopping needs at least 100 more epochs at >= 50.8 s each, i.e. at least 151 min of training, more than the 150-minute... |
| e95df209741f | pubmed | sgc | tuned | 30 | 6 | time | stopped after 329 epochs (122.6 min): early stopping needs at least 100 more epochs at >= 17.3 s each, i.e. at least 152 min of training, more than the 150-minu... |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 61fe132f4351 | citeseer | gcnii | tuned | 30 | 0 |
| d9f950c9bbb2 | citeseer | nhdp | tuned | 30 | 0 |
| a830f6955d4c | citeseer | pairnorm | tuned | 10 | 0 |
| af21138b0089 | citeseer | pairnorm | tuned | 30 | 0 |
| 4adeb4c46a8f | citeseer | sgc | tuned | 2 | 0 |
| c9c2bbc8051e | citeseer | sgc | tuned | 10 | 0 |
| dc1ab647052e | citeseer | sgc | tuned | 30 | 0 |
| 82a82fecb67e | cora | appnp | tuned | 2 | 0 |
| ae2914926b2c | cora | appnp | tuned | 10 | 0 |
| 1469be4014c6 | cora | appnp | tuned | 30 | 0 |
| 74a3225503b7 | cora | arma | tuned | 2 | 0 |
| cb7cd5bd05c3 | cora | arma | tuned | 10 | 0 |
| cf7b28568c6c | cora | arma | tuned | 30 | 0 |
| f538131d5f75 | cora | dropedge | tuned | 2 | 0 |
| 51569407af2c | cora | dropedge | tuned | 10 | 0 |
| e712d4f9ed31 | cora | dropedge | tuned | 30 | 0 |
| 313d420a9296 | cora | gat | tuned | 2 | 0 |
| 63a7622fa145 | cora | gat | tuned | 10 | 0 |
| e595c4858dd4 | cora | gat | tuned | 30 | 0 |
| 2e3b631d1b28 | cora | gcn | tuned | 2 | 0 |
| 5c0a3b0d5f00 | cora | gcn | tuned | 10 | 0 |
| c4affb29f4c5 | cora | gcn | tuned | 30 | 0 |
| e203ef58ff09 | cora | gcnii | tuned | 2 | 0 |
| 0ec4354bf2a2 | cora | gcnii | tuned | 10 | 0 |
| 35da99549be3 | cora | gcnii | tuned | 30 | 0 |
| 50f89efe2d9a | cora | graphunet | tuned | 2 | 0 |
| f5a5c48c1825 | cora | graphunet | tuned | 10 | 0 |
| 53f249830ce6 | cora | nhdp | tuned | 2 | 0 |
| b3a8a3092e53 | cora | nhdp | tuned | 10 | 0 |
| 269ee1314f81 | cora | nhdp | tuned | 30 | 0 |
| 884eccf06ace | cora | pairnorm | tuned | 2 | 0 |
| 20e31ef47e46 | cora | pairnorm | tuned | 10 | 0 |
| f13f59fa55c9 | cora | pairnorm | tuned | 30 | 0 |
| 6bebbb29df54 | cora | sgc | tuned | 2 | 0 |
| 40959a52d414 | cora | sgc | tuned | 10 | 0 |
| f954cca3eac5 | cora | sgc | tuned | 30 | 0 |
| 0b1c6c71f90a | photo | appnp | tuned | 2 | 0 |
| efcde0dcdaf0 | photo | appnp | tuned | 10 | 0 |
| 37f580eb04a9 | photo | appnp | tuned | 30 | 0 |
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
| 384e867496f0 | pubmed | arma | tuned | 2 | 0 |
| 76f998854957 | pubmed | dropedge | tuned | 30 | 0 |
| 81beacdced9c | pubmed | gat | tuned | 10 | 0 |
| e11a5962ec18 | pubmed | gat | tuned | 30 | 0 |
| f8c89b2a0c72 | pubmed | gcn | tuned | 2 | 0 |
| 58047507c21a | pubmed | gcn | tuned | 10 | 0 |
| 79b3c5a826f0 | pubmed | gcn | tuned | 30 | 0 |
| bd0bf20e6f53 | pubmed | gcnii | tuned | 2 | 0 |
| 5b732059eab4 | pubmed | gcnii | tuned | 10 | 0 |
| ab4056ae8638 | pubmed | gcnii | tuned | 30 | 0 |
| 89c1c5bd7917 | pubmed | graphunet | tuned | 2 | 0 |
| 656e4945cb20 | pubmed | nhdp | tuned | 2 | 0 |
| a7fc96334761 | pubmed | nhdp | tuned | 10 | 0 |
| 94dbfb11e1a3 | pubmed | nhdp | tuned | 30 | 0 |
| 122a64069d57 | pubmed | pairnorm | tuned | 2 | 0 |
| c0bb4ae87bfb | pubmed | pairnorm | tuned | 10 | 0 |
| 463f9827a56e | pubmed | pairnorm | tuned | 30 | 0 |
| bd97931f51a9 | pubmed | sgc | tuned | 2 | 0 |
| 3f017ecf1937 | pubmed | sgc | tuned | 10 | 0 |
| 8f80c373e859 | pubmed | sgc | tuned | 30 | 0 |
| f83f40aba240 | citeseer | appnp | tuned | 2 | 1 |
| 3bbc95f65797 | citeseer | appnp | tuned | 10 | 1 |
| 20848d64bef9 | citeseer | appnp | tuned | 30 | 1 |
| d9fdc7bbe67a | citeseer | arma | tuned | 2 | 1 |
| fd01db256184 | citeseer | arma | tuned | 10 | 1 |
| 0e5207f05b48 | citeseer | arma | tuned | 30 | 1 |
| da0ba13ac69b | citeseer | dropedge | tuned | 2 | 1 |
| d463209f77f6 | citeseer | dropedge | tuned | 10 | 1 |
| 59311dbc55ce | citeseer | dropedge | tuned | 30 | 1 |
| 4303a90fdfcf | citeseer | gat | tuned | 2 | 1 |
| 01f27f944064 | citeseer | gat | tuned | 10 | 1 |
| a25643fb7370 | citeseer | gat | tuned | 30 | 1 |
| daf4d831ccdd | citeseer | gcn | tuned | 2 | 1 |
| 00b08c37e5a8 | citeseer | gcn | tuned | 10 | 1 |
| f9451fed3db5 | citeseer | gcn | tuned | 30 | 1 |
| 79c005375410 | citeseer | gcnii | tuned | 2 | 1 |
| 9aa54ea88b9b | citeseer | gcnii | tuned | 10 | 1 |
| 556e8bf9e90a | citeseer | gcnii | tuned | 30 | 1 |
| 15aaba1aae07 | citeseer | graphunet | tuned | 2 | 1 |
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
| a3761ab7eb35 | cora | gcnii | tuned | 30 | 1 |
| 8d7746e34843 | cora | nhdp | tuned | 30 | 1 |
| 03ffd7448419 | cora | pairnorm | tuned | 10 | 1 |
| 18fcad746eec | cora | pairnorm | tuned | 30 | 1 |
| 25d450da0c8f | cora | sgc | tuned | 2 | 1 |
| 028ad9c93b79 | cora | sgc | tuned | 10 | 1 |
| 55e75f5bf153 | cora | sgc | tuned | 30 | 1 |
| 21eb55629767 | photo | appnp | tuned | 2 | 1 |
| 45f6218e6288 | photo | appnp | tuned | 10 | 1 |
| 17a1ae0c5049 | photo | appnp | tuned | 30 | 1 |
| fb96c8a60e2b | photo | arma | tuned | 2 | 1 |
| 108cd092b4be | photo | arma | tuned | 10 | 1 |
| 7bb0394ac211 | photo | arma | tuned | 30 | 1 |
| f41e3ca28020 | photo | dropedge | tuned | 2 | 1 |
| 46c59849da7e | photo | dropedge | tuned | 10 | 1 |
| ff9421651d36 | photo | dropedge | tuned | 30 | 1 |
| 6ed4b52cbeae | photo | gat | tuned | 2 | 1 |
| 21c8b1413f9f | photo | gat | tuned | 10 | 1 |
| b6154f0ee6ca | photo | gat | tuned | 30 | 1 |
| 9352ec81eda4 | photo | gcn | tuned | 2 | 1 |
| 695c4aa13f15 | photo | gcn | tuned | 10 | 1 |
| d6b360fc3a80 | photo | gcn | tuned | 30 | 1 |
| 37531d537c67 | photo | gcnii | tuned | 2 | 1 |
| 875f54c26225 | photo | gcnii | tuned | 10 | 1 |
| 26d25dbf3045 | photo | gcnii | tuned | 30 | 1 |
| 296e4fef8a16 | photo | nhdp | tuned | 2 | 1 |
| 309f9c0a2a92 | photo | nhdp | tuned | 10 | 1 |
| 57dba8cf7d7e | photo | nhdp | tuned | 30 | 1 |
| 3c6f8ad13354 | photo | pairnorm | tuned | 2 | 1 |
| df6ac36ac98a | photo | pairnorm | tuned | 10 | 1 |
| 458dd285d959 | photo | pairnorm | tuned | 30 | 1 |
| 909fde76a089 | photo | sgc | tuned | 2 | 1 |
| c20d70da4529 | photo | sgc | tuned | 10 | 1 |
| 984e0150f86a | photo | sgc | tuned | 30 | 1 |
| 68d7274ca896 | pubmed | appnp | tuned | 2 | 1 |
| ca842d1e29de | pubmed | appnp | tuned | 10 | 1 |
| 0d567187db06 | pubmed | appnp | tuned | 30 | 1 |
| 7b6e45f4065c | pubmed | arma | tuned | 2 | 1 |
| 0266aab3c0c8 | pubmed | arma | tuned | 10 | 1 |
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
| 584ae6c54c37 | citeseer | arma | tuned | 10 | 2 |
| e59ae99ec386 | citeseer | gat | tuned | 2 | 2 |
| ec2b557f539c | citeseer | gat | tuned | 30 | 2 |
| 6a82c7155781 | citeseer | gcn | tuned | 2 | 2 |
| 15445a563f68 | citeseer | gcn | tuned | 10 | 2 |
| d4a40b5fa4e2 | citeseer | gcn | tuned | 30 | 2 |
| 1ebc8f89252e | citeseer | gcnii | tuned | 2 | 2 |
| 493f6335e2b9 | citeseer | gcnii | tuned | 10 | 2 |
| 9cff218fd999 | citeseer | gcnii | tuned | 30 | 2 |
| 193e6f1c4cf1 | citeseer | graphunet | tuned | 2 | 2 |
| e8f2daafc2e6 | citeseer | graphunet | tuned | 10 | 2 |
| dd29925d058e | citeseer | nhdp | tuned | 2 | 2 |
| 1b67eaf68ca6 | citeseer | nhdp | tuned | 10 | 2 |
| 16813ccbfc82 | citeseer | nhdp | tuned | 30 | 2 |
| 6d15ec5c3c17 | citeseer | pairnorm | tuned | 2 | 2 |
| bf469aedbd85 | citeseer | pairnorm | tuned | 10 | 2 |
| 4cdf2c490ff7 | citeseer | pairnorm | tuned | 30 | 2 |
| dcab7a8cd637 | citeseer | sgc | tuned | 2 | 2 |
| b2914f6adc8b | citeseer | sgc | tuned | 10 | 2 |
| cabc4cafd5a5 | citeseer | sgc | tuned | 30 | 2 |
| 518f20c46c0b | cora | appnp | tuned | 2 | 2 |
| fd71558044ab | cora | appnp | tuned | 10 | 2 |
| 162180d5d3f3 | cora | appnp | tuned | 30 | 2 |
| 4435283596f1 | cora | arma | tuned | 2 | 2 |
| 882d829fc804 | cora | arma | tuned | 10 | 2 |
| 6a0fd851d9d3 | cora | arma | tuned | 30 | 2 |
| 360710593ed1 | cora | dropedge | tuned | 2 | 2 |
| 3a74f402972d | cora | dropedge | tuned | 10 | 2 |
| e5e335c9bb44 | cora | dropedge | tuned | 30 | 2 |
| ef09ff41b161 | cora | gat | tuned | 2 | 2 |
| d856ea7ca2b6 | cora | gat | tuned | 10 | 2 |
| bef7f2f79209 | cora | gat | tuned | 30 | 2 |
| 8ff571dc4a61 | cora | gcn | tuned | 2 | 2 |
| b06a4ebbdcf9 | cora | gcn | tuned | 10 | 2 |
| fd517f7253ac | cora | gcn | tuned | 30 | 2 |
| e60279cecea0 | cora | gcnii | tuned | 2 | 2 |
| 6aadec58ead6 | cora | gcnii | tuned | 10 | 2 |
| 5328d9a31bb9 | cora | gcnii | tuned | 30 | 2 |
| b29637ea99e5 | cora | graphunet | tuned | 2 | 2 |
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
| 934d9035aa1c | photo | gcnii | tuned | 30 | 2 |
| 4faf18d45ad4 | photo | pairnorm | tuned | 10 | 2 |
| ffdd78740007 | photo | sgc | tuned | 2 | 2 |
| 000a7c1a029b | photo | sgc | tuned | 10 | 2 |
| fef7cf7c1621 | photo | sgc | tuned | 30 | 2 |
| 382356c8dc56 | pubmed | appnp | tuned | 2 | 2 |
| cef46dcc6825 | pubmed | appnp | tuned | 10 | 2 |
| 67e4fa1a08ec | pubmed | appnp | tuned | 30 | 2 |
| d3516d7b7323 | pubmed | arma | tuned | 2 | 2 |
| 56b68f50f527 | pubmed | arma | tuned | 10 | 2 |
| 5a130dafe48f | pubmed | arma | tuned | 30 | 2 |
| b4305fad6c4f | pubmed | dropedge | tuned | 2 | 2 |
| fb5fa748d422 | pubmed | dropedge | tuned | 10 | 2 |
| 095715b0f951 | pubmed | dropedge | tuned | 30 | 2 |
| a136bffb9bff | pubmed | gat | tuned | 2 | 2 |
| 8705e638b092 | pubmed | gat | tuned | 10 | 2 |
| 33fe8bdb14bd | pubmed | gat | tuned | 30 | 2 |
| 9734fe6d03e2 | pubmed | gcn | tuned | 2 | 2 |
| 71cd39143663 | pubmed | gcn | tuned | 10 | 2 |
| d164eb362776 | pubmed | gcn | tuned | 30 | 2 |
| d91e0b183af1 | pubmed | gcnii | tuned | 2 | 2 |
| 90bf15d0295e | pubmed | gcnii | tuned | 10 | 2 |
| c7f5f54bba35 | pubmed | gcnii | tuned | 30 | 2 |
| a5595e900eae | pubmed | graphunet | tuned | 2 | 2 |
| 87f2167def27 | pubmed | nhdp | tuned | 2 | 2 |
| 0653160f08b1 | pubmed | nhdp | tuned | 10 | 2 |
| 37c3c7ec2ec6 | pubmed | nhdp | tuned | 30 | 2 |
| c0c857e91322 | pubmed | pairnorm | tuned | 2 | 2 |
| 325d7737a074 | pubmed | pairnorm | tuned | 10 | 2 |
| 4a707998bf56 | pubmed | pairnorm | tuned | 30 | 2 |
| 21a1f1a01053 | pubmed | sgc | tuned | 2 | 2 |
| 7e02283fcc1f | pubmed | sgc | tuned | 10 | 2 |
| 5d1fb7ec3ff3 | pubmed | sgc | tuned | 30 | 2 |
| afca03652ad2 | citeseer | appnp | tuned | 2 | 3 |
| 3b28b047f21e | citeseer | appnp | tuned | 10 | 3 |
| 7569f64e5eb6 | citeseer | appnp | tuned | 30 | 3 |
| f187d92ad91f | citeseer | arma | tuned | 2 | 3 |
| f00d17abe0c5 | citeseer | arma | tuned | 10 | 3 |
| 007aff120c80 | citeseer | arma | tuned | 30 | 3 |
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
| 46f729d20e76 | cora | arma | tuned | 10 | 3 |
| 725a762f4564 | cora | gat | tuned | 2 | 3 |
| 7250c4f87019 | cora | gat | tuned | 30 | 3 |
| 37dd767026ab | cora | gcn | tuned | 2 | 3 |
| f2f622b53758 | cora | gcn | tuned | 10 | 3 |
| 5a1a71dfdd99 | cora | gcn | tuned | 30 | 3 |
| 47b6552faf35 | cora | gcnii | tuned | 2 | 3 |
| 0ea7d780f28a | cora | gcnii | tuned | 10 | 3 |
| be23c758504b | cora | gcnii | tuned | 30 | 3 |
| ba69d173cae3 | cora | graphunet | tuned | 2 | 3 |
| 7a7c884a1854 | cora | graphunet | tuned | 10 | 3 |
| 74cca1e2df1e | cora | nhdp | tuned | 2 | 3 |
| 2d57e0964a2d | cora | nhdp | tuned | 10 | 3 |
| c445b2e6eed4 | cora | nhdp | tuned | 30 | 3 |
| 0571463a7ff3 | cora | pairnorm | tuned | 2 | 3 |
| c1b59d5f32cf | cora | pairnorm | tuned | 10 | 3 |
| e538efdfc666 | cora | pairnorm | tuned | 30 | 3 |
| b00f8f05bb40 | cora | sgc | tuned | 2 | 3 |
| 7cf8a0ef22c0 | cora | sgc | tuned | 10 | 3 |
| 03c50df7fde5 | cora | sgc | tuned | 30 | 3 |
| d42f532bb77f | photo | appnp | tuned | 2 | 3 |
| 76e5870dd555 | photo | appnp | tuned | 10 | 3 |
| 33f4939c760f | photo | appnp | tuned | 30 | 3 |
| 47c5146e765f | photo | arma | tuned | 2 | 3 |
| f0c29243e282 | photo | arma | tuned | 10 | 3 |
| 3d2b8c9b32f5 | photo | arma | tuned | 30 | 3 |
| 4e3d30f641db | photo | dropedge | tuned | 2 | 3 |
| de3f7376c6c6 | photo | dropedge | tuned | 10 | 3 |
| e2b42a707b88 | photo | dropedge | tuned | 30 | 3 |
| 27c0e4b62e99 | photo | gat | tuned | 2 | 3 |
| fddf18a2ac9c | photo | gat | tuned | 10 | 3 |
| a8d39a429167 | photo | gat | tuned | 30 | 3 |
| da213549ef16 | photo | gcn | tuned | 2 | 3 |
| dc632f8b117b | photo | gcn | tuned | 10 | 3 |
| 33819c6edc0d | photo | gcn | tuned | 30 | 3 |
| b2f850e02e8c | photo | gcnii | tuned | 2 | 3 |
| c52929d8c9a1 | photo | gcnii | tuned | 10 | 3 |
| ef6ca20308d1 | photo | gcnii | tuned | 30 | 3 |
| e243afd59b4a | photo | nhdp | tuned | 2 | 3 |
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
| 0170aeb52425 | pubmed | nhdp | tuned | 2 | 3 |
| 489735635d0e | pubmed | pairnorm | tuned | 30 | 3 |
| 69ef75099f5c | pubmed | sgc | tuned | 10 | 3 |
| 502bbf7b9087 | pubmed | sgc | tuned | 30 | 3 |
| 989cc638e1ce | citeseer | appnp | tuned | 2 | 4 |
| a4d7aa9122f8 | citeseer | appnp | tuned | 10 | 4 |
| 2075f129a17d | citeseer | appnp | tuned | 30 | 4 |
| 16bb22b3aa00 | citeseer | arma | tuned | 2 | 4 |
| 0f8e10d60e22 | citeseer | arma | tuned | 10 | 4 |
| 05a5e3b8cdb7 | citeseer | arma | tuned | 30 | 4 |
| b158416e3e21 | citeseer | dropedge | tuned | 2 | 4 |
| d1545bb08182 | citeseer | dropedge | tuned | 10 | 4 |
| 7ebd833b2c55 | citeseer | dropedge | tuned | 30 | 4 |
| 43e820ede551 | citeseer | gat | tuned | 2 | 4 |
| 5e0da8297c96 | citeseer | gat | tuned | 10 | 4 |
| a3ce89f51950 | citeseer | gat | tuned | 30 | 4 |
| 8bf8e271844c | citeseer | gcn | tuned | 2 | 4 |
| 67e1a13bf839 | citeseer | gcn | tuned | 10 | 4 |
| f9cebfaf9884 | citeseer | gcn | tuned | 30 | 4 |
| afca7c5e6e76 | citeseer | gcnii | tuned | 2 | 4 |
| 2742f3e2ee0e | citeseer | gcnii | tuned | 10 | 4 |
| 1b23c13cb89d | citeseer | gcnii | tuned | 30 | 4 |
| 89d4e11edba2 | citeseer | graphunet | tuned | 2 | 4 |
| f07e32bbfb4a | citeseer | graphunet | tuned | 10 | 4 |
| f5fd371257f4 | citeseer | nhdp | tuned | 2 | 4 |
| 5a166df12860 | citeseer | nhdp | tuned | 10 | 4 |
| 833418df3109 | citeseer | nhdp | tuned | 30 | 4 |
| 6b436ea9c36e | citeseer | pairnorm | tuned | 2 | 4 |
| be6e6e47d5d8 | citeseer | pairnorm | tuned | 10 | 4 |
| 7139efb2baf8 | citeseer | pairnorm | tuned | 30 | 4 |
| e78cba582f73 | citeseer | sgc | tuned | 2 | 4 |
| d2888d9e5981 | citeseer | sgc | tuned | 10 | 4 |
| 9dac7d4e454b | citeseer | sgc | tuned | 30 | 4 |
| 1048f84a00b5 | cora | appnp | tuned | 2 | 4 |
| c5fa2c0e5d88 | cora | appnp | tuned | 10 | 4 |
| 2e609b64b338 | cora | appnp | tuned | 30 | 4 |
| b5913c76a55a | cora | arma | tuned | 2 | 4 |
| 5a86220d4c29 | cora | arma | tuned | 10 | 4 |
| f5a5eaefff7d | cora | arma | tuned | 30 | 4 |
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
| 17c832fecd7b | photo | arma | tuned | 10 | 4 |
| 1ab5e8eb5bae | photo | gat | tuned | 2 | 4 |
| 00dfd682d322 | photo | gat | tuned | 30 | 4 |
| a34520b29b00 | photo | gcn | tuned | 2 | 4 |
| 2c3e3e1823af | photo | gcn | tuned | 10 | 4 |
| 9e7b02b53010 | photo | gcn | tuned | 30 | 4 |
| 29d2a0a7cda8 | photo | gcnii | tuned | 2 | 4 |
| 9da4fa372565 | photo | gcnii | tuned | 10 | 4 |
| 30f15a69b305 | photo | gcnii | tuned | 30 | 4 |
| 3c4857b8b017 | photo | nhdp | tuned | 2 | 4 |
| f76979360774 | photo | nhdp | tuned | 10 | 4 |
| 61fcf85ca801 | photo | nhdp | tuned | 30 | 4 |
| 21ffb68cedf0 | photo | pairnorm | tuned | 2 | 4 |
| f9aaef703780 | photo | pairnorm | tuned | 10 | 4 |
| a0418085ec45 | photo | pairnorm | tuned | 30 | 4 |
| db8586504138 | photo | sgc | tuned | 2 | 4 |
| 2ecd6d6fffc2 | photo | sgc | tuned | 10 | 4 |
| 9b5c65b8f802 | photo | sgc | tuned | 30 | 4 |
| 084ab768d070 | pubmed | appnp | tuned | 2 | 4 |
| c944960fbc04 | pubmed | appnp | tuned | 10 | 4 |
| 1841aaf6bacc | pubmed | appnp | tuned | 30 | 4 |
| d8d7b57f738f | pubmed | arma | tuned | 2 | 4 |
| aec9327e0163 | pubmed | arma | tuned | 10 | 4 |
| d4ac50aaccd6 | pubmed | arma | tuned | 30 | 4 |
| 601e0784f037 | pubmed | dropedge | tuned | 2 | 4 |
| 9020c8fd7027 | pubmed | dropedge | tuned | 10 | 4 |
| abb4bc4d9cae | pubmed | dropedge | tuned | 30 | 4 |
| c32f028cbe80 | pubmed | gat | tuned | 2 | 4 |
| 54b53d0d8b27 | pubmed | gat | tuned | 10 | 4 |
| 16ee1cea7079 | pubmed | gat | tuned | 30 | 4 |
| 06263cffa537 | pubmed | gcn | tuned | 2 | 4 |
| ad75b49e2c67 | pubmed | gcn | tuned | 10 | 4 |
| 1f4aa41ea748 | pubmed | gcn | tuned | 30 | 4 |
| 1757165af8a2 | pubmed | gcnii | tuned | 2 | 4 |
| 219202b18d58 | pubmed | gcnii | tuned | 10 | 4 |
| 7829a17ab4bb | pubmed | gcnii | tuned | 30 | 4 |
| 3968c8f65b36 | pubmed | graphunet | tuned | 2 | 4 |
| 9bac7bb1eb38 | pubmed | nhdp | tuned | 2 | 4 |
| 64a09ee0caee | pubmed | nhdp | tuned | 10 | 4 |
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
| 6563b5cf0db5 | citeseer | nhdp | tuned | 2 | 5 |
| 32c2794bf6cf | citeseer | pairnorm | tuned | 30 | 5 |
| 914fed81c89a | citeseer | sgc | tuned | 10 | 5 |
| 1e591b25caeb | citeseer | sgc | tuned | 30 | 5 |
| 96018be3504a | cora | appnp | tuned | 2 | 5 |
| f8720353dba7 | cora | appnp | tuned | 10 | 5 |
| be51ad2eb56f | cora | appnp | tuned | 30 | 5 |
| 803e6beacfab | cora | arma | tuned | 2 | 5 |
| 62e0d154dae3 | cora | arma | tuned | 10 | 5 |
| 8084a51e6f89 | cora | arma | tuned | 30 | 5 |
| 7385f7126ce2 | cora | dropedge | tuned | 2 | 5 |
| 6dab06363076 | cora | dropedge | tuned | 10 | 5 |
| eecc3e7086fc | cora | dropedge | tuned | 30 | 5 |
| cad1450898e4 | cora | gat | tuned | 2 | 5 |
| 0d3f13932d5c | cora | gat | tuned | 10 | 5 |
| 7b16db1a08d4 | cora | gat | tuned | 30 | 5 |
| 988820f4aeca | cora | gcn | tuned | 2 | 5 |
| 4318ad522aac | cora | gcn | tuned | 10 | 5 |
| 3677c3a2327d | cora | gcn | tuned | 30 | 5 |
| 50612b3a7a53 | cora | gcnii | tuned | 2 | 5 |
| db001b61bb3a | cora | gcnii | tuned | 10 | 5 |
| fa2b9ee1ef37 | cora | gcnii | tuned | 30 | 5 |
| c1108ef54faf | cora | graphunet | tuned | 2 | 5 |
| 1db20c946228 | cora | graphunet | tuned | 10 | 5 |
| de9c7e808fca | cora | nhdp | tuned | 2 | 5 |
| 8c70dfea9ae8 | cora | nhdp | tuned | 10 | 5 |
| 4872a81f73a2 | cora | nhdp | tuned | 30 | 5 |
| ed3a6982dfcc | cora | pairnorm | tuned | 2 | 5 |
| ff275428bc3e | cora | pairnorm | tuned | 10 | 5 |
| 6a54a0d006bf | cora | pairnorm | tuned | 30 | 5 |
| 75a3e40aa4f1 | cora | sgc | tuned | 2 | 5 |
| 6e5e69c79a3c | cora | sgc | tuned | 10 | 5 |
| 896de7623f04 | cora | sgc | tuned | 30 | 5 |
| 1acedcf4f1cc | photo | appnp | tuned | 2 | 5 |
| 351dc4153c5f | photo | appnp | tuned | 10 | 5 |
| 1dbba5605114 | photo | appnp | tuned | 30 | 5 |
| e5992c4e3fbf | photo | arma | tuned | 2 | 5 |
| 16258250c0fb | photo | arma | tuned | 10 | 5 |
| 105bf17bd240 | photo | arma | tuned | 30 | 5 |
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
| 4632d80e2f59 | pubmed | dropedge | tuned | 2 | 5 |
| e728e17ac913 | pubmed | gat | tuned | 30 | 5 |
| ff4c2ebd8865 | pubmed | gcn | tuned | 10 | 5 |
| bf4ac6cd1794 | pubmed | gcn | tuned | 30 | 5 |
| 0f58750d0c61 | pubmed | gcnii | tuned | 2 | 5 |
| aaa0152c5ad9 | pubmed | gcnii | tuned | 10 | 5 |
| 812c90f43694 | pubmed | gcnii | tuned | 30 | 5 |
| f0e1820747d8 | pubmed | graphunet | tuned | 2 | 5 |
| 1c050ea890b8 | pubmed | nhdp | tuned | 2 | 5 |
| 1834dae44280 | pubmed | nhdp | tuned | 10 | 5 |
| 359b44488263 | pubmed | nhdp | tuned | 30 | 5 |
| 73bfd2328304 | pubmed | pairnorm | tuned | 2 | 5 |
| aafd5d1f0aae | pubmed | pairnorm | tuned | 10 | 5 |
| 400884f017aa | pubmed | pairnorm | tuned | 30 | 5 |
| bdbb1e5249e9 | pubmed | sgc | tuned | 2 | 5 |
| 56d1ccf9a840 | pubmed | sgc | tuned | 10 | 5 |
| 4f5d0e98a64c | pubmed | sgc | tuned | 30 | 5 |
| 8149cb8f3b9b | citeseer | appnp | tuned | 2 | 6 |
| 1764d66bb07d | citeseer | appnp | tuned | 10 | 6 |
| 035a53c253b5 | citeseer | appnp | tuned | 30 | 6 |
| b0eb13831b8f | citeseer | arma | tuned | 2 | 6 |
| 8b416c6a143a | citeseer | arma | tuned | 10 | 6 |
| 1aff51fed221 | citeseer | arma | tuned | 30 | 6 |
| 2ac27f0f0dd9 | citeseer | dropedge | tuned | 2 | 6 |
| 8ec004893f2b | citeseer | dropedge | tuned | 10 | 6 |
| b1037304102b | citeseer | dropedge | tuned | 30 | 6 |
| 90742df8a367 | citeseer | gat | tuned | 2 | 6 |
| e0ce6833faf2 | citeseer | gat | tuned | 10 | 6 |
| 615723fa2088 | citeseer | gat | tuned | 30 | 6 |
| 4f415e7b57eb | citeseer | gcn | tuned | 2 | 6 |
| 6f4eebd4e79b | citeseer | gcn | tuned | 10 | 6 |
| 53b8c6629052 | citeseer | gcn | tuned | 30 | 6 |
| cd8da429e753 | citeseer | gcnii | tuned | 2 | 6 |
| c6ea836e89ff | citeseer | gcnii | tuned | 10 | 6 |
| 6ff6bfb8c7ab | citeseer | gcnii | tuned | 30 | 6 |
| 836af755d945 | citeseer | graphunet | tuned | 2 | 6 |
| 9d0a05905342 | citeseer | graphunet | tuned | 10 | 6 |
| 33a08fb21f7a | citeseer | nhdp | tuned | 2 | 6 |
| 2668a962623f | citeseer | nhdp | tuned | 10 | 6 |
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
| 9bb393673ec2 | cora | nhdp | tuned | 2 | 6 |
| 6db45167f298 | cora | pairnorm | tuned | 30 | 6 |
| 638281c216e3 | cora | sgc | tuned | 10 | 6 |
| 027da55379a2 | cora | sgc | tuned | 30 | 6 |
| 38f576d1631a | photo | appnp | tuned | 2 | 6 |
| 5dedc80ce92e | photo | appnp | tuned | 10 | 6 |
| a20f92133faa | photo | appnp | tuned | 30 | 6 |
| 1c8efec734df | photo | arma | tuned | 2 | 6 |
| a06825adc453 | photo | arma | tuned | 10 | 6 |
| 59dc532d741a | photo | arma | tuned | 30 | 6 |
| 9319da630e96 | photo | dropedge | tuned | 2 | 6 |
| da7ef63b1b35 | photo | dropedge | tuned | 10 | 6 |
| 7c69c5a61dce | photo | dropedge | tuned | 30 | 6 |
| 2c21421185b5 | photo | gat | tuned | 2 | 6 |
| b64d27a80fae | photo | gat | tuned | 10 | 6 |
| f27ce0c6f280 | photo | gat | tuned | 30 | 6 |
| ebda1b18b03d | photo | gcn | tuned | 2 | 6 |
| 76ba4279a1a8 | photo | gcn | tuned | 10 | 6 |
| 26b94f9ea199 | photo | gcn | tuned | 30 | 6 |
| 10b4b5e308c9 | photo | gcnii | tuned | 2 | 6 |
| 44f13345152d | photo | gcnii | tuned | 10 | 6 |
| 9b48f0d0c2fa | photo | gcnii | tuned | 30 | 6 |
| 62e8322bb461 | photo | nhdp | tuned | 2 | 6 |
| 437c009452f9 | photo | nhdp | tuned | 10 | 6 |
| 7d4ff7b16316 | photo | nhdp | tuned | 30 | 6 |
| d690b10b741e | photo | pairnorm | tuned | 2 | 6 |
| 3d5b2af0c6e5 | photo | pairnorm | tuned | 10 | 6 |
| 5bafe77b7750 | photo | pairnorm | tuned | 30 | 6 |
| 6018ba6ca26a | photo | sgc | tuned | 2 | 6 |
| 4b4b5a255a02 | photo | sgc | tuned | 10 | 6 |
| a8e7ac7b7e05 | photo | sgc | tuned | 30 | 6 |
| 1a62dbeca744 | pubmed | appnp | tuned | 2 | 6 |
| 779677365df2 | pubmed | appnp | tuned | 10 | 6 |
| 5d0da4a833ef | pubmed | appnp | tuned | 30 | 6 |
| 267ef08814af | pubmed | arma | tuned | 2 | 6 |
| 29bc64ddc9e9 | pubmed | arma | tuned | 10 | 6 |
| 13755249df3b | pubmed | arma | tuned | 30 | 6 |
| 1eaea4d0bfb5 | pubmed | dropedge | tuned | 2 | 6 |
| 4b73d189f646 | pubmed | dropedge | tuned | 10 | 6 |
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
| 7993bdf833ef | citeseer | dropedge | tuned | 10 | 7 |
| f35e1df3ed21 | citeseer | gcn | tuned | 2 | 7 |
| 7442b7c5662a | citeseer | gcn | tuned | 30 | 7 |
| e5ea3f7ae7c0 | citeseer | gcnii | tuned | 2 | 7 |
| 105d584b9fa5 | citeseer | gcnii | tuned | 10 | 7 |
| e7a8b8cc2195 | citeseer | gcnii | tuned | 30 | 7 |
| da7012c3e27c | citeseer | graphunet | tuned | 2 | 7 |
| 2eb3400181a0 | citeseer | graphunet | tuned | 10 | 7 |
| e750f206b8bb | citeseer | nhdp | tuned | 2 | 7 |
| 26202442dc18 | citeseer | nhdp | tuned | 10 | 7 |
| ad24de5f4fad | citeseer | nhdp | tuned | 30 | 7 |
| 55b192dcc6f3 | citeseer | pairnorm | tuned | 2 | 7 |
| 0e974c0fabce | citeseer | pairnorm | tuned | 10 | 7 |
| cb829013ba75 | citeseer | pairnorm | tuned | 30 | 7 |
| 12f47e32c4c2 | citeseer | sgc | tuned | 2 | 7 |
| 79587460e83e | citeseer | sgc | tuned | 10 | 7 |
| a50b00c1b9b7 | citeseer | sgc | tuned | 30 | 7 |
| 6b35347c8ce8 | cora | appnp | tuned | 2 | 7 |
| 0798fc8d9a13 | cora | appnp | tuned | 10 | 7 |
| 06ed8bea9d70 | cora | appnp | tuned | 30 | 7 |
| df02f9ae26d2 | cora | arma | tuned | 2 | 7 |
| da2dde2d5fa2 | cora | arma | tuned | 10 | 7 |
| 10399bf16796 | cora | arma | tuned | 30 | 7 |
| e512488493fa | cora | dropedge | tuned | 2 | 7 |
| 5e7ef2407788 | cora | dropedge | tuned | 10 | 7 |
| 55fe7556c202 | cora | dropedge | tuned | 30 | 7 |
| 467330f01c00 | cora | gat | tuned | 2 | 7 |
| e4494ac4d8af | cora | gat | tuned | 10 | 7 |
| 5a79cfaea143 | cora | gat | tuned | 30 | 7 |
| 8af54bdabcf8 | cora | gcn | tuned | 2 | 7 |
| a096e1334059 | cora | gcn | tuned | 10 | 7 |
| b9e01217dbaa | cora | gcn | tuned | 30 | 7 |
| 707c7f19dbc9 | cora | gcnii | tuned | 2 | 7 |
| a61823c3f0e0 | cora | gcnii | tuned | 10 | 7 |
| e0b7a8122a3d | cora | gcnii | tuned | 30 | 7 |
| b9a6ac600af5 | cora | graphunet | tuned | 2 | 7 |
| b59f5bab3ec4 | cora | graphunet | tuned | 10 | 7 |
| 094add625cab | cora | nhdp | tuned | 2 | 7 |
| e810aed4a4d9 | cora | nhdp | tuned | 10 | 7 |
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
| 97fc1f41b0c7 | photo | nhdp | tuned | 30 | 7 |
| 937e7fbafc8e | photo | sgc | tuned | 10 | 7 |
| c1439c67c09d | pubmed | appnp | tuned | 2 | 7 |
| 007ef8c763ff | pubmed | appnp | tuned | 10 | 7 |
| 357a2fdc0aab | pubmed | appnp | tuned | 30 | 7 |
| aba1d6b33ad1 | pubmed | arma | tuned | 2 | 7 |
| 68b5ac78ecd1 | pubmed | arma | tuned | 10 | 7 |
| 85ba34525387 | pubmed | arma | tuned | 30 | 7 |
| 0341a824754f | pubmed | dropedge | tuned | 2 | 7 |
| f50dce6324b1 | pubmed | dropedge | tuned | 10 | 7 |
| 16c8e77c3e00 | pubmed | dropedge | tuned | 30 | 7 |
| 794632781091 | pubmed | gat | tuned | 2 | 7 |
| f55f217b312c | pubmed | gat | tuned | 10 | 7 |
| b8a481497fea | pubmed | gat | tuned | 30 | 7 |
| e5b87f286461 | pubmed | gcn | tuned | 2 | 7 |
| b52e19755676 | pubmed | gcn | tuned | 10 | 7 |
| c6ada5676844 | pubmed | gcn | tuned | 30 | 7 |
| 9094ef054809 | pubmed | gcnii | tuned | 2 | 7 |
| eded9190718f | pubmed | gcnii | tuned | 10 | 7 |
| df36350f5764 | pubmed | gcnii | tuned | 30 | 7 |
| 4fe4ea23802f | pubmed | graphunet | tuned | 2 | 7 |
| 07554116f1aa | pubmed | nhdp | tuned | 2 | 7 |
| 243c9410e728 | pubmed | nhdp | tuned | 10 | 7 |
| 7a4ef6fd44cd | pubmed | nhdp | tuned | 30 | 7 |
| 1c7e7f947262 | pubmed | pairnorm | tuned | 2 | 7 |
| d5b2b7470ce8 | pubmed | pairnorm | tuned | 10 | 7 |
| 9936d1fa0f24 | pubmed | pairnorm | tuned | 30 | 7 |
| 3bccdcdfc9ff | pubmed | sgc | tuned | 2 | 7 |
| 7f5971765ed6 | pubmed | sgc | tuned | 10 | 7 |
| bd09f978219f | pubmed | sgc | tuned | 30 | 7 |
| a23c851c6634 | citeseer | appnp | tuned | 2 | 8 |
| c601c45ce5e2 | citeseer | appnp | tuned | 10 | 8 |
| c77ee63b3fb1 | citeseer | appnp | tuned | 30 | 8 |
| 7134322ebd2d | citeseer | arma | tuned | 2 | 8 |
| ece4b0545821 | citeseer | arma | tuned | 10 | 8 |
| 487a09bca3a2 | citeseer | arma | tuned | 30 | 8 |
| ed3da8137d16 | citeseer | dropedge | tuned | 2 | 8 |
| 8dd8fee3e541 | citeseer | dropedge | tuned | 10 | 8 |
| b1e44aa454c9 | citeseer | dropedge | tuned | 30 | 8 |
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
| 100e7e24fa12 | cora | dropedge | tuned | 10 | 8 |
| 35a24f4cdbe6 | cora | gcn | tuned | 2 | 8 |
| 933561b8125e | cora | gcn | tuned | 30 | 8 |
| 9811a0660e6a | cora | gcnii | tuned | 2 | 8 |
| 5eeabd994de2 | cora | gcnii | tuned | 10 | 8 |
| e3ef05a05878 | cora | gcnii | tuned | 30 | 8 |
| 3df9f9466c55 | cora | graphunet | tuned | 2 | 8 |
| 32cf374d1513 | cora | graphunet | tuned | 10 | 8 |
| e9d2cb64e694 | cora | nhdp | tuned | 2 | 8 |
| 6bf833639281 | cora | nhdp | tuned | 10 | 8 |
| 54ad04d70ea3 | cora | nhdp | tuned | 30 | 8 |
| 40e4a3eb6194 | cora | pairnorm | tuned | 2 | 8 |
| d304a4c4f2af | cora | pairnorm | tuned | 10 | 8 |
| 030f3fa8fbab | cora | pairnorm | tuned | 30 | 8 |
| bae043a56f4b | cora | sgc | tuned | 2 | 8 |
| 7aef183b2702 | cora | sgc | tuned | 10 | 8 |
| ccd070d5e5e8 | cora | sgc | tuned | 30 | 8 |
| 58869ea3b24b | photo | appnp | tuned | 2 | 8 |
| ea145f0e0af3 | photo | appnp | tuned | 10 | 8 |
| 0d67eadb81d4 | photo | appnp | tuned | 30 | 8 |
| 741af779ec5a | photo | arma | tuned | 2 | 8 |
| deffc13bf5fb | photo | arma | tuned | 10 | 8 |
| 02cd8d7ed834 | photo | arma | tuned | 30 | 8 |
| 91c58a3ae4a9 | photo | dropedge | tuned | 2 | 8 |
| 6968dd069046 | photo | dropedge | tuned | 10 | 8 |
| 7a4708a0fee4 | photo | dropedge | tuned | 30 | 8 |
| b73b6e4ab40a | photo | gat | tuned | 2 | 8 |
| 3057415a96da | photo | gat | tuned | 10 | 8 |
| e2ed1cf7b5e4 | photo | gat | tuned | 30 | 8 |
| f2ee15fd10f2 | photo | gcn | tuned | 2 | 8 |
| 4372b623b6c7 | photo | gcn | tuned | 10 | 8 |
| 5f66bb60ed79 | photo | gcn | tuned | 30 | 8 |
| eac55b6ac164 | photo | gcnii | tuned | 2 | 8 |
| 852c72763511 | photo | gcnii | tuned | 10 | 8 |
| 422309b0044b | photo | gcnii | tuned | 30 | 8 |
| 9bd557e75971 | photo | nhdp | tuned | 2 | 8 |
| 250f4f36e885 | photo | nhdp | tuned | 10 | 8 |
| a5fce3b7d566 | photo | nhdp | tuned | 30 | 8 |
| f12bc2d648ec | photo | pairnorm | tuned | 2 | 8 |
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
| ec4f8eb0979e | pubmed | pairnorm | tuned | 2 | 8 |
| 3759332c6cd6 | pubmed | sgc | tuned | 30 | 8 |
| af3d356468fd | citeseer | appnp | tuned | 10 | 9 |
| 28d08c16dc64 | citeseer | appnp | tuned | 30 | 9 |
| 374c15250f24 | citeseer | arma | tuned | 2 | 9 |
| 3e29b8ee527e | citeseer | arma | tuned | 10 | 9 |
| cc76fc9a1328 | citeseer | arma | tuned | 30 | 9 |
| aa58661433f0 | citeseer | dropedge | tuned | 2 | 9 |
| 0dd4d9a8d323 | citeseer | dropedge | tuned | 10 | 9 |
| 6cfdc0a143a1 | citeseer | dropedge | tuned | 30 | 9 |
| 7bf749cdc65e | citeseer | gat | tuned | 2 | 9 |
| 9bc98fd570ad | citeseer | gat | tuned | 10 | 9 |
| e125e63d2b09 | citeseer | gat | tuned | 30 | 9 |
| 532814d34eff | citeseer | gcn | tuned | 2 | 9 |
| b0882e7c103c | citeseer | gcn | tuned | 10 | 9 |
| 2edac99c4a33 | citeseer | gcn | tuned | 30 | 9 |
| 15cb1b976509 | citeseer | gcnii | tuned | 2 | 9 |
| 0eecf0694e21 | citeseer | gcnii | tuned | 10 | 9 |
| 24f82865b118 | citeseer | gcnii | tuned | 30 | 9 |
| e86b51f6e118 | citeseer | graphunet | tuned | 2 | 9 |
| 876832a72660 | citeseer | graphunet | tuned | 10 | 9 |
| c950884f6aa0 | citeseer | nhdp | tuned | 2 | 9 |
| f7bcc44e26a6 | citeseer | nhdp | tuned | 10 | 9 |
| b3857937c60f | citeseer | nhdp | tuned | 30 | 9 |
| 8db74fd71912 | citeseer | pairnorm | tuned | 2 | 9 |
| d0be62bc87ca | citeseer | pairnorm | tuned | 10 | 9 |
| c2db0f858953 | citeseer | pairnorm | tuned | 30 | 9 |
| 81d0713d46fb | citeseer | sgc | tuned | 2 | 9 |
| ae334622ce6a | citeseer | sgc | tuned | 10 | 9 |
| 9c1dbae4c177 | citeseer | sgc | tuned | 30 | 9 |
| f1dbca05bffe | cora | appnp | tuned | 2 | 9 |
| f056f469e4be | cora | appnp | tuned | 10 | 9 |
| 51fc8a715eb6 | cora | appnp | tuned | 30 | 9 |
| e3c2cff6e10d | cora | arma | tuned | 2 | 9 |
| e204370fbd11 | cora | arma | tuned | 10 | 9 |
| f7f4335fc882 | cora | arma | tuned | 30 | 9 |
| 3243ce71633e | cora | dropedge | tuned | 2 | 9 |
| b928bf5c6dc2 | cora | dropedge | tuned | 10 | 9 |
| 96018ea3ab86 | cora | dropedge | tuned | 30 | 9 |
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
| 0058f45a874a | photo | dropedge | tuned | 10 | 9 |
| 3cd80e7b9a37 | photo | gcn | tuned | 2 | 9 |
| 271db05c1ba4 | photo | gcn | tuned | 30 | 9 |
| 93bc53a37f2e | photo | gcnii | tuned | 2 | 9 |
| f37dabca2486 | photo | gcnii | tuned | 10 | 9 |
| 1ffdacaaabfe | photo | gcnii | tuned | 30 | 9 |
| c870131a20bc | photo | nhdp | tuned | 2 | 9 |
| 65adc902b5f8 | photo | nhdp | tuned | 10 | 9 |
| 640ef40872a9 | photo | nhdp | tuned | 30 | 9 |
| b96c6b7d74b4 | photo | pairnorm | tuned | 2 | 9 |
| c03b97e073c5 | photo | pairnorm | tuned | 10 | 9 |
| 7da2c12bf9a4 | photo | pairnorm | tuned | 30 | 9 |
| 10388e0b9409 | photo | sgc | tuned | 2 | 9 |
| 681a4e6de09f | photo | sgc | tuned | 10 | 9 |
| cc1d11a2b785 | photo | sgc | tuned | 30 | 9 |
| c9438de6d423 | pubmed | appnp | tuned | 2 | 9 |
| 2b98dddfdcf7 | pubmed | appnp | tuned | 10 | 9 |
| 679448bc8df3 | pubmed | appnp | tuned | 30 | 9 |
| 94c9c569db01 | pubmed | arma | tuned | 2 | 9 |
| 40fa10bc3319 | pubmed | arma | tuned | 10 | 9 |
| 9d432a648bf7 | pubmed | arma | tuned | 30 | 9 |
| 75dcb922f96f | pubmed | dropedge | tuned | 2 | 9 |
| 6073107b45b4 | pubmed | dropedge | tuned | 10 | 9 |
| ddcdd8bc6666 | pubmed | dropedge | tuned | 30 | 9 |
| 6dc2c727b144 | pubmed | gat | tuned | 2 | 9 |
| 9d9b871d3f3f | pubmed | gat | tuned | 10 | 9 |
| 2a59c4506083 | pubmed | gat | tuned | 30 | 9 |
| 43fa34b7fc2d | pubmed | gcn | tuned | 2 | 9 |
| 60a29fe733c1 | pubmed | gcn | tuned | 10 | 9 |
| 88a89b93ad1a | pubmed | gcn | tuned | 30 | 9 |
| 31ec91fa5ca7 | pubmed | gcnii | tuned | 2 | 9 |
| bbc755d1fced | pubmed | gcnii | tuned | 10 | 9 |
| f4c00187a7c3 | pubmed | gcnii | tuned | 30 | 9 |
| eec17f845a8a | pubmed | graphunet | tuned | 2 | 9 |
| 06f01eb5bfd7 | pubmed | nhdp | tuned | 2 | 9 |
| 13af4d4e750e | pubmed | nhdp | tuned | 10 | 9 |
| 160b6c96ccc6 | pubmed | nhdp | tuned | 30 | 9 |
| 682fa5101a9f | pubmed | pairnorm | tuned | 2 | 9 |
| ac5336f7a677 | pubmed | pairnorm | tuned | 10 | 9 |
| 4b92be487cc1 | pubmed | pairnorm | tuned | 30 | 9 |
| c6b30fb09e9a | pubmed | sgc | tuned | 2 | 9 |
| c6626b58ecb6 | pubmed | sgc | tuned | 10 | 9 |
| 1d413e9648c6 | pubmed | sgc | tuned | 30 | 9 |
