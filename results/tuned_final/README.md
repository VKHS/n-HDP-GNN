# tuned_final

Sweep `configs/tuned_final.toml`: 1130 runs expected, 208 completed, 0 failed, 922 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 18dd5a61846d48cb40f508d6a0102e6504c02b23

## test (accuracy in %)

**citeseer** -- test

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 77.26 ± 21.05 (n=2) | 77.41 ± 22.96 (n=2) | 77.56 ± 24.88 (n=2) |
| arma | 75.80 ± 5.02 (n=3) | 71.54 (n=1) | 44.53 ± 48.41 (n=3) |
| dropedge | 76.73 ± 4.75 (n=4) | 68.52 (n=1) | 67.77 ± 21.05 (n=2) |
| gat | 77.48 ± 0.96 (n=2) | 71.08 ± 17.22 (n=2) | 64.38 ± 46.88 (n=2) |
| gcn |  | 70.93 (n=1) | 61.45 (n=1) |
| gcnii | 72.74 (n=1) | 75.68 ± 18.18 (n=2) | 77.56 (n=1) |
| graphunet | 75.15 ± 13.40 (n=2) | 73.08 ± 4.10 (n=4) |  |
| nhdp | 65.06 (n=1) | 73.19 ± 21.05 (n=2) | 71.18 ± 5.26 (n=3) |
| pairnorm | 73.95 (n=1) | 72.29 ± 1.91 (n=2) | 65.96 (n=1) |
| sgc | 75.15 ± 21.05 (n=2) | 73.64 ± 11.48 (n=2) |  |

**cora** -- test

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 88.24 ± 3.53 (n=2) | 87.31 ± 8.24 (n=2) | 87.69 ± 10.59 (n=2) |
| arma | 88.09 ± 3.57 (n=3) | 88.52 (n=1) | 62.84 ± 5.45 (n=3) |
| dropedge | 88.24 ± 1.64 (n=4) | 82.59 (n=1) | 75.83 ± 10.59 (n=2) |
| gat | 88.89 ± 7.06 (n=2) | 86.02 ± 24.71 (n=2) | 83.43 ± 8.24 (n=2) |
| gcn |  | 86.85 (n=1) | 84.07 (n=1) |
| gcnii | 86.67 (n=1) | 88.24 ± 12.94 (n=2) | 88.52 (n=1) |
| graphunet | 88.06 ± 3.53 (n=2) | 87.13 ± 2.91 (n=4) |  |
| nhdp | 83.33 (n=1) | 83.52 ± 7.06 (n=2) | 79.20 ± 25.37 (n=3) |
| pairnorm | 88.33 (n=1) | 86.02 ± 5.88 (n=2) | 83.33 (n=1) |
| sgc | 88.52 ± 7.06 (n=2) | 85.74 ± 0.00 (n=2) |  |

**photo** -- test

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 95.16 ± 1.66 (n=2) | 95.19 ± 2.08 (n=2) | 94.70 ± 4.16 (n=2) |
| arma | 95.18 ± 0.66 (n=3) | 93.39 (n=1) | 83.58 ± 6.59 (n=3) |
| dropedge | 93.98 ± 0.81 (n=4) | 90.39 (n=1) | 56.67 ± 187.39 (n=2) |
| gat | 94.31 ± 3.32 (n=2) | 90.61 ± 5.40 (n=2) | 43.59 ± 94.32 (n=2) |
| gcn |  | 84.34 ± 48.61 (n=2) | 68.28 ± 27.42 (n=2) |
| gcnii | 94.54 ± 8.73 (n=2) | 95.38 ± 1.79 (n=3) | 95.03 (n=1) |
| nhdp | 83.61 ± 25.48 (n=3) | 81.67 ± 13.10 (n=4) | 25.38 (n=1) |
| pairnorm | 94.02 ± 7.06 (n=2) | 92.94 ± 1.66 (n=2) | 90.65 ± 4.16 (n=2) |
| sgc | 85.94 ± 0.83 (n=2) |  | 25.38 (n=1) |

**pubmed** -- test

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 90.21 (n=1) | 89.68 (n=1) | 89.88 ± 4.83 (n=2) |
| arma | 89.12 (n=1) | 89.61 ± 2.42 (n=2) | 78.61 ± 26.87 (n=4) |
| dropedge | 90.13 (n=1) | 85.38 ± 7.25 (n=2) | 82.10 ± 1.38 (n=3) |
| gat | 87.57 (n=1) | 85.09 ± 0.32 (n=2) | 83.74 (n=1) |
| gcn | 89.17 ± 5.80 (n=2) | 83.90 ± 2.90 (n=2) |  |
| gcnii | 90.46 ± 0.97 (n=2) | 90.50 ± 1.77 (n=2) | 90.05 ± 1.45 (n=2) |
| graphunet | 88.22 ± 1.77 (n=3) |  |  |
| nhdp | 88.08 (n=1) | 87.35 ± 0.19 (n=3) | 87.71 ± 0.73 (n=4) |
| pairnorm | 88.49 (n=1) | 86.43 ± 7.09 (n=2) | 84.35 ± 0.64 (n=2) |
| sgc | 85.30 ± 0.48 (n=2) | 81.46 ± 2.90 (n=2) |  |

**Paired comparison with nhdp** -- test

Row minus nhdp, in points, over the seeds both completed: mean difference [95% t-interval], Cohen's d_z, seeds above / equal / below. Then the p-values: paired t-test, Holm-adjusted over the 18 comparisons of this table, and the raw two-sided Wilcoxon signed-rank test. With 3 pairs the smallest possible Wilcoxon p-value is 0.25.

*citeseer*

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | no pairs | no pairs | no pairs |
| arma | no pairs | no pairs | -37.50, 0/0/1 ‡ |
| dropedge | no pairs | no pairs | -3.77, 0/0/1 ‡ |
| gat | no pairs | no pairs | -12.50, 0/0/1 ‡ |
| gcn |  | no pairs | -11.75, 0/0/1 ‡ |
| gcnii | no pairs | +2.26, 1/0/0 ‡ | +6.17, 1/0/0 ‡ |
| graphunet | no pairs | +0.60 [+0.60, +0.60], 2/0/0 ‡ |  |
| pairnorm | no pairs | -0.90 [-23.87, +22.06], d -0.35, 1/0/1 | -3.01, 0/0/1 ‡ |
| sgc | +8.43, 1/0/0 ‡ | +0.45 [-9.12, +10.02], d +0.42, 1/0/1 |  |

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | no pairs | no pairs | no pairs |
| arma | no pairs | no pairs | - / - ‡ |
| dropedge | no pairs | no pairs | - / - ‡ |
| gat | no pairs | no pairs | - / - ‡ |
| gcn |  | no pairs | - / - ‡ |
| gcnii | no pairs | - / - ‡ | - / - ‡ |
| graphunet | no pairs | - / 0.5 ‡ |  |
| pairnorm | no pairs | 1 / 1 | - / - ‡ |
| sgc | - / - ‡ | 1 / 1 |  |

*cora*

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | no pairs | no pairs | no pairs |
| arma | no pairs | no pairs | -23.52, 0/0/1 ‡ |
| dropedge | no pairs | no pairs | -10.19, 0/0/1 ‡ |
| gat | no pairs | no pairs | -1.11, 0/0/1 ‡ |
| gcn |  | no pairs | -1.11, 0/0/1 ‡ |
| gcnii | no pairs | +5.19, 1/0/0 ‡ | +21.11, 1/0/0 ‡ |
| graphunet | no pairs | +3.80 [+2.62, +4.97], d +28.99, 2/0/0 ‡ |  |
| pairnorm | no pairs | +2.50 [+1.32, +3.68], d +19.09, 2/0/0 | -1.67, 0/0/1 ‡ |
| sgc | +4.63, 1/0/0 ‡ | +2.22 [-4.84, +9.28], d +2.83, 2/0/0 |  |

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | no pairs | no pairs | no pairs |
| arma | no pairs | no pairs | - / - ‡ |
| dropedge | no pairs | no pairs | - / - ‡ |
| gat | no pairs | no pairs | - / - ‡ |
| gcn |  | no pairs | - / - ‡ |
| gcnii | no pairs | - / - ‡ | - / - ‡ |
| graphunet | no pairs | 0.279 / 0.5 ‡ |  |
| pairnorm | no pairs | 0.401 / 0.5 | - / - ‡ |
| sgc | - / - ‡ | 1 / 0.5 |  |

*photo*

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | no pairs | +21.26, 1/0/0 ‡ | no pairs |
| arma | +6.87, 1/0/0 ‡ | +3.14, 1/0/0 ‡ | no pairs |
| dropedge | +5.49, 1/0/0 ‡ | +16.61, 1/0/0 ‡ | no pairs |
| gat | +5.49, 1/0/0 ‡ | +8.60 [-101.51, +118.71], d +0.70, 1/0/1 ‡ | no pairs |
| gcn |  | +1.44 [-140.66, +143.54], d +0.09, 1/0/1 ‡ | +45.06, 1/0/0 ‡ |
| gcnii | +3.40, 1/0/0 ‡ | +16.57 [-0.10, +33.24], d +2.47, 3/0/0 ‡ | no pairs |
| pairnorm | +12.88 [-112.60, +138.37], d +0.92, 2/0/0 ‡ | +4.25 [-17.36, +25.86], d +1.77, 2/0/0 ‡ | +64.94, 1/0/0 ‡ |
| sgc | +4.81 [-112.78, +122.40], d +0.37, 1/0/1 ‡ |  | no pairs |

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | no pairs | - / - ‡ | no pairs |
| arma | - / - ‡ | - / - ‡ | no pairs |
| dropedge | - / - ‡ | - / - ‡ | no pairs |
| gat | - / - ‡ | 1 / 1 ‡ | no pairs |
| gcn |  | 1 / 1 ‡ | - / - ‡ |
| gcnii | - / - ‡ | 0.607 / 0.25 ‡ | no pairs |
| pairnorm | 1 / 0.5 ‡ | 1 / 0.5 ‡ | - / - ‡ |
| sgc | 1 / 1 ‡ |  | no pairs |

*pubmed*

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | no pairs | no pairs | +2.13, 1/0/0 ‡ |
| arma | no pairs | no pairs | -17.04 [-242.29, +208.21], d -0.68, 1/0/1 ‡ |
| dropedge | no pairs | -1.32, 0/0/1 ‡ | -5.53 [-18.10, +7.04], d -3.95, 0/0/2 ‡ |
| gat | no pairs | -2.21, 0/0/1 ‡ | -3.50, 0/0/1 ‡ |
| gcn | no pairs | -3.60, 0/0/1 ‡ |  |
| gcnii | no pairs | +3.18 [+0.77, +5.60], d +11.83, 2/0/0 ‡ | +1.94 [+0.17, +3.71], d +9.84, 2/0/0 ‡ |
| graphunet | +0.36, 1/0/0 ‡ |  |  |
| pairnorm | no pairs | -0.96 [-8.38, +6.45], d -1.17, 0/0/2 ‡ | -2.97 [-4.58, -1.36], d -16.55, 0/0/2 ‡ |
| sgc | -2.74, 0/0/1 ‡ | -5.93 [-9.16, -2.71], d -16.55, 0/0/2 ‡ |  |

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | no pairs | no pairs | - / - ‡ |
| arma | no pairs | no pairs | 1 / 1 ‡ |
| dropedge | no pairs | - / - ‡ | 1 / 0.5 ‡ |
| gat | no pairs | - / - ‡ | - / - ‡ |
| gcn | no pairs | - / - ‡ |  |
| gcnii | no pairs | 0.532 / 0.5 ‡ | 0.594 / 0.5 ‡ |
| graphunet | - / - ‡ |  |  |
| pairnorm | no pairs | 1 / 0.5 ‡ | 0.435 / 0.5 ‡ |
| sgc | - / - ‡ | 0.435 / 0.5 ‡ |  |

‡ Seeds left out of the pair because one of the two runs failed or is missing. *Shift*: the mean over the paired seeds minus the mean over all completed seeds, for the row and for nhdp; a large shift means the comparison rests on unrepresentative seeds.

| group | row | column | pairs | seeds only the row has | seeds only the reference has | failed (row; reference) | shift of the row | shift of the reference |
|---|---|---|---|---|---|---|---|---|
| citeseer | appnp | 2 | 0 | 2 | 1 | -; - | +0.00 | +0.00 |
| citeseer | appnp | 10 | 0 | 2 | 2 | -; - | +0.00 | +0.00 |
| citeseer | appnp | 30 | 0 | 2 | 3 | -; - | +0.00 | +0.00 |
| citeseer | arma | 2 | 0 | 3 | 1 | -; - | +0.00 | +0.00 |
| citeseer | arma | 10 | 0 | 1 | 2 | -; - | +0.00 | +0.00 |
| citeseer | arma | 30 | 1 | 2 | 2 | -; - | -8.84 | +2.01 |
| citeseer | dropedge | 2 | 0 | 4 | 1 | -; - | +0.00 | +0.00 |
| citeseer | dropedge | 10 | 0 | 1 | 2 | -; - | +0.00 | +0.00 |
| citeseer | dropedge | 30 | 1 | 1 | 2 | -; - | +1.66 | +2.01 |
| citeseer | gat | 2 | 0 | 2 | 1 | -; - | +0.00 | +0.00 |
| citeseer | gat | 10 | 0 | 2 | 2 | -; - | +0.00 | +0.00 |
| citeseer | gat | 30 | 1 | 1 | 2 | -; - | -3.69 | +2.01 |
| citeseer | gcn | 10 | 0 | 1 | 2 | -; - | +0.00 | +0.00 |
| citeseer | gcn | 30 | 1 | 0 | 2 | -; - | +0.00 | +2.01 |
| citeseer | gcnii | 2 | 0 | 1 | 1 | -; - | +0.00 | +0.00 |
| citeseer | gcnii | 10 | 1 | 1 | 1 | -; - | +1.43 | +1.66 |
| citeseer | gcnii | 30 | 1 | 0 | 2 | -; - | +0.00 | +0.20 |
| citeseer | graphunet | 2 | 0 | 2 | 1 | -; - | +0.00 | +0.00 |
| citeseer | graphunet | 10 | 2 | 2 | 0 | -; - | +0.72 | +0.00 |
| citeseer | pairnorm | 2 | 0 | 1 | 1 | -; - | +0.00 | +0.00 |
| citeseer | pairnorm | 30 | 1 | 0 | 2 | -; - | +0.00 | -2.21 |
| citeseer | sgc | 2 | 1 | 1 | 0 | -; - | -1.66 | +0.00 |
| cora | appnp | 2 | 0 | 2 | 1 | -; - | +0.00 | +0.00 |
| cora | appnp | 10 | 0 | 2 | 2 | -; - | +0.00 | +0.00 |
| cora | appnp | 30 | 0 | 2 | 3 | -; - | +0.00 | +0.00 |
| cora | arma | 2 | 0 | 3 | 1 | -; - | +0.00 | +0.00 |
| cora | arma | 10 | 0 | 1 | 2 | -; - | +0.00 | +0.00 |
| cora | arma | 30 | 1 | 2 | 2 | -; - | -1.17 | +5.99 |
| cora | dropedge | 2 | 0 | 4 | 1 | -; - | +0.00 | +0.00 |
| cora | dropedge | 10 | 0 | 1 | 2 | -; - | +0.00 | +0.00 |
| cora | dropedge | 30 | 1 | 1 | 2 | -; - | -0.83 | +5.99 |
| cora | gat | 2 | 0 | 2 | 1 | -; - | +0.00 | +0.00 |
| cora | gat | 10 | 0 | 2 | 2 | -; - | +0.00 | +0.00 |
| cora | gat | 30 | 1 | 1 | 2 | -; - | +0.65 | +5.99 |
| cora | gcn | 10 | 0 | 1 | 2 | -; - | +0.00 | +0.00 |
| cora | gcn | 30 | 1 | 0 | 2 | -; - | +0.00 | +5.99 |
| cora | gcnii | 2 | 0 | 1 | 1 | -; - | +0.00 | +0.00 |
| cora | gcnii | 10 | 1 | 1 | 1 | -; - | +1.02 | +0.56 |
| cora | gcnii | 30 | 1 | 0 | 2 | -; - | +0.00 | -11.79 |
| cora | graphunet | 2 | 0 | 2 | 1 | -; - | +0.00 | +0.00 |
| cora | graphunet | 10 | 2 | 2 | 0 | -; - | +0.19 | +0.00 |
| cora | pairnorm | 2 | 0 | 1 | 1 | -; - | +0.00 | +0.00 |
| cora | pairnorm | 30 | 1 | 0 | 2 | -; - | +0.00 | +5.80 |
| cora | sgc | 2 | 1 | 1 | 0 | -; - | -0.56 | +0.00 |
| photo | appnp | 2 | 0 | 2 | 3 | -; - | +0.00 | +0.00 |
| photo | appnp | 10 | 1 | 1 | 3 | -; - | -0.16 | -7.90 |
| photo | appnp | 30 | 0 | 2 | 1 | -; - | +0.00 | +0.00 |
| photo | arma | 2 | 1 | 2 | 2 | -; - | +0.24 | +4.95 |
| photo | arma | 10 | 1 | 0 | 3 | -; - | +0.00 | +8.58 |
| photo | arma | 30 | 0 | 3 | 1 | -; - | +0.00 | +0.00 |
| photo | dropedge | 2 | 1 | 3 | 2 | -; - | +0.07 | +4.95 |
| photo | dropedge | 10 | 1 | 0 | 3 | -; - | +0.00 | -7.90 |
| photo | dropedge | 30 | 0 | 2 | 1 | -; - | +0.00 | +0.00 |
| photo | gat | 2 | 1 | 1 | 2 | -; - | -0.26 | +4.95 |
| photo | gat | 10 | 2 | 0 | 2 | -; - | +0.00 | +0.34 |
| photo | gat | 30 | 0 | 2 | 1 | -; - | +0.00 | +0.00 |
| photo | gcn | 10 | 2 | 0 | 2 | -; - | +0.00 | +1.23 |
| photo | gcn | 30 | 1 | 1 | 0 | -; - | +2.16 | +0.00 |
| photo | gcnii | 2 | 1 | 1 | 2 | -; - | -0.69 | +6.85 |
| photo | gcnii | 10 | 3 | 0 | 1 | -; - | +0.00 | -2.86 |
| photo | gcnii | 30 | 0 | 1 | 1 | -; - | +0.00 | +0.00 |
| photo | pairnorm | 2 | 2 | 0 | 1 | -; - | +0.00 | -2.47 |
| photo | pairnorm | 10 | 2 | 0 | 2 | -; - | +0.00 | +7.01 |
| photo | pairnorm | 30 | 1 | 1 | 0 | -; - | -0.33 | +0.00 |
| photo | sgc | 2 | 2 | 0 | 1 | -; - | +0.00 | -2.47 |
| photo | sgc | 30 | 0 | 1 | 1 | -; - | +0.00 | +0.00 |
| pubmed | appnp | 2 | 0 | 1 | 1 | -; - | +0.00 | +0.00 |
| pubmed | appnp | 10 | 0 | 1 | 3 | -; - | +0.00 | +0.00 |
| pubmed | appnp | 30 | 1 | 1 | 3 | -; - | +0.38 | +0.42 |
| pubmed | arma | 2 | 0 | 1 | 1 | -; - | +0.00 | +0.00 |
| pubmed | arma | 10 | 0 | 2 | 3 | -; - | +0.00 | +0.00 |
| pubmed | arma | 30 | 2 | 2 | 2 | -; - | -7.97 | -0.03 |
| pubmed | dropedge | 2 | 0 | 1 | 1 | -; - | +0.00 | +0.00 |
| pubmed | dropedge | 10 | 1 | 1 | 2 | -; - | +0.57 | -0.08 |
| pubmed | dropedge | 30 | 2 | 1 | 2 | -; - | +0.05 | -0.03 |
| pubmed | gat | 2 | 0 | 1 | 1 | -; - | +0.00 | +0.00 |
| pubmed | gat | 10 | 1 | 1 | 2 | -; - | -0.03 | -0.08 |
| pubmed | gat | 30 | 1 | 0 | 3 | -; - | +0.00 | -0.47 |
| pubmed | gcn | 2 | 0 | 2 | 1 | -; - | +0.00 | +0.00 |
| pubmed | gcn | 10 | 1 | 1 | 2 | -; - | -0.23 | -0.08 |
| pubmed | gcnii | 2 | 0 | 2 | 1 | -; - | +0.00 | +0.00 |
| pubmed | gcnii | 10 | 2 | 0 | 1 | -; - | +0.00 | -0.03 |
| pubmed | gcnii | 30 | 2 | 0 | 2 | -; - | +0.00 | +0.39 |
| pubmed | graphunet | 2 | 1 | 2 | 0 | -; - | +0.22 | +0.00 |
| pubmed | pairnorm | 2 | 0 | 1 | 1 | -; - | +0.00 | +0.00 |
| pubmed | pairnorm | 10 | 2 | 0 | 1 | -; - | +0.00 | +0.04 |
| pubmed | pairnorm | 30 | 2 | 0 | 2 | -; - | +0.00 | -0.39 |
| pubmed | sgc | 2 | 1 | 1 | 0 | -; - | +0.04 | +0.00 |
| pubmed | sgc | 10 | 2 | 0 | 1 | -; - | +0.00 | +0.04 |

## val

**citeseer** -- val

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 79.50 ± 20.03 (n=2) | 79.50 ± 20.03 (n=2) | 77.78 ± 1.91 (n=2) |
| arma | 77.13 ± 2.62 (n=3) | 74.02 (n=1) | 45.45 ± 52.84 (n=3) |
| dropedge | 77.93 ± 2.16 (n=4) | 74.47 (n=1) | 70.20 ± 0.95 (n=2) |
| gat | 78.53 ± 0.00 (n=2) | 74.62 ± 7.63 (n=2) | 67.57 ± 70.59 (n=2) |
| gcn |  | 74.32 (n=1) | 63.21 (n=1) |
| gcnii | 77.78 (n=1) | 77.85 ± 6.68 (n=2) | 78.23 (n=1) |
| graphunet | 76.88 ± 9.54 (n=2) | 76.43 ± 1.09 (n=4) |  |
| nhdp | 68.47 (n=1) | 74.55 ± 6.68 (n=2) | 71.37 ± 4.09 (n=3) |
| pairnorm | 75.38 (n=1) | 71.32 ± 19.08 (n=2) | 68.17 (n=1) |
| sgc | 76.58 ± 0.00 (n=2) | 74.17 ± 11.45 (n=2) |  |

**cora** -- val

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 89.39 ± 3.52 (n=2) | 89.85 ± 0.00 (n=2) | 89.58 ± 5.86 (n=2) |
| arma | 88.87 ± 1.47 (n=3) | 88.75 (n=1) | 63.22 ± 4.70 (n=3) |
| dropedge | 89.35 ± 0.65 (n=4) | 88.38 (n=1) | 78.23 ± 35.16 (n=2) |
| gat | 89.85 ± 7.03 (n=2) | 89.21 ± 8.21 (n=2) | 85.89 ± 15.24 (n=2) |
| gcn |  | 88.75 (n=1) | 81.55 (n=1) |
| gcnii | 87.08 (n=1) | 88.38 ± 11.72 (n=2) | 86.90 (n=1) |
| graphunet | 88.01 ± 21.10 (n=2) | 88.65 ± 2.81 (n=4) |  |
| nhdp | 85.79 (n=1) | 84.32 ± 2.34 (n=2) | 81.24 ± 29.99 (n=3) |
| pairnorm | 86.90 (n=1) | 86.44 ± 3.52 (n=2) | 86.90 (n=1) |
| sgc | 87.45 ± 23.44 (n=2) | 85.70 ± 29.30 (n=2) |  |

**photo** -- val

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 95.29 ± 2.49 (n=2) | 95.42 ± 2.49 (n=2) | 95.65 ± 0.42 (n=2) |
| arma | 95.77 ± 0.73 (n=3) | 94.38 (n=1) | 83.88 ± 7.48 (n=3) |
| dropedge | 94.66 ± 0.55 (n=4) | 90.13 (n=1) | 56.67 ± 175.23 (n=2) |
| gat | 94.15 ± 2.91 (n=2) | 91.08 ± 5.40 (n=2) | 44.12 ± 99.66 (n=2) |
| gcn |  | 85.20 ± 57.72 (n=2) | 70.16 ± 32.80 (n=2) |
| gcnii | 95.26 ± 7.06 (n=2) | 95.51 ± 1.87 (n=3) | 95.88 (n=1) |
| nhdp | 84.18 ± 24.06 (n=3) | 82.19 ± 14.11 (n=4) | 25.36 (n=1) |
| pairnorm | 94.84 ± 6.64 (n=2) | 94.35 ± 7.89 (n=2) | 91.93 ± 5.40 (n=2) |
| sgc | 86.67 ± 3.32 (n=2) |  | 25.36 (n=1) |

**pubmed** -- val

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 89.60 (n=1) | 90.04 (n=1) | 90.25 ± 3.38 (n=2) |
| arma | 89.66 (n=1) | 89.40 ± 7.73 (n=2) | 78.85 ± 26.14 (n=4) |
| dropedge | 89.73 (n=1) | 85.10 ± 2.74 (n=2) | 81.68 ± 1.97 (n=3) |
| gat | 88.13 (n=1) | 85.10 ± 3.38 (n=2) | 83.32 (n=1) |
| gcn | 89.48 ± 0.97 (n=2) | 84.51 ± 4.19 (n=2) |  |
| gcnii | 90.82 ± 0.00 (n=2) | 91.06 ± 0.81 (n=2) | 90.86 ± 1.13 (n=2) |
| graphunet | 88.86 ± 1.12 (n=3) |  |  |
| nhdp | 88.34 (n=1) | 87.89 ± 1.71 (n=3) | 88.25 ± 0.59 (n=4) |
| pairnorm | 88.39 (n=1) | 86.82 ± 1.29 (n=2) | 84.20 ± 1.29 (n=2) |
| sgc | 85.12 ± 6.44 (n=2) | 81.31 ± 1.93 (n=2) |  |

## timings.epoch_s_mean (seconds per training epoch (one thread))

**citeseer** -- timings.epoch_s_mean

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 0.30 ± 0.51 (n=2) | 0.26 ± 0.12 (n=2) | 0.30 ± 0.02 (n=2) |
| arma | 0.50 ± 0.13 (n=3) | 0.33 (n=1) | 0.79 ± 0.18 (n=3) |
| dropedge | 0.35 ± 0.09 (n=4) | 0.38 (n=1) | 0.41 ± 0.33 (n=2) |
| gat | 0.29 ± 0.66 (n=2) | 0.25 ± 0.03 (n=2) | 0.58 ± 2.17 (n=2) |
| gcn |  | 0.40 (n=1) | 0.27 (n=1) |
| gcnii | 0.20 (n=1) | 0.54 ± 0.20 (n=2) | 0.69 (n=1) |
| graphunet | 0.22 ± 0.01 (n=2) | 0.42 ± 0.10 (n=4) |  |
| nhdp | 0.21 (n=1) | 0.65 ± 0.52 (n=2) | 0.85 ± 0.55 (n=3) |
| pairnorm | 0.20 (n=1) | 0.38 ± 0.52 (n=2) | 0.57 (n=1) |
| sgc | 0.49 ± 0.45 (n=2) | 2.65 ± 5.23 (n=2) |  |

**cora** -- timings.epoch_s_mean

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 0.05 ± 0.10 (n=2) | 0.04 ± 0.02 (n=2) | 0.07 ± 0.00 (n=2) |
| arma | 0.24 ± 0.03 (n=3) | 0.16 (n=1) | 0.29 ± 0.04 (n=3) |
| dropedge | 0.07 ± 0.02 (n=4) | 0.09 (n=1) | 0.22 ± 0.29 (n=2) |
| gat | 0.11 ± 0.25 (n=2) | 0.15 ± 0.04 (n=2) | 0.34 ± 1.41 (n=2) |
| gcn |  | 0.12 (n=1) | 0.14 (n=1) |
| gcnii | 0.12 (n=1) | 0.25 ± 0.10 (n=2) | 0.19 (n=1) |
| graphunet | 0.08 ± 0.00 (n=2) | 0.30 ± 0.17 (n=4) |  |
| nhdp | 0.08 (n=1) | 0.15 ± 0.02 (n=2) | 1.03 ± 0.66 (n=3) |
| pairnorm | 0.09 (n=1) | 0.11 ± 0.12 (n=2) | 0.32 (n=1) |
| sgc | 0.19 ± 0.18 (n=2) | 0.96 ± 1.13 (n=2) |  |

**photo** -- timings.epoch_s_mean

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 0.20 ± 0.19 (n=2) | 0.23 ± 0.27 (n=2) | 0.64 ± 0.01 (n=2) |
| arma | 0.88 ± 0.17 (n=3) | 1.79 (n=1) | 2.52 ± 1.04 (n=3) |
| dropedge | 0.31 ± 0.07 (n=4) | 1.22 (n=1) | 4.27 ± 8.98 (n=2) |
| gat | 0.44 ± 1.26 (n=2) | 2.06 ± 3.78 (n=2) | 1.94 ± 6.77 (n=2) |
| gcn |  | 3.24 ± 0.25 (n=2) | 3.87 ± 3.21 (n=2) |
| gcnii | 0.79 ± 0.01 (n=2) | 3.59 ± 0.83 (n=3) | 7.75 (n=1) |
| nhdp | 0.66 ± 0.11 (n=3) | 0.99 ± 0.49 (n=4) | 7.52 (n=1) |
| pairnorm | 0.61 ± 0.58 (n=2) | 3.36 ± 11.28 (n=2) | 4.36 ± 5.03 (n=2) |
| sgc | 2.00 ± 4.31 (n=2) |  | 22.23 (n=1) |

**pubmed** -- timings.epoch_s_mean

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 0.27 (n=1) | 0.31 (n=1) | 0.46 ± 0.08 (n=2) |
| arma | 0.34 (n=1) | 1.19 ± 0.02 (n=2) | 1.77 ± 0.77 (n=4) |
| dropedge | 0.15 (n=1) | 0.43 ± 0.16 (n=2) | 1.61 ± 0.84 (n=3) |
| gat | 0.33 (n=1) | 0.62 ± 0.80 (n=2) | 2.76 (n=1) |
| gcn | 0.29 ± 0.02 (n=2) | 2.25 ± 5.47 (n=2) |  |
| gcnii | 0.84 ± 0.80 (n=2) | 0.87 ± 0.19 (n=2) | 4.57 ± 2.82 (n=2) |
| graphunet | 0.48 ± 0.33 (n=3) |  |  |
| nhdp | 0.74 (n=1) | 2.55 ± 0.33 (n=3) | 2.07 ± 0.91 (n=4) |
| pairnorm | 0.22 (n=1) | 2.88 ± 3.56 (n=2) | 2.58 ± 8.27 (n=2) |
| sgc | 0.56 ± 0.27 (n=2) | 3.10 ± 5.57 (n=2) |  |

## peak_rss_mb (peak resident memory of the run's process in MB)

**citeseer** -- peak_rss_mb

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 754.28 ± 6.87 (n=2) | 759.10 ± 4.94 (n=2) | 759.05 ± 3.08 (n=2) |
| arma | 801.87 ± 3.79 (n=3) | 820.00 (n=1) | 1033.33 ± 10.06 (n=3) |
| dropedge | 767.83 ± 1.88 (n=4) | 818.81 (n=1) | 849.61 ± 19.75 (n=2) |
| gat | 750.20 ± 10.45 (n=2) | 803.94 ± 0.27 (n=2) | 942.69 ± 15.88 (n=2) |
| gcn |  | 787.29 (n=1) | 860.02 (n=1) |
| gcnii | 746.82 (n=1) | 823.25 ± 4.81 (n=2) | 1034.46 (n=1) |
| graphunet | 1104.24 ± 974.43 (n=2) | 1846.85 ± 565.66 (n=4) |  |
| nhdp | 801.66 (n=1) | 1073.12 ± 14.29 (n=2) | 1208.99 ± 19.14 (n=3) |
| pairnorm | 744.66 (n=1) | 804.83 ± 27.12 (n=2) | 952.65 (n=1) |
| sgc | 1085.77 ± 1.91 (n=2) | 1084.90 ± 10.75 (n=2) |  |

**cora** -- peak_rss_mb

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 631.45 ± 9.68 (n=2) | 630.65 ± 8.76 (n=2) | 634.54 ± 12.26 (n=2) |
| arma | 679.44 ± 20.44 (n=3) | 736.72 (n=1) | 767.50 ± 15.97 (n=3) |
| dropedge | 632.05 ± 1.86 (n=4) | 655.85 (n=1) | 701.20 ± 9.18 (n=2) |
| gat | 641.13 ± 27.03 (n=2) | 721.67 ± 147.93 (n=2) | 959.73 ± 38.12 (n=2) |
| gcn |  | 659.00 (n=1) | 707.23 (n=1) |
| gcnii | 652.56 (n=1) | 688.49 ± 21.07 (n=2) | 723.79 (n=1) |
| graphunet | 1164.40 ± 771.75 (n=2) | 4561.06 ± 1817.26 (n=4) |  |
| nhdp | 664.25 (n=1) | 707.75 ± 34.45 (n=2) | 1383.18 ± 38.03 (n=3) |
| pairnorm | 637.06 (n=1) | 651.89 ± 29.93 (n=2) | 773.71 (n=1) |
| sgc | 750.96 ± 2.08 (n=2) | 776.98 ± 10.30 (n=2) |  |

**photo** -- peak_rss_mb

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 759.34 ± 42.29 (n=2) | 769.62 ± 77.28 (n=2) | 828.78 ± 46.90 (n=2) |
| arma | 936.33 ± 64.60 (n=3) | 1021.14 (n=1) | 1234.09 ± 165.77 (n=3) |
| dropedge | 782.94 ± 2.88 (n=4) | 865.15 (n=1) | 1095.86 ± 97.38 (n=2) |
| gat | 970.69 ± 16.73 (n=2) | 1621.33 ± 16.53 (n=2) | 3112.35 ± 308.45 (n=2) |
| gcn |  | 1063.58 ± 20.70 (n=2) | 1156.95 ± 28.49 (n=2) |
| gcnii | 945.97 ± 3.55 (n=2) | 1151.34 ± 13.07 (n=3) | 1676.54 (n=1) |
| nhdp | 1118.14 ± 12.16 (n=3) | 1469.33 ± 28.65 (n=4) | 3402.50 (n=1) |
| pairnorm | 928.65 ± 20.28 (n=2) | 1200.84 ± 102.74 (n=2) | 1379.39 ± 10.52 (n=2) |
| sgc | 2055.50 ± 11.29 (n=2) |  | 2076.66 (n=1) |

**pubmed** -- peak_rss_mb

| model | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 988.79 (n=1) | 1009.90 (n=1) | 1022.75 ± 175.88 (n=2) |
| arma | 992.65 (n=1) | 1370.02 ± 517.11 (n=2) | 1638.51 ± 50.87 (n=4) |
| dropedge | 997.50 (n=1) | 1044.81 ± 70.41 (n=2) | 1458.45 ± 25.30 (n=3) |
| gat | 1019.94 (n=1) | 1305.99 ± 357.98 (n=2) | 3417.67 (n=1) |
| gcn | 1003.49 ± 3.95 (n=2) | 1198.31 ± 6.15 (n=2) |  |
| gcnii | 1037.29 ± 15.56 (n=2) | 1206.38 ± 223.08 (n=2) | 2627.69 ± 240.72 (n=2) |
| graphunet | 9430.06 ± 4066.19 (n=3) |  |  |
| nhdp | 1305.27 (n=1) | 2589.10 ± 50.95 (n=3) | 2394.32 ± 53.75 (n=4) |
| pairnorm | 999.04 (n=1) | 1520.48 ± 51.49 (n=2) | 1978.91 ± 119.00 (n=2) |
| sgc | 1122.97 ± 1.94 (n=2) | 1117.83 ± 1.89 (n=2) |  |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 1fd4530ba4a8 | citeseer | arma | tuned | 10 | 0 |
| 7a497108f122 | citeseer | gat | tuned | 2 | 0 |
| 869fb0ff92e0 | citeseer | gcn | tuned | 2 | 0 |
| 91fc52d7ce46 | citeseer | gcn | tuned | 10 | 0 |
| b1bca89d44eb | citeseer | gcn | tuned | 30 | 0 |
| 61fe132f4351 | citeseer | gcnii | tuned | 30 | 0 |
| 7b3e9edbf34f | citeseer | graphunet | tuned | 2 | 0 |
| aa1eac0a4174 | citeseer | nhdp | tuned | 2 | 0 |
| a9998b603772 | citeseer | nhdp | tuned | 10 | 0 |
| d9f950c9bbb2 | citeseer | nhdp | tuned | 30 | 0 |
| 7c50450d701e | citeseer | pairnorm | tuned | 2 | 0 |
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
| d79a2111e6ff | photo | gcnii | tuned | 30 | 0 |
| d88030aca405 | photo | pairnorm | tuned | 10 | 0 |
| 1a6b1c1500e2 | photo | sgc | tuned | 10 | 0 |
| e32e30477ada | photo | sgc | tuned | 30 | 0 |
| 2cf9e9601215 | pubmed | appnp | tuned | 2 | 0 |
| 384e867496f0 | pubmed | arma | tuned | 2 | 0 |
| 89a38e773a7c | pubmed | arma | tuned | 10 | 0 |
| c5b4225848e1 | pubmed | dropedge | tuned | 2 | 0 |
| b28d7774128c | pubmed | dropedge | tuned | 10 | 0 |
| 76f998854957 | pubmed | dropedge | tuned | 30 | 0 |
| a88f3b65e93c | pubmed | gat | tuned | 2 | 0 |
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
| e94540631b46 | cora | arma | tuned | 10 | 1 |
| 0426ee385c91 | cora | gat | tuned | 2 | 1 |
| 105b614a4a3e | cora | gcn | tuned | 2 | 1 |
| 00aa85a545b8 | cora | gcn | tuned | 10 | 1 |
| 8251483e4d1a | cora | gcn | tuned | 30 | 1 |
| a3761ab7eb35 | cora | gcnii | tuned | 30 | 1 |
| 52496bd10c37 | cora | graphunet | tuned | 2 | 1 |
| 2de71324aa85 | cora | nhdp | tuned | 2 | 1 |
| 021003254a08 | cora | nhdp | tuned | 10 | 1 |
| 8d7746e34843 | cora | nhdp | tuned | 30 | 1 |
| d995d78e808f | cora | pairnorm | tuned | 2 | 1 |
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
| 3705f1fe0069 | pubmed | nhdp | tuned | 2 | 1 |
| 17cb36c97e9f | pubmed | pairnorm | tuned | 30 | 1 |
| d0fec85a4deb | pubmed | sgc | tuned | 30 | 1 |
| a718b7e5266f | citeseer | appnp | tuned | 2 | 2 |
| 4e8dc9e36f61 | citeseer | appnp | tuned | 10 | 2 |
| 584ae6c54c37 | citeseer | arma | tuned | 10 | 2 |
| 7a2ef27603b3 | citeseer | arma | tuned | 30 | 2 |
| 2b11fdceece8 | citeseer | dropedge | tuned | 10 | 2 |
| d844152ac7e9 | citeseer | dropedge | tuned | 30 | 2 |
| e59ae99ec386 | citeseer | gat | tuned | 2 | 2 |
| 148f26626baf | citeseer | gat | tuned | 10 | 2 |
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
| a73444be21f6 | photo | arma | tuned | 10 | 2 |
| ae70b35547d1 | photo | gat | tuned | 2 | 2 |
| 10b1e18ea1a6 | photo | gcn | tuned | 2 | 2 |
| 9192d397c52b | photo | gcn | tuned | 10 | 2 |
| ef554d8e8f14 | photo | gcn | tuned | 30 | 2 |
| 934d9035aa1c | photo | gcnii | tuned | 30 | 2 |
| a1395f16f9af | photo | nhdp | tuned | 2 | 2 |
| d9c041ca1ee7 | photo | nhdp | tuned | 30 | 2 |
| c97233861ecd | photo | pairnorm | tuned | 2 | 2 |
| 4faf18d45ad4 | photo | pairnorm | tuned | 10 | 2 |
| 364614ad7e7f | photo | pairnorm | tuned | 30 | 2 |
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
| a7541837cca3 | citeseer | nhdp | tuned | 2 | 3 |
| 7cc573489392 | citeseer | pairnorm | tuned | 30 | 3 |
| 8827f6e5501d | citeseer | sgc | tuned | 30 | 3 |
| 6c5e2e51dd8d | cora | appnp | tuned | 2 | 3 |
| 8f041d51870b | cora | appnp | tuned | 10 | 3 |
| 46f729d20e76 | cora | arma | tuned | 10 | 3 |
| 02e134f15a05 | cora | arma | tuned | 30 | 3 |
| b935b119c7b7 | cora | dropedge | tuned | 10 | 3 |
| 902ad1a05bf0 | cora | dropedge | tuned | 30 | 3 |
| 725a762f4564 | cora | gat | tuned | 2 | 3 |
| 2b287eec5e08 | cora | gat | tuned | 10 | 3 |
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
| 0b106715a4aa | pubmed | dropedge | tuned | 2 | 3 |
| b040166dcbcd | pubmed | gat | tuned | 30 | 3 |
| b0093c36ee9c | pubmed | gcn | tuned | 30 | 3 |
| 3877507b4ea7 | pubmed | gcnii | tuned | 2 | 3 |
| 67934dba276d | pubmed | gcnii | tuned | 10 | 3 |
| 0170aeb52425 | pubmed | nhdp | tuned | 2 | 3 |
| 2910084892d5 | pubmed | nhdp | tuned | 10 | 3 |
| fd989deb57e5 | pubmed | pairnorm | tuned | 2 | 3 |
| c52421bd00e7 | pubmed | pairnorm | tuned | 10 | 3 |
| 489735635d0e | pubmed | pairnorm | tuned | 30 | 3 |
| 3b269c4654bf | pubmed | sgc | tuned | 2 | 3 |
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
| fe09edd5a75a | cora | nhdp | tuned | 2 | 4 |
| dde343e32785 | cora | pairnorm | tuned | 30 | 4 |
| 72704018e3e9 | cora | sgc | tuned | 30 | 4 |
| cf991534d27b | photo | appnp | tuned | 2 | 4 |
| 1c26ee546952 | photo | appnp | tuned | 10 | 4 |
| 17c832fecd7b | photo | arma | tuned | 10 | 4 |
| 573283eb1407 | photo | arma | tuned | 30 | 4 |
| 0df3499f5898 | photo | dropedge | tuned | 10 | 4 |
| 83b92bacee05 | photo | dropedge | tuned | 30 | 4 |
| 1ab5e8eb5bae | photo | gat | tuned | 2 | 4 |
| 8ef606557956 | photo | gat | tuned | 10 | 4 |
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
| 188c65899065 | citeseer | dropedge | tuned | 10 | 5 |
| 4dc2738f62f4 | citeseer | gcn | tuned | 2 | 5 |
| 43745a45f35a | citeseer | gcnii | tuned | 2 | 5 |
| 6701e8899a6d | citeseer | gcnii | tuned | 10 | 5 |
| 8d1e73541096 | citeseer | gcnii | tuned | 30 | 5 |
| 6563b5cf0db5 | citeseer | nhdp | tuned | 2 | 5 |
| 4560aa4aa16f | citeseer | nhdp | tuned | 10 | 5 |
| f06f157fb41a | citeseer | pairnorm | tuned | 2 | 5 |
| f6942ceacf18 | citeseer | pairnorm | tuned | 10 | 5 |
| 32c2794bf6cf | citeseer | pairnorm | tuned | 30 | 5 |
| 4222bf1169d9 | citeseer | sgc | tuned | 2 | 5 |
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
| e9f4720e99cf | photo | nhdp | tuned | 30 | 5 |
| c0473f06f4f0 | photo | sgc | tuned | 10 | 5 |
| 7a15ff13d509 | pubmed | appnp | tuned | 10 | 5 |
| 9df1ba497118 | pubmed | appnp | tuned | 30 | 5 |
| d774db4e7051 | pubmed | arma | tuned | 2 | 5 |
| 4632d80e2f59 | pubmed | dropedge | tuned | 2 | 5 |
| c3711cd63027 | pubmed | dropedge | tuned | 10 | 5 |
| 4168ca0f1d78 | pubmed | gat | tuned | 2 | 5 |
| e0941b0111dc | pubmed | gat | tuned | 10 | 5 |
| e728e17ac913 | pubmed | gat | tuned | 30 | 5 |
| 3e3cd9ccd12e | pubmed | gcn | tuned | 2 | 5 |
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
| 45082f5c3e37 | cora | dropedge | tuned | 10 | 6 |
| f00690cffc74 | cora | gcn | tuned | 2 | 6 |
| baf92ba4b880 | cora | gcnii | tuned | 2 | 6 |
| 11279b6f04d5 | cora | gcnii | tuned | 10 | 6 |
| f3afd8cf69bd | cora | gcnii | tuned | 30 | 6 |
| 9bb393673ec2 | cora | nhdp | tuned | 2 | 6 |
| c3cdac208264 | cora | nhdp | tuned | 10 | 6 |
| a5c6bfed453d | cora | pairnorm | tuned | 2 | 6 |
| 527bde1a500b | cora | pairnorm | tuned | 10 | 6 |
| 6db45167f298 | cora | pairnorm | tuned | 30 | 6 |
| da0673e73ff1 | cora | sgc | tuned | 2 | 6 |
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
| ae6b3f9d0e8b | pubmed | pairnorm | tuned | 2 | 6 |
| e95df209741f | pubmed | sgc | tuned | 30 | 6 |
| a7e8940c185e | citeseer | appnp | tuned | 30 | 7 |
| bfa5448c2711 | citeseer | arma | tuned | 2 | 7 |
| f51b7d6f5a95 | citeseer | arma | tuned | 10 | 7 |
| 7993bdf833ef | citeseer | dropedge | tuned | 10 | 7 |
| 23c7ee7a95aa | citeseer | dropedge | tuned | 30 | 7 |
| 2fe6444f1026 | citeseer | gat | tuned | 10 | 7 |
| 57dfc75d661f | citeseer | gat | tuned | 30 | 7 |
| f35e1df3ed21 | citeseer | gcn | tuned | 2 | 7 |
| f83b74a3899e | citeseer | gcn | tuned | 10 | 7 |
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
| 17fd719f11e7 | photo | dropedge | tuned | 10 | 7 |
| adfb1cbc5e2e | photo | gcn | tuned | 2 | 7 |
| 2e7d19319f9d | photo | gcnii | tuned | 2 | 7 |
| 7dd89da299de | photo | gcnii | tuned | 10 | 7 |
| 5b1d79998cdf | photo | gcnii | tuned | 30 | 7 |
| 97fc1f41b0c7 | photo | nhdp | tuned | 30 | 7 |
| 158d2d100978 | photo | pairnorm | tuned | 2 | 7 |
| ac9696a90740 | photo | pairnorm | tuned | 30 | 7 |
| 82401ad503f6 | photo | sgc | tuned | 2 | 7 |
| 937e7fbafc8e | photo | sgc | tuned | 10 | 7 |
| 86585c82d440 | photo | sgc | tuned | 30 | 7 |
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
| aadfe1998946 | citeseer | pairnorm | tuned | 2 | 8 |
| ab481123932a | citeseer | sgc | tuned | 30 | 8 |
| 56f524b2b1c9 | cora | appnp | tuned | 30 | 8 |
| 6257f976f04d | cora | arma | tuned | 2 | 8 |
| a3816d094e62 | cora | arma | tuned | 10 | 8 |
| 100e7e24fa12 | cora | dropedge | tuned | 10 | 8 |
| cbcd99d1e5ee | cora | dropedge | tuned | 30 | 8 |
| 5b891eb2c7fb | cora | gat | tuned | 10 | 8 |
| 49cacaa48aaf | cora | gat | tuned | 30 | 8 |
| 35a24f4cdbe6 | cora | gcn | tuned | 2 | 8 |
| 64e2111570a7 | cora | gcn | tuned | 10 | 8 |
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
| f16a600e5334 | pubmed | gat | tuned | 2 | 8 |
| e63d643b297c | pubmed | gcn | tuned | 30 | 8 |
| 84eb968c720f | pubmed | gcnii | tuned | 30 | 8 |
| 86b1b9cee545 | pubmed | graphunet | tuned | 2 | 8 |
| 033ca70fbdb9 | pubmed | nhdp | tuned | 2 | 8 |
| ec4f8eb0979e | pubmed | pairnorm | tuned | 2 | 8 |
| 7521f0e49553 | pubmed | pairnorm | tuned | 10 | 8 |
| 30266a95e0ba | pubmed | sgc | tuned | 2 | 8 |
| 1ae7438c24aa | pubmed | sgc | tuned | 10 | 8 |
| 3759332c6cd6 | pubmed | sgc | tuned | 30 | 8 |
| 116ee0e59eeb | citeseer | appnp | tuned | 2 | 9 |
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
| d52cc2200334 | cora | pairnorm | tuned | 2 | 9 |
| 2818f77585f9 | cora | sgc | tuned | 30 | 9 |
| 88b3a0736902 | photo | appnp | tuned | 30 | 9 |
| f760c76ffaf2 | photo | arma | tuned | 2 | 9 |
| c064c946869c | photo | arma | tuned | 10 | 9 |
| 0058f45a874a | photo | dropedge | tuned | 10 | 9 |
| b64ac5ef7afa | photo | dropedge | tuned | 30 | 9 |
| 7e41004e9647 | photo | gat | tuned | 10 | 9 |
| 93b2fa5c01d9 | photo | gat | tuned | 30 | 9 |
| 3cd80e7b9a37 | photo | gcn | tuned | 2 | 9 |
| b977a51fa165 | photo | gcn | tuned | 10 | 9 |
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
