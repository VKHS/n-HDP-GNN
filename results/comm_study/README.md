# comm_study

Sweep `configs/comm_study.toml`: 1620 runs expected, 340 completed, 0 failed, 1280 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 66270525eaf5bd3cbaf19a7238233ef6655d5546, 7437ee83b995f2c576f38cf6bec2ea1bd9bc329a

## test (accuracy in %)

**citeseer / community** -- test

| tag | 4 |
|---|---|
| gat-drop | 79.07 (n=1) |
| gat-halo | 78.61 (n=1) |
| gcn-drop | 79.52 (n=1) |
| gcn-halo | 79.22 (n=1) |
| gcnii-drop | 74.55 ± 13.40 (n=2) |
| gcnii-halo | 77.26 (n=1) |
| nhdp | 73.64 (n=1) |
| nhdp-louvain | 72.89 (n=1) |
| nhdp-nogate | 72.44 (n=1) |

**citeseer / metis** -- test

| tag | 2 |
|---|---|
| gat-drop | 72.14 (n=1) |
| gat-halo | 71.84 (n=1) |
| gcn-drop | 72.14 (n=1) |
| gcn-halo | 72.14 (n=1) |
| gcnii-drop | 72.89 (n=1) |
| gcnii-halo | 73.34 (n=1) |
| nhdp | 72.89 (n=1) |

**citeseer / random** -- test

| tag | 2 | 14 |
|---|---|---|
| gat-drop |  | 73.95 (n=1) |
| gat-halo |  | 77.26 (n=1) |
| gcn-drop |  | 74.10 (n=1) |
| gcn-halo |  | 77.86 (n=1) |
| gcnii-drop |  | 71.84 (n=1) |
| gcnii-halo |  | 76.05 ± 19.14 (n=2) |
| nhdp | 74.25 (n=1) | 71.84 (n=1) |
| nhdp-louvain | 73.49 (n=1) | 72.89 (n=1) |
| nhdp-nogate | 75.45 (n=1) | 73.19 (n=1) |

**computers / community** -- test

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| gat-drop | 88.25 (n=1) | 88.40 (n=1) | 88.33 (n=1) | 87.93 (n=1) |
| gat-halo | 88.07 (n=1) | 87.82 (n=1) | 87.89 (n=1) | 87.82 (n=1) |
| gcn-drop | 85.82 (n=1) | 86.33 (n=1) | 85.53 (n=1) | 86.40 (n=1) |
| gcn-halo | 84.36 (n=1) | 83.53 (n=1) | 84.44 (n=1) | 82.95 (n=1) |
| gcnii-drop | 85.75 (n=1) | 87.24 (n=1) | 87.31 (n=1) | 87.31 (n=1) |
| gcnii-halo | 84.00 (n=1) | 86.00 (n=1) | 84.15 (n=1) | 84.29 (n=1) |
| nhdp | 88.18 (n=1) | 89.27 (n=1) | 88.65 (n=1) | 88.98 (n=1) |
| nhdp-louvain | 91.38 (n=1) | 90.76 (n=1) | 90.51 (n=1) | 90.84 (n=1) |
| nhdp-nogate | 91.49 (n=1) | 90.69 (n=1) | 91.56 (n=1) | 90.47 (n=1) |

**computers / metis** -- test

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| gat-drop | 87.56 (n=1) | 87.85 (n=1) | 88.04 (n=1) | 88.62 (n=1) |
| gat-halo | 87.75 (n=1) | 88.00 (n=1) | 87.96 (n=1) | 88.18 (n=1) |
| gcn-drop | 84.25 (n=1) | 85.02 (n=1) | 85.13 (n=1) | 86.62 (n=1) |
| gcn-halo | 84.91 (n=1) | 84.95 (n=1) | 84.91 (n=1) | 83.09 (n=1) |
| gcnii-drop | 87.67 (n=1) | 85.49 (n=1) | 86.91 ± 15.25 (n=2) | 86.87 (n=1) |
| gcnii-halo | 86.33 (n=1) | 84.80 (n=1) | 83.96 (n=1) | 86.25 (n=1) |
| nhdp | 88.22 (n=1) | 88.62 (n=1) | 88.42 ± 3.00 (n=2) | 88.98 (n=1) |
| nhdp-louvain | 91.24 (n=1) | 91.02 (n=1) | 90.75 ± 8.09 (n=2) | 90.47 (n=1) |
| nhdp-nogate | 91.13 (n=1) | 91.13 (n=1) | 91.05 ± 5.54 (n=2) | 91.09 (n=1) |

**computers / random** -- test

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| gat-drop | 85.89 (n=1) | 84.00 ± 4.16 (n=2) | 82.33 (n=1) | 81.05 (n=1) |
| gat-halo | 88.04 (n=1) | 87.95 ± 0.69 (n=2) | 88.15 (n=1) | 88.07 (n=1) |
| gcn-drop | 83.42 (n=1) | 82.27 ± 2.08 (n=2) | 82.04 (n=1) | 81.56 (n=1) |
| gcn-halo | 84.69 (n=1) | 84.60 ± 6.70 (n=2) | 85.02 (n=1) | 84.73 (n=1) |
| gcnii-drop | 85.93 (n=1) | 83.22 ± 8.09 (n=2) | 80.98 (n=1) | 78.47 (n=1) |
| gcnii-halo | 85.78 (n=1) | 86.95 ± 8.78 (n=2) | 85.31 (n=1) | 86.29 (n=1) |
| nhdp | 87.20 (n=1) | 85.95 ± 1.64 (n=3) | 85.93 (n=1) | 85.96 (n=1) |
| nhdp-louvain | 89.49 (n=1) | 89.05 ± 4.62 (n=2) | 87.49 (n=1) | 86.51 (n=1) |
| nhdp-nogate | 89.67 (n=1) | 89.07 ± 8.09 (n=2) | 88.80 (n=1) | 86.22 (n=1) |

**cora / community** -- test

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| gat-drop | 87.78 (n=1) | 87.96 (n=1) | 85.65 ± 20.00 (n=2) | 87.04 (n=1) |
| gat-halo | 89.44 (n=1) | 89.44 (n=1) | 88.70 ± 9.41 (n=2) | 89.44 (n=1) |
| gcn-drop | 87.78 (n=1) | 87.78 (n=1) | 85.93 ± 9.41 (n=2) | 86.85 (n=1) |
| gcn-halo | 88.70 (n=1) | 88.52 (n=1) | 88.06 ± 5.88 (n=2) | 88.89 (n=1) |
| gcnii-drop | 88.15 (n=1) | 87.59 (n=1) | 86.20 ± 12.94 (n=2) | 87.22 (n=1) |
| gcnii-halo | 88.52 (n=1) | 88.70 (n=1) | 87.78 ± 7.06 (n=2) | 88.70 (n=1) |
| nhdp | 80.00 (n=1) | 82.22 (n=1) | 81.85 ± 7.06 (n=2) | 82.41 (n=1) |
| nhdp-louvain | 87.22 (n=1) | 86.11 (n=1) | 84.26 ± 14.12 (n=2) | 85.37 (n=1) |
| nhdp-nogate | 87.04 (n=1) | 85.93 (n=1) | 85.49 ± 4.54 (n=3) | 86.67 (n=1) |

**cora / metis** -- test

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| gat-drop | 89.07 (n=1) | 86.20 ± 12.94 (n=2) | 87.78 (n=1) | 87.59 (n=1) |
| gat-halo | 88.89 (n=1) | 87.41 ± 16.47 (n=2) | 89.07 (n=1) | 88.33 (n=1) |
| gcn-drop | 87.96 (n=1) | 86.57 ± 12.94 (n=2) | 87.04 (n=1) | 87.04 (n=1) |
| gcn-halo | 88.52 (n=1) | 87.50 ± 10.59 (n=2) | 87.96 (n=1) | 88.15 (n=1) |
| gcnii-drop | 88.70 (n=1) | 85.93 ± 14.12 (n=2) | 87.22 (n=1) | 88.15 (n=1) |
| gcnii-halo | 87.78 (n=1) | 87.13 ± 17.65 (n=2) | 87.78 (n=1) | 88.70 (n=1) |
| nhdp | 80.56 (n=1) | 80.83 ± 8.24 (n=2) | 81.85 (n=1) | 82.96 (n=1) |
| nhdp-louvain | 87.04 (n=1) | 85.19 ± 16.47 (n=2) | 85.74 (n=1) | 84.81 (n=1) |
| nhdp-nogate | 88.52 (n=1) | 85.56 ± 11.77 (n=2) | 86.30 (n=1) | 86.30 (n=1) |

**cora / random** -- test

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| gat-drop | 84.81 (n=1) | 79.81 (n=1) | 79.26 (n=1) | 75.93 (n=1) |
| gat-halo | 88.52 (n=1) | 88.70 (n=1) | 88.52 (n=1) | 88.70 (n=1) |
| gcn-drop | 84.07 (n=1) | 80.74 (n=1) | 79.81 (n=1) | 76.48 (n=1) |
| gcn-halo | 87.04 ± 18.82 (n=2) | 88.15 (n=1) | 88.52 (n=1) | 88.70 (n=1) |
| gcnii-drop | 83.33 (n=1) | 79.81 (n=1) | 78.52 (n=1) | 77.59 (n=1) |
| gcnii-halo | 88.15 (n=1) | 88.70 (n=1) | 88.52 (n=1) | 87.41 (n=1) |
| nhdp | 78.33 (n=1) | 76.30 (n=1) | 77.04 (n=1) | 75.56 (n=1) |
| nhdp-louvain | 82.78 (n=1) | 80.19 (n=1) | 80.37 (n=1) | 78.52 (n=1) |
| nhdp-nogate | 83.70 (n=1) | 80.37 (n=1) | 78.52 (n=1) | 77.59 (n=1) |

**photo / community** -- test

| tag | 2 | 14 |
|---|---|---|
| gat-drop | 92.81 (n=1) | 92.35 (n=1) |
| gat-halo | 93.13 (n=1) | 93.13 (n=1) |
| gcn-drop | 93.00 (n=1) | 91.43 (n=1) |
| gcn-halo | 92.74 (n=1) | 92.41 (n=1) |
| gcnii-drop | 93.72 (n=1) | 92.41 (n=1) |
| gcnii-halo | 93.46 (n=1) | 93.79 (n=1) |
| nhdp | 93.39 (n=1) | 92.15 (n=1) |
| nhdp-louvain | 93.85 (n=1) | 92.28 (n=1) |
| nhdp-nogate | 94.44 (n=1) | 93.13 ± 7.48 (n=2) |

**photo / metis** -- test

| tag | 8 |
|---|---|
| gat-drop | 91.69 (n=1) |
| gat-halo | 92.81 (n=1) |
| gcn-drop | 91.69 (n=1) |
| gcn-halo | 91.43 (n=1) |
| gcnii-drop | 92.28 (n=1) |
| gcnii-halo | 91.96 (n=1) |
| nhdp | 93.26 (n=1) |
| nhdp-louvain | 92.41 (n=1) |
| nhdp-nogate | 93.39 (n=1) |

**photo / random** -- test

| tag | 4 | 8 |
|---|---|---|
| gcn-halo | 91.82 (n=1) |  |
| nhdp-louvain |  | 90.84 (n=1) |

**pubmed / community** -- test

| tag | 2 |
|---|---|
| gat-drop | 86.41 (n=1) |
| gat-halo | 86.43 (n=1) |
| gcn-drop | 87.85 (n=1) |
| gcn-halo | 87.78 (n=1) |

**pubmed / metis** -- test

| tag | 2 | 14 |
|---|---|---|
| gat-drop | 86.38 (n=1) | 87.14 (n=1) |
| gat-halo |  | 87.24 (n=1) |
| gcn-drop |  | 87.69 ± 2.09 (n=2) |
| gcn-halo |  | 87.55 (n=1) |
| gcnii-drop | 88.36 (n=1) | 88.82 (n=1) |
| gcnii-halo | 89.09 (n=1) | 89.17 (n=1) |
| nhdp | 87.93 (n=1) | 88.26 (n=1) |
| nhdp-louvain | 87.47 (n=1) | 88.00 (n=1) |
| nhdp-nogate | 87.52 (n=1) | 88.11 (n=1) |

**pubmed / random** -- test

| tag | 8 |
|---|---|
| gat-drop | 86.51 (n=1) |
| gat-halo | 87.03 ± 4.03 (n=2) |
| gcn-drop | 87.47 (n=1) |
| gcn-halo | 88.61 (n=1) |
| gcnii-drop | 87.57 (n=1) |
| gcnii-halo | 89.30 (n=1) |
| nhdp | 87.19 (n=1) |
| nhdp-louvain | 87.09 (n=1) |
| nhdp-nogate | 87.22 (n=1) |

## systems.bytes_per_step_sent_per_rank (KiB that a rank sends per training step: the gradient all-reduce (ring estimate) plus, for the halo arms, the halo exchange)

**citeseer / community** -- systems.bytes_per_step_sent_per_rank

| tag | 4 |
|---|---|
| gat-drop | 1392.11 (n=1) |
| gat-halo | 1439.23 (n=1) |
| gcn-drop | 1391.29 (n=1) |
| gcn-halo | 1438.41 (n=1) |
| gcnii-drop | 1439.29 ± 0.00 (n=2) |
| gcnii-halo | 1486.41 (n=1) |
| nhdp | 1542.79 (n=1) |
| nhdp-louvain | 1542.79 (n=1) |
| nhdp-nogate | 1542.79 (n=1) |

**citeseer / metis** -- systems.bytes_per_step_sent_per_rank

| tag | 2 |
|---|---|
| gat-drop | 928.07 (n=1) |
| gat-halo | 940.82 (n=1) |
| gcn-drop | 927.52 (n=1) |
| gcn-halo | 940.27 (n=1) |
| gcnii-drop | 959.52 (n=1) |
| gcnii-halo | 972.27 (n=1) |
| nhdp | 1028.52 (n=1) |

**citeseer / random** -- systems.bytes_per_step_sent_per_rank

| tag | 2 | 14 |
|---|---|---|
| gat-drop |  | 1723.56 (n=1) |
| gat-halo |  | 1981.13 (n=1) |
| gcn-drop |  | 1722.54 (n=1) |
| gcn-halo |  | 1980.11 (n=1) |
| gcnii-drop |  | 1781.97 (n=1) |
| gcnii-halo |  | 2039.45 ± 1.13 (n=2) |
| nhdp | 1028.52 (n=1) | 1910.11 (n=1) |
| nhdp-louvain | 1028.52 (n=1) | 1910.11 (n=1) |
| nhdp-nogate | 1028.52 (n=1) | 1910.11 (n=1) |

**computers / community** -- systems.bytes_per_step_sent_per_rank

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| gat-drop | 195.12 (n=1) | 292.68 (n=1) | 341.46 (n=1) | 362.36 (n=1) |
| gat-halo | 1678.87 (n=1) | 2322.05 (n=1) | 1661.83 (n=1) | 1540.93 (n=1) |
| gcn-drop | 194.54 (n=1) | 291.81 (n=1) | 340.44 (n=1) | 361.29 (n=1) |
| gcn-halo | 1678.29 (n=1) | 2321.18 (n=1) | 1660.82 (n=1) | 1539.86 (n=1) |
| gcnii-drop | 226.54 (n=1) | 339.81 (n=1) | 396.44 (n=1) | 420.72 (n=1) |
| gcnii-halo | 1710.29 (n=1) | 2369.18 (n=1) | 1716.82 (n=1) | 1599.29 (n=1) |
| nhdp | 295.54 (n=1) | 443.31 (n=1) | 517.19 (n=1) | 548.86 (n=1) |
| nhdp-louvain | 295.54 (n=1) | 443.31 (n=1) | 517.19 (n=1) | 548.86 (n=1) |
| nhdp-nogate | 295.54 (n=1) | 443.31 (n=1) | 517.19 (n=1) | 548.86 (n=1) |

**computers / metis** -- systems.bytes_per_step_sent_per_rank

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| gat-drop | 195.12 (n=1) | 292.68 (n=1) | 341.46 (n=1) | 362.36 (n=1) |
| gat-halo | 1403.12 (n=1) | 1733.93 (n=1) | 1668.08 (n=1) | 1487.82 (n=1) |
| gcn-drop | 194.54 (n=1) | 291.81 (n=1) | 340.44 (n=1) | 361.29 (n=1) |
| gcn-halo | 1402.54 (n=1) | 1733.06 (n=1) | 1667.07 (n=1) | 1486.75 (n=1) |
| gcnii-drop | 226.54 (n=1) | 339.81 (n=1) | 396.44 ± 0.00 (n=2) | 420.72 (n=1) |
| gcnii-halo | 1434.54 (n=1) | 1781.06 (n=1) | 1723.07 (n=1) | 1546.18 (n=1) |
| nhdp | 295.54 (n=1) | 443.31 (n=1) | 517.19 ± 0.00 (n=2) | 548.86 (n=1) |
| nhdp-louvain | 295.54 (n=1) | 443.31 (n=1) | 517.19 ± 0.00 (n=2) | 548.86 (n=1) |
| nhdp-nogate | 295.54 (n=1) | 443.31 (n=1) | 517.19 ± 0.00 (n=2) | 548.86 (n=1) |

**computers / random** -- systems.bytes_per_step_sent_per_rank

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| gat-drop | 195.12 (n=1) | 292.68 ± 0.00 (n=2) | 341.46 (n=1) | 362.36 (n=1) |
| gat-halo | 3473.37 (n=1) | 4955.49 ± 10.32 (n=2) | 5219.96 (n=1) | 4851.86 (n=1) |
| gcn-drop | 194.54 (n=1) | 291.81 ± 0.00 (n=2) | 340.44 (n=1) | 361.29 (n=1) |
| gcn-halo | 3472.79 (n=1) | 4954.62 ± 10.32 (n=2) | 5218.94 (n=1) | 4850.79 (n=1) |
| gcnii-drop | 226.54 (n=1) | 339.81 ± 0.00 (n=2) | 396.44 (n=1) | 420.72 (n=1) |
| gcnii-halo | 3504.79 (n=1) | 5002.62 ± 10.32 (n=2) | 5274.94 (n=1) | 4910.22 (n=1) |
| nhdp | 295.54 (n=1) | 443.31 ± 0.00 (n=3) | 517.19 (n=1) | 548.86 (n=1) |
| nhdp-louvain | 295.54 (n=1) | 443.31 ± 0.00 (n=2) | 517.19 (n=1) | 548.86 (n=1) |
| nhdp-nogate | 295.54 (n=1) | 443.31 ± 0.00 (n=2) | 517.19 (n=1) | 548.86 (n=1) |

**cora / community** -- systems.bytes_per_step_sent_per_rank

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| gat-drop | 360.83 (n=1) | 541.25 (n=1) | 631.46 ± 0.00 (n=2) | 670.12 (n=1) |
| gat-halo | 472.33 (n=1) | 634.37 (n=1) | 688.42 ± 12.31 (n=2) | 712.01 (n=1) |
| gcn-drop | 360.28 (n=1) | 540.42 (n=1) | 630.49 ± 0.00 (n=2) | 669.09 (n=1) |
| gcn-halo | 471.78 (n=1) | 633.54 (n=1) | 687.45 ± 12.31 (n=2) | 710.98 (n=1) |
| gcnii-drop | 392.28 (n=1) | 588.42 (n=1) | 686.49 ± 0.00 (n=2) | 728.52 (n=1) |
| gcnii-halo | 503.78 (n=1) | 681.54 (n=1) | 743.45 ± 12.31 (n=2) | 770.41 (n=1) |
| nhdp | 461.28 (n=1) | 691.92 (n=1) | 807.24 ± 0.00 (n=2) | 856.66 (n=1) |
| nhdp-louvain | 461.28 (n=1) | 691.92 (n=1) | 807.24 ± 0.00 (n=2) | 856.66 (n=1) |
| nhdp-nogate | 461.28 (n=1) | 691.92 (n=1) | 807.24 ± 0.00 (n=3) | 856.66 (n=1) |

**cora / metis** -- systems.bytes_per_step_sent_per_rank

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| gat-drop | 360.83 (n=1) | 541.25 ± 0.00 (n=2) | 631.46 (n=1) | 670.12 (n=1) |
| gat-halo | 429.08 (n=1) | 600.75 ± 0.00 (n=2) | 679.33 (n=1) | 708.33 (n=1) |
| gcn-drop | 360.28 (n=1) | 540.42 ± 0.00 (n=2) | 630.49 (n=1) | 669.09 (n=1) |
| gcn-halo | 428.53 (n=1) | 599.92 ± 0.00 (n=2) | 678.36 (n=1) | 707.30 (n=1) |
| gcnii-drop | 392.28 (n=1) | 588.42 ± 0.00 (n=2) | 686.49 (n=1) | 728.52 (n=1) |
| gcnii-halo | 460.53 (n=1) | 647.92 ± 0.00 (n=2) | 734.36 (n=1) | 766.73 (n=1) |
| nhdp | 461.28 (n=1) | 691.92 ± 0.00 (n=2) | 807.24 (n=1) | 856.66 (n=1) |
| nhdp-louvain | 461.28 (n=1) | 691.92 ± 0.00 (n=2) | 807.24 (n=1) | 856.66 (n=1) |
| nhdp-nogate | 461.28 (n=1) | 691.92 ± 0.00 (n=2) | 807.24 (n=1) | 856.66 (n=1) |

**cora / random** -- systems.bytes_per_step_sent_per_rank

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| gat-drop | 360.83 (n=1) | 541.25 (n=1) | 631.46 (n=1) | 670.12 (n=1) |
| gat-halo | 918.83 (n=1) | 1121.50 (n=1) | 1047.46 (n=1) | 954.51 (n=1) |
| gcn-drop | 360.28 (n=1) | 540.42 (n=1) | 630.49 (n=1) | 669.09 (n=1) |
| gcn-halo | 911.40 ± 87.36 (n=2) | 1120.67 (n=1) | 1046.49 (n=1) | 953.48 (n=1) |
| gcnii-drop | 392.28 (n=1) | 588.42 (n=1) | 686.49 (n=1) | 728.52 (n=1) |
| gcnii-halo | 950.28 (n=1) | 1168.67 (n=1) | 1102.49 (n=1) | 1012.91 (n=1) |
| nhdp | 461.28 (n=1) | 691.92 (n=1) | 807.24 (n=1) | 856.66 (n=1) |
| nhdp-louvain | 461.28 (n=1) | 691.92 (n=1) | 807.24 (n=1) | 856.66 (n=1) |
| nhdp-nogate | 461.28 (n=1) | 691.92 (n=1) | 807.24 (n=1) | 856.66 (n=1) |

**photo / community** -- systems.bytes_per_step_sent_per_rank

| tag | 2 | 14 |
|---|---|---|
| gat-drop | 189.09 (n=1) | 351.17 (n=1) |
| gat-halo | 867.09 (n=1) | 795.78 (n=1) |
| gcn-drop | 188.53 (n=1) | 350.13 (n=1) |
| gcn-halo | 866.53 (n=1) | 794.74 (n=1) |
| gcnii-drop | 220.53 (n=1) | 409.56 (n=1) |
| gcnii-halo | 898.53 (n=1) | 854.17 (n=1) |
| nhdp | 289.53 (n=1) | 537.70 (n=1) |
| nhdp-louvain | 289.53 (n=1) | 537.70 (n=1) |
| nhdp-nogate | 289.53 (n=1) | 537.70 ± 0.00 (n=2) |

**photo / metis** -- systems.bytes_per_step_sent_per_rank

| tag | 8 |
|---|---|
| gat-drop | 330.91 (n=1) |
| gat-halo | 850.10 (n=1) |
| gcn-drop | 329.93 (n=1) |
| gcn-halo | 849.12 (n=1) |
| gcnii-drop | 385.93 (n=1) |
| gcnii-halo | 905.12 (n=1) |
| nhdp | 506.68 (n=1) |
| nhdp-louvain | 506.68 (n=1) |
| nhdp-nogate | 506.68 (n=1) |

**photo / random** -- systems.bytes_per_step_sent_per_rank

| tag | 4 | 8 |
|---|---|---|
| gcn-halo | 2881.67 (n=1) |  |
| nhdp-louvain |  | 506.68 (n=1) |

**pubmed / community** -- systems.bytes_per_step_sent_per_rank

| tag | 2 |
|---|---|
| gat-drop | 126.54 (n=1) |
| gat-halo | 957.04 (n=1) |
| gcn-drop | 126.01 (n=1) |
| gcn-halo | 956.51 (n=1) |

**pubmed / metis** -- systems.bytes_per_step_sent_per_rank

| tag | 2 | 14 |
|---|---|---|
| gat-drop | 126.54 (n=1) | 234.99 (n=1) |
| gat-halo |  | 557.71 (n=1) |
| gcn-drop |  | 234.02 ± 0.00 (n=2) |
| gcn-halo |  | 544.84 (n=1) |
| gcnii-drop | 158.01 (n=1) | 293.45 (n=1) |
| gcnii-halo | 590.51 (n=1) | 616.16 (n=1) |
| nhdp | 227.01 (n=1) | 421.59 (n=1) |
| nhdp-louvain | 227.01 (n=1) | 421.59 (n=1) |
| nhdp-nogate | 227.01 (n=1) | 421.59 (n=1) |

**pubmed / random** -- systems.bytes_per_step_sent_per_rank

| tag | 8 |
|---|---|
| gat-drop | 221.44 (n=1) |
| gat-halo | 2994.47 ± 99.66 (n=2) |
| gcn-drop | 220.52 (n=1) |
| gcn-halo | 3001.40 (n=1) |
| gcnii-drop | 276.52 (n=1) |
| gcnii-halo | 3041.71 (n=1) |
| nhdp | 397.27 (n=1) |
| nhdp-louvain | 397.27 (n=1) |
| nhdp-nogate | 397.27 (n=1) |

## systems.rho (share of the edges that the partition cuts)

**citeseer / community** -- systems.rho

| tag | 4 |
|---|---|
| gat-drop | 0.06 (n=1) |
| gat-halo | 0.06 (n=1) |
| gcn-drop | 0.06 (n=1) |
| gcn-halo | 0.06 (n=1) |
| gcnii-drop | 0.05 ± 0.10 (n=2) |
| gcnii-halo | 0.06 (n=1) |
| nhdp | 0.04 (n=1) |
| nhdp-louvain | 0.04 (n=1) |
| nhdp-nogate | 0.04 (n=1) |

**citeseer / metis** -- systems.rho

| tag | 2 |
|---|---|
| gat-drop | 0.01 (n=1) |
| gat-halo | 0.01 (n=1) |
| gcn-drop | 0.01 (n=1) |
| gcn-halo | 0.01 (n=1) |
| gcnii-drop | 0.01 (n=1) |
| gcnii-halo | 0.01 (n=1) |
| nhdp | 0.01 (n=1) |

**citeseer / random** -- systems.rho

| tag | 2 | 14 |
|---|---|---|
| gat-drop |  | 0.93 (n=1) |
| gat-halo |  | 0.93 (n=1) |
| gcn-drop |  | 0.93 (n=1) |
| gcn-halo |  | 0.93 (n=1) |
| gcnii-drop |  | 0.93 (n=1) |
| gcnii-halo |  | 0.93 ± 0.02 (n=2) |
| nhdp | 0.51 (n=1) | 0.93 (n=1) |
| nhdp-louvain | 0.51 (n=1) | 0.93 (n=1) |
| nhdp-nogate | 0.51 (n=1) | 0.93 (n=1) |

**computers / community** -- systems.rho

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| gat-drop | 0.07 (n=1) | 0.21 (n=1) | 0.22 (n=1) | 0.36 (n=1) |
| gat-halo | 0.07 (n=1) | 0.21 (n=1) | 0.22 (n=1) | 0.36 (n=1) |
| gcn-drop | 0.07 (n=1) | 0.21 (n=1) | 0.22 (n=1) | 0.36 (n=1) |
| gcn-halo | 0.07 (n=1) | 0.21 (n=1) | 0.22 (n=1) | 0.36 (n=1) |
| gcnii-drop | 0.07 (n=1) | 0.21 (n=1) | 0.22 (n=1) | 0.36 (n=1) |
| gcnii-halo | 0.07 (n=1) | 0.21 (n=1) | 0.22 (n=1) | 0.36 (n=1) |
| nhdp | 0.07 (n=1) | 0.21 (n=1) | 0.22 (n=1) | 0.36 (n=1) |
| nhdp-louvain | 0.07 (n=1) | 0.21 (n=1) | 0.22 (n=1) | 0.36 (n=1) |
| nhdp-nogate | 0.07 (n=1) | 0.21 (n=1) | 0.22 (n=1) | 0.36 (n=1) |

**computers / metis** -- systems.rho

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| gat-drop | 0.06 (n=1) | 0.12 (n=1) | 0.23 (n=1) | 0.32 (n=1) |
| gat-halo | 0.06 (n=1) | 0.12 (n=1) | 0.23 (n=1) | 0.32 (n=1) |
| gcn-drop | 0.06 (n=1) | 0.12 (n=1) | 0.23 (n=1) | 0.32 (n=1) |
| gcn-halo | 0.06 (n=1) | 0.12 (n=1) | 0.23 (n=1) | 0.32 (n=1) |
| gcnii-drop | 0.06 (n=1) | 0.12 (n=1) | 0.23 ± 0.04 (n=2) | 0.32 (n=1) |
| gcnii-halo | 0.06 (n=1) | 0.12 (n=1) | 0.23 (n=1) | 0.32 (n=1) |
| nhdp | 0.06 (n=1) | 0.12 (n=1) | 0.23 ± 0.04 (n=2) | 0.32 (n=1) |
| nhdp-louvain | 0.06 (n=1) | 0.12 (n=1) | 0.23 ± 0.04 (n=2) | 0.32 (n=1) |
| nhdp-nogate | 0.06 (n=1) | 0.12 (n=1) | 0.23 ± 0.04 (n=2) | 0.32 (n=1) |

**computers / random** -- systems.rho

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| gat-drop | 0.50 (n=1) | 0.75 ± 0.01 (n=2) | 0.88 (n=1) | 0.93 (n=1) |
| gat-halo | 0.50 (n=1) | 0.75 ± 0.01 (n=2) | 0.88 (n=1) | 0.93 (n=1) |
| gcn-drop | 0.50 (n=1) | 0.75 ± 0.01 (n=2) | 0.88 (n=1) | 0.93 (n=1) |
| gcn-halo | 0.50 (n=1) | 0.75 ± 0.01 (n=2) | 0.88 (n=1) | 0.93 (n=1) |
| gcnii-drop | 0.50 (n=1) | 0.75 ± 0.01 (n=2) | 0.88 (n=1) | 0.93 (n=1) |
| gcnii-halo | 0.50 (n=1) | 0.75 ± 0.01 (n=2) | 0.88 (n=1) | 0.93 (n=1) |
| nhdp | 0.50 (n=1) | 0.75 ± 0.00 (n=3) | 0.88 (n=1) | 0.93 (n=1) |
| nhdp-louvain | 0.50 (n=1) | 0.75 ± 0.01 (n=2) | 0.88 (n=1) | 0.93 (n=1) |
| nhdp-nogate | 0.50 (n=1) | 0.75 ± 0.01 (n=2) | 0.88 (n=1) | 0.93 (n=1) |

**cora / community** -- systems.rho

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| gat-drop | 0.07 (n=1) | 0.10 (n=1) | 0.11 ± 0.03 (n=2) | 0.15 (n=1) |
| gat-halo | 0.07 (n=1) | 0.10 (n=1) | 0.11 ± 0.03 (n=2) | 0.15 (n=1) |
| gcn-drop | 0.07 (n=1) | 0.10 (n=1) | 0.11 ± 0.03 (n=2) | 0.15 (n=1) |
| gcn-halo | 0.07 (n=1) | 0.10 (n=1) | 0.11 ± 0.03 (n=2) | 0.15 (n=1) |
| gcnii-drop | 0.07 (n=1) | 0.10 (n=1) | 0.11 ± 0.03 (n=2) | 0.15 (n=1) |
| gcnii-halo | 0.07 (n=1) | 0.10 (n=1) | 0.11 ± 0.03 (n=2) | 0.15 (n=1) |
| nhdp | 0.07 (n=1) | 0.10 (n=1) | 0.11 ± 0.03 (n=2) | 0.15 (n=1) |
| nhdp-louvain | 0.07 (n=1) | 0.10 (n=1) | 0.11 ± 0.02 (n=2) | 0.15 (n=1) |
| nhdp-nogate | 0.07 (n=1) | 0.10 (n=1) | 0.11 ± 0.01 (n=3) | 0.15 (n=1) |

**cora / metis** -- systems.rho

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| gat-drop | 0.04 (n=1) | 0.06 ± 0.00 (n=2) | 0.10 (n=1) | 0.13 (n=1) |
| gat-halo | 0.04 (n=1) | 0.06 ± 0.00 (n=2) | 0.10 (n=1) | 0.13 (n=1) |
| gcn-drop | 0.04 (n=1) | 0.06 ± 0.00 (n=2) | 0.10 (n=1) | 0.13 (n=1) |
| gcn-halo | 0.04 (n=1) | 0.06 ± 0.00 (n=2) | 0.10 (n=1) | 0.13 (n=1) |
| gcnii-drop | 0.04 (n=1) | 0.06 ± 0.00 (n=2) | 0.10 (n=1) | 0.13 (n=1) |
| gcnii-halo | 0.04 (n=1) | 0.06 ± 0.00 (n=2) | 0.10 (n=1) | 0.13 (n=1) |
| nhdp | 0.04 (n=1) | 0.06 ± 0.00 (n=2) | 0.10 (n=1) | 0.13 (n=1) |
| nhdp-louvain | 0.04 (n=1) | 0.06 ± 0.00 (n=2) | 0.10 (n=1) | 0.13 (n=1) |
| nhdp-nogate | 0.04 (n=1) | 0.06 ± 0.00 (n=2) | 0.10 (n=1) | 0.13 (n=1) |

**cora / random** -- systems.rho

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| gat-drop | 0.51 (n=1) | 0.74 (n=1) | 0.88 (n=1) | 0.93 (n=1) |
| gat-halo | 0.51 (n=1) | 0.74 (n=1) | 0.88 (n=1) | 0.93 (n=1) |
| gcn-drop | 0.51 (n=1) | 0.74 (n=1) | 0.88 (n=1) | 0.93 (n=1) |
| gcn-halo | 0.50 ± 0.09 (n=2) | 0.74 (n=1) | 0.88 (n=1) | 0.93 (n=1) |
| gcnii-drop | 0.51 (n=1) | 0.74 (n=1) | 0.88 (n=1) | 0.93 (n=1) |
| gcnii-halo | 0.51 (n=1) | 0.74 (n=1) | 0.88 (n=1) | 0.93 (n=1) |
| nhdp | 0.51 (n=1) | 0.74 (n=1) | 0.88 (n=1) | 0.93 (n=1) |
| nhdp-louvain | 0.51 (n=1) | 0.74 (n=1) | 0.88 (n=1) | 0.93 (n=1) |
| nhdp-nogate | 0.51 (n=1) | 0.74 (n=1) | 0.88 (n=1) | 0.93 (n=1) |

**photo / community** -- systems.rho

| tag | 2 | 14 |
|---|---|---|
| gat-drop | 0.06 (n=1) | 0.31 (n=1) |
| gat-halo | 0.06 (n=1) | 0.31 (n=1) |
| gcn-drop | 0.06 (n=1) | 0.31 (n=1) |
| gcn-halo | 0.06 (n=1) | 0.31 (n=1) |
| gcnii-drop | 0.06 (n=1) | 0.31 (n=1) |
| gcnii-halo | 0.06 (n=1) | 0.31 (n=1) |
| nhdp | 0.06 (n=1) | 0.31 (n=1) |
| nhdp-louvain | 0.06 (n=1) | 0.31 (n=1) |
| nhdp-nogate | 0.06 (n=1) | 0.31 ± 0.01 (n=2) |

**photo / metis** -- systems.rho

| tag | 8 |
|---|---|
| gat-drop | 0.17 (n=1) |
| gat-halo | 0.17 (n=1) |
| gcn-drop | 0.17 (n=1) |
| gcn-halo | 0.17 (n=1) |
| gcnii-drop | 0.17 (n=1) |
| gcnii-halo | 0.17 (n=1) |
| nhdp | 0.17 (n=1) |
| nhdp-louvain | 0.17 (n=1) |
| nhdp-nogate | 0.17 (n=1) |

**photo / random** -- systems.rho

| tag | 4 | 8 |
|---|---|---|
| gcn-halo | 0.75 (n=1) |  |
| nhdp-louvain |  | 0.87 (n=1) |

**pubmed / community** -- systems.rho

| tag | 2 |
|---|---|
| gat-drop | 0.08 (n=1) |
| gat-halo | 0.08 (n=1) |
| gcn-drop | 0.08 (n=1) |
| gcn-halo | 0.08 (n=1) |

**pubmed / metis** -- systems.rho

| tag | 2 | 14 |
|---|---|---|
| gat-drop | 0.03 (n=1) | 0.16 (n=1) |
| gat-halo |  | 0.16 (n=1) |
| gcn-drop |  | 0.16 ± 0.05 (n=2) |
| gcn-halo |  | 0.16 (n=1) |
| gcnii-drop | 0.03 (n=1) | 0.16 (n=1) |
| gcnii-halo | 0.03 (n=1) | 0.16 (n=1) |
| nhdp | 0.03 (n=1) | 0.16 (n=1) |
| nhdp-louvain | 0.03 (n=1) | 0.16 (n=1) |
| nhdp-nogate | 0.03 (n=1) | 0.16 (n=1) |

**pubmed / random** -- systems.rho

| tag | 8 |
|---|---|
| gat-drop | 0.87 (n=1) |
| gat-halo | 0.87 ± 0.03 (n=2) |
| gcn-drop | 0.88 (n=1) |
| gcn-halo | 0.88 (n=1) |
| gcnii-drop | 0.87 (n=1) |
| gcnii-halo | 0.87 (n=1) |
| nhdp | 0.87 (n=1) |
| nhdp-louvain | 0.87 (n=1) |
| nhdp-nogate | 0.87 (n=1) |

## systems.peak_rss_mb.max (peak resident memory of the largest rank in MB)

**citeseer / community** -- systems.peak_rss_mb.max

| tag | 4 |
|---|---|
| gat-drop | 645.07 (n=1) |
| gat-halo | 649.47 (n=1) |
| gcn-drop | 642.35 (n=1) |
| gcn-halo | 645.79 (n=1) |
| gcnii-drop | 641.79 ± 3.55 (n=2) |
| gcnii-halo | 647.50 (n=1) |
| nhdp | 695.07 (n=1) |
| nhdp-louvain | 653.27 (n=1) |
| nhdp-nogate | 695.10 (n=1) |

**citeseer / metis** -- systems.peak_rss_mb.max

| tag | 2 |
|---|---|
| gat-drop | 682.94 (n=1) |
| gat-halo | 685.27 (n=1) |
| gcn-drop | 677.22 (n=1) |
| gcn-halo | 680.63 (n=1) |
| gcnii-drop | 679.76 (n=1) |
| gcnii-halo | 681.08 (n=1) |
| nhdp | 704.57 (n=1) |

**citeseer / random** -- systems.peak_rss_mb.max

| tag | 2 | 14 |
|---|---|---|
| gat-drop |  | 633.21 (n=1) |
| gat-halo |  | 643.34 (n=1) |
| gcn-drop |  | 633.35 (n=1) |
| gcn-halo |  | 640.78 (n=1) |
| gcnii-drop |  | 633.23 (n=1) |
| gcnii-halo |  | 640.29 ± 24.35 (n=2) |
| nhdp | 700.16 (n=1) | 689.12 (n=1) |
| nhdp-louvain | 714.82 (n=1) | 632.94 (n=1) |
| nhdp-nogate | 702.70 (n=1) | 688.00 (n=1) |

**computers / community** -- systems.peak_rss_mb.max

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| gat-drop | 1067.39 (n=1) | 804.52 (n=1) | 742.30 (n=1) | 684.91 (n=1) |
| gat-halo | 1122.46 (n=1) | 907.08 (n=1) | 821.09 (n=1) | 793.75 (n=1) |
| gcn-drop | 848.02 (n=1) | 708.66 (n=1) | 712.92 (n=1) | 649.11 (n=1) |
| gcn-halo | 947.79 (n=1) | 802.50 (n=1) | 727.57 (n=1) | 717.85 (n=1) |
| gcnii-drop | 853.11 (n=1) | 712.41 (n=1) | 685.76 (n=1) | 649.23 (n=1) |
| gcnii-halo | 902.66 (n=1) | 787.99 (n=1) | 735.07 (n=1) | 713.20 (n=1) |
| nhdp | 1176.75 (n=1) | 908.61 (n=1) | 803.35 (n=1) | 747.75 (n=1) |
| nhdp-louvain | 1169.82 (n=1) | 922.69 (n=1) | 825.78 (n=1) | 730.76 (n=1) |
| nhdp-nogate | 1173.43 (n=1) | 908.35 (n=1) | 794.47 (n=1) | 737.81 (n=1) |

**computers / metis** -- systems.peak_rss_mb.max

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| gat-drop | 1117.81 (n=1) | 913.02 (n=1) | 749.12 (n=1) | 688.97 (n=1) |
| gat-halo | 1133.07 (n=1) | 988.87 (n=1) | 867.60 (n=1) | 796.81 (n=1) |
| gcn-drop | 870.11 (n=1) | 777.08 (n=1) | 665.35 (n=1) | 646.98 (n=1) |
| gcn-halo | 888.16 (n=1) | 841.33 (n=1) | 745.09 (n=1) | 720.93 (n=1) |
| gcnii-drop | 875.88 (n=1) | 757.45 (n=1) | 669.52 ± 33.20 (n=2) | 648.31 (n=1) |
| gcnii-halo | 890.84 (n=1) | 812.88 (n=1) | 738.68 (n=1) | 803.83 (n=1) |
| nhdp | 1182.89 (n=1) | 962.23 (n=1) | 812.06 ± 0.60 (n=2) | 767.06 (n=1) |
| nhdp-louvain | 1173.57 (n=1) | 956.97 (n=1) | 823.88 ± 6.18 (n=2) | 744.06 (n=1) |
| nhdp-nogate | 1168.94 (n=1) | 971.77 (n=1) | 813.35 ± 30.03 (n=2) | 759.05 (n=1) |

**computers / random** -- systems.peak_rss_mb.max

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| gat-drop | 883.70 (n=1) | 684.49 ± 45.64 (n=2) | 633.47 (n=1) | 613.86 (n=1) |
| gat-halo | 1082.36 (n=1) | 950.39 ± 148.01 (n=2) | 806.00 (n=1) | 763.96 (n=1) |
| gcn-drop | 797.60 (n=1) | 655.40 ± 0.42 (n=2) | 620.93 (n=1) | 611.51 (n=1) |
| gcn-halo | 932.82 (n=1) | 832.71 ± 218.83 (n=2) | 745.34 (n=1) | 737.71 (n=1) |
| gcnii-drop | 818.52 (n=1) | 663.27 ± 23.77 (n=2) | 624.96 (n=1) | 612.08 (n=1) |
| gcnii-halo | 897.29 (n=1) | 823.84 ± 140.21 (n=2) | 776.73 (n=1) | 749.69 (n=1) |
| nhdp | 1086.95 (n=1) | 734.17 ± 8.85 (n=3) | 688.32 (n=1) | 686.59 (n=1) |
| nhdp-louvain | 1004.99 (n=1) | 749.96 ± 62.71 (n=2) | 671.23 (n=1) | 645.84 (n=1) |
| nhdp-nogate | 974.51 (n=1) | 726.53 ± 0.45 (n=2) | 688.77 (n=1) | 686.71 (n=1) |

**cora / community** -- systems.peak_rss_mb.max

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| gat-drop | 598.11 (n=1) | 581.83 (n=1) | 575.91 ± 4.27 (n=2) | 572.39 (n=1) |
| gat-halo | 599.67 (n=1) | 586.93 (n=1) | 577.05 ± 5.24 (n=2) | 576.25 (n=1) |
| gcn-drop | 588.85 (n=1) | 576.22 (n=1) | 573.81 ± 2.13 (n=2) | 567.86 (n=1) |
| gcn-halo | 593.34 (n=1) | 579.71 (n=1) | 574.53 ± 14.29 (n=2) | 575.13 (n=1) |
| gcnii-drop | 594.51 (n=1) | 579.49 (n=1) | 573.01 ± 34.54 (n=2) | 567.98 (n=1) |
| gcnii-halo | 598.42 (n=1) | 582.70 (n=1) | 576.91 ± 14.29 (n=2) | 570.85 (n=1) |
| nhdp | 615.51 (n=1) | 603.43 (n=1) | 603.89 ± 16.73 (n=2) | 610.00 (n=1) |
| nhdp-louvain | 607.98 (n=1) | 594.61 (n=1) | 581.62 ± 13.43 (n=2) | 575.34 (n=1) |
| nhdp-nogate | 618.48 (n=1) | 603.46 (n=1) | 605.80 ± 8.22 (n=3) | 605.20 (n=1) |

**cora / metis** -- systems.peak_rss_mb.max

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| gat-drop | 594.98 (n=1) | 582.08 ± 16.80 (n=2) | 575.73 (n=1) | 571.34 (n=1) |
| gat-halo | 598.98 (n=1) | 584.93 ± 15.34 (n=2) | 579.16 (n=1) | 575.97 (n=1) |
| gcn-drop | 590.63 (n=1) | 577.31 ± 8.76 (n=2) | 570.64 (n=1) | 571.02 (n=1) |
| gcn-halo | 592.23 (n=1) | 580.82 ± 8.71 (n=2) | 574.07 (n=1) | 571.59 (n=1) |
| gcnii-drop | 595.77 (n=1) | 580.57 ± 32.06 (n=2) | 572.21 (n=1) | 568.20 (n=1) |
| gcnii-halo | 600.36 (n=1) | 581.72 ± 2.46 (n=2) | 573.66 (n=1) | 572.85 (n=1) |
| nhdp | 611.84 (n=1) | 608.46 ± 35.04 (n=2) | 602.96 (n=1) | 606.36 (n=1) |
| nhdp-louvain | 607.26 (n=1) | 591.33 ± 10.87 (n=2) | 579.80 (n=1) | 576.84 (n=1) |
| nhdp-nogate | 616.34 (n=1) | 603.84 ± 18.94 (n=2) | 605.26 (n=1) | 602.34 (n=1) |

**cora / random** -- systems.peak_rss_mb.max

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| gat-drop | 593.50 (n=1) | 581.70 (n=1) | 573.93 (n=1) | 570.41 (n=1) |
| gat-halo | 619.36 (n=1) | 605.04 (n=1) | 593.75 (n=1) | 583.98 (n=1) |
| gcn-drop | 588.69 (n=1) | 577.66 (n=1) | 570.05 (n=1) | 568.50 (n=1) |
| gcn-halo | 610.15 ± 16.16 (n=2) | 598.02 (n=1) | 589.01 (n=1) | 579.88 (n=1) |
| gcnii-drop | 591.16 (n=1) | 578.77 (n=1) | 570.01 (n=1) | 568.35 (n=1) |
| gcnii-halo | 618.91 (n=1) | 600.67 (n=1) | 589.53 (n=1) | 580.27 (n=1) |
| nhdp | 610.75 (n=1) | 603.20 (n=1) | 603.38 (n=1) | 586.09 (n=1) |
| nhdp-louvain | 612.73 (n=1) | 595.79 (n=1) | 582.23 (n=1) | 579.05 (n=1) |
| nhdp-nogate | 610.96 (n=1) | 603.22 (n=1) | 610.09 (n=1) | 603.01 (n=1) |

**photo / community** -- systems.peak_rss_mb.max

| tag | 2 | 14 |
|---|---|---|
| gat-drop | 836.81 (n=1) | 616.49 (n=1) |
| gat-halo | 854.04 (n=1) | 700.30 (n=1) |
| gcn-drop | 731.90 (n=1) | 603.34 (n=1) |
| gcn-halo | 721.86 (n=1) | 634.31 (n=1) |
| gcnii-drop | 731.88 (n=1) | 603.34 (n=1) |
| gcnii-halo | 727.68 (n=1) | 658.40 (n=1) |
| nhdp | 897.49 (n=1) | 646.95 (n=1) |
| nhdp-louvain | 890.63 (n=1) | 642.90 (n=1) |
| nhdp-nogate | 894.24 (n=1) | 647.29 ± 6.35 (n=2) |

**photo / metis** -- systems.peak_rss_mb.max

| tag | 8 |
|---|---|
| gat-drop | 647.77 (n=1) |
| gat-halo | 705.72 (n=1) |
| gcn-drop | 642.21 (n=1) |
| gcn-halo | 643.25 (n=1) |
| gcnii-drop | 623.12 (n=1) |
| gcnii-halo | 654.72 (n=1) |
| nhdp | 686.83 (n=1) |
| nhdp-louvain | 669.85 (n=1) |
| nhdp-nogate | 681.38 (n=1) |

**photo / random** -- systems.peak_rss_mb.max

| tag | 4 | 8 |
|---|---|---|
| gcn-halo | 690.79 (n=1) |  |
| nhdp-louvain |  | 608.34 (n=1) |

**pubmed / community** -- systems.peak_rss_mb.max

| tag | 2 |
|---|---|
| gat-drop | 726.29 (n=1) |
| gat-halo | 741.05 (n=1) |
| gcn-drop | 691.62 (n=1) |
| gcn-halo | 696.86 (n=1) |

**pubmed / metis** -- systems.peak_rss_mb.max

| tag | 2 | 14 |
|---|---|---|
| gat-drop | 722.95 (n=1) | 615.81 (n=1) |
| gat-halo |  | 630.65 (n=1) |
| gcn-drop |  | 604.36 ± 9.80 (n=2) |
| gcn-halo |  | 610.17 (n=1) |
| gcnii-drop | 723.07 (n=1) | 605.38 (n=1) |
| gcnii-halo | 735.70 (n=1) | 619.24 (n=1) |
| nhdp | 808.61 (n=1) | 658.18 (n=1) |
| nhdp-louvain | 789.73 (n=1) | 638.19 (n=1) |
| nhdp-nogate | 793.07 (n=1) | 655.08 (n=1) |

**pubmed / random** -- systems.peak_rss_mb.max

| tag | 8 |
|---|---|
| gat-drop | 612.23 (n=1) |
| gat-halo | 674.91 ± 43.53 (n=2) |
| gcn-drop | 607.99 (n=1) |
| gcn-halo | 658.42 (n=1) |
| gcnii-drop | 616.68 (n=1) |
| gcnii-halo | 672.97 (n=1) |
| nhdp | 673.61 (n=1) |
| nhdp-louvain | 1324.04 (n=1) |
| nhdp-nogate | 658.17 (n=1) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 023faea41b93 | cora | gcn | gcn-drop | 2 | 1 |
| 0284bfb01a38 | cora | gat | gat-halo | 2 | 1 |
| 4d8cbddd8e73 | cora | gat | gat-drop | 2 | 1 |
| f02fc8640b06 | cora | gcnii | gcnii-halo | 2 | 1 |
| 3c70154b80cc | cora | gcnii | gcnii-drop | 2 | 1 |
| 65e885c4ba0d | cora | nhdp | nhdp | 2 | 1 |
| e3afcd0392c8 | cora | nhdp | nhdp-nogate | 2 | 1 |
| c5a270b52ca1 | cora | nhdp | nhdp-louvain | 2 | 1 |
| 024ad2b52d5e | cora | gcn | gcn-halo | 2 | 2 |
| 568c2c2c6abf | cora | gcn | gcn-drop | 2 | 2 |
| c80758ad50cc | cora | gat | gat-halo | 2 | 2 |
| e9fb0ea55723 | cora | gat | gat-drop | 2 | 2 |
| 583685a92c86 | cora | gcnii | gcnii-halo | 2 | 2 |
| c4e71b949b8c | cora | gcnii | gcnii-drop | 2 | 2 |
| 5aab72f8f35b | cora | nhdp | nhdp | 2 | 2 |
| dff88866cf6c | cora | nhdp | nhdp-nogate | 2 | 2 |
| 9893842e656a | cora | nhdp | nhdp-louvain | 2 | 2 |
| 238893ba9b7b | cora | gcn | gcn-halo | 2 | 1 |
| 1bd6d2ddd8f3 | cora | gcn | gcn-drop | 2 | 1 |
| 1a1b4f438fad | cora | gat | gat-halo | 2 | 1 |
| 97a9545a6463 | cora | gat | gat-drop | 2 | 1 |
| f291844bed17 | cora | gcnii | gcnii-halo | 2 | 1 |
| caa1f856b808 | cora | gcnii | gcnii-drop | 2 | 1 |
| a82f417ab8d6 | cora | nhdp | nhdp | 2 | 1 |
| 7cc3585816be | cora | nhdp | nhdp-nogate | 2 | 1 |
| 1f13539984e3 | cora | nhdp | nhdp-louvain | 2 | 1 |
| 3ebdde6bd959 | cora | gcn | gcn-halo | 2 | 2 |
| 172776a94597 | cora | gcn | gcn-drop | 2 | 2 |
| 9d55c4f29800 | cora | gat | gat-halo | 2 | 2 |
| bd48bdaf850e | cora | gat | gat-drop | 2 | 2 |
| f273eaac5c79 | cora | gcnii | gcnii-halo | 2 | 2 |
| 087a07aaa4cc | cora | gcnii | gcnii-drop | 2 | 2 |
| 667c054e6787 | cora | nhdp | nhdp | 2 | 2 |
| 5f249db60d38 | cora | nhdp | nhdp-nogate | 2 | 2 |
| 9b90265c95a0 | cora | nhdp | nhdp-louvain | 2 | 2 |
| 4816891079db | cora | gcn | gcn-halo | 2 | 1 |
| 9cea8526c43d | cora | gcn | gcn-drop | 2 | 1 |
| 67d7cdc5e889 | cora | gat | gat-halo | 2 | 1 |
| 8a1348035ec3 | cora | gat | gat-drop | 2 | 1 |
| a3c022fc6b14 | cora | gcnii | gcnii-halo | 2 | 1 |
| 18f1ad674081 | cora | gcnii | gcnii-drop | 2 | 1 |
| 21f239ed3e7c | cora | nhdp | nhdp | 2 | 1 |
| 53d2284ea116 | cora | nhdp | nhdp-nogate | 2 | 1 |
| fd5f649b6448 | cora | nhdp | nhdp-louvain | 2 | 1 |
| 395f8b358f90 | cora | gcn | gcn-halo | 2 | 2 |
| d03d25b465ab | cora | gcn | gcn-drop | 2 | 2 |
| 3ad6c283dd32 | cora | gat | gat-halo | 2 | 2 |
| 9c60f9e6fc5a | cora | gat | gat-drop | 2 | 2 |
| dd95c296a29c | cora | gcnii | gcnii-halo | 2 | 2 |
| 8945f0b72db9 | cora | gcnii | gcnii-drop | 2 | 2 |
| 7a431d245c00 | cora | nhdp | nhdp | 2 | 2 |
| 6bdc980a886a | cora | nhdp | nhdp-nogate | 2 | 2 |
| e1b54fddd8a6 | cora | nhdp | nhdp-louvain | 2 | 2 |
| 86be43d951da | cora | gcn | gcn-halo | 2 | 1 |
| 86f77e756497 | cora | gcn | gcn-drop | 2 | 1 |
| 7a60e5b64363 | cora | gat | gat-halo | 2 | 1 |
| 201547a339b5 | cora | gat | gat-drop | 2 | 1 |
| 64b61ba08fa1 | cora | gcnii | gcnii-halo | 2 | 1 |
| 45ccff39afc6 | cora | gcnii | gcnii-drop | 2 | 1 |
| d5ac13259d06 | cora | nhdp | nhdp | 2 | 1 |
| 311236abe25f | cora | nhdp | nhdp-nogate | 2 | 1 |
| e4c04f440885 | cora | nhdp | nhdp-louvain | 2 | 1 |
| 4d589e7f4713 | cora | gcn | gcn-halo | 2 | 2 |
| bb9c07b61f2e | cora | gcn | gcn-drop | 2 | 2 |
| 4c156761db2b | cora | gat | gat-halo | 2 | 2 |
| a058fa03e164 | cora | gat | gat-drop | 2 | 2 |
| 7ce1f66b7a35 | cora | gcnii | gcnii-halo | 2 | 2 |
| 8aa4a3f4fc22 | cora | gcnii | gcnii-drop | 2 | 2 |
| 28fd275b4628 | cora | nhdp | nhdp | 2 | 2 |
| 533f798e1384 | cora | nhdp | nhdp-nogate | 2 | 2 |
| c182772a099a | cora | nhdp | nhdp-louvain | 2 | 2 |
| 5045dfd3412b | cora | gcn | gcn-halo | 2 | 2 |
| c1b9b06b8333 | cora | gcn | gcn-drop | 2 | 2 |
| 26a162a781a6 | cora | gat | gat-halo | 2 | 2 |
| 650ac3a2019f | cora | gat | gat-drop | 2 | 2 |
| dcb4f62bca82 | cora | gcnii | gcnii-halo | 2 | 2 |
| ec12c87e935b | cora | gcnii | gcnii-drop | 2 | 2 |
| 88156c9f6ab1 | cora | nhdp | nhdp | 2 | 2 |
| d80adabd39ec | cora | nhdp | nhdp-nogate | 2 | 2 |
| 8e4dd2f45cfa | cora | nhdp | nhdp-louvain | 2 | 2 |
| 334cb87fc155 | cora | gcn | gcn-halo | 2 | 1 |
| af5a2b3736e6 | cora | gcn | gcn-drop | 2 | 1 |
| 9ecf0d11743f | cora | gat | gat-halo | 2 | 1 |
| f033f0c318a5 | cora | gat | gat-drop | 2 | 1 |
| abf0ef94f45e | cora | gcnii | gcnii-halo | 2 | 1 |
| 3f33dc1341ab | cora | gcnii | gcnii-drop | 2 | 1 |
| 8077614b25d1 | cora | nhdp | nhdp | 2 | 1 |
| 80bf4718d64f | cora | nhdp | nhdp-nogate | 2 | 1 |
| ada0c9587681 | cora | nhdp | nhdp-louvain | 2 | 1 |
| 487379fa0fd2 | cora | gcn | gcn-halo | 2 | 2 |
| 2d5d3258d5e8 | cora | gcn | gcn-drop | 2 | 2 |
| efa3a3c6b4b6 | cora | gat | gat-halo | 2 | 2 |
| bfa5f996953f | cora | gat | gat-drop | 2 | 2 |
| a57defd04a13 | cora | gcnii | gcnii-halo | 2 | 2 |
| c1c6605602a7 | cora | gcnii | gcnii-drop | 2 | 2 |
| 1854f46a7cbb | cora | nhdp | nhdp | 2 | 2 |
| dfc9eff08183 | cora | nhdp | nhdp-nogate | 2 | 2 |
| 6a00c9a7ad14 | cora | nhdp | nhdp-louvain | 2 | 2 |
| 8310f1a1c7ca | cora | gcn | gcn-halo | 2 | 1 |
| f162afc3b6fd | cora | gcn | gcn-drop | 2 | 1 |
| 1307ba7ec0ec | cora | gat | gat-halo | 2 | 1 |
| 5dd4f14878bd | cora | gat | gat-drop | 2 | 1 |
| 3334a1fc990d | cora | gcnii | gcnii-halo | 2 | 1 |
| 0ad4d4733b8c | cora | gcnii | gcnii-drop | 2 | 1 |
| f939d8a4b9fe | cora | nhdp | nhdp | 2 | 1 |
| f845e4931da5 | cora | nhdp | nhdp-nogate | 2 | 1 |
| 5388f9fabeb0 | cora | nhdp | nhdp-louvain | 2 | 1 |
| c9565c0de0e2 | cora | gcn | gcn-halo | 2 | 2 |
| 043c4a3d85d0 | cora | gcn | gcn-drop | 2 | 2 |
| 5519b9ea7ed3 | cora | gat | gat-halo | 2 | 2 |
| 7a72544004e2 | cora | gat | gat-drop | 2 | 2 |
| 3b6147ff51fe | cora | gcnii | gcnii-halo | 2 | 2 |
| 54fb96904f13 | cora | gcnii | gcnii-drop | 2 | 2 |
| 72a4493799d3 | cora | nhdp | nhdp | 2 | 2 |
| 39239008e2d3 | cora | nhdp | nhdp-nogate | 2 | 2 |
| 2fd0de44ec12 | cora | nhdp | nhdp-louvain | 2 | 2 |
| df231af1f0c2 | cora | gcn | gcn-halo | 2 | 1 |
| c1ea9242c96d | cora | gcn | gcn-drop | 2 | 1 |
| 30bac60af19b | cora | gat | gat-halo | 2 | 1 |
| 0ca179934020 | cora | gat | gat-drop | 2 | 1 |
| bd69510f5577 | cora | gcnii | gcnii-halo | 2 | 1 |
| a57ac75c8ec5 | cora | gcnii | gcnii-drop | 2 | 1 |
| 796d9ad23012 | cora | nhdp | nhdp | 2 | 1 |
| e1b881d73e28 | cora | nhdp | nhdp-nogate | 2 | 1 |
| b8d0f571ced1 | cora | nhdp | nhdp-louvain | 2 | 1 |
| a8af69d94488 | cora | gcn | gcn-halo | 2 | 2 |
| 109273cda954 | cora | gcn | gcn-drop | 2 | 2 |
| efe971e583d6 | cora | gat | gat-halo | 2 | 2 |
| 28b83e3a389e | cora | gat | gat-drop | 2 | 2 |
| 42d86bde6226 | cora | gcnii | gcnii-halo | 2 | 2 |
| adddeadfb1d9 | cora | gcnii | gcnii-drop | 2 | 2 |
| 017af0449d22 | cora | nhdp | nhdp | 2 | 2 |
| a632fef7b547 | cora | nhdp | nhdp-nogate | 2 | 2 |
| 4ce895caffa1 | cora | nhdp | nhdp-louvain | 2 | 2 |
| 8061ec59d8d1 | cora | gcn | gcn-halo | 2 | 1 |
| 646eba068dd6 | cora | gcn | gcn-drop | 2 | 1 |
| e34b8213806c | cora | gat | gat-halo | 2 | 1 |
| 99b34fed8076 | cora | gat | gat-drop | 2 | 1 |
| 399401b135a4 | cora | gcnii | gcnii-halo | 2 | 1 |
| 573fad11b58e | cora | gcnii | gcnii-drop | 2 | 1 |
| 307967bef050 | cora | nhdp | nhdp | 2 | 1 |
| f1212f691b25 | cora | nhdp | nhdp-louvain | 2 | 2 |
| dbc85b91247f | cora | gcn | gcn-halo | 2 | 1 |
| e29946dcdbc6 | cora | gcn | gcn-drop | 2 | 1 |
| 74c43d1f3cf8 | cora | gat | gat-halo | 2 | 1 |
| 45b51bac64c4 | cora | gat | gat-drop | 2 | 1 |
| d394f9eafecc | cora | gcnii | gcnii-halo | 2 | 1 |
| e7fac8a8906e | cora | gcnii | gcnii-drop | 2 | 1 |
| 3be5a16f2f15 | cora | nhdp | nhdp | 2 | 1 |
| 538590e42873 | cora | nhdp | nhdp-nogate | 2 | 1 |
| b42a77f29166 | cora | nhdp | nhdp-louvain | 2 | 1 |
| 4ab912858513 | cora | gcn | gcn-halo | 2 | 2 |
| f41252c38024 | cora | gcn | gcn-drop | 2 | 2 |
| ccbd6ec6585c | cora | gat | gat-halo | 2 | 2 |
| 2cdb3fe2feb4 | cora | gat | gat-drop | 2 | 2 |
| 6749bab2a968 | cora | gcnii | gcnii-halo | 2 | 2 |
| d61dcbcf3647 | cora | gcnii | gcnii-drop | 2 | 2 |
| f2014e638e75 | cora | nhdp | nhdp | 2 | 2 |
| a0cf922a4245 | cora | nhdp | nhdp-nogate | 2 | 2 |
| 18edaef5fa84 | cora | nhdp | nhdp-louvain | 2 | 2 |
| 7ff8316a63bb | cora | gcn | gcn-halo | 2 | 1 |
| b7951fe7e351 | cora | gcn | gcn-drop | 2 | 1 |
| 81503b147e07 | cora | gat | gat-halo | 2 | 1 |
| 9cd719581d95 | cora | gat | gat-drop | 2 | 1 |
| 09d24c5e5fdb | cora | gcnii | gcnii-halo | 2 | 1 |
| 8ad2b7d24d46 | cora | gcnii | gcnii-drop | 2 | 1 |
| 657c8cd90e98 | cora | nhdp | nhdp | 2 | 1 |
| eb5fe02cc401 | cora | nhdp | nhdp-nogate | 2 | 1 |
| b4a1ad8a24b5 | cora | nhdp | nhdp-louvain | 2 | 1 |
| 19f6b8a55374 | cora | gcn | gcn-halo | 2 | 2 |
| c76417abdfca | cora | gcn | gcn-drop | 2 | 2 |
| 63654ca47888 | cora | gat | gat-halo | 2 | 2 |
| 7d448af32b6c | cora | gat | gat-drop | 2 | 2 |
| ea204034486e | cora | gcnii | gcnii-halo | 2 | 2 |
| 7ce84a0e5c11 | cora | gcnii | gcnii-drop | 2 | 2 |
| a30c5779c6b2 | cora | nhdp | nhdp | 2 | 2 |
| 6060522fc4b2 | cora | nhdp | nhdp-nogate | 2 | 2 |
| 142281d465ce | cora | nhdp | nhdp-louvain | 2 | 2 |
| 833855386b43 | cora | gcn | gcn-halo | 2 | 1 |
| af060be86df3 | cora | gcn | gcn-drop | 2 | 1 |
| a850b15549e1 | cora | gat | gat-halo | 2 | 1 |
| 7e5319cb9d72 | cora | gat | gat-drop | 2 | 1 |
| 32cf6d07ac37 | cora | gcnii | gcnii-halo | 2 | 1 |
| ed47bb9e3b30 | cora | gcnii | gcnii-drop | 2 | 1 |
| 923ae82aa728 | cora | nhdp | nhdp | 2 | 1 |
| 06b0c18e9b5b | cora | nhdp | nhdp-nogate | 2 | 1 |
| 3bba64b4734c | cora | nhdp | nhdp-louvain | 2 | 1 |
| bb093f11f54e | cora | gcn | gcn-halo | 2 | 2 |
| 1a0c374f571c | cora | gcn | gcn-drop | 2 | 2 |
| dfbeeaf1578e | cora | gat | gat-halo | 2 | 2 |
| 55cf5110a9d4 | cora | gat | gat-drop | 2 | 2 |
| c7a4657f0c46 | cora | gcnii | gcnii-halo | 2 | 2 |
| 19cfbf2ebc44 | cora | gcnii | gcnii-drop | 2 | 2 |
| 603aceaa8a88 | cora | nhdp | nhdp | 2 | 2 |
| 1d4a8926baed | cora | nhdp | nhdp-nogate | 2 | 2 |
| 3183f2426e52 | cora | nhdp | nhdp-louvain | 2 | 2 |
| e3fe1404f4be | citeseer | gcn | gcn-halo | 2 | 0 |
| d8a60626617b | citeseer | gcn | gcn-drop | 2 | 0 |
| bf7a48fe1096 | citeseer | gat | gat-halo | 2 | 0 |
| 260a0420c737 | citeseer | gat | gat-drop | 2 | 0 |
| 80314af13c40 | citeseer | gcnii | gcnii-halo | 2 | 0 |
| 5eb434027048 | citeseer | gcnii | gcnii-drop | 2 | 0 |
| 6aceae640067 | citeseer | nhdp | nhdp | 2 | 0 |
| 5bac56cb0fcb | citeseer | nhdp | nhdp-nogate | 2 | 0 |
| c5babd0f56fa | citeseer | nhdp | nhdp-louvain | 2 | 0 |
| b0cc054f314a | citeseer | gcn | gcn-halo | 2 | 1 |
| f3a5149f5604 | citeseer | gcn | gcn-drop | 2 | 1 |
| f24c386b0638 | citeseer | gat | gat-halo | 2 | 1 |
| 242bc6bdf79f | citeseer | gat | gat-drop | 2 | 1 |
| 50da9b60b38d | citeseer | gcnii | gcnii-halo | 2 | 1 |
| e2db9860bace | citeseer | gcnii | gcnii-drop | 2 | 1 |
| 280c77924efe | citeseer | nhdp | nhdp | 2 | 1 |
| 4f9852903870 | citeseer | nhdp | nhdp-nogate | 2 | 1 |
| 286a013401f1 | citeseer | nhdp | nhdp-louvain | 2 | 1 |
| fe7d49f784a8 | citeseer | gcn | gcn-halo | 2 | 2 |
| 1ad7308a8b26 | citeseer | gcn | gcn-drop | 2 | 2 |
| a7a3bc433bf1 | citeseer | gat | gat-halo | 2 | 2 |
| 2a175131d252 | citeseer | gat | gat-drop | 2 | 2 |
| 5e5f7774e1cc | citeseer | gcnii | gcnii-halo | 2 | 2 |
| ea31eeaa5360 | citeseer | gcnii | gcnii-drop | 2 | 2 |
| 7803e731b034 | citeseer | nhdp | nhdp-nogate | 2 | 0 |
| e0a1ad5ad44c | citeseer | nhdp | nhdp-louvain | 2 | 0 |
| 181ea280b3f1 | citeseer | gcn | gcn-halo | 2 | 1 |
| abc169556ad1 | citeseer | gcn | gcn-drop | 2 | 1 |
| 80d0bfa9ae6e | citeseer | gat | gat-halo | 2 | 1 |
| 786168885cfa | citeseer | gat | gat-drop | 2 | 1 |
| 3c3e219f18d6 | citeseer | gcnii | gcnii-halo | 2 | 1 |
| d0204539ced4 | citeseer | gcnii | gcnii-drop | 2 | 1 |
| 58cfaf119aee | citeseer | nhdp | nhdp | 2 | 1 |
| 25d6988efb0e | citeseer | nhdp | nhdp-nogate | 2 | 1 |
| 555ca07af628 | citeseer | nhdp | nhdp-louvain | 2 | 1 |
| 8a5c0a913332 | citeseer | gcn | gcn-halo | 2 | 2 |
| 7edc76af4a5d | citeseer | gcn | gcn-drop | 2 | 2 |
| f2c8c153d19e | citeseer | gat | gat-halo | 2 | 2 |
| e820eb3bd8e7 | citeseer | gat | gat-drop | 2 | 2 |
| 12a0608bc5b8 | citeseer | gcnii | gcnii-halo | 2 | 2 |
| 1cd67e16a894 | citeseer | gcnii | gcnii-drop | 2 | 2 |
| 02d3fe9d8f5d | citeseer | nhdp | nhdp | 2 | 2 |
| 869c2ab0527a | citeseer | nhdp | nhdp-nogate | 2 | 2 |
| 9b08f3f6591e | citeseer | nhdp | nhdp-louvain | 2 | 2 |
| 278181a9c3ca | citeseer | gcn | gcn-halo | 2 | 0 |
| 2dd1f4e60f90 | citeseer | gcn | gcn-drop | 2 | 0 |
| 0ffa17cdb453 | citeseer | gat | gat-halo | 2 | 0 |
| f5fc01acc1ae | citeseer | gat | gat-drop | 2 | 0 |
| 079eda55b83d | citeseer | gcnii | gcnii-halo | 2 | 0 |
| 9d0634f51b03 | citeseer | gcnii | gcnii-drop | 2 | 0 |
| 37c84b77ebd0 | citeseer | nhdp | nhdp | 2 | 0 |
| e3c8f833f362 | citeseer | nhdp | nhdp-nogate | 2 | 0 |
| ad2acf678f51 | citeseer | nhdp | nhdp-louvain | 2 | 0 |
| ab8446d89e89 | citeseer | gcn | gcn-halo | 2 | 1 |
| 8547e8b32cb2 | citeseer | gcn | gcn-drop | 2 | 1 |
| 378fe7f5e497 | citeseer | gat | gat-halo | 2 | 1 |
| d6d5290d3c57 | citeseer | gat | gat-drop | 2 | 1 |
| 539a6ca01bd5 | citeseer | gcnii | gcnii-halo | 2 | 1 |
| c62b2f446f05 | citeseer | gcnii | gcnii-drop | 2 | 1 |
| 7118ba1fc4c7 | citeseer | nhdp | nhdp | 2 | 1 |
| e05c5428843b | citeseer | nhdp | nhdp-nogate | 2 | 1 |
| 68a4e75aa474 | citeseer | nhdp | nhdp-louvain | 2 | 1 |
| 235fcc61fb2f | citeseer | gcn | gcn-halo | 2 | 2 |
| d47ed1a6334d | citeseer | gcn | gcn-drop | 2 | 2 |
| c13d08830dc4 | citeseer | gat | gat-halo | 2 | 2 |
| b429257f1027 | citeseer | gat | gat-drop | 2 | 2 |
| 368d0a759424 | citeseer | gcnii | gcnii-halo | 2 | 2 |
| 20fa4a48d1f2 | citeseer | gcnii | gcnii-drop | 2 | 2 |
| 5d48dc41ba35 | citeseer | nhdp | nhdp | 2 | 2 |
| eaaecc726778 | citeseer | nhdp | nhdp-nogate | 2 | 2 |
| 25c4a060e1a2 | citeseer | nhdp | nhdp-louvain | 2 | 2 |
| 014fc3bb7995 | citeseer | gcn | gcn-halo | 2 | 0 |
| 1d55b9ca869e | citeseer | gcn | gcn-drop | 2 | 0 |
| b888eded1ee7 | citeseer | gat | gat-halo | 2 | 0 |
| 18b45db70908 | citeseer | gat | gat-drop | 2 | 0 |
| 61a518d95773 | citeseer | gcnii | gcnii-halo | 2 | 0 |
| 49383a4c28dc | citeseer | gcnii | gcnii-drop | 2 | 0 |
| 1edca1f26d95 | citeseer | nhdp | nhdp | 2 | 0 |
| 54f3a7790605 | citeseer | nhdp | nhdp-nogate | 2 | 0 |
| 6752054454c2 | citeseer | nhdp | nhdp-louvain | 2 | 0 |
| 7c38fec20b03 | citeseer | gcn | gcn-halo | 2 | 1 |
| 2ac81b2678f5 | citeseer | gcn | gcn-drop | 2 | 1 |
| e422ebedea48 | citeseer | gat | gat-halo | 2 | 1 |
| 794bd84562b0 | citeseer | gat | gat-drop | 2 | 1 |
| 0d6780c7ffe3 | citeseer | gcnii | gcnii-halo | 2 | 1 |
| 4731e5a2ac77 | citeseer | gcnii | gcnii-drop | 2 | 1 |
| 94b805603612 | citeseer | nhdp | nhdp | 2 | 1 |
| eefe93b0bfab | citeseer | nhdp | nhdp-nogate | 2 | 1 |
| 7fc8599ca10e | citeseer | nhdp | nhdp-louvain | 2 | 1 |
| f4b63e560f30 | citeseer | gcn | gcn-halo | 2 | 2 |
| 3279727057a0 | citeseer | gcn | gcn-drop | 2 | 2 |
| 92602832b43b | citeseer | gat | gat-halo | 2 | 2 |
| 0479482270f6 | citeseer | gat | gat-drop | 2 | 2 |
| 2f381fc1f534 | citeseer | gcnii | gcnii-halo | 2 | 2 |
| c813edd3fa93 | citeseer | gcnii | gcnii-drop | 2 | 2 |
| fb353d1a6d32 | citeseer | nhdp | nhdp | 2 | 2 |
| 2a087b92c337 | citeseer | nhdp | nhdp-nogate | 2 | 2 |
| c2574e1ecdfa | citeseer | nhdp | nhdp-louvain | 2 | 2 |
| 9fd5bddf3d5e | citeseer | gcn | gcn-halo | 2 | 0 |
| 3b0603d46d6c | citeseer | gcn | gcn-drop | 2 | 0 |
| ac93105f6474 | citeseer | gat | gat-halo | 2 | 0 |
| 906ff56d0b7a | citeseer | gat | gat-drop | 2 | 0 |
| 9ad660a38dd1 | citeseer | gcnii | gcnii-halo | 2 | 0 |
| 4ba3fd0db062 | citeseer | gcnii | gcnii-drop | 2 | 0 |
| 6a9e32c3907a | citeseer | nhdp | nhdp | 2 | 0 |
| 43a3ffd1bbde | citeseer | nhdp | nhdp-nogate | 2 | 0 |
| 0e40e8ad4613 | citeseer | nhdp | nhdp-louvain | 2 | 0 |
| ded6c66a4c83 | citeseer | gcn | gcn-halo | 2 | 1 |
| 261d581b93b4 | citeseer | gcn | gcn-drop | 2 | 1 |
| 001e37ad916d | citeseer | gat | gat-halo | 2 | 1 |
| 0212913e2544 | citeseer | gat | gat-drop | 2 | 1 |
| 74aee8e58310 | citeseer | gcnii | gcnii-halo | 2 | 1 |
| 648758510d55 | citeseer | gcnii | gcnii-drop | 2 | 1 |
| 60ccd1ce0295 | citeseer | nhdp | nhdp | 2 | 1 |
| 348cd823a733 | citeseer | nhdp | nhdp-nogate | 2 | 1 |
| 8926b53ce105 | citeseer | nhdp | nhdp-louvain | 2 | 1 |
| a51e94efb55d | citeseer | gcn | gcn-halo | 2 | 2 |
| 540a027d0200 | citeseer | gcn | gcn-drop | 2 | 2 |
| 94aca99699fd | citeseer | gat | gat-halo | 2 | 2 |
| b0ea406aa3e4 | citeseer | gat | gat-drop | 2 | 2 |
| e829e6cda1da | citeseer | gcnii | gcnii-halo | 2 | 2 |
| 64c5311d35f4 | citeseer | gcnii | gcnii-drop | 2 | 2 |
| a15c8af1a742 | citeseer | nhdp | nhdp | 2 | 2 |
| 9e150fcbfe3c | citeseer | nhdp | nhdp-nogate | 2 | 2 |
| 8e73ed7195e6 | citeseer | nhdp | nhdp-louvain | 2 | 2 |
| 17ef4338562e | citeseer | gcn | gcn-halo | 2 | 0 |
| 770cf9deb773 | citeseer | gcn | gcn-drop | 2 | 0 |
| 73eb6c89c31e | citeseer | gat | gat-halo | 2 | 0 |
| b0273a6cdd08 | citeseer | gat | gat-drop | 2 | 0 |
| b1bf44851feb | citeseer | gcnii | gcnii-halo | 2 | 0 |
| d1c45894bd65 | citeseer | nhdp | nhdp | 2 | 1 |
| e9f32ea588bf | citeseer | nhdp | nhdp-nogate | 2 | 1 |
| 876042e0a6cf | citeseer | nhdp | nhdp-louvain | 2 | 1 |
| 757818ed419d | citeseer | gcn | gcn-halo | 2 | 2 |
| f619edfabe38 | citeseer | gcn | gcn-drop | 2 | 2 |
| 541e6dedac48 | citeseer | gat | gat-halo | 2 | 2 |
| 75f0659ac12f | citeseer | gat | gat-drop | 2 | 2 |
| a8961bf6b4be | citeseer | gcnii | gcnii-halo | 2 | 2 |
| 7b2f325263e3 | citeseer | gcnii | gcnii-drop | 2 | 2 |
| e3f9d1877749 | citeseer | nhdp | nhdp | 2 | 2 |
| b032b01213d7 | citeseer | nhdp | nhdp-nogate | 2 | 2 |
| 4d67ea849b9c | citeseer | nhdp | nhdp-louvain | 2 | 2 |
| 4379704d3df1 | citeseer | gcn | gcn-halo | 2 | 0 |
| 9a73621f33dd | citeseer | gcn | gcn-drop | 2 | 0 |
| 591a1b61f363 | citeseer | gat | gat-halo | 2 | 0 |
| 361d4ae5cbe7 | citeseer | gat | gat-drop | 2 | 0 |
| bd4309a660eb | citeseer | gcnii | gcnii-halo | 2 | 0 |
| 01911f748b8b | citeseer | gcnii | gcnii-drop | 2 | 0 |
| 2b21960190c4 | citeseer | nhdp | nhdp | 2 | 0 |
| 17de3996d98c | citeseer | nhdp | nhdp-nogate | 2 | 0 |
| d93d79a4b745 | citeseer | nhdp | nhdp-louvain | 2 | 0 |
| d7306f167f5f | citeseer | gcn | gcn-halo | 2 | 1 |
| 4457dcd9e5f2 | citeseer | gcn | gcn-drop | 2 | 1 |
| 0efbe838714d | citeseer | gat | gat-halo | 2 | 1 |
| b7c8e9cf2467 | citeseer | gat | gat-drop | 2 | 1 |
| e3f6878bf00c | citeseer | gcnii | gcnii-halo | 2 | 1 |
| dd92ad1dd83c | citeseer | gcnii | gcnii-drop | 2 | 1 |
| 0afc7f4705dd | citeseer | nhdp | nhdp | 2 | 1 |
| 37d1cb54e2d1 | citeseer | nhdp | nhdp-nogate | 2 | 1 |
| e39e84b1a275 | citeseer | nhdp | nhdp-louvain | 2 | 1 |
| 6eabddc04831 | citeseer | gcn | gcn-halo | 2 | 2 |
| da4950e1ac3a | citeseer | gcn | gcn-drop | 2 | 2 |
| 6442fc86578d | citeseer | gat | gat-halo | 2 | 2 |
| c320746a5563 | citeseer | gat | gat-drop | 2 | 2 |
| 4d52205bf613 | citeseer | gcnii | gcnii-halo | 2 | 2 |
| a130237bf2a2 | citeseer | gcnii | gcnii-drop | 2 | 2 |
| db2ac274357f | citeseer | nhdp | nhdp | 2 | 2 |
| 16cf8215bccb | citeseer | nhdp | nhdp-nogate | 2 | 2 |
| 77dd7c289eac | citeseer | nhdp | nhdp-louvain | 2 | 2 |
| 041008ace0c8 | citeseer | gcn | gcn-halo | 2 | 0 |
| 811fd3c1baaf | citeseer | gcn | gcn-drop | 2 | 0 |
| cd494a5b94a9 | citeseer | gat | gat-halo | 2 | 0 |
| 7602871f2974 | citeseer | gat | gat-drop | 2 | 0 |
| f9214c804ff9 | citeseer | gcnii | gcnii-halo | 2 | 0 |
| 2f3d85412792 | citeseer | gcnii | gcnii-drop | 2 | 0 |
| 3fa55e07daa6 | citeseer | nhdp | nhdp | 2 | 0 |
| 5b5ab3128ecb | citeseer | nhdp | nhdp-nogate | 2 | 0 |
| db2a8dfd4e89 | citeseer | nhdp | nhdp-louvain | 2 | 0 |
| 6521a436e8dc | citeseer | gcn | gcn-halo | 2 | 1 |
| d7216276a1fa | citeseer | gcn | gcn-drop | 2 | 1 |
| 3bcc72226e7e | citeseer | gat | gat-halo | 2 | 1 |
| fa7727d2f589 | citeseer | gat | gat-drop | 2 | 1 |
| c0ac8f2e54be | citeseer | gcnii | gcnii-halo | 2 | 1 |
| 403d8c24e63c | citeseer | gcnii | gcnii-drop | 2 | 1 |
| 6e55afdde3f7 | citeseer | nhdp | nhdp | 2 | 1 |
| 7e9e96fb8f4a | citeseer | nhdp | nhdp-nogate | 2 | 1 |
| 1a07055f3ec7 | citeseer | nhdp | nhdp-louvain | 2 | 1 |
| 5761b9c59992 | citeseer | gcn | gcn-halo | 2 | 2 |
| 4668e4994d67 | citeseer | gcn | gcn-drop | 2 | 2 |
| 8c7f0ed76614 | citeseer | gat | gat-halo | 2 | 2 |
| 65e87adbc265 | citeseer | gat | gat-drop | 2 | 2 |
| a2f1e2615e26 | citeseer | gcnii | gcnii-halo | 2 | 2 |
| e696f8df8f17 | citeseer | gcnii | gcnii-drop | 2 | 2 |
| 8036b45bfc12 | citeseer | nhdp | nhdp | 2 | 2 |
| 45079d954475 | citeseer | nhdp | nhdp-nogate | 2 | 2 |
| 7fa3344ce066 | citeseer | nhdp | nhdp-louvain | 2 | 2 |
| bbf5a1148eaf | citeseer | gcn | gcn-halo | 2 | 0 |
| 413b4011263f | citeseer | gcn | gcn-drop | 2 | 0 |
| b7751612d5e5 | citeseer | gat | gat-halo | 2 | 0 |
| 4fe227a46397 | citeseer | gat | gat-drop | 2 | 0 |
| 6a027b843b0f | citeseer | gcnii | gcnii-halo | 2 | 0 |
| 8edd1cd6e4e8 | citeseer | gcnii | gcnii-drop | 2 | 0 |
| caa768fbd0b5 | citeseer | nhdp | nhdp | 2 | 0 |
| dae60507c074 | citeseer | nhdp | nhdp-nogate | 2 | 0 |
| 9003116f7abc | citeseer | nhdp | nhdp-louvain | 2 | 0 |
| 4fb728d190ae | citeseer | gcn | gcn-halo | 2 | 1 |
| f24bf45cc1c2 | citeseer | gcn | gcn-drop | 2 | 1 |
| fadd8b1ee468 | citeseer | gat | gat-halo | 2 | 1 |
| 07a81a0f2d1a | citeseer | gat | gat-drop | 2 | 1 |
| bb5e225f4361 | citeseer | gcnii | gcnii-halo | 2 | 1 |
| 6386f4661144 | citeseer | gcnii | gcnii-drop | 2 | 1 |
| 0fda520dc69c | citeseer | nhdp | nhdp | 2 | 1 |
| 873a8c056670 | citeseer | nhdp | nhdp-nogate | 2 | 1 |
| 0adcbab15137 | citeseer | nhdp | nhdp-louvain | 2 | 1 |
| 8cf9c40ea458 | citeseer | gcn | gcn-halo | 2 | 2 |
| 21ad63037b60 | citeseer | gcn | gcn-drop | 2 | 2 |
| fd64ac41b777 | citeseer | gat | gat-halo | 2 | 2 |
| 1fca3e4fc50e | citeseer | gat | gat-drop | 2 | 2 |
| 5860ad7446d2 | citeseer | gcnii | gcnii-halo | 2 | 2 |
| 1516945da4ed | citeseer | gcnii | gcnii-drop | 2 | 2 |
| 7e2a03c4c91c | citeseer | nhdp | nhdp | 2 | 2 |
| 3f7bf59c3011 | citeseer | nhdp | nhdp-nogate | 2 | 2 |
| 38d90cea661f | citeseer | nhdp | nhdp-louvain | 2 | 2 |
| 463bf0497840 | citeseer | gcn | gcn-halo | 2 | 0 |
| a224f5a1452c | citeseer | gcn | gcn-drop | 2 | 0 |
| 1df111f45b6a | citeseer | gat | gat-halo | 2 | 0 |
| f9943052e456 | citeseer | gat | gat-drop | 2 | 0 |
| d5e695d67fde | citeseer | gcnii | gcnii-halo | 2 | 0 |
| 68a25e7b16df | citeseer | gcnii | gcnii-drop | 2 | 0 |
| 7a54c40015fd | citeseer | nhdp | nhdp | 2 | 0 |
| 0acd09393ea1 | citeseer | nhdp | nhdp-nogate | 2 | 0 |
| 035d7749e0a7 | citeseer | nhdp | nhdp-louvain | 2 | 0 |
| 231d262759fe | citeseer | gcn | gcn-halo | 2 | 1 |
| 21dacbe4a6d6 | citeseer | gcn | gcn-drop | 2 | 1 |
| d083fe912c5b | citeseer | gat | gat-halo | 2 | 1 |
| 301ae96966bb | citeseer | gat | gat-drop | 2 | 1 |
| 654282fbc805 | citeseer | gcnii | gcnii-drop | 2 | 2 |
| 8079a9bc6a77 | citeseer | nhdp | nhdp | 2 | 2 |
| e7cc4133a33c | citeseer | nhdp | nhdp-nogate | 2 | 2 |
| 59ea6465031f | citeseer | nhdp | nhdp-louvain | 2 | 2 |
| 948e1f16be3b | citeseer | gcn | gcn-halo | 2 | 0 |
| 1a2d5f14c9cb | citeseer | gcn | gcn-drop | 2 | 0 |
| 69927c9cfe25 | citeseer | gat | gat-halo | 2 | 0 |
| 87eb9ce6adfa | citeseer | gat | gat-drop | 2 | 0 |
| 2744d9942a52 | citeseer | gcnii | gcnii-halo | 2 | 0 |
| 52c8069725d1 | citeseer | gcnii | gcnii-drop | 2 | 0 |
| 5accc17fee2f | citeseer | nhdp | nhdp | 2 | 0 |
| f566bea84893 | citeseer | nhdp | nhdp-nogate | 2 | 0 |
| 7f668b13fe02 | citeseer | nhdp | nhdp-louvain | 2 | 0 |
| 4c8d7107262c | citeseer | gcn | gcn-halo | 2 | 1 |
| 82f8cfd473b7 | citeseer | gcn | gcn-drop | 2 | 1 |
| 3546c0e7b4ac | citeseer | gat | gat-halo | 2 | 1 |
| 54eafa2e20b9 | citeseer | gat | gat-drop | 2 | 1 |
| 6d0360a671c7 | citeseer | gcnii | gcnii-halo | 2 | 1 |
| a2361c186171 | citeseer | gcnii | gcnii-drop | 2 | 1 |
| dcaee11724a1 | citeseer | nhdp | nhdp | 2 | 1 |
| 275dd6ecf7cb | citeseer | nhdp | nhdp-nogate | 2 | 1 |
| 948d68512f14 | citeseer | nhdp | nhdp-louvain | 2 | 1 |
| 63dde733ad14 | citeseer | gcn | gcn-halo | 2 | 2 |
| 5df700101d96 | citeseer | gcn | gcn-drop | 2 | 2 |
| c15ff2e969b2 | citeseer | gat | gat-halo | 2 | 2 |
| e3e2f560eee7 | citeseer | gat | gat-drop | 2 | 2 |
| a63e4494b12c | citeseer | gcnii | gcnii-halo | 2 | 2 |
| 0f8755aee066 | citeseer | gcnii | gcnii-drop | 2 | 2 |
| 9f9df3c4a6b2 | citeseer | nhdp | nhdp | 2 | 2 |
| a25923ac8d36 | citeseer | nhdp | nhdp-nogate | 2 | 2 |
| d43b9f7ca791 | citeseer | nhdp | nhdp-louvain | 2 | 2 |
| 9c52c7e0941e | citeseer | gcn | gcn-halo | 2 | 0 |
| ede73710ae85 | citeseer | gcn | gcn-drop | 2 | 0 |
| ec798ebfb65d | citeseer | gat | gat-halo | 2 | 0 |
| 90c9551f823b | citeseer | gat | gat-drop | 2 | 0 |
| b43ef9573d5d | citeseer | gcnii | gcnii-halo | 2 | 0 |
| 19959e78f8c6 | citeseer | gcnii | gcnii-drop | 2 | 0 |
| d1983772418a | citeseer | nhdp | nhdp | 2 | 0 |
| 190872590a58 | citeseer | nhdp | nhdp-nogate | 2 | 0 |
| 5e80334a7fee | citeseer | nhdp | nhdp-louvain | 2 | 0 |
| 16705929b56e | citeseer | gcn | gcn-halo | 2 | 1 |
| 1bab9cc60e8d | citeseer | gcn | gcn-drop | 2 | 1 |
| 2167417762c1 | citeseer | gat | gat-halo | 2 | 1 |
| 0353f4bf9ea4 | citeseer | gat | gat-drop | 2 | 1 |
| 5f9bb93d23ae | citeseer | gcnii | gcnii-halo | 2 | 1 |
| aedb23604cdd | citeseer | gcnii | gcnii-drop | 2 | 1 |
| 1b4e5979fb5c | citeseer | nhdp | nhdp | 2 | 1 |
| b05130b7920c | citeseer | nhdp | nhdp-nogate | 2 | 1 |
| ab9415687990 | citeseer | nhdp | nhdp-louvain | 2 | 1 |
| 16e4f75f11f3 | citeseer | gcn | gcn-halo | 2 | 2 |
| 3297833913e2 | citeseer | gcn | gcn-drop | 2 | 2 |
| 130764fc9030 | citeseer | gat | gat-halo | 2 | 2 |
| 4684f9966265 | citeseer | gat | gat-drop | 2 | 2 |
| 8f96ec5b74cc | citeseer | gcnii | gcnii-halo | 2 | 2 |
| 9493a2681f8f | citeseer | gcnii | gcnii-drop | 2 | 2 |
| fc7e288a70f4 | citeseer | nhdp | nhdp | 2 | 2 |
| b38df31267ba | citeseer | nhdp | nhdp-nogate | 2 | 2 |
| 593e6a7d7edb | citeseer | nhdp | nhdp-louvain | 2 | 2 |
| 39bfcbe6b203 | pubmed | gcn | gcn-halo | 2 | 0 |
| f00ff981ab7f | pubmed | gcn | gcn-drop | 2 | 0 |
| a877c293e270 | pubmed | gat | gat-halo | 2 | 0 |
| df7a7603c53d | pubmed | gat | gat-drop | 2 | 0 |
| 8ef0b6ca4d17 | pubmed | gcnii | gcnii-halo | 2 | 0 |
| 0e2e6ac588e6 | pubmed | gcnii | gcnii-drop | 2 | 0 |
| b49b9a991ec9 | pubmed | nhdp | nhdp | 2 | 0 |
| 278d9041178f | pubmed | nhdp | nhdp-nogate | 2 | 0 |
| aea9875b39d4 | pubmed | nhdp | nhdp-louvain | 2 | 0 |
| fcd5a3711bce | pubmed | gcn | gcn-halo | 2 | 1 |
| 543772b26f40 | pubmed | gcn | gcn-drop | 2 | 1 |
| c2f61e3ee8b9 | pubmed | gat | gat-halo | 2 | 1 |
| 89824366e224 | pubmed | gat | gat-drop | 2 | 1 |
| f22857b59321 | pubmed | gcnii | gcnii-halo | 2 | 1 |
| 9bd99655d554 | pubmed | gcnii | gcnii-drop | 2 | 1 |
| fb73009c5086 | pubmed | nhdp | nhdp | 2 | 1 |
| 5e3bd7784c04 | pubmed | nhdp | nhdp-nogate | 2 | 1 |
| ac7259eae260 | pubmed | nhdp | nhdp-louvain | 2 | 1 |
| 52ddf7a61d32 | pubmed | gcn | gcn-halo | 2 | 2 |
| 43e1367a676f | pubmed | gcn | gcn-drop | 2 | 2 |
| a4e6e8c97eac | pubmed | gat | gat-halo | 2 | 2 |
| ed9cd9c37433 | pubmed | gat | gat-drop | 2 | 2 |
| 5bc30db7f12d | pubmed | gcnii | gcnii-halo | 2 | 2 |
| 82d209112e04 | pubmed | gcnii | gcnii-drop | 2 | 2 |
| 71e7fb0ee54d | pubmed | nhdp | nhdp | 2 | 2 |
| 8b2c1fec78aa | pubmed | nhdp | nhdp-nogate | 2 | 2 |
| a629538d08e1 | pubmed | nhdp | nhdp-louvain | 2 | 2 |
| 303f105f10ba | pubmed | gcn | gcn-halo | 2 | 0 |
| cbdcbfa275a1 | pubmed | gcn | gcn-drop | 2 | 0 |
| a13e672d2726 | pubmed | gat | gat-halo | 2 | 0 |
| a008be5321a2 | pubmed | gat | gat-drop | 2 | 0 |
| 9dde7e24a399 | pubmed | gcnii | gcnii-halo | 2 | 0 |
| e36ab83b7731 | pubmed | gcnii | gcnii-drop | 2 | 0 |
| 4e66eb424cd1 | pubmed | nhdp | nhdp | 2 | 0 |
| a970ea5e9165 | pubmed | nhdp | nhdp-nogate | 2 | 0 |
| aef6de433610 | pubmed | nhdp | nhdp-louvain | 2 | 0 |
| fa93c551fd47 | pubmed | gcn | gcn-halo | 2 | 1 |
| 062020d034f8 | pubmed | gcn | gcn-drop | 2 | 1 |
| e77f96e23b9f | pubmed | gat | gat-halo | 2 | 1 |
| c5de461d3bb3 | pubmed | gat | gat-drop | 2 | 1 |
| ba5adeecec63 | pubmed | gcnii | gcnii-halo | 2 | 1 |
| 3a316705a87f | pubmed | gcnii | gcnii-drop | 2 | 1 |
| 55d8af58c133 | pubmed | nhdp | nhdp | 2 | 1 |
| 39de1b087f26 | pubmed | nhdp | nhdp-nogate | 2 | 1 |
| 9463ce5a5e78 | pubmed | nhdp | nhdp-louvain | 2 | 1 |
| c0ceaafba0db | pubmed | gcn | gcn-halo | 2 | 2 |
| 62bc3e8b5e33 | pubmed | gcn | gcn-drop | 2 | 2 |
| 92a9f1387bd4 | pubmed | gat | gat-halo | 2 | 2 |
| a038ccd5afab | pubmed | gcnii | gcnii-halo | 2 | 0 |
| 3818099976f1 | pubmed | gcnii | gcnii-drop | 2 | 0 |
| a0e32b929b29 | pubmed | nhdp | nhdp | 2 | 0 |
| 827d0826d3fd | pubmed | nhdp | nhdp-nogate | 2 | 0 |
| c5b8984e926b | pubmed | nhdp | nhdp-louvain | 2 | 0 |
| c844ea1a4d2e | pubmed | gcn | gcn-halo | 2 | 1 |
| fcb07ec96f48 | pubmed | gcn | gcn-drop | 2 | 1 |
| b656c1840c02 | pubmed | gat | gat-halo | 2 | 1 |
| f292020566b0 | pubmed | gat | gat-drop | 2 | 1 |
| 2fe2814309c1 | pubmed | gcnii | gcnii-halo | 2 | 1 |
| 50296f193d11 | pubmed | gcnii | gcnii-drop | 2 | 1 |
| 066aa47664ec | pubmed | nhdp | nhdp | 2 | 1 |
| d7836a7a6364 | pubmed | nhdp | nhdp-nogate | 2 | 1 |
| 64dd55b55f3b | pubmed | nhdp | nhdp-louvain | 2 | 1 |
| 3d85a8ace9a5 | pubmed | gcn | gcn-halo | 2 | 2 |
| 28a243d3ee70 | pubmed | gcn | gcn-drop | 2 | 2 |
| ded99d673996 | pubmed | gat | gat-halo | 2 | 2 |
| eb74e23962f0 | pubmed | gat | gat-drop | 2 | 2 |
| eaa236531b6a | pubmed | gcnii | gcnii-halo | 2 | 2 |
| 9e4a9aeee0ab | pubmed | gcnii | gcnii-drop | 2 | 2 |
| a0dec7718ae5 | pubmed | nhdp | nhdp | 2 | 2 |
| c4b7485a87f0 | pubmed | nhdp | nhdp-nogate | 2 | 2 |
| b930dcc9781a | pubmed | nhdp | nhdp-louvain | 2 | 2 |
| 3f97eeb927b5 | pubmed | gcn | gcn-halo | 2 | 0 |
| be0bd33f89f7 | pubmed | gcn | gcn-drop | 2 | 0 |
| 2f5a6338d96b | pubmed | gat | gat-halo | 2 | 0 |
| 1ecdbb00265b | pubmed | gat | gat-drop | 2 | 0 |
| f80ffc1d973c | pubmed | gcnii | gcnii-halo | 2 | 0 |
| b568eb6acd25 | pubmed | gcnii | gcnii-drop | 2 | 0 |
| b7c5d4fd6cea | pubmed | nhdp | nhdp | 2 | 0 |
| 591195b86626 | pubmed | nhdp | nhdp-nogate | 2 | 0 |
| 6133a763f1e5 | pubmed | nhdp | nhdp-louvain | 2 | 0 |
| f707e31e18db | pubmed | gcn | gcn-halo | 2 | 1 |
| 2a9e9d78cd09 | pubmed | gcn | gcn-drop | 2 | 1 |
| 71cc1f762878 | pubmed | gat | gat-halo | 2 | 1 |
| cf998997e329 | pubmed | gat | gat-drop | 2 | 1 |
| 7e7b43def341 | pubmed | gcnii | gcnii-halo | 2 | 1 |
| 82230dd96dd3 | pubmed | gcnii | gcnii-drop | 2 | 1 |
| 1f608c5d2928 | pubmed | nhdp | nhdp | 2 | 1 |
| ad5036dc5ceb | pubmed | nhdp | nhdp-nogate | 2 | 1 |
| 04aa4ae4d077 | pubmed | nhdp | nhdp-louvain | 2 | 1 |
| f41a13d92f90 | pubmed | gcn | gcn-halo | 2 | 2 |
| 6fc569ac0e27 | pubmed | gcn | gcn-drop | 2 | 2 |
| 0f3e0b6afe2c | pubmed | gat | gat-halo | 2 | 2 |
| bf6bd34c0295 | pubmed | gat | gat-drop | 2 | 2 |
| c2e34d0e8fd3 | pubmed | gcnii | gcnii-halo | 2 | 2 |
| 35b61c21dcf8 | pubmed | gcnii | gcnii-drop | 2 | 2 |
| dff6d8d00d9a | pubmed | nhdp | nhdp | 2 | 2 |
| 8f3dd889ca32 | pubmed | nhdp | nhdp-nogate | 2 | 2 |
| afedeb91418e | pubmed | nhdp | nhdp-louvain | 2 | 2 |
| ba035d761b08 | pubmed | gcn | gcn-halo | 2 | 0 |
| cfefac15b62a | pubmed | gcn | gcn-drop | 2 | 0 |
| d2c8b6374646 | pubmed | gat | gat-halo | 2 | 0 |
| af5a33c8805b | pubmed | gat | gat-drop | 2 | 0 |
| 9a4e6557e7c8 | pubmed | gcnii | gcnii-halo | 2 | 0 |
| 2d3222c3da8b | pubmed | gcnii | gcnii-drop | 2 | 0 |
| 59534f0dab98 | pubmed | nhdp | nhdp | 2 | 0 |
| 0e33bb396b37 | pubmed | nhdp | nhdp-nogate | 2 | 0 |
| d6ae82186d46 | pubmed | nhdp | nhdp-louvain | 2 | 0 |
| 5441b679cf50 | pubmed | gcn | gcn-halo | 2 | 1 |
| e1792d9cc814 | pubmed | gcn | gcn-drop | 2 | 1 |
| 0904627fc3a8 | pubmed | gat | gat-halo | 2 | 1 |
| 4fbad09f3e5e | pubmed | gat | gat-drop | 2 | 1 |
| 1bc1a9027a23 | pubmed | gcnii | gcnii-halo | 2 | 1 |
| bf4d299672e8 | pubmed | gcnii | gcnii-drop | 2 | 1 |
| 87348ebe5020 | pubmed | nhdp | nhdp | 2 | 1 |
| 1f6a1aa80e59 | pubmed | nhdp | nhdp-nogate | 2 | 1 |
| 9da764560cca | pubmed | nhdp | nhdp-louvain | 2 | 1 |
| 07dec41db6dc | pubmed | gcn | gcn-halo | 2 | 2 |
| 049ca6f9a2a3 | pubmed | gcn | gcn-drop | 2 | 2 |
| 5f8b6cf1c4db | pubmed | gat | gat-halo | 2 | 2 |
| 5df2b3f10863 | pubmed | gat | gat-drop | 2 | 2 |
| e9aebe310616 | pubmed | gcnii | gcnii-halo | 2 | 2 |
| ff2c095417e8 | pubmed | gcnii | gcnii-drop | 2 | 2 |
| bcc8f2a400b0 | pubmed | nhdp | nhdp | 2 | 2 |
| f920af0cd39a | pubmed | nhdp | nhdp-nogate | 2 | 2 |
| 4efc9b8ff7c5 | pubmed | nhdp | nhdp-louvain | 2 | 2 |
| cb484854ae9d | pubmed | gcn | gcn-halo | 2 | 0 |
| 1fc740cc5305 | pubmed | gcn | gcn-drop | 2 | 0 |
| b3ec7ba5dead | pubmed | gat | gat-halo | 2 | 0 |
| 96f7eaff4b57 | pubmed | gat | gat-drop | 2 | 0 |
| c63adb7428be | pubmed | gcnii | gcnii-halo | 2 | 0 |
| 03f4051ffb73 | pubmed | gcnii | gcnii-drop | 2 | 0 |
| 042338e853a3 | pubmed | nhdp | nhdp | 2 | 0 |
| ff77259006c3 | pubmed | nhdp | nhdp-nogate | 2 | 0 |
| c76ed5e1d026 | pubmed | nhdp | nhdp-louvain | 2 | 0 |
| 518aa6ebeebc | pubmed | gcn | gcn-halo | 2 | 1 |
| 171812155ce1 | pubmed | gcn | gcn-drop | 2 | 1 |
| 6612c7c626e9 | pubmed | gat | gat-halo | 2 | 1 |
| 6764f579b87d | pubmed | gat | gat-drop | 2 | 1 |
| 5515e818f212 | pubmed | gcnii | gcnii-halo | 2 | 1 |
| 6df1bd4a5d8a | pubmed | gcnii | gcnii-drop | 2 | 1 |
| 522db6a800ed | pubmed | nhdp | nhdp | 2 | 1 |
| a8e3f48a83f3 | pubmed | nhdp | nhdp-nogate | 2 | 1 |
| ba451932afe5 | pubmed | nhdp | nhdp-louvain | 2 | 1 |
| 71feb81c131f | pubmed | gcn | gcn-halo | 2 | 2 |
| 24eb4e3d8f61 | pubmed | gcn | gcn-drop | 2 | 2 |
| 374764a47d40 | pubmed | gat | gat-halo | 2 | 2 |
| 7d47902275d4 | pubmed | gat | gat-drop | 2 | 2 |
| 6f64eb30a155 | pubmed | gcnii | gcnii-halo | 2 | 2 |
| 07069ca3f8f3 | pubmed | gcnii | gcnii-drop | 2 | 2 |
| 88c823518741 | pubmed | nhdp | nhdp | 2 | 2 |
| 6774cc3d77e0 | pubmed | nhdp | nhdp-nogate | 2 | 2 |
| 8e6f56692c12 | pubmed | nhdp | nhdp-louvain | 2 | 2 |
| 5bee3366af71 | pubmed | gcn | gcn-halo | 2 | 0 |
| e8e7090c4bae | pubmed | gcn | gcn-drop | 2 | 0 |
| 552b0c3167c1 | pubmed | gat | gat-drop | 2 | 1 |
| 1ff1a59007d9 | pubmed | gcnii | gcnii-halo | 2 | 1 |
| 930fac3f496c | pubmed | gcnii | gcnii-drop | 2 | 1 |
| 586875f3a205 | pubmed | nhdp | nhdp | 2 | 1 |
| 368ef022adf1 | pubmed | nhdp | nhdp-nogate | 2 | 1 |
| 25a61e1a31c5 | pubmed | nhdp | nhdp-louvain | 2 | 1 |
| a645d94ddbf3 | pubmed | gcn | gcn-halo | 2 | 2 |
| 169b2cbbead1 | pubmed | gcn | gcn-drop | 2 | 2 |
| 44415c39c8d0 | pubmed | gat | gat-halo | 2 | 2 |
| 2ff08daa5174 | pubmed | gat | gat-drop | 2 | 2 |
| 2d5b2f3f7e6d | pubmed | gcnii | gcnii-halo | 2 | 2 |
| 62c0531e24ef | pubmed | gcnii | gcnii-drop | 2 | 2 |
| 3d77b7bdef44 | pubmed | nhdp | nhdp | 2 | 2 |
| a42ea3905382 | pubmed | nhdp | nhdp-nogate | 2 | 2 |
| 9fd82e59caf7 | pubmed | nhdp | nhdp-louvain | 2 | 2 |
| 329eac369225 | pubmed | gcn | gcn-halo | 2 | 0 |
| 2985cd1b438a | pubmed | gcn | gcn-drop | 2 | 0 |
| de479c860864 | pubmed | gat | gat-halo | 2 | 0 |
| 106e476d939d | pubmed | gat | gat-drop | 2 | 0 |
| edcd330c649d | pubmed | gcnii | gcnii-halo | 2 | 0 |
| 8c1d044604b0 | pubmed | gcnii | gcnii-drop | 2 | 0 |
| a98ed7478ad9 | pubmed | nhdp | nhdp | 2 | 0 |
| 33b00d5e0ffa | pubmed | nhdp | nhdp-nogate | 2 | 0 |
| e7ebc25c2762 | pubmed | nhdp | nhdp-louvain | 2 | 0 |
| 76b1577f06c9 | pubmed | gcn | gcn-halo | 2 | 1 |
| a1c69d0bb941 | pubmed | gcn | gcn-drop | 2 | 1 |
| 172053987841 | pubmed | gat | gat-halo | 2 | 1 |
| 38884b388a45 | pubmed | gat | gat-drop | 2 | 1 |
| edb9b1389933 | pubmed | gcnii | gcnii-halo | 2 | 1 |
| e7a70f9deeb3 | pubmed | gcnii | gcnii-drop | 2 | 1 |
| 1a64c1f3aaac | pubmed | nhdp | nhdp | 2 | 1 |
| 163165e2a671 | pubmed | nhdp | nhdp-nogate | 2 | 1 |
| 9874917a2bdc | pubmed | nhdp | nhdp-louvain | 2 | 1 |
| 8413292878d9 | pubmed | gcn | gcn-halo | 2 | 2 |
| ee46e2a4b465 | pubmed | gcn | gcn-drop | 2 | 2 |
| 02ce38b3d7a4 | pubmed | gat | gat-halo | 2 | 2 |
| 542ba604e5a0 | pubmed | gat | gat-drop | 2 | 2 |
| 8fdc76940785 | pubmed | gcnii | gcnii-halo | 2 | 2 |
| ce30ce070efc | pubmed | gcnii | gcnii-drop | 2 | 2 |
| 1777cad5f64a | pubmed | nhdp | nhdp | 2 | 2 |
| ead474bdd942 | pubmed | nhdp | nhdp-nogate | 2 | 2 |
| d615fde546fd | pubmed | nhdp | nhdp-louvain | 2 | 2 |
| 0d464e6af15e | pubmed | gcn | gcn-halo | 2 | 0 |
| 9a673b7aadfe | pubmed | gcn | gcn-drop | 2 | 0 |
| fcb1e0562196 | pubmed | gat | gat-halo | 2 | 0 |
| f90688fbe875 | pubmed | gat | gat-drop | 2 | 0 |
| 5ef6f83340b0 | pubmed | gcnii | gcnii-halo | 2 | 0 |
| 1842e36fb62f | pubmed | gcnii | gcnii-drop | 2 | 0 |
| c7f578b36210 | pubmed | nhdp | nhdp | 2 | 0 |
| cd26cc62dfa0 | pubmed | nhdp | nhdp-nogate | 2 | 0 |
| f4780f595122 | pubmed | nhdp | nhdp-louvain | 2 | 0 |
| c5e551559d41 | pubmed | gcn | gcn-halo | 2 | 1 |
| d607c7faf547 | pubmed | gcn | gcn-drop | 2 | 1 |
| 9539c3a0b0e6 | pubmed | gat | gat-halo | 2 | 1 |
| 7eed3e309f26 | pubmed | gat | gat-drop | 2 | 1 |
| cac0de89f973 | pubmed | gcnii | gcnii-halo | 2 | 1 |
| 94ce3bf40da8 | pubmed | gcnii | gcnii-drop | 2 | 1 |
| 90a9cdb38dc7 | pubmed | nhdp | nhdp | 2 | 1 |
| aa4ff056c6a9 | pubmed | nhdp | nhdp-nogate | 2 | 1 |
| 1c967d0f5619 | pubmed | nhdp | nhdp-louvain | 2 | 1 |
| 0dbb52decc67 | pubmed | gcn | gcn-halo | 2 | 2 |
| ca610f8ca562 | pubmed | gcn | gcn-drop | 2 | 2 |
| f8084f82686b | pubmed | gat | gat-halo | 2 | 2 |
| 6b1bfc0dd123 | pubmed | gat | gat-drop | 2 | 2 |
| 8fbc4e4db1ec | pubmed | gcnii | gcnii-halo | 2 | 2 |
| aa4e329d93ed | pubmed | gcnii | gcnii-drop | 2 | 2 |
| 337c97c72c05 | pubmed | nhdp | nhdp | 2 | 2 |
| 39a0ecc0a1b3 | pubmed | nhdp | nhdp-nogate | 2 | 2 |
| 2762bec5b96b | pubmed | nhdp | nhdp-louvain | 2 | 2 |
| 0a9df4a09efd | pubmed | gcn | gcn-halo | 2 | 0 |
| e1f12fba72d4 | pubmed | gcn | gcn-drop | 2 | 0 |
| 790afa208561 | pubmed | gat | gat-halo | 2 | 0 |
| ff34361443a9 | pubmed | gat | gat-drop | 2 | 0 |
| ea87bb151715 | pubmed | gcnii | gcnii-halo | 2 | 0 |
| 3c96d34ac8ee | pubmed | gcnii | gcnii-drop | 2 | 0 |
| 9e2e5ed69f43 | pubmed | nhdp | nhdp | 2 | 0 |
| a209cadbb35f | pubmed | nhdp | nhdp-nogate | 2 | 0 |
| 8b04aac55de4 | pubmed | nhdp | nhdp-louvain | 2 | 0 |
| d02c465053fd | pubmed | gcn | gcn-halo | 2 | 1 |
| 07263242f299 | pubmed | gcn | gcn-drop | 2 | 1 |
| 769a65c1dc7d | pubmed | gat | gat-halo | 2 | 1 |
| 6c0c6c19a616 | pubmed | gat | gat-drop | 2 | 1 |
| 2bc97db2b8eb | pubmed | gcnii | gcnii-halo | 2 | 1 |
| 25f16665cfe0 | pubmed | gcnii | gcnii-drop | 2 | 1 |
| 71f2e5c3dd3e | pubmed | nhdp | nhdp | 2 | 1 |
| 72aa354bd0c7 | pubmed | nhdp | nhdp-nogate | 2 | 1 |
| 3f73103ead87 | pubmed | nhdp | nhdp-louvain | 2 | 1 |
| 09df1b4f48ed | pubmed | gcn | gcn-halo | 2 | 2 |
| 0d56436f074e | pubmed | gcn | gcn-drop | 2 | 2 |
| 0adeda32573c | pubmed | gat | gat-halo | 2 | 2 |
| 7f0f02dbaf7d | pubmed | gat | gat-drop | 2 | 2 |
| 9c255f180f32 | pubmed | gcnii | gcnii-halo | 2 | 2 |
| 45b1f4972bb1 | pubmed | gcnii | gcnii-drop | 2 | 2 |
| 7db3ca8d8f91 | pubmed | nhdp | nhdp | 2 | 2 |
| 2ae8c7142fe4 | pubmed | nhdp | nhdp-nogate | 2 | 2 |
| f1b2e336d5c4 | pubmed | nhdp | nhdp-louvain | 2 | 2 |
| a40d9e30c941 | pubmed | gcn | gcn-halo | 2 | 0 |
| 57366f4cb381 | pubmed | gcn | gcn-drop | 2 | 0 |
| 3db9a0c33841 | pubmed | gat | gat-halo | 2 | 0 |
| 32a33afd908f | pubmed | gat | gat-drop | 2 | 0 |
| 53f2d3530e1e | pubmed | gcnii | gcnii-halo | 2 | 0 |
| 57159296a35e | pubmed | gcnii | gcnii-drop | 2 | 0 |
| 7cf924293107 | pubmed | nhdp | nhdp | 2 | 0 |
| b977a84369f6 | pubmed | nhdp | nhdp-nogate | 2 | 0 |
| e816e245de7e | pubmed | nhdp | nhdp-louvain | 2 | 0 |
| a3ce002868b1 | pubmed | gcn | gcn-halo | 2 | 1 |
| 8f8b0288d1c5 | pubmed | gat | gat-halo | 2 | 2 |
| faf9236dc394 | pubmed | gat | gat-drop | 2 | 2 |
| 5706a140b2cb | pubmed | gcnii | gcnii-halo | 2 | 2 |
| d44f0801c5ad | pubmed | gcnii | gcnii-drop | 2 | 2 |
| c5af5f5cc1d6 | pubmed | nhdp | nhdp | 2 | 2 |
| b5271f84c408 | pubmed | nhdp | nhdp-nogate | 2 | 2 |
| c32ad86fc94e | pubmed | nhdp | nhdp-louvain | 2 | 2 |
| 21133a8379b1 | pubmed | gcn | gcn-halo | 2 | 0 |
| dc8de4372590 | pubmed | gcn | gcn-drop | 2 | 0 |
| 7917b149b7f5 | pubmed | gat | gat-halo | 2 | 0 |
| b3045c022ff3 | pubmed | gat | gat-drop | 2 | 0 |
| a501c465909a | pubmed | gcnii | gcnii-halo | 2 | 0 |
| 00f8a0b02e2a | pubmed | gcnii | gcnii-drop | 2 | 0 |
| e7a48f1023f9 | pubmed | nhdp | nhdp | 2 | 0 |
| c8aab01ac6f2 | pubmed | nhdp | nhdp-nogate | 2 | 0 |
| 5906692c4e4e | pubmed | nhdp | nhdp-louvain | 2 | 0 |
| 09d83b5f0c20 | pubmed | gcn | gcn-halo | 2 | 1 |
| bac97fde5601 | pubmed | gcn | gcn-drop | 2 | 1 |
| b08089ccf6e9 | pubmed | gat | gat-halo | 2 | 1 |
| 23e683e15d4b | pubmed | gat | gat-drop | 2 | 1 |
| fbc50e7154cb | pubmed | gcnii | gcnii-halo | 2 | 1 |
| 5af95a3479f7 | pubmed | gcnii | gcnii-drop | 2 | 1 |
| 4c46e82e8bac | pubmed | nhdp | nhdp | 2 | 1 |
| 024bb6e0e5a0 | pubmed | nhdp | nhdp-nogate | 2 | 1 |
| e644a4436720 | pubmed | nhdp | nhdp-louvain | 2 | 1 |
| 3b8bccf466f9 | pubmed | gcn | gcn-halo | 2 | 2 |
| 657d7a8a6264 | pubmed | gcn | gcn-drop | 2 | 2 |
| dc3b8bf26375 | pubmed | gat | gat-halo | 2 | 2 |
| b18e7540d3f6 | pubmed | gat | gat-drop | 2 | 2 |
| 992f2996ed3b | pubmed | gcnii | gcnii-halo | 2 | 2 |
| c7274591468e | pubmed | gcnii | gcnii-drop | 2 | 2 |
| 98ce640cdd5d | pubmed | nhdp | nhdp | 2 | 2 |
| a1ec27f2f423 | pubmed | nhdp | nhdp-nogate | 2 | 2 |
| 7cb8d17ce124 | pubmed | nhdp | nhdp-louvain | 2 | 2 |
| 6b867ef3929c | photo | gcn | gcn-halo | 2 | 0 |
| 00bb9410e294 | photo | gcn | gcn-drop | 2 | 0 |
| 3a248a09105b | photo | gat | gat-halo | 2 | 0 |
| 656679f16a48 | photo | gat | gat-drop | 2 | 0 |
| b06cf60ba510 | photo | gcnii | gcnii-halo | 2 | 0 |
| 460e2a2020a3 | photo | gcnii | gcnii-drop | 2 | 0 |
| 7123e4134e40 | photo | nhdp | nhdp | 2 | 0 |
| cbc1f1f54f5f | photo | nhdp | nhdp-nogate | 2 | 0 |
| 91853f26e874 | photo | nhdp | nhdp-louvain | 2 | 0 |
| af99328055a3 | photo | gcn | gcn-halo | 2 | 1 |
| a4bbe731a848 | photo | gcn | gcn-drop | 2 | 1 |
| a51584be5c7d | photo | gat | gat-halo | 2 | 1 |
| 67d17e9fd1d9 | photo | gat | gat-drop | 2 | 1 |
| 8f39e83d17d8 | photo | gcnii | gcnii-halo | 2 | 1 |
| a4284b5faf71 | photo | gcnii | gcnii-drop | 2 | 1 |
| 591601952e95 | photo | nhdp | nhdp | 2 | 1 |
| 4b573834134b | photo | nhdp | nhdp-nogate | 2 | 1 |
| 7b02ec458669 | photo | nhdp | nhdp-louvain | 2 | 1 |
| b9013a4c4c7a | photo | gcn | gcn-halo | 2 | 2 |
| 291ac0d9d5ba | photo | gcn | gcn-drop | 2 | 2 |
| a1762c4e0945 | photo | gat | gat-halo | 2 | 2 |
| 0c956a3f7702 | photo | gat | gat-drop | 2 | 2 |
| 64e72da9b909 | photo | gcnii | gcnii-halo | 2 | 2 |
| 3b1cce035764 | photo | gcnii | gcnii-drop | 2 | 2 |
| cc79ef0b7f7b | photo | nhdp | nhdp | 2 | 2 |
| ab240b3426db | photo | nhdp | nhdp-nogate | 2 | 2 |
| a9774e2677ba | photo | nhdp | nhdp-louvain | 2 | 2 |
| 5b6a47ae570f | photo | gcn | gcn-halo | 2 | 0 |
| 56c5daf05951 | photo | gcn | gcn-drop | 2 | 0 |
| 5e2cf4acb40a | photo | gat | gat-halo | 2 | 0 |
| 2dcf06601b29 | photo | gat | gat-drop | 2 | 0 |
| c1745cc096b5 | photo | gcnii | gcnii-halo | 2 | 0 |
| d78d11e7b2ea | photo | gcnii | gcnii-drop | 2 | 0 |
| 402557a9c827 | photo | nhdp | nhdp | 2 | 0 |
| 58cf4aaa3c01 | photo | nhdp | nhdp-nogate | 2 | 0 |
| 83aa83e22f61 | photo | nhdp | nhdp-louvain | 2 | 0 |
| e7191959e07d | photo | gcn | gcn-halo | 2 | 1 |
| ff5aff305f1e | photo | gcn | gcn-drop | 2 | 1 |
| a7110e35972c | photo | gat | gat-halo | 2 | 1 |
| 2f6fce932dba | photo | gat | gat-drop | 2 | 1 |
| d9ed076fb319 | photo | gcnii | gcnii-halo | 2 | 1 |
| b5bc08c9fc3e | photo | gcnii | gcnii-drop | 2 | 1 |
| eeb96fc37c59 | photo | nhdp | nhdp | 2 | 1 |
| 7fb3aebd4eef | photo | nhdp | nhdp-nogate | 2 | 1 |
| 3125b0a7a08a | photo | nhdp | nhdp-louvain | 2 | 1 |
| 9dc4ad1b3d95 | photo | gcn | gcn-halo | 2 | 2 |
| b5ae57d85b0d | photo | gcn | gcn-drop | 2 | 2 |
| 2a733044f97a | photo | gat | gat-halo | 2 | 2 |
| 67e5cda2cb83 | photo | gat | gat-drop | 2 | 2 |
| 902af09c8dff | photo | gcnii | gcnii-halo | 2 | 2 |
| 7d21dbacb3dc | photo | gcnii | gcnii-drop | 2 | 2 |
| 02c048e4d89c | photo | nhdp | nhdp | 2 | 2 |
| 7730a616662c | photo | nhdp | nhdp-nogate | 2 | 2 |
| 1ae201a9bb37 | photo | nhdp | nhdp-louvain | 2 | 2 |
| 82859b4c0c8f | photo | gcn | gcn-halo | 2 | 0 |
| 5093da11b5a8 | photo | gcn | gcn-drop | 2 | 0 |
| d3e8357112bb | photo | gat | gat-halo | 2 | 0 |
| 2107b634b2f8 | photo | gat | gat-drop | 2 | 0 |
| 2aedaf7be3b0 | photo | gcnii | gcnii-halo | 2 | 0 |
| 0be903214701 | photo | gcnii | gcnii-drop | 2 | 0 |
| f309c82f6426 | photo | nhdp | nhdp | 2 | 0 |
| bf322041d10c | photo | nhdp | nhdp-nogate | 2 | 0 |
| 8a57334b004a | photo | nhdp | nhdp-louvain | 2 | 0 |
| 40503118b289 | photo | gcn | gcn-halo | 2 | 1 |
| 5b73562be779 | photo | gcn | gcn-drop | 2 | 1 |
| 4bf3d3142851 | photo | gat | gat-halo | 2 | 1 |
| e943a9d22859 | photo | gat | gat-drop | 2 | 1 |
| 3303b33abb79 | photo | gcnii | gcnii-halo | 2 | 1 |
| 91cbc5e8e476 | photo | gcnii | gcnii-drop | 2 | 1 |
| 91e82aecc901 | photo | nhdp | nhdp | 2 | 1 |
| c7af54d130c3 | photo | nhdp | nhdp-nogate | 2 | 1 |
| 6e2d84cf2e42 | photo | nhdp | nhdp-louvain | 2 | 1 |
| f5fdb4993365 | photo | gcn | gcn-drop | 2 | 0 |
| 242389dcbfa6 | photo | gat | gat-halo | 2 | 0 |
| 6c704a936c2b | photo | gat | gat-drop | 2 | 0 |
| 9b8a79f97b33 | photo | gcnii | gcnii-halo | 2 | 0 |
| 819874893fa1 | photo | gcnii | gcnii-drop | 2 | 0 |
| 05f57916cbac | photo | nhdp | nhdp | 2 | 0 |
| edfa5962b86f | photo | nhdp | nhdp-nogate | 2 | 0 |
| 467034497096 | photo | nhdp | nhdp-louvain | 2 | 0 |
| 42e72d0eaea3 | photo | gcn | gcn-halo | 2 | 1 |
| db108baf2c72 | photo | gcn | gcn-drop | 2 | 1 |
| acb8072dc87c | photo | gat | gat-halo | 2 | 1 |
| 2dc03d2abd26 | photo | gat | gat-drop | 2 | 1 |
| af79a559a290 | photo | gcnii | gcnii-halo | 2 | 1 |
| 31d2d890373e | photo | gcnii | gcnii-drop | 2 | 1 |
| a82467734c6d | photo | nhdp | nhdp | 2 | 1 |
| 59277bc39ef5 | photo | nhdp | nhdp-nogate | 2 | 1 |
| 2a0601392a26 | photo | nhdp | nhdp-louvain | 2 | 1 |
| 11e12bf3a1ed | photo | gcn | gcn-halo | 2 | 2 |
| e642faae12b7 | photo | gcn | gcn-drop | 2 | 2 |
| 3001e55697ae | photo | gat | gat-halo | 2 | 2 |
| da24d834a44a | photo | gat | gat-drop | 2 | 2 |
| b64b581c0216 | photo | gcnii | gcnii-halo | 2 | 2 |
| fe2aed4d789a | photo | gcnii | gcnii-drop | 2 | 2 |
| e5b076a3b2ce | photo | nhdp | nhdp | 2 | 2 |
| 4a81d7090022 | photo | nhdp | nhdp-nogate | 2 | 2 |
| 579d5519f670 | photo | nhdp | nhdp-louvain | 2 | 2 |
| 4f4531b083ca | photo | gcn | gcn-halo | 2 | 0 |
| 857204495185 | photo | gcn | gcn-drop | 2 | 0 |
| e828843d9453 | photo | gat | gat-halo | 2 | 0 |
| 4ff4b43d8568 | photo | gat | gat-drop | 2 | 0 |
| 1ab03e89f021 | photo | gcnii | gcnii-halo | 2 | 0 |
| 064dde0e7983 | photo | gcnii | gcnii-drop | 2 | 0 |
| 96185f645122 | photo | nhdp | nhdp | 2 | 0 |
| ad8fcb93e1ec | photo | nhdp | nhdp-nogate | 2 | 0 |
| 354f2eb8a14f | photo | nhdp | nhdp-louvain | 2 | 0 |
| 43245379adb5 | photo | gcn | gcn-halo | 2 | 1 |
| d9f3f0f07bd9 | photo | gcn | gcn-drop | 2 | 1 |
| a1e812e4d7d3 | photo | gat | gat-halo | 2 | 1 |
| 48e6e2f26aa7 | photo | gat | gat-drop | 2 | 1 |
| 33af2d7616f9 | photo | gcnii | gcnii-halo | 2 | 1 |
| 516caea0145e | photo | gcnii | gcnii-drop | 2 | 1 |
| 308af6af2e23 | photo | nhdp | nhdp | 2 | 1 |
| ac318c95c62b | photo | nhdp | nhdp-nogate | 2 | 1 |
| fb38923bb6bb | photo | nhdp | nhdp-louvain | 2 | 1 |
| 0c1c58822c85 | photo | gcn | gcn-halo | 2 | 2 |
| ad0883e90470 | photo | gcn | gcn-drop | 2 | 2 |
| ef7a59453ad7 | photo | gat | gat-halo | 2 | 2 |
| a6cd137550e2 | photo | gat | gat-drop | 2 | 2 |
| d09f525694d6 | photo | gcnii | gcnii-halo | 2 | 2 |
| eb28a718662f | photo | gcnii | gcnii-drop | 2 | 2 |
| ffcb6f7d644f | photo | nhdp | nhdp | 2 | 2 |
| eea6b027faa6 | photo | nhdp | nhdp-nogate | 2 | 2 |
| a86f01036044 | photo | nhdp | nhdp-louvain | 2 | 2 |
| 4ff2fe3da33d | photo | gcn | gcn-halo | 2 | 0 |
| b4ef33dd381a | photo | gcn | gcn-drop | 2 | 0 |
| caf0c09347ce | photo | gat | gat-halo | 2 | 0 |
| 69859644549a | photo | gat | gat-drop | 2 | 0 |
| 9912a1407ae8 | photo | gcnii | gcnii-halo | 2 | 0 |
| fd6a321bfa09 | photo | gcnii | gcnii-drop | 2 | 0 |
| fb43a5259607 | photo | nhdp | nhdp | 2 | 0 |
| 4caa2c4417f5 | photo | nhdp | nhdp-nogate | 2 | 0 |
| e2344d9d1ef5 | photo | nhdp | nhdp-louvain | 2 | 0 |
| 4b68bc80e806 | photo | gcn | gcn-halo | 2 | 1 |
| a2ed25da9918 | photo | gcn | gcn-drop | 2 | 1 |
| 6d284160c600 | photo | gat | gat-halo | 2 | 1 |
| afc7249ddba6 | photo | gat | gat-drop | 2 | 1 |
| 6f270e17f315 | photo | gcnii | gcnii-halo | 2 | 1 |
| 606a1a00d024 | photo | gcnii | gcnii-drop | 2 | 1 |
| 7f0436a1c5c3 | photo | nhdp | nhdp | 2 | 1 |
| b89a2a0857cf | photo | nhdp | nhdp-nogate | 2 | 1 |
| 2de4c629a835 | photo | nhdp | nhdp-louvain | 2 | 1 |
| 28dda4ed9ec1 | photo | gcn | gcn-halo | 2 | 2 |
| 442e8cfb82ea | photo | gcn | gcn-drop | 2 | 2 |
| 76068f3e3c23 | photo | gat | gat-halo | 2 | 2 |
| e1806d12fc45 | photo | gat | gat-drop | 2 | 2 |
| a8406864d607 | photo | gcnii | gcnii-halo | 2 | 2 |
| cb9df431fc39 | photo | gcnii | gcnii-drop | 2 | 2 |
| 089a4ac392c4 | photo | nhdp | nhdp | 2 | 2 |
| 7fcad63e98a6 | photo | nhdp | nhdp-nogate | 2 | 2 |
| f0062d9153ce | photo | nhdp | nhdp-louvain | 2 | 2 |
| c636f65041ce | photo | gcn | gcn-halo | 2 | 0 |
| 6cac85cf994f | photo | gcn | gcn-drop | 2 | 0 |
| d86491d9ec42 | photo | gat | gat-halo | 2 | 0 |
| 8a17aba8d340 | photo | gat | gat-drop | 2 | 0 |
| 390c0d1f82bd | photo | gcnii | gcnii-halo | 2 | 0 |
| 8b74263a86e6 | photo | gcnii | gcnii-drop | 2 | 0 |
| f053e3d94ef6 | photo | nhdp | nhdp | 2 | 0 |
| f24b5fb4e72c | photo | nhdp | nhdp-nogate | 2 | 0 |
| f09ad10ccdbd | photo | nhdp | nhdp-louvain | 2 | 0 |
| 97c16a3309fb | photo | gcn | gcn-halo | 2 | 1 |
| 4161460911c8 | photo | gcn | gcn-drop | 2 | 1 |
| d4dcd70d068e | photo | gat | gat-halo | 2 | 1 |
| 3f5dfc230f06 | photo | gat | gat-drop | 2 | 1 |
| 9c284cf9a967 | photo | gcnii | gcnii-halo | 2 | 1 |
| 89e9fa8c349e | photo | gcnii | gcnii-drop | 2 | 1 |
| d4719a8a58e4 | photo | nhdp | nhdp | 2 | 1 |
| 9fc7effa426d | photo | nhdp | nhdp-nogate | 2 | 1 |
| 27e93880b117 | photo | nhdp | nhdp-louvain | 2 | 1 |
| 5e9820f6afd4 | photo | gcn | gcn-halo | 2 | 2 |
| 642c57bce3c9 | photo | gcn | gcn-drop | 2 | 2 |
| d9bdc31e57bf | photo | gat | gat-halo | 2 | 2 |
| 4862189b1086 | photo | gat | gat-drop | 2 | 2 |
| 249f1de5c90d | photo | gcnii | gcnii-halo | 2 | 2 |
| f1e8c512c41e | photo | gcnii | gcnii-drop | 2 | 2 |
| 4f7234833bb2 | photo | nhdp | nhdp | 2 | 2 |
| 2669f0d6b928 | photo | nhdp | nhdp-nogate | 2 | 2 |
| ff1401fd3b15 | photo | gcn | gcn-halo | 2 | 1 |
| 7774c9dc65bf | photo | gcn | gcn-drop | 2 | 1 |
| 15d2f7de3bb7 | photo | gat | gat-halo | 2 | 1 |
| b088969ad890 | photo | gat | gat-drop | 2 | 1 |
| c56f73f69b67 | photo | gcnii | gcnii-halo | 2 | 1 |
| b140714486ab | photo | gcnii | gcnii-drop | 2 | 1 |
| 57ec817ddcde | photo | nhdp | nhdp | 2 | 1 |
| e6a4c715bb5c | photo | nhdp | nhdp-nogate | 2 | 1 |
| 7c695c962537 | photo | nhdp | nhdp-louvain | 2 | 1 |
| 23ac444c9ed7 | photo | gcn | gcn-halo | 2 | 2 |
| f793634f74e5 | photo | gcn | gcn-drop | 2 | 2 |
| b9d1ee3fd643 | photo | gat | gat-halo | 2 | 2 |
| 0f1d962f8885 | photo | gat | gat-drop | 2 | 2 |
| 81d2db3a88c3 | photo | gcnii | gcnii-halo | 2 | 2 |
| 0c30670f09e4 | photo | gcnii | gcnii-drop | 2 | 2 |
| d4329a632643 | photo | nhdp | nhdp | 2 | 2 |
| 153481be52f7 | photo | nhdp | nhdp-nogate | 2 | 2 |
| 6feed6fa17eb | photo | nhdp | nhdp-louvain | 2 | 2 |
| d0e97ff342e3 | photo | gcn | gcn-halo | 2 | 0 |
| 1db183b1e514 | photo | gcn | gcn-drop | 2 | 0 |
| d48e1e7ed902 | photo | gat | gat-halo | 2 | 0 |
| ffd1481352a9 | photo | gat | gat-drop | 2 | 0 |
| daa660b07099 | photo | gcnii | gcnii-halo | 2 | 0 |
| cac4ee46e90f | photo | gcnii | gcnii-drop | 2 | 0 |
| 7490149fedc9 | photo | nhdp | nhdp | 2 | 0 |
| 47d1d7ff2219 | photo | nhdp | nhdp-nogate | 2 | 0 |
| 47ceab5a7509 | photo | nhdp | nhdp-louvain | 2 | 0 |
| 8cc3d1175714 | photo | gcn | gcn-halo | 2 | 1 |
| cce0173ecadc | photo | gcn | gcn-drop | 2 | 1 |
| 04f48f4defe8 | photo | gat | gat-halo | 2 | 1 |
| a787c5386a79 | photo | gat | gat-drop | 2 | 1 |
| efd9422f95fb | photo | gcnii | gcnii-halo | 2 | 1 |
| abee4507456a | photo | gcnii | gcnii-drop | 2 | 1 |
| c61829f44ff5 | photo | nhdp | nhdp | 2 | 1 |
| a3208d522888 | photo | nhdp | nhdp-nogate | 2 | 1 |
| 8ac0619830ff | photo | nhdp | nhdp-louvain | 2 | 1 |
| b843d87dc66a | photo | gcn | gcn-halo | 2 | 2 |
| f9ee607b6c90 | photo | gcn | gcn-drop | 2 | 2 |
| 4599ae31a096 | photo | gat | gat-halo | 2 | 2 |
| dfa7f8e01558 | photo | gat | gat-drop | 2 | 2 |
| f3c90038b5ca | photo | gcnii | gcnii-halo | 2 | 2 |
| 7c6d494a592a | photo | gcnii | gcnii-drop | 2 | 2 |
| 0b5eaa8f42c9 | photo | nhdp | nhdp | 2 | 2 |
| c7b2390caa5e | photo | nhdp | nhdp-nogate | 2 | 2 |
| 4d5cbdf7223d | photo | nhdp | nhdp-louvain | 2 | 2 |
| 16be4441f9d0 | photo | gcn | gcn-halo | 2 | 0 |
| f3e947286811 | photo | gcn | gcn-drop | 2 | 0 |
| def9cf16afb8 | photo | gat | gat-halo | 2 | 0 |
| 585884228819 | photo | gat | gat-drop | 2 | 0 |
| c7552f4defea | photo | gcnii | gcnii-halo | 2 | 0 |
| 881e8ebd8fb0 | photo | gcnii | gcnii-drop | 2 | 0 |
| 35357e4f9ba1 | photo | nhdp | nhdp | 2 | 0 |
| 02f8dc2e9bc4 | photo | nhdp | nhdp-nogate | 2 | 0 |
| 079e7aa0ecfa | photo | nhdp | nhdp-louvain | 2 | 0 |
| d3a4d1f192c7 | photo | gcn | gcn-halo | 2 | 1 |
| 1ab547e5592b | photo | gcn | gcn-drop | 2 | 1 |
| 86d97acc898f | photo | gat | gat-halo | 2 | 1 |
| d7752ae7c0b9 | photo | gat | gat-drop | 2 | 1 |
| 38ab7537a314 | photo | gcnii | gcnii-halo | 2 | 1 |
| 4f01635f308e | photo | gcnii | gcnii-drop | 2 | 1 |
| 0fb6c221687e | photo | nhdp | nhdp | 2 | 1 |
| 5895b1b7d9d4 | photo | nhdp | nhdp-nogate | 2 | 1 |
| 01560b191948 | photo | nhdp | nhdp-louvain | 2 | 1 |
| f44dfbbfa198 | photo | gcn | gcn-halo | 2 | 2 |
| 1776b0bcf37d | photo | gcn | gcn-drop | 2 | 2 |
| 71a75fa4fa0c | photo | gat | gat-halo | 2 | 2 |
| 9bc102ebefd2 | photo | gat | gat-drop | 2 | 2 |
| 501021cea80c | photo | gcnii | gcnii-halo | 2 | 2 |
| a2670ed43e85 | photo | gcnii | gcnii-drop | 2 | 2 |
| 7020c0cccc7f | photo | nhdp | nhdp | 2 | 2 |
| 46f487e38f9f | photo | nhdp | nhdp-nogate | 2 | 2 |
| f781c6fe237e | photo | nhdp | nhdp-louvain | 2 | 2 |
| c424987886db | photo | gcn | gcn-halo | 2 | 0 |
| 320a2f1116a4 | photo | gcn | gcn-drop | 2 | 0 |
| 50e8b927cd30 | photo | gat | gat-halo | 2 | 0 |
| 84e6338d6030 | photo | gat | gat-drop | 2 | 0 |
| 6ca9ff037c7b | photo | gcnii | gcnii-halo | 2 | 0 |
| 700c95035820 | photo | gcnii | gcnii-drop | 2 | 0 |
| f36643cd5e97 | photo | nhdp | nhdp | 2 | 0 |
| 33944c18559f | photo | nhdp | nhdp-nogate | 2 | 0 |
| dd0d9c0e0ebd | photo | nhdp | nhdp-louvain | 2 | 0 |
| 30b3912ef68b | photo | gcn | gcn-halo | 2 | 1 |
| b26a63142896 | photo | gcn | gcn-drop | 2 | 1 |
| 6e718005d582 | photo | gat | gat-halo | 2 | 1 |
| 46ab66112258 | photo | gat | gat-drop | 2 | 1 |
| 677965eb2c99 | photo | gcnii | gcnii-halo | 2 | 1 |
| ccc4760eb7e7 | photo | gcnii | gcnii-drop | 2 | 1 |
| 8b42cbc9f415 | photo | nhdp | nhdp | 2 | 1 |
| f044219a4168 | photo | nhdp | nhdp-nogate | 2 | 1 |
| a60fcd527531 | photo | nhdp | nhdp-louvain | 2 | 1 |
| 5cee45fd9151 | photo | gcn | gcn-halo | 2 | 2 |
| a9b8ec10360f | photo | gcn | gcn-drop | 2 | 2 |
| 23ee672d2970 | photo | gat | gat-halo | 2 | 2 |
| 41b0b2f82997 | photo | gat | gat-drop | 2 | 2 |
| bb363513dc03 | photo | gcnii | gcnii-halo | 2 | 2 |
| 82c84b6d52be | photo | gcnii | gcnii-drop | 2 | 2 |
| c28fef8346dc | photo | nhdp | nhdp | 2 | 2 |
| fd0ec4373b95 | photo | nhdp | nhdp-nogate | 2 | 2 |
| ab416c7a4780 | photo | nhdp | nhdp-louvain | 2 | 2 |
| f8aaf32f4a1b | photo | gcn | gcn-halo | 2 | 0 |
| 16ff384e9279 | photo | gcn | gcn-drop | 2 | 0 |
| 53e1815623a3 | photo | gat | gat-halo | 2 | 0 |
| 9aa112841cb0 | photo | gat | gat-drop | 2 | 0 |
| 15d450c944d3 | photo | gcnii | gcnii-halo | 2 | 0 |
| 7cb5db174d85 | photo | gcnii | gcnii-drop | 2 | 0 |
| 7c85f5a13e11 | photo | nhdp | nhdp | 2 | 0 |
| 9e52d882028a | photo | nhdp | nhdp-louvain | 2 | 1 |
| 8a0d5ef6ccf8 | photo | gcn | gcn-halo | 2 | 2 |
| e7ab531cebeb | photo | gcn | gcn-drop | 2 | 2 |
| 2d9b041739a9 | photo | gat | gat-halo | 2 | 2 |
| cf49b254de47 | photo | gat | gat-drop | 2 | 2 |
| 82a785931082 | photo | gcnii | gcnii-halo | 2 | 2 |
| 6739f38b88c7 | photo | gcnii | gcnii-drop | 2 | 2 |
| eab151f89c57 | photo | nhdp | nhdp | 2 | 2 |
| 43f8e57595f9 | photo | nhdp | nhdp-nogate | 2 | 2 |
| 3ccb3d29e45a | photo | nhdp | nhdp-louvain | 2 | 2 |
| 2967499e40ed | computers | gcn | gcn-halo | 2 | 1 |
| dc8bb1b552da | computers | gcn | gcn-drop | 2 | 1 |
| 9dbb2734a45a | computers | gat | gat-halo | 2 | 1 |
| 24494b89c348 | computers | gat | gat-drop | 2 | 1 |
| 0235174c836a | computers | gcnii | gcnii-halo | 2 | 1 |
| 82e806a2f225 | computers | gcnii | gcnii-drop | 2 | 1 |
| eacd213d85f1 | computers | nhdp | nhdp | 2 | 1 |
| 9c66d1c6f17f | computers | nhdp | nhdp-nogate | 2 | 1 |
| 27eb451ac83f | computers | nhdp | nhdp-louvain | 2 | 1 |
| 8aa7755ad383 | computers | gcn | gcn-halo | 2 | 2 |
| 3c6633129100 | computers | gcn | gcn-drop | 2 | 2 |
| 34a7f2b922b8 | computers | gat | gat-halo | 2 | 2 |
| 5e0669ee4016 | computers | gat | gat-drop | 2 | 2 |
| fae39ddb0772 | computers | gcnii | gcnii-halo | 2 | 2 |
| ced986b4dfb4 | computers | gcnii | gcnii-drop | 2 | 2 |
| c19959a64e11 | computers | nhdp | nhdp | 2 | 2 |
| 4f0f4196df7d | computers | nhdp | nhdp-nogate | 2 | 2 |
| aebb054902fe | computers | nhdp | nhdp-louvain | 2 | 2 |
| 4c5eed4c980e | computers | gcn | gcn-halo | 2 | 1 |
| 04463c8d17cd | computers | gcn | gcn-drop | 2 | 1 |
| bf7281828359 | computers | gat | gat-halo | 2 | 1 |
| 71be761ec28e | computers | gat | gat-drop | 2 | 1 |
| b799b9725fa2 | computers | gcnii | gcnii-halo | 2 | 1 |
| 8d998bd47818 | computers | gcnii | gcnii-drop | 2 | 1 |
| 3a2aecccee4e | computers | nhdp | nhdp | 2 | 1 |
| ac650b3106a0 | computers | nhdp | nhdp-nogate | 2 | 1 |
| ae5f5bc8bd3f | computers | nhdp | nhdp-louvain | 2 | 1 |
| b5b591216dae | computers | gcn | gcn-halo | 2 | 2 |
| 6c20c091ef74 | computers | gcn | gcn-drop | 2 | 2 |
| 042ebb348f14 | computers | gat | gat-halo | 2 | 2 |
| a3293f683d15 | computers | gat | gat-drop | 2 | 2 |
| b619b575bf38 | computers | gcnii | gcnii-halo | 2 | 2 |
| 90dff878c29a | computers | gcnii | gcnii-drop | 2 | 2 |
| 8dfe081c9494 | computers | nhdp | nhdp | 2 | 2 |
| 6c824662540a | computers | nhdp | nhdp-nogate | 2 | 2 |
| 1e96e3a8b747 | computers | nhdp | nhdp-louvain | 2 | 2 |
| 19975333288a | computers | gcn | gcn-halo | 2 | 1 |
| 0cca0900d754 | computers | gcn | gcn-drop | 2 | 1 |
| 80ab7cebec27 | computers | gat | gat-halo | 2 | 1 |
| 8030afb35b83 | computers | gat | gat-drop | 2 | 1 |
| a70106934870 | computers | gcnii | gcnii-halo | 2 | 1 |
| 43bfc308143a | computers | gcnii | gcnii-drop | 2 | 1 |
| a48c6898b12f | computers | nhdp | nhdp | 2 | 1 |
| 8f0eaf654f30 | computers | nhdp | nhdp-nogate | 2 | 1 |
| 8e1cd463193f | computers | nhdp | nhdp-louvain | 2 | 1 |
| 4d27eff5e612 | computers | gcn | gcn-halo | 2 | 2 |
| b6fb8e93fc06 | computers | gcn | gcn-drop | 2 | 2 |
| c45239d419b6 | computers | gat | gat-halo | 2 | 2 |
| 54cb18bb46bf | computers | gat | gat-drop | 2 | 2 |
| 4dd2630f84ad | computers | gcnii | gcnii-halo | 2 | 2 |
| fc44371328e4 | computers | gcnii | gcnii-drop | 2 | 2 |
| b0c9f6008127 | computers | nhdp | nhdp | 2 | 2 |
| dcdc7158bad8 | computers | nhdp | nhdp-nogate | 2 | 2 |
| 64e06e43fdce | computers | nhdp | nhdp-louvain | 2 | 2 |
| 717e1869ca2e | computers | gcn | gcn-halo | 2 | 1 |
| d3ce53f1ba4c | computers | gcn | gcn-drop | 2 | 1 |
| e2060820762f | computers | gat | gat-halo | 2 | 1 |
| 9a1c26e9def7 | computers | gat | gat-drop | 2 | 1 |
| d179245f29c8 | computers | gcnii | gcnii-halo | 2 | 1 |
| d4e63ae67aa3 | computers | gcnii | gcnii-drop | 2 | 1 |
| 1c784aa2a17b | computers | nhdp | nhdp-nogate | 2 | 2 |
| e3017b6cf310 | computers | nhdp | nhdp-louvain | 2 | 2 |
| 17cf2d62e605 | computers | gcn | gcn-halo | 2 | 1 |
| 077128a3c08f | computers | gcn | gcn-drop | 2 | 1 |
| a092701b6458 | computers | gat | gat-halo | 2 | 1 |
| d0b203994bab | computers | gat | gat-drop | 2 | 1 |
| 7ff5d055f692 | computers | gcnii | gcnii-halo | 2 | 1 |
| 1b53f5163a36 | computers | gcnii | gcnii-drop | 2 | 1 |
| 15faa1c36e48 | computers | nhdp | nhdp | 2 | 1 |
| 8669f41c30f5 | computers | nhdp | nhdp-nogate | 2 | 1 |
| 5f7cc9965a41 | computers | nhdp | nhdp-louvain | 2 | 1 |
| c87047c8f62d | computers | gcn | gcn-halo | 2 | 2 |
| e8e2a19b921c | computers | gcn | gcn-drop | 2 | 2 |
| 343932a0a5b7 | computers | gat | gat-halo | 2 | 2 |
| 676c20332ebb | computers | gat | gat-drop | 2 | 2 |
| bedc520c739b | computers | gcnii | gcnii-halo | 2 | 2 |
| a1dac3220b42 | computers | gcnii | gcnii-drop | 2 | 2 |
| a967549d0fcb | computers | nhdp | nhdp | 2 | 2 |
| 57be4a429b16 | computers | nhdp | nhdp-nogate | 2 | 2 |
| 274014da826e | computers | nhdp | nhdp-louvain | 2 | 2 |
| 78c48f4969ab | computers | gcn | gcn-halo | 2 | 1 |
| d3d627dd4c38 | computers | gcn | gcn-drop | 2 | 1 |
| 5a68dd059223 | computers | gat | gat-halo | 2 | 1 |
| b170f6406ea9 | computers | gat | gat-drop | 2 | 1 |
| 6c76d8c6d6dc | computers | gcnii | gcnii-halo | 2 | 1 |
| 9a38283c142c | computers | gcnii | gcnii-drop | 2 | 1 |
| 14b87a524a4b | computers | nhdp | nhdp | 2 | 1 |
| ccfcb4798732 | computers | nhdp | nhdp-nogate | 2 | 1 |
| d6483be0b5da | computers | nhdp | nhdp-louvain | 2 | 1 |
| ff3a55d3429d | computers | gcn | gcn-halo | 2 | 2 |
| bcc987db0272 | computers | gcn | gcn-drop | 2 | 2 |
| 29d5b0be09f3 | computers | gat | gat-halo | 2 | 2 |
| 6c86e59d9905 | computers | gat | gat-drop | 2 | 2 |
| 13ccf74f0042 | computers | gcnii | gcnii-halo | 2 | 2 |
| c0df943cafcb | computers | gcnii | gcnii-drop | 2 | 2 |
| 2b0647720a4c | computers | nhdp | nhdp | 2 | 2 |
| f7c9b4f1eee0 | computers | nhdp | nhdp-nogate | 2 | 2 |
| f16a55bae705 | computers | nhdp | nhdp-louvain | 2 | 2 |
| 74c3b2a2862a | computers | gcn | gcn-halo | 2 | 1 |
| 01180476ba88 | computers | gcn | gcn-drop | 2 | 1 |
| 87cd72a61543 | computers | gat | gat-halo | 2 | 1 |
| 17f9a9d42924 | computers | gat | gat-drop | 2 | 1 |
| 35a4423c0b02 | computers | gcnii | gcnii-halo | 2 | 1 |
| 449c66387c00 | computers | gcnii | gcnii-drop | 2 | 1 |
| fa8e44b44517 | computers | nhdp | nhdp | 2 | 1 |
| 27b9187ec935 | computers | nhdp | nhdp-nogate | 2 | 1 |
| 2808e57ff8a9 | computers | nhdp | nhdp-louvain | 2 | 1 |
| 23234231ed75 | computers | gcn | gcn-halo | 2 | 2 |
| a3fb103cbd27 | computers | gcn | gcn-drop | 2 | 2 |
| 6cac9a577a63 | computers | gat | gat-halo | 2 | 2 |
| c79d5cac51ce | computers | gat | gat-drop | 2 | 2 |
| c06fe6ae74ba | computers | gcnii | gcnii-halo | 2 | 2 |
| 7679edbc9f34 | computers | gcnii | gcnii-drop | 2 | 2 |
| 808ca1f7d350 | computers | nhdp | nhdp | 2 | 2 |
| 377ba7b005eb | computers | nhdp | nhdp-nogate | 2 | 2 |
| 975324efad22 | computers | nhdp | nhdp-louvain | 2 | 2 |
| d6043e46d6a8 | computers | gcn | gcn-halo | 2 | 1 |
| 279b16c4bb34 | computers | gcn | gcn-drop | 2 | 1 |
| 526c06f5dc98 | computers | gat | gat-halo | 2 | 1 |
| bde8b034d6b7 | computers | gat | gat-drop | 2 | 1 |
| e3abec05dc5c | computers | gcnii | gcnii-halo | 2 | 1 |
| 2b8097a28689 | computers | gcnii | gcnii-drop | 2 | 1 |
| 48da4f8f842d | computers | nhdp | nhdp | 2 | 1 |
| fc7d289a033a | computers | nhdp | nhdp-nogate | 2 | 1 |
| b4a8361c670b | computers | nhdp | nhdp-louvain | 2 | 1 |
| 2102293c767f | computers | gcn | gcn-halo | 2 | 2 |
| cfcdc82bd362 | computers | gcn | gcn-drop | 2 | 2 |
| 62af70211683 | computers | gat | gat-halo | 2 | 2 |
| df01e152c78f | computers | gat | gat-drop | 2 | 2 |
| 00f46f7329ab | computers | gcnii | gcnii-halo | 2 | 2 |
| 4bc5816bea6f | computers | gcn | gcn-halo | 2 | 1 |
| bc77ae482fb6 | computers | gcn | gcn-drop | 2 | 1 |
| 173d88b08ccc | computers | gat | gat-halo | 2 | 1 |
| 8635bbe2bc69 | computers | gat | gat-drop | 2 | 1 |
| 1602082e052c | computers | gcnii | gcnii-halo | 2 | 1 |
| 6f8aba437836 | computers | gcnii | gcnii-drop | 2 | 1 |
| 718c9851502f | computers | nhdp | nhdp | 2 | 1 |
| a2e6b8a7441b | computers | nhdp | nhdp-nogate | 2 | 1 |
| a3ee10b9df1d | computers | nhdp | nhdp-louvain | 2 | 1 |
| 3023c78c49bd | computers | gcn | gcn-halo | 2 | 2 |
| 903628fd8867 | computers | gcn | gcn-drop | 2 | 2 |
| 733fd22aac18 | computers | gat | gat-halo | 2 | 2 |
| 340fde44c470 | computers | gat | gat-drop | 2 | 2 |
| f91d66dede02 | computers | gcnii | gcnii-halo | 2 | 2 |
| b577b9770767 | computers | gcnii | gcnii-drop | 2 | 2 |
| 02d13888b944 | computers | nhdp | nhdp | 2 | 2 |
| 7f6d7ee5b544 | computers | nhdp | nhdp-nogate | 2 | 2 |
| fa2fa2a480d5 | computers | nhdp | nhdp-louvain | 2 | 2 |
| 9538fcc5c6d3 | computers | gcn | gcn-halo | 2 | 1 |
| 3140c9745fba | computers | gcn | gcn-drop | 2 | 1 |
| 7f4abac9a1ac | computers | gat | gat-halo | 2 | 1 |
| d0e18f32a454 | computers | gat | gat-drop | 2 | 1 |
| dd8b580a2a1c | computers | gcnii | gcnii-halo | 2 | 1 |
| e70eb38d77a0 | computers | gcnii | gcnii-drop | 2 | 1 |
| 62a1e29af5ef | computers | nhdp | nhdp | 2 | 1 |
| 94d4ab9d3c07 | computers | nhdp | nhdp-nogate | 2 | 1 |
| 1a73d3bd1452 | computers | nhdp | nhdp-louvain | 2 | 1 |
| a0d01183ed90 | computers | gcn | gcn-halo | 2 | 2 |
| 9ba231843082 | computers | gcn | gcn-drop | 2 | 2 |
| e8345f08005f | computers | gat | gat-halo | 2 | 2 |
| 2cd5b35c78d3 | computers | gat | gat-drop | 2 | 2 |
| 19ec482f6977 | computers | gcnii | gcnii-halo | 2 | 2 |
| 9617c0ea2bd5 | computers | gcnii | gcnii-drop | 2 | 2 |
| 4d75127fa5b1 | computers | nhdp | nhdp | 2 | 2 |
| 60ab06cffbfc | computers | nhdp | nhdp-nogate | 2 | 2 |
| a035b3de445e | computers | nhdp | nhdp-louvain | 2 | 2 |
| 4fa3ad7707ce | computers | gcn | gcn-halo | 2 | 1 |
| 99d2d013d72f | computers | gcn | gcn-drop | 2 | 1 |
| cfa0f4f4e7d5 | computers | gat | gat-halo | 2 | 1 |
| 318edb6c4226 | computers | gat | gat-drop | 2 | 1 |
| 691e4a91c631 | computers | gcnii | gcnii-halo | 2 | 1 |
| d059621ad927 | computers | gcnii | gcnii-drop | 2 | 1 |
| d7b901bc03f0 | computers | nhdp | nhdp | 2 | 1 |
| 1f1397921466 | computers | nhdp | nhdp-nogate | 2 | 1 |
| b1843108e430 | computers | nhdp | nhdp-louvain | 2 | 1 |
| c427a295c673 | computers | gcn | gcn-halo | 2 | 2 |
| be076492195d | computers | gcn | gcn-drop | 2 | 2 |
| 5f30f2ec5bdb | computers | gat | gat-halo | 2 | 2 |
| ae5045737ba4 | computers | gat | gat-drop | 2 | 2 |
| a847fe481b1d | computers | gcnii | gcnii-halo | 2 | 2 |
| 52a1fc8db4a1 | computers | gcnii | gcnii-drop | 2 | 2 |
| 96690db3c351 | computers | nhdp | nhdp | 2 | 2 |
| f09068b511ab | computers | nhdp | nhdp-nogate | 2 | 2 |
| c7fc075d10bc | computers | nhdp | nhdp-louvain | 2 | 2 |
| bb443aab5583 | computers | gcn | gcn-halo | 2 | 1 |
| 26e4fc52418f | computers | gcn | gcn-drop | 2 | 1 |
| 743d3fbe0036 | computers | gat | gat-halo | 2 | 1 |
| 38c5d91f6f3e | computers | gat | gat-drop | 2 | 1 |
| 7ceab39daa4f | computers | gcnii | gcnii-halo | 2 | 1 |
| 57ff1da7fc30 | computers | gcnii | gcnii-drop | 2 | 1 |
| 0c349ffefb4f | computers | nhdp | nhdp | 2 | 1 |
| 868d46ed9b98 | computers | nhdp | nhdp-nogate | 2 | 1 |
| 7c705390e7c5 | computers | nhdp | nhdp-louvain | 2 | 1 |
| f20c9626e691 | computers | gcn | gcn-halo | 2 | 2 |
| 57feb3cab8e3 | computers | gcn | gcn-drop | 2 | 2 |
| 6ecb5c197a4e | computers | gat | gat-halo | 2 | 2 |
| c1edf88e0f67 | computers | gat | gat-drop | 2 | 2 |
| d78af905dcca | computers | gcnii | gcnii-halo | 2 | 2 |
| 1ba3a0262ac9 | computers | gcnii | gcnii-drop | 2 | 2 |
| 539a6b157eb6 | computers | nhdp | nhdp | 2 | 2 |
| ca4b2d9d44f3 | computers | nhdp | nhdp-nogate | 2 | 2 |
| 027cf53834b8 | computers | nhdp | nhdp-louvain | 2 | 2 |
