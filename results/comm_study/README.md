# comm_study

Sweep `configs/comm_study.toml --only dataset=cora|computers,seed=0`: 216 runs expected, 130 completed, 0 failed, 86 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 7437ee83b995f2c576f38cf6bec2ea1bd9bc329a

## test (accuracy in %)

**computers / community** -- test

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| gat-drop | 88.25 (n=1) | 88.40 (n=1) | 88.33 (n=1) | 87.93 (n=1) |
| gat-halo | 88.07 (n=1) | 87.82 (n=1) | 87.89 (n=1) | 87.82 (n=1) |
| gcn-drop | 85.82 (n=1) | 86.33 (n=1) | 85.53 (n=1) | 86.40 (n=1) |
| gcn-halo | 84.36 (n=1) | 83.53 (n=1) | 84.44 (n=1) | 82.95 (n=1) |
| gcnii-drop | 85.75 (n=1) | 87.24 (n=1) |  |  |
| gcnii-halo | 84.00 (n=1) | 86.00 (n=1) | 84.15 (n=1) |  |
| nhdp | 88.18 (n=1) |  |  | 88.98 (n=1) |
| nhdp-louvain |  | 90.76 (n=1) | 90.51 (n=1) |  |
| nhdp-nogate |  |  | 91.56 (n=1) | 90.47 (n=1) |

**computers / metis** -- test

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| gat-drop |  | 87.85 (n=1) | 88.04 (n=1) |  |
| gat-halo |  |  | 87.96 (n=1) | 88.18 (n=1) |
| gcn-drop | 84.25 (n=1) |  |  | 86.62 (n=1) |
| gcn-halo | 84.91 (n=1) | 84.95 (n=1) |  |  |
| gcnii-drop | 87.67 (n=1) |  |  |  |
| gcnii-halo | 86.33 (n=1) | 84.80 (n=1) |  |  |
| nhdp |  |  |  | 88.98 (n=1) |
| nhdp-louvain |  | 91.02 (n=1) |  | 90.47 (n=1) |
| nhdp-nogate |  |  | 90.62 (n=1) |  |

**computers / random** -- test

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| gat-drop |  | 83.67 (n=1) |  | 81.05 (n=1) |
| gat-halo |  |  | 88.15 (n=1) |  |
| gcn-drop |  |  |  | 81.56 (n=1) |
| gcn-halo | 84.69 (n=1) |  |  |  |
| gcnii-drop |  | 82.58 (n=1) | 80.98 (n=1) | 78.47 (n=1) |
| gcnii-halo | 85.78 (n=1) |  | 85.31 (n=1) | 86.29 (n=1) |
| nhdp | 87.20 (n=1) | 86.22 (n=1) | 85.93 (n=1) | 85.96 (n=1) |
| nhdp-louvain | 89.49 (n=1) | 88.69 (n=1) | 87.49 (n=1) | 86.51 (n=1) |
| nhdp-nogate | 89.67 (n=1) | 88.44 (n=1) | 88.80 (n=1) | 86.22 (n=1) |

**cora / community** -- test

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| gat-drop | 87.78 (n=1) | 87.96 (n=1) | 87.22 (n=1) | 87.04 (n=1) |
| gat-halo | 89.44 (n=1) | 89.44 (n=1) | 89.44 (n=1) | 89.44 (n=1) |
| gcn-drop | 87.78 (n=1) | 87.78 (n=1) | 86.67 (n=1) | 86.85 (n=1) |
| gcn-halo | 88.70 (n=1) | 88.52 (n=1) | 88.52 (n=1) | 88.89 (n=1) |
| gcnii-drop | 88.15 (n=1) | 87.59 (n=1) |  |  |
| gcnii-halo | 88.52 (n=1) | 88.70 (n=1) | 88.33 (n=1) |  |
| nhdp | 80.00 (n=1) |  |  | 82.41 (n=1) |
| nhdp-louvain |  | 86.11 (n=1) | 85.37 (n=1) |  |
| nhdp-nogate |  |  | 87.59 (n=1) | 86.67 (n=1) |

**cora / metis** -- test

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| gat-drop |  | 87.22 (n=1) | 87.78 (n=1) |  |
| gat-halo |  |  | 89.07 (n=1) | 88.33 (n=1) |
| gcn-drop | 87.96 (n=1) |  |  | 87.04 (n=1) |
| gcn-halo | 88.52 (n=1) | 88.33 (n=1) |  |  |
| gcnii-drop | 88.70 (n=1) |  |  |  |
| gcnii-halo | 87.78 (n=1) | 88.52 (n=1) |  |  |
| nhdp |  |  |  | 82.96 (n=1) |
| nhdp-louvain |  | 86.48 (n=1) |  | 84.81 (n=1) |
| nhdp-nogate |  |  | 86.30 (n=1) |  |

**cora / random** -- test

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| gat-drop |  | 79.81 (n=1) |  | 75.93 (n=1) |
| gat-halo |  |  | 88.52 (n=1) |  |
| gcn-drop |  |  |  | 76.48 (n=1) |
| gcn-halo | 88.52 (n=1) |  |  |  |
| gcnii-drop |  | 79.81 (n=1) | 78.52 (n=1) | 77.59 (n=1) |
| gcnii-halo | 88.15 (n=1) |  | 88.52 (n=1) | 87.41 (n=1) |
| nhdp | 78.33 (n=1) | 76.30 (n=1) | 77.04 (n=1) | 75.56 (n=1) |
| nhdp-louvain | 82.78 (n=1) | 80.19 (n=1) | 80.37 (n=1) | 78.52 (n=1) |
| nhdp-nogate | 83.70 (n=1) | 80.37 (n=1) | 78.52 (n=1) | 77.59 (n=1) |

## systems.bytes_per_step_sent_per_rank (KiB that a rank sends per training step: the gradient all-reduce (ring estimate) plus, for the halo arms, the halo exchange)

**computers / community** -- systems.bytes_per_step_sent_per_rank

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| gat-drop | 195.12 (n=1) | 292.68 (n=1) | 341.46 (n=1) | 362.36 (n=1) |
| gat-halo | 1678.87 (n=1) | 2322.05 (n=1) | 1661.83 (n=1) | 1540.93 (n=1) |
| gcn-drop | 194.54 (n=1) | 291.81 (n=1) | 340.44 (n=1) | 361.29 (n=1) |
| gcn-halo | 1678.29 (n=1) | 2321.18 (n=1) | 1660.82 (n=1) | 1539.86 (n=1) |
| gcnii-drop | 226.54 (n=1) | 339.81 (n=1) |  |  |
| gcnii-halo | 1710.29 (n=1) | 2369.18 (n=1) | 1716.82 (n=1) |  |
| nhdp | 295.54 (n=1) |  |  | 548.86 (n=1) |
| nhdp-louvain |  | 443.31 (n=1) | 517.19 (n=1) |  |
| nhdp-nogate |  |  | 517.19 (n=1) | 548.86 (n=1) |

**computers / metis** -- systems.bytes_per_step_sent_per_rank

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| gat-drop |  | 292.68 (n=1) | 341.46 (n=1) |  |
| gat-halo |  |  | 1668.08 (n=1) | 1487.82 (n=1) |
| gcn-drop | 194.54 (n=1) |  |  | 361.29 (n=1) |
| gcn-halo | 1402.54 (n=1) | 1733.06 (n=1) |  |  |
| gcnii-drop | 226.54 (n=1) |  |  |  |
| gcnii-halo | 1434.54 (n=1) | 1781.06 (n=1) |  |  |
| nhdp |  |  |  | 548.86 (n=1) |
| nhdp-louvain |  | 443.31 (n=1) |  | 548.86 (n=1) |
| nhdp-nogate |  |  | 517.19 (n=1) |  |

**computers / random** -- systems.bytes_per_step_sent_per_rank

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| gat-drop |  | 292.68 (n=1) |  | 362.36 (n=1) |
| gat-halo |  |  | 5219.96 (n=1) |  |
| gcn-drop |  |  |  | 361.29 (n=1) |
| gcn-halo | 3472.79 (n=1) |  |  |  |
| gcnii-drop |  | 339.81 (n=1) | 396.44 (n=1) | 420.72 (n=1) |
| gcnii-halo | 3504.79 (n=1) |  | 5274.94 (n=1) | 4910.22 (n=1) |
| nhdp | 295.54 (n=1) | 443.31 (n=1) | 517.19 (n=1) | 548.86 (n=1) |
| nhdp-louvain | 295.54 (n=1) | 443.31 (n=1) | 517.19 (n=1) | 548.86 (n=1) |
| nhdp-nogate | 295.54 (n=1) | 443.31 (n=1) | 517.19 (n=1) | 548.86 (n=1) |

**cora / community** -- systems.bytes_per_step_sent_per_rank

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| gat-drop | 360.83 (n=1) | 541.25 (n=1) | 631.46 (n=1) | 670.12 (n=1) |
| gat-halo | 472.33 (n=1) | 634.37 (n=1) | 689.39 (n=1) | 712.01 (n=1) |
| gcn-drop | 360.28 (n=1) | 540.42 (n=1) | 630.49 (n=1) | 669.09 (n=1) |
| gcn-halo | 471.78 (n=1) | 633.54 (n=1) | 688.42 (n=1) | 710.98 (n=1) |
| gcnii-drop | 392.28 (n=1) | 588.42 (n=1) |  |  |
| gcnii-halo | 503.78 (n=1) | 681.54 (n=1) | 744.42 (n=1) |  |
| nhdp | 461.28 (n=1) |  |  | 856.66 (n=1) |
| nhdp-louvain |  | 691.92 (n=1) | 807.24 (n=1) |  |
| nhdp-nogate |  |  | 807.24 (n=1) | 856.66 (n=1) |

**cora / metis** -- systems.bytes_per_step_sent_per_rank

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| gat-drop |  | 541.25 (n=1) | 631.46 (n=1) |  |
| gat-halo |  |  | 679.33 (n=1) | 708.33 (n=1) |
| gcn-drop | 360.28 (n=1) |  |  | 669.09 (n=1) |
| gcn-halo | 428.53 (n=1) | 599.92 (n=1) |  |  |
| gcnii-drop | 392.28 (n=1) |  |  |  |
| gcnii-halo | 460.53 (n=1) | 647.92 (n=1) |  |  |
| nhdp |  |  |  | 856.66 (n=1) |
| nhdp-louvain |  | 691.92 (n=1) |  | 856.66 (n=1) |
| nhdp-nogate |  |  | 807.24 (n=1) |  |

**cora / random** -- systems.bytes_per_step_sent_per_rank

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| gat-drop |  | 541.25 (n=1) |  | 670.12 (n=1) |
| gat-halo |  |  | 1047.46 (n=1) |  |
| gcn-drop |  |  |  | 669.09 (n=1) |
| gcn-halo | 918.28 (n=1) |  |  |  |
| gcnii-drop |  | 588.42 (n=1) | 686.49 (n=1) | 728.52 (n=1) |
| gcnii-halo | 950.28 (n=1) |  | 1102.49 (n=1) | 1012.91 (n=1) |
| nhdp | 461.28 (n=1) | 691.92 (n=1) | 807.24 (n=1) | 856.66 (n=1) |
| nhdp-louvain | 461.28 (n=1) | 691.92 (n=1) | 807.24 (n=1) | 856.66 (n=1) |
| nhdp-nogate | 461.28 (n=1) | 691.92 (n=1) | 807.24 (n=1) | 856.66 (n=1) |

## systems.rho (share of the edges that the partition cuts)

**computers / community** -- systems.rho

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| gat-drop | 0.07 (n=1) | 0.21 (n=1) | 0.22 (n=1) | 0.36 (n=1) |
| gat-halo | 0.07 (n=1) | 0.21 (n=1) | 0.22 (n=1) | 0.36 (n=1) |
| gcn-drop | 0.07 (n=1) | 0.21 (n=1) | 0.22 (n=1) | 0.36 (n=1) |
| gcn-halo | 0.07 (n=1) | 0.21 (n=1) | 0.22 (n=1) | 0.36 (n=1) |
| gcnii-drop | 0.07 (n=1) | 0.21 (n=1) |  |  |
| gcnii-halo | 0.07 (n=1) | 0.21 (n=1) | 0.22 (n=1) |  |
| nhdp | 0.07 (n=1) |  |  | 0.36 (n=1) |
| nhdp-louvain |  | 0.21 (n=1) | 0.22 (n=1) |  |
| nhdp-nogate |  |  | 0.22 (n=1) | 0.36 (n=1) |

**computers / metis** -- systems.rho

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| gat-drop |  | 0.12 (n=1) | 0.23 (n=1) |  |
| gat-halo |  |  | 0.23 (n=1) | 0.32 (n=1) |
| gcn-drop | 0.06 (n=1) |  |  | 0.32 (n=1) |
| gcn-halo | 0.06 (n=1) | 0.12 (n=1) |  |  |
| gcnii-drop | 0.06 (n=1) |  |  |  |
| gcnii-halo | 0.06 (n=1) | 0.12 (n=1) |  |  |
| nhdp |  |  |  | 0.32 (n=1) |
| nhdp-louvain |  | 0.12 (n=1) |  | 0.32 (n=1) |
| nhdp-nogate |  |  | 0.23 (n=1) |  |

**computers / random** -- systems.rho

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| gat-drop |  | 0.75 (n=1) |  | 0.93 (n=1) |
| gat-halo |  |  | 0.88 (n=1) |  |
| gcn-drop |  |  |  | 0.93 (n=1) |
| gcn-halo | 0.50 (n=1) |  |  |  |
| gcnii-drop |  | 0.75 (n=1) | 0.88 (n=1) | 0.93 (n=1) |
| gcnii-halo | 0.50 (n=1) |  | 0.88 (n=1) | 0.93 (n=1) |
| nhdp | 0.50 (n=1) | 0.75 (n=1) | 0.88 (n=1) | 0.93 (n=1) |
| nhdp-louvain | 0.50 (n=1) | 0.75 (n=1) | 0.88 (n=1) | 0.93 (n=1) |
| nhdp-nogate | 0.50 (n=1) | 0.75 (n=1) | 0.88 (n=1) | 0.93 (n=1) |

**cora / community** -- systems.rho

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| gat-drop | 0.07 (n=1) | 0.10 (n=1) | 0.12 (n=1) | 0.15 (n=1) |
| gat-halo | 0.07 (n=1) | 0.10 (n=1) | 0.12 (n=1) | 0.15 (n=1) |
| gcn-drop | 0.07 (n=1) | 0.10 (n=1) | 0.12 (n=1) | 0.15 (n=1) |
| gcn-halo | 0.07 (n=1) | 0.10 (n=1) | 0.12 (n=1) | 0.15 (n=1) |
| gcnii-drop | 0.07 (n=1) | 0.10 (n=1) |  |  |
| gcnii-halo | 0.07 (n=1) | 0.10 (n=1) | 0.12 (n=1) |  |
| nhdp | 0.07 (n=1) |  |  | 0.15 (n=1) |
| nhdp-louvain |  | 0.10 (n=1) | 0.12 (n=1) |  |
| nhdp-nogate |  |  | 0.12 (n=1) | 0.15 (n=1) |

**cora / metis** -- systems.rho

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| gat-drop |  | 0.06 (n=1) | 0.10 (n=1) |  |
| gat-halo |  |  | 0.10 (n=1) | 0.13 (n=1) |
| gcn-drop | 0.04 (n=1) |  |  | 0.13 (n=1) |
| gcn-halo | 0.04 (n=1) | 0.06 (n=1) |  |  |
| gcnii-drop | 0.04 (n=1) |  |  |  |
| gcnii-halo | 0.04 (n=1) | 0.06 (n=1) |  |  |
| nhdp |  |  |  | 0.13 (n=1) |
| nhdp-louvain |  | 0.06 (n=1) |  | 0.13 (n=1) |
| nhdp-nogate |  |  | 0.10 (n=1) |  |

**cora / random** -- systems.rho

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| gat-drop |  | 0.74 (n=1) |  | 0.93 (n=1) |
| gat-halo |  |  | 0.88 (n=1) |  |
| gcn-drop |  |  |  | 0.93 (n=1) |
| gcn-halo | 0.51 (n=1) |  |  |  |
| gcnii-drop |  | 0.74 (n=1) | 0.88 (n=1) | 0.93 (n=1) |
| gcnii-halo | 0.51 (n=1) |  | 0.88 (n=1) | 0.93 (n=1) |
| nhdp | 0.51 (n=1) | 0.74 (n=1) | 0.88 (n=1) | 0.93 (n=1) |
| nhdp-louvain | 0.51 (n=1) | 0.74 (n=1) | 0.88 (n=1) | 0.93 (n=1) |
| nhdp-nogate | 0.51 (n=1) | 0.74 (n=1) | 0.88 (n=1) | 0.93 (n=1) |

## systems.peak_rss_mb.max (peak resident memory of the largest rank in MB)

**computers / community** -- systems.peak_rss_mb.max

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| gat-drop | 1067.39 (n=1) | 804.52 (n=1) | 742.30 (n=1) | 684.91 (n=1) |
| gat-halo | 1122.46 (n=1) | 907.08 (n=1) | 821.09 (n=1) | 793.75 (n=1) |
| gcn-drop | 848.02 (n=1) | 708.66 (n=1) | 712.92 (n=1) | 649.11 (n=1) |
| gcn-halo | 947.79 (n=1) | 802.50 (n=1) | 727.57 (n=1) | 717.85 (n=1) |
| gcnii-drop | 853.11 (n=1) | 712.41 (n=1) |  |  |
| gcnii-halo | 902.66 (n=1) | 787.99 (n=1) | 735.07 (n=1) |  |
| nhdp | 1176.75 (n=1) |  |  | 747.75 (n=1) |
| nhdp-louvain |  | 922.69 (n=1) | 825.78 (n=1) |  |
| nhdp-nogate |  |  | 794.47 (n=1) | 737.81 (n=1) |

**computers / metis** -- systems.peak_rss_mb.max

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| gat-drop |  | 913.02 (n=1) | 749.12 (n=1) |  |
| gat-halo |  |  | 867.60 (n=1) | 796.81 (n=1) |
| gcn-drop | 870.11 (n=1) |  |  | 646.98 (n=1) |
| gcn-halo | 888.16 (n=1) | 841.33 (n=1) |  |  |
| gcnii-drop | 875.88 (n=1) |  |  |  |
| gcnii-halo | 890.84 (n=1) | 812.88 (n=1) |  |  |
| nhdp |  |  |  | 767.06 (n=1) |
| nhdp-louvain |  | 956.97 (n=1) |  | 744.06 (n=1) |
| nhdp-nogate |  |  | 815.71 (n=1) |  |

**computers / random** -- systems.peak_rss_mb.max

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| gat-drop |  | 680.90 (n=1) |  | 613.86 (n=1) |
| gat-halo |  |  | 806.00 (n=1) |  |
| gcn-drop |  |  |  | 611.51 (n=1) |
| gcn-halo | 932.82 (n=1) |  |  |  |
| gcnii-drop |  | 661.40 (n=1) | 624.96 (n=1) | 612.08 (n=1) |
| gcnii-halo | 897.29 (n=1) |  | 776.73 (n=1) | 749.69 (n=1) |
| nhdp | 1086.95 (n=1) | 735.97 (n=1) | 688.32 (n=1) | 686.59 (n=1) |
| nhdp-louvain | 1004.99 (n=1) | 754.89 (n=1) | 671.23 (n=1) | 645.84 (n=1) |
| nhdp-nogate | 974.51 (n=1) | 726.57 (n=1) | 688.77 (n=1) | 686.71 (n=1) |

**cora / community** -- systems.peak_rss_mb.max

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| gat-drop | 598.11 (n=1) | 581.83 (n=1) | 576.24 (n=1) | 572.39 (n=1) |
| gat-halo | 599.67 (n=1) | 586.93 (n=1) | 576.64 (n=1) | 576.25 (n=1) |
| gcn-drop | 588.85 (n=1) | 576.22 (n=1) | 573.98 (n=1) | 567.86 (n=1) |
| gcn-halo | 593.34 (n=1) | 579.71 (n=1) | 573.41 (n=1) | 575.13 (n=1) |
| gcnii-drop | 594.51 (n=1) | 579.49 (n=1) |  |  |
| gcnii-halo | 598.42 (n=1) | 582.70 (n=1) | 575.78 (n=1) |  |
| nhdp | 615.51 (n=1) |  |  | 610.00 (n=1) |
| nhdp-louvain |  | 594.61 (n=1) | 582.68 (n=1) |  |
| nhdp-nogate |  |  | 609.43 (n=1) | 605.20 (n=1) |

**cora / metis** -- systems.peak_rss_mb.max

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| gat-drop |  | 583.40 (n=1) | 575.73 (n=1) |  |
| gat-halo |  |  | 579.16 (n=1) | 575.97 (n=1) |
| gcn-drop | 590.63 (n=1) |  |  | 571.02 (n=1) |
| gcn-halo | 592.23 (n=1) | 581.50 (n=1) |  |  |
| gcnii-drop | 595.77 (n=1) |  |  |  |
| gcnii-halo | 600.36 (n=1) | 581.91 (n=1) |  |  |
| nhdp |  |  |  | 606.36 (n=1) |
| nhdp-louvain |  | 592.18 (n=1) |  | 576.84 (n=1) |
| nhdp-nogate |  |  | 605.26 (n=1) |  |

**cora / random** -- systems.peak_rss_mb.max

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| gat-drop |  | 581.70 (n=1) |  | 570.41 (n=1) |
| gat-halo |  |  | 593.75 (n=1) |  |
| gcn-drop |  |  |  | 568.50 (n=1) |
| gcn-halo | 611.42 (n=1) |  |  |  |
| gcnii-drop |  | 578.77 (n=1) | 570.01 (n=1) | 568.35 (n=1) |
| gcnii-halo | 618.91 (n=1) |  | 589.53 (n=1) | 580.27 (n=1) |
| nhdp | 610.75 (n=1) | 603.20 (n=1) | 603.38 (n=1) | 586.09 (n=1) |
| nhdp-louvain | 612.73 (n=1) | 595.79 (n=1) | 582.23 (n=1) | 579.05 (n=1) |
| nhdp-nogate | 610.96 (n=1) | 603.22 (n=1) | 610.09 (n=1) | 603.01 (n=1) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 138b61ee712f | cora | gcn | gcn-drop | 2 | 0 |
| 8ebe78ce6f63 | cora | gat | gat-halo | 2 | 0 |
| e493314eb063 | cora | gat | gat-drop | 2 | 0 |
| 84fd7bf67c94 | cora | gcnii | gcnii-drop | 2 | 0 |
| 9cfc25d31265 | cora | gat | gat-halo | 2 | 0 |
| cd5f8955b452 | cora | gat | gat-drop | 2 | 0 |
| b3574f9fc9d8 | cora | nhdp | nhdp | 2 | 0 |
| b42f27ea853c | cora | nhdp | nhdp-nogate | 2 | 0 |
| dc56aa9f442e | cora | nhdp | nhdp-louvain | 2 | 0 |
| 990ed4a3ff4c | cora | nhdp | nhdp-nogate | 2 | 0 |
| 230b35894fbd | cora | nhdp | nhdp-louvain | 2 | 0 |
| 1aa19b21e790 | cora | gcn | gcn-halo | 2 | 0 |
| cdd692cca8e0 | cora | gcn | gcn-drop | 2 | 0 |
| 04fe28730383 | cora | gat | gat-halo | 2 | 0 |
| f3f0a0ca2be1 | cora | gcnii | gcnii-halo | 2 | 0 |
| a10765138c8e | cora | gcn | gcn-drop | 2 | 0 |
| 805b9c8b7c8f | cora | gat | gat-halo | 2 | 0 |
| 801a1d17779b | cora | gcnii | gcnii-drop | 2 | 0 |
| 96e9415ac99d | cora | nhdp | nhdp | 2 | 0 |
| d9ae20d3cbe0 | cora | nhdp | nhdp-nogate | 2 | 0 |
| 28d74c205eeb | cora | nhdp | nhdp | 2 | 0 |
| 2276eaa91109 | cora | nhdp | nhdp-nogate | 2 | 0 |
| f3ee3ca0af07 | cora | gcn | gcn-halo | 2 | 0 |
| 1503eaaa217e | cora | gcn | gcn-drop | 2 | 0 |
| 5d1f88c493b2 | cora | gat | gat-drop | 2 | 0 |
| 3690779e52c1 | cora | gcn | gcn-halo | 2 | 0 |
| 294c74aa6f55 | cora | gcn | gcn-drop | 2 | 0 |
| a7efd0ca47c3 | cora | gcnii | gcnii-halo | 2 | 0 |
| 7afb8436d2d1 | cora | gcnii | gcnii-drop | 2 | 0 |
| ed583273ad91 | cora | nhdp | nhdp | 2 | 0 |
| 15cf008a9e59 | cora | nhdp | nhdp-louvain | 2 | 0 |
| e28f20ea3f03 | cora | gcnii | gcnii-drop | 2 | 0 |
| 04ea989133a8 | cora | nhdp | nhdp | 2 | 0 |
| 7e9acab05749 | cora | gcn | gcn-halo | 2 | 0 |
| 9f840cc54321 | cora | gat | gat-halo | 2 | 0 |
| b99c1850e490 | cora | gcn | gcn-halo | 2 | 0 |
| 4e6e94f64d98 | cora | gat | gat-drop | 2 | 0 |
| bdda50e2f1cf | cora | gcnii | gcnii-halo | 2 | 0 |
| 0541aa44b8d1 | cora | gcnii | gcnii-drop | 2 | 0 |
| ee6cb7934316 | cora | nhdp | nhdp-nogate | 2 | 0 |
| 76de655356b5 | cora | gcnii | gcnii-halo | 2 | 0 |
| e80cdaf7cc76 | cora | gcnii | gcnii-drop | 2 | 0 |
| 2a6e6844228a | cora | nhdp | nhdp-louvain | 2 | 0 |
| b6aa86d56a8c | computers | gcn | gcn-drop | 2 | 0 |
| 028ff59d1f46 | computers | gat | gat-halo | 2 | 0 |
| 0693ae4327ea | computers | gat | gat-drop | 2 | 0 |
| fd35b3bdde43 | computers | gcnii | gcnii-drop | 2 | 0 |
| 49f29a807835 | computers | gat | gat-halo | 2 | 0 |
| 9cd3ffd3c49d | computers | gat | gat-drop | 2 | 0 |
| b30e80753aa2 | computers | nhdp | nhdp | 2 | 0 |
| 7d96d9ab0527 | computers | nhdp | nhdp-nogate | 2 | 0 |
| 51b11f645012 | computers | nhdp | nhdp-louvain | 2 | 0 |
| 06f347549b9a | computers | nhdp | nhdp-nogate | 2 | 0 |
| 0761e9b622e6 | computers | nhdp | nhdp-louvain | 2 | 0 |
| 1ca870ca20b9 | computers | gcn | gcn-halo | 2 | 0 |
| 6c19907e9703 | computers | gcn | gcn-drop | 2 | 0 |
| 79fd5108ec75 | computers | gat | gat-halo | 2 | 0 |
| 5337ff0cfe82 | computers | gcnii | gcnii-halo | 2 | 0 |
| 2458a3f4584f | computers | gcn | gcn-drop | 2 | 0 |
| 5f27c857ff6a | computers | gat | gat-halo | 2 | 0 |
| a84b5d8c7df5 | computers | gcnii | gcnii-drop | 2 | 0 |
| d32288206848 | computers | nhdp | nhdp | 2 | 0 |
| 333cb5725c4d | computers | nhdp | nhdp-nogate | 2 | 0 |
| 3ea7b1cbd3d6 | computers | nhdp | nhdp | 2 | 0 |
| 2e38b69d3154 | computers | nhdp | nhdp-nogate | 2 | 0 |
| 219d7f36362c | computers | gcn | gcn-halo | 2 | 0 |
| 5cc83da2f99a | computers | gcn | gcn-drop | 2 | 0 |
| cb3c041ee148 | computers | gat | gat-drop | 2 | 0 |
| b944995fbec5 | computers | gcn | gcn-halo | 2 | 0 |
| 826a156a47c7 | computers | gcn | gcn-drop | 2 | 0 |
| ca96ae3407d4 | computers | gcnii | gcnii-halo | 2 | 0 |
| 602fed823a75 | computers | gcnii | gcnii-drop | 2 | 0 |
| 5ace60288615 | computers | nhdp | nhdp | 2 | 0 |
| a0c3481fb923 | computers | nhdp | nhdp-louvain | 2 | 0 |
| 427544635c3f | computers | gcnii | gcnii-drop | 2 | 0 |
| 07a1877915bd | computers | nhdp | nhdp | 2 | 0 |
| cc150ef879ca | computers | gcn | gcn-halo | 2 | 0 |
| 88d90fc0a70d | computers | gat | gat-halo | 2 | 0 |
| 5e549de1dec5 | computers | gcn | gcn-halo | 2 | 0 |
| 9bbb256a2b06 | computers | gat | gat-drop | 2 | 0 |
| bb74e209280a | computers | gcnii | gcnii-halo | 2 | 0 |
| 8ebdb11c21e0 | computers | gcnii | gcnii-drop | 2 | 0 |
| 0866955755a9 | computers | nhdp | nhdp-nogate | 2 | 0 |
| 19781c4290ac | computers | gcnii | gcnii-halo | 2 | 0 |
| 2c11add1e879 | computers | gcnii | gcnii-drop | 2 | 0 |
| e52212b267a3 | computers | nhdp | nhdp-louvain | 2 | 0 |
