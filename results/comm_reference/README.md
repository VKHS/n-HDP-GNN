# comm_reference

Sweep `configs/comm_reference.toml`: 90 runs expected, 60 completed, 0 failed, 30 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 66270525eaf5bd3cbaf19a7238233ef6655d5546

## test (accuracy in %)

**test**

| tag | citeseer | computers | cora | photo | pubmed |
|---|---|---|---|---|---|
| gat | 76.71 ± 6.44 (n=3) | 87.49 ± 0.65 (n=3) | 87.35 ± 3.23 (n=3) | 92.98 ± 0.34 (n=3) | 86.59 ± 1.23 (n=3) |
| gcn | 76.61 ± 8.98 (n=3) | 83.93 ± 2.68 (n=3) | 87.65 ± 1.48 (n=3) | 92.15 ± 1.33 (n=3) | 87.88 ± 1.14 (n=3) |
| gcnii | 74.90 ± 7.76 (n=3) | 85.55 ± 4.20 (n=3) | 86.17 ± 2.53 (n=3) | 92.96 ± 2.31 (n=3) | 89.19 ± 1.24 (n=3) |
| nhdp | 74.00 ± 4.46 (n=3) | 87.99 ± 0.79 (n=3) | 79.69 ± 3.72 (n=3) | 92.65 ± 2.12 (n=3) | 88.15 ± 0.20 (n=3) |

## systems.peak_rss_mb.max (peak resident memory of the largest rank in MB)

**systems.peak_rss_mb.max**

| tag | citeseer | computers | cora | photo | pubmed |
|---|---|---|---|---|---|
| gat | 767.56 ± 2.86 (n=3) | 1387.34 ± 40.84 (n=3) | 622.24 ± 0.43 (n=3) | 988.69 ± 11.26 (n=3) | 863.37 ± 15.17 (n=3) |
| gcn | 753.89 ± 1.89 (n=3) | 1053.61 ± 11.36 (n=3) | 612.22 ± 1.38 (n=3) | 806.95 ± 5.56 (n=3) | 758.67 ± 4.76 (n=3) |
| gcnii | 762.74 ± 6.33 (n=3) | 1031.32 ± 7.38 (n=3) | 619.15 ± 12.62 (n=3) | 810.54 ± 1.28 (n=3) | 811.04 ± 14.46 (n=3) |
| nhdp | 798.10 ± 16.30 (n=3) | 1566.60 ± 30.68 (n=3) | 664.59 ± 19.04 (n=3) | 1113.11 ± 5.47 (n=3) | 992.04 ± 17.21 (n=3) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| fe3549a59722 | cora | nhdp | nhdp-nogate | 2 | 0 |
| cde88fdbd4a3 | cora | nhdp | nhdp-louvain | 2 | 0 |
| 8ffaba5a7cd4 | cora | nhdp | nhdp-nogate | 2 | 1 |
| 3dd1d23083fd | cora | nhdp | nhdp-louvain | 2 | 1 |
| f80a6d125a5b | cora | nhdp | nhdp-nogate | 2 | 2 |
| 632a12ff811e | cora | nhdp | nhdp-louvain | 2 | 2 |
| d703a9c34adc | citeseer | nhdp | nhdp-nogate | 2 | 0 |
| e6db2dfb7bea | citeseer | nhdp | nhdp-louvain | 2 | 0 |
| e7219e75e9db | citeseer | nhdp | nhdp-nogate | 2 | 1 |
| 292d8e623fad | citeseer | nhdp | nhdp-louvain | 2 | 1 |
| 166b54e60def | citeseer | nhdp | nhdp-nogate | 2 | 2 |
| 0bb6e3393a2a | citeseer | nhdp | nhdp-louvain | 2 | 2 |
| f6b56d863d9b | pubmed | nhdp | nhdp-nogate | 2 | 0 |
| 47dfab150038 | pubmed | nhdp | nhdp-louvain | 2 | 0 |
| 2db4c5b5dd12 | pubmed | nhdp | nhdp-nogate | 2 | 1 |
| 78e0d6c10613 | pubmed | nhdp | nhdp-louvain | 2 | 1 |
| 1df91edcd383 | pubmed | nhdp | nhdp-nogate | 2 | 2 |
| d70116b56026 | pubmed | nhdp | nhdp-louvain | 2 | 2 |
| 329e24256ae3 | photo | nhdp | nhdp-nogate | 2 | 0 |
| 8d2de552a757 | photo | nhdp | nhdp-louvain | 2 | 0 |
| a4d09001bb4a | photo | nhdp | nhdp-nogate | 2 | 1 |
| 609d96ec41c1 | photo | nhdp | nhdp-louvain | 2 | 1 |
| 0ad3b05b0ad5 | photo | nhdp | nhdp-nogate | 2 | 2 |
| 2cb4e839aa5b | photo | nhdp | nhdp-louvain | 2 | 2 |
| 60a8e969e2e4 | computers | nhdp | nhdp-nogate | 2 | 0 |
| 42045c116037 | computers | nhdp | nhdp-louvain | 2 | 0 |
| e2041d64be99 | computers | nhdp | nhdp-nogate | 2 | 1 |
| 54a4afe58abc | computers | nhdp | nhdp-louvain | 2 | 1 |
| 2eb12a6b3797 | computers | nhdp | nhdp-nogate | 2 | 2 |
| 4f569b140565 | computers | nhdp | nhdp-louvain | 2 | 2 |
