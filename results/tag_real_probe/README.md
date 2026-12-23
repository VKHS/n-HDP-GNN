# tag_real_probe

Sweep `configs/tag_real_probe.toml`: 400 runs expected, 277 completed, 0 failed, 123 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 74cc7b0404bfee46976a9299d7e9f8ee44577f97

## test (accuracy in %)

**test**

| tag | citeseer | cora | photo | pubmed |
|---|---|---|---|---|
| 16 atoms | 72.50 ± 0.27 (n=6) | 80.47 ± 0.89 (n=6) | 90.23 ± 0.91 (n=7) | 79.48 ± 0.27 (n=8) |
| HDP | 72.81 ± 0.25 (n=8) | 80.10 ± 1.19 (n=6) | 90.03 ± 1.54 (n=7) | 79.39 ± 0.44 (n=7) |
| Louvain | 72.20 ± 0.31 (n=7) | 79.85 ± 0.71 (n=8) | 89.05 ± 1.74 (n=6) | 79.17 ± 0.69 (n=6) |
| n-HDP | 72.51 ± 0.31 (n=8) | 80.21 ± 0.97 (n=8) | 90.65 ± 2.09 (n=6) | 79.73 ± 0.34 (n=6) |
| n-HDP from DP | 72.23 ± 0.49 (n=6) | 79.84 ± 1.29 (n=7) | 90.54 ± 1.02 (n=8) | 79.46 ± 0.32 (n=7) |
| random | 72.38 ± 0.30 (n=8) | 80.50 ± 1.35 (n=6) | 90.37 ± 1.52 (n=6) | 79.55 ± 0.24 (n=8) |
| text smoothed 1 | 72.37 ± 0.30 (n=7) | 79.77 ± 0.74 (n=7) | 89.85 ± 1.60 (n=7) | 79.30 ± 0.40 (n=6) |
| text smoothed 2 | 72.37 ± 0.33 (n=8) | 80.53 ± 0.52 (n=7) | 89.71 ± 2.13 (n=6) | 78.93 ± 0.45 (n=7) |
| text smoothed 2 with 16 atoms | 72.42 ± 0.19 (n=6) | 79.99 ± 0.83 (n=8) | 89.68 ± 1.43 (n=8) | 78.78 ± 0.75 (n=6) |
| text smoothed 4 | 72.22 ± 0.12 (n=6) | 80.22 ± 0.94 (n=6) | 89.80 ± 1.62 (n=8) | 79.03 ± 0.14 (n=8) |

## probe.plain.test (accuracy in %: the same probe without a gate)

**probe.plain.test**

| tag | citeseer | cora | photo | pubmed |
|---|---|---|---|---|
| 16 atoms | 72.50 ± 0.00 (n=6) | 80.70 ± 0.00 (n=6) | 90.01 ± 1.15 (n=7) | 79.40 ± 0.00 (n=8) |
| HDP | 72.50 ± 0.00 (n=8) | 80.70 ± 0.00 (n=6) | 89.76 ± 1.85 (n=7) | 79.40 ± 0.00 (n=7) |
| Louvain | 72.50 ± 0.00 (n=7) | 80.70 ± 0.00 (n=8) | 89.31 ± 1.71 (n=6) | 79.40 ± 0.00 (n=6) |
| n-HDP | 72.50 ± 0.00 (n=8) | 80.70 ± 0.00 (n=8) | 90.46 ± 2.25 (n=6) | 79.40 ± 0.00 (n=6) |
| n-HDP from DP | 72.50 ± 0.00 (n=6) | 80.70 ± 0.00 (n=7) | 90.57 ± 0.98 (n=8) | 79.40 ± 0.00 (n=7) |
| random | 72.50 ± 0.00 (n=8) | 80.70 ± 0.00 (n=6) | 90.42 ± 1.62 (n=6) | 79.40 ± 0.00 (n=8) |
| text smoothed 1 | 72.50 ± 0.00 (n=7) | 80.70 ± 0.00 (n=7) | 89.78 ± 1.83 (n=7) | 79.40 ± 0.00 (n=6) |
| text smoothed 2 | 72.50 ± 0.00 (n=8) | 80.70 ± 0.00 (n=7) | 89.60 ± 2.06 (n=6) | 79.40 ± 0.00 (n=7) |
| text smoothed 2 with 16 atoms | 72.50 ± 0.00 (n=6) | 80.70 ± 0.00 (n=8) | 89.84 ± 1.43 (n=8) | 79.40 ± 0.00 (n=6) |
| text smoothed 4 | 72.50 ± 0.00 (n=6) | 80.70 ± 0.00 (n=6) | 89.76 ± 1.61 (n=8) | 79.40 ± 0.00 (n=8) |

## by_class.gate_auc (chance that an edge inside a class has a larger gate than an edge between classes)

**by_class.gate_auc**

| tag | citeseer | cora | photo | pubmed |
|---|---|---|---|---|
| 16 atoms | 0.59 ± 0.02 (n=6) | 0.58 ± 0.01 (n=6) | 0.64 ± 0.01 (n=7) | 0.55 ± 0.01 (n=8) |
| HDP | 0.60 ± 0.01 (n=8) | 0.59 ± 0.01 (n=6) | 0.64 ± 0.01 (n=7) | 0.55 ± 0.00 (n=7) |
| Louvain | 0.51 ± 0.00 (n=7) | 0.59 ± 0.01 (n=8) | 0.70 ± 0.01 (n=6) | 0.52 ± 0.00 (n=6) |
| n-HDP | 0.56 ± 0.01 (n=8) | 0.60 ± 0.01 (n=8) | 0.65 ± 0.01 (n=6) | 0.54 ± 0.00 (n=6) |
| n-HDP from DP | 0.58 ± 0.01 (n=6) | 0.59 ± 0.01 (n=7) | 0.66 ± 0.01 (n=8) | 0.54 ± 0.01 (n=7) |
| random | 0.50 ± 0.00 (n=8) | 0.50 ± 0.01 (n=6) | 0.50 ± 0.00 (n=6) | 0.50 ± 0.00 (n=8) |
| text smoothed 1 | 0.50 ± 0.01 (n=7) | 0.63 ± 0.01 (n=7) | 0.74 ± 0.01 (n=7) | 0.49 ± 0.01 (n=6) |
| text smoothed 2 | 0.50 ± 0.02 (n=8) | 0.65 ± 0.02 (n=7) | 0.77 ± 0.01 (n=6) | 0.53 ± 0.01 (n=7) |
| text smoothed 2 with 16 atoms | 0.56 ± 0.01 (n=6) | 0.66 ± 0.02 (n=8) | 0.70 ± 0.03 (n=8) | 0.52 ± 0.01 (n=6) |
| text smoothed 4 | 0.49 ± 0.01 (n=6) | 0.68 ± 0.01 (n=6) | 0.75 ± 0.01 (n=8) | 0.52 ± 0.01 (n=8) |

## by_class.homophily_gated (share of the gated edge weight that stays inside a class)

**by_class.homophily_gated**

| tag | citeseer | cora | photo | pubmed |
|---|---|---|---|---|
| 16 atoms | 0.78 ± 0.01 (n=6) | 0.85 ± 0.01 (n=6) | 0.89 ± 0.01 (n=7) | 0.82 ± 0.00 (n=8) |
| HDP | 0.80 ± 0.01 (n=8) | 0.88 ± 0.01 (n=6) | 0.89 ± 0.00 (n=7) | 0.83 ± 0.00 (n=7) |
| Louvain | 0.74 ± 0.00 (n=7) | 0.84 ± 0.00 (n=8) | 0.89 ± 0.00 (n=6) | 0.81 ± 0.00 (n=6) |
| n-HDP | 0.77 ± 0.01 (n=8) | 0.87 ± 0.01 (n=8) | 0.88 ± 0.00 (n=6) | 0.82 ± 0.00 (n=6) |
| n-HDP from DP | 0.79 ± 0.01 (n=6) | 0.87 ± 0.02 (n=7) | 0.89 ± 0.00 (n=8) | 0.83 ± 0.00 (n=7) |
| random | 0.73 ± 0.02 (n=8) | 0.82 ± 0.03 (n=6) | 0.83 ± 0.01 (n=6) | 0.81 ± 0.01 (n=8) |
| text smoothed 1 | 0.74 ± 0.00 (n=7) | 0.86 ± 0.01 (n=7) | 0.93 ± 0.01 (n=7) | 0.80 ± 0.01 (n=6) |
| text smoothed 2 | 0.74 ± 0.01 (n=8) | 0.86 ± 0.01 (n=7) | 0.92 ± 0.00 (n=6) | 0.81 ± 0.01 (n=7) |
| text smoothed 2 with 16 atoms | 0.75 ± 0.00 (n=6) | 0.84 ± 0.00 (n=8) | 0.89 ± 0.01 (n=8) | 0.81 ± 0.01 (n=6) |
| text smoothed 4 | 0.73 ± 0.00 (n=6) | 0.86 ± 0.01 (n=6) | 0.92 ± 0.00 (n=8) | 0.81 ± 0.01 (n=8) |

## by_class.gate_same_class (mean gate of the edges inside a class)

**by_class.gate_same_class**

| tag | citeseer | cora | photo | pubmed |
|---|---|---|---|---|
| 16 atoms | 0.58 ± 0.03 (n=6) | 0.40 ± 0.03 (n=6) | 0.30 ± 0.02 (n=7) | 0.52 ± 0.02 (n=8) |
| HDP | 0.28 ± 0.01 (n=8) | 0.23 ± 0.01 (n=6) | 0.24 ± 0.00 (n=7) | 0.26 ± 0.00 (n=7) |
| Louvain | 0.94 ± 0.01 (n=7) | 0.92 ± 0.01 (n=8) | 0.95 ± 0.00 (n=6) | 0.86 ± 0.01 (n=6) |
| n-HDP | 0.38 ± 0.01 (n=8) | 0.31 ± 0.01 (n=8) | 0.25 ± 0.01 (n=6) | 0.31 ± 0.01 (n=6) |
| n-HDP from DP | 0.45 ± 0.02 (n=6) | 0.25 ± 0.02 (n=7) | 0.23 ± 0.00 (n=8) | 0.30 ± 0.01 (n=7) |
| random | 0.02 ± 0.00 (n=8) | 0.06 ± 0.01 (n=6) | 0.11 ± 0.00 (n=6) | 0.06 ± 0.00 (n=8) |
| text smoothed 1 | 0.71 ± 0.01 (n=7) | 0.59 ± 0.01 (n=7) | 0.46 ± 0.02 (n=7) | 0.30 ± 0.02 (n=6) |
| text smoothed 2 | 0.80 ± 0.02 (n=8) | 0.71 ± 0.01 (n=7) | 0.66 ± 0.02 (n=6) | 0.49 ± 0.01 (n=7) |
| text smoothed 2 with 16 atoms | 0.91 ± 0.01 (n=6) | 0.79 ± 0.04 (n=8) | 0.76 ± 0.03 (n=8) | 0.62 ± 0.02 (n=6) |
| text smoothed 4 | 0.78 ± 0.01 (n=6) | 0.76 ± 0.04 (n=6) | 0.63 ± 0.03 (n=8) | 0.47 ± 0.02 (n=8) |

## by_class.gate_cross_class (mean gate of the edges between classes)

**by_class.gate_cross_class**

| tag | citeseer | cora | photo | pubmed |
|---|---|---|---|---|
| 16 atoms | 0.45 ± 0.01 (n=6) | 0.30 ± 0.02 (n=6) | 0.19 ± 0.01 (n=7) | 0.45 ± 0.02 (n=8) |
| HDP | 0.20 ± 0.01 (n=8) | 0.14 ± 0.01 (n=6) | 0.14 ± 0.01 (n=7) | 0.22 ± 0.00 (n=7) |
| Louvain | 0.93 ± 0.00 (n=7) | 0.73 ± 0.01 (n=8) | 0.56 ± 0.01 (n=6) | 0.81 ± 0.01 (n=6) |
| n-HDP | 0.31 ± 0.01 (n=8) | 0.19 ± 0.01 (n=8) | 0.16 ± 0.01 (n=6) | 0.27 ± 0.01 (n=6) |
| n-HDP from DP | 0.33 ± 0.01 (n=6) | 0.16 ± 0.02 (n=7) | 0.13 ± 0.00 (n=8) | 0.26 ± 0.01 (n=7) |
| random | 0.02 ± 0.00 (n=8) | 0.05 ± 0.01 (n=6) | 0.10 ± 0.00 (n=6) | 0.06 ± 0.01 (n=8) |
| text smoothed 1 | 0.71 ± 0.01 (n=7) | 0.40 ± 0.03 (n=7) | 0.17 ± 0.01 (n=7) | 0.31 ± 0.02 (n=6) |
| text smoothed 2 | 0.79 ± 0.01 (n=8) | 0.50 ± 0.02 (n=7) | 0.26 ± 0.01 (n=6) | 0.46 ± 0.02 (n=7) |
| text smoothed 2 with 16 atoms | 0.84 ± 0.01 (n=6) | 0.62 ± 0.03 (n=8) | 0.44 ± 0.02 (n=8) | 0.59 ± 0.03 (n=6) |
| text smoothed 4 | 0.81 ± 0.01 (n=6) | 0.54 ± 0.04 (n=6) | 0.28 ± 0.01 (n=8) | 0.45 ± 0.01 (n=8) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 351b69b70603 | cora | probe | Louvain | 2 | 0 |
| 7b4d8cb10269 | cora | probe | 16 atoms | 2 | 0 |
| 5df36df3dbfd | cora | probe | text smoothed 1 | 2 | 0 |
| 37d2bb061cde | cora | probe | n-HDP from DP | 2 | 1 |
| 4ad764532245 | cora | probe | text smoothed 1 | 2 | 1 |
| 980086310d36 | cora | probe | text smoothed 4 | 2 | 1 |
| 2361988f8a1c | cora | probe | text smoothed 2 with 16 atoms | 2 | 1 |
| 9a88f42f85f2 | cora | probe | 16 atoms | 2 | 2 |
| b4147401bb32 | cora | probe | text smoothed 2 with 16 atoms | 2 | 2 |
| bda1da06b1f4 | cora | probe | HDP | 2 | 3 |
| d91eeedb0248 | cora | probe | n-HDP from DP | 2 | 3 |
| db20ecfa0b40 | cora | probe | text smoothed 4 | 2 | 3 |
| 83ef844f521a | cora | probe | n-HDP from DP | 2 | 4 |
| 0c3ff82084f7 | cora | probe | random | 2 | 4 |
| 3a21b2885b91 | cora | probe | 16 atoms | 2 | 4 |
| aedd6289c165 | cora | probe | HDP | 2 | 5 |
| c88ca819e01a | cora | probe | 16 atoms | 2 | 5 |
| 7e53543d6086 | cora | probe | text smoothed 2 | 2 | 5 |
| 8cb847811e45 | cora | probe | text smoothed 4 | 2 | 5 |
| fa0188bd27ab | cora | probe | random | 2 | 6 |
| ef6636ee27a2 | cora | probe | text smoothed 4 | 2 | 6 |
| 81ca8ef04ad8 | cora | probe | n-HDP | 2 | 7 |
| 2890897187d6 | cora | probe | HDP | 2 | 7 |
| 4461a087328e | cora | probe | text smoothed 2 | 2 | 7 |
| c909a8d3253e | cora | probe | HDP | 2 | 8 |
| e764c8d3279f | cora | probe | Louvain | 2 | 8 |
| 6d82560e5cc7 | cora | probe | random | 2 | 8 |
| 9954621a3453 | cora | probe | n-HDP | 2 | 9 |
| 213b829a93d2 | cora | probe | random | 2 | 9 |
| 4d4a0b0ef5bf | cora | probe | text smoothed 1 | 2 | 9 |
| aa288bb44148 | cora | probe | text smoothed 2 | 2 | 9 |
| 8c75a4a30208 | citeseer | probe | Louvain | 2 | 0 |
| 15a27cede400 | citeseer | probe | text smoothed 2 | 2 | 0 |
| 6819717250d4 | citeseer | probe | text smoothed 2 with 16 atoms | 2 | 0 |
| 4659fb6cec89 | citeseer | probe | n-HDP | 2 | 1 |
| f9dee6a92bbb | citeseer | probe | text smoothed 1 | 2 | 1 |
| 17f41ba8c609 | citeseer | probe | n-HDP | 2 | 2 |
| 5af39c196505 | citeseer | probe | n-HDP from DP | 2 | 2 |
| 7814f68e772d | citeseer | probe | Louvain | 2 | 2 |
| 69ce1d1affd3 | citeseer | probe | text smoothed 2 with 16 atoms | 2 | 2 |
| 30c999470e4c | citeseer | probe | Louvain | 2 | 3 |
| 9df428675590 | citeseer | probe | 16 atoms | 2 | 3 |
| 39f2ba31d648 | citeseer | probe | text smoothed 1 | 2 | 3 |
| bcfa84a67a8a | citeseer | probe | n-HDP from DP | 2 | 4 |
| 8790ff3e54cf | citeseer | probe | text smoothed 1 | 2 | 4 |
| a3751d6da025 | citeseer | probe | text smoothed 4 | 2 | 4 |
| 9d819afeac1e | citeseer | probe | text smoothed 2 with 16 atoms | 2 | 4 |
| 76c1310bac4e | citeseer | probe | 16 atoms | 2 | 5 |
| fc0efb7e4cab | citeseer | probe | text smoothed 2 with 16 atoms | 2 | 5 |
| 7b1bb2cfe77a | citeseer | probe | HDP | 2 | 6 |
| cf4d148a8541 | citeseer | probe | n-HDP from DP | 2 | 6 |
| 33cfac8d598f | citeseer | probe | text smoothed 4 | 2 | 6 |
| 2272fee39bd7 | citeseer | probe | n-HDP from DP | 2 | 7 |
| 897f79ae1a15 | citeseer | probe | random | 2 | 7 |
| 44ba413e6e56 | citeseer | probe | 16 atoms | 2 | 7 |
| 39eec80665cb | citeseer | probe | HDP | 2 | 8 |
| 83ffe8169bf9 | citeseer | probe | 16 atoms | 2 | 8 |
| 502ee4a2bfc8 | citeseer | probe | text smoothed 2 | 2 | 8 |
| 27b40acead9f | citeseer | probe | text smoothed 4 | 2 | 8 |
| 5553a362ff9a | citeseer | probe | random | 2 | 9 |
| df8a73987503 | citeseer | probe | text smoothed 4 | 2 | 9 |
| f4560a4c2ea0 | pubmed | probe | n-HDP | 2 | 0 |
| 13aa67e1a9ab | pubmed | probe | HDP | 2 | 0 |
| ba3e8ff18586 | pubmed | probe | text smoothed 2 | 2 | 0 |
| 1fbd8cae5acd | pubmed | probe | HDP | 2 | 1 |
| ee8c9c0114a0 | pubmed | probe | Louvain | 2 | 1 |
| 0359ab4f2ab8 | pubmed | probe | random | 2 | 1 |
| a99176803163 | pubmed | probe | n-HDP | 2 | 2 |
| 8e741e56c30e | pubmed | probe | random | 2 | 2 |
| 82060a750485 | pubmed | probe | text smoothed 1 | 2 | 2 |
| 25faf06caa9d | pubmed | probe | text smoothed 2 | 2 | 2 |
| 37c5221ce3bd | pubmed | probe | Louvain | 2 | 3 |
| 1f91174a94b9 | pubmed | probe | text smoothed 2 | 2 | 3 |
| f452f286e1a4 | pubmed | probe | text smoothed 2 with 16 atoms | 2 | 3 |
| d8d6bf211a94 | pubmed | probe | n-HDP | 2 | 4 |
| 2e4d95ca6dfd | pubmed | probe | text smoothed 1 | 2 | 4 |
| 4c783a60c1d8 | pubmed | probe | n-HDP | 2 | 5 |
| 154c3cd682dd | pubmed | probe | n-HDP from DP | 2 | 5 |
| a4feaf7fee25 | pubmed | probe | Louvain | 2 | 5 |
| 8054df40bc19 | pubmed | probe | text smoothed 2 with 16 atoms | 2 | 5 |
| 1ab13575dd75 | pubmed | probe | Louvain | 2 | 6 |
| ad9d4ae3d009 | pubmed | probe | 16 atoms | 2 | 6 |
| 127ba7c116a1 | pubmed | probe | text smoothed 1 | 2 | 6 |
| 5574620aa746 | pubmed | probe | n-HDP from DP | 2 | 7 |
| 1737a9d2704a | pubmed | probe | text smoothed 1 | 2 | 7 |
| a0bdd968ffd6 | pubmed | probe | text smoothed 4 | 2 | 7 |
| 4e976dfdcf05 | pubmed | probe | text smoothed 2 with 16 atoms | 2 | 7 |
| d1db868cce98 | pubmed | probe | 16 atoms | 2 | 8 |
| 680cd9d4dd3b | pubmed | probe | text smoothed 2 with 16 atoms | 2 | 8 |
| 6f0752c33b9f | pubmed | probe | HDP | 2 | 9 |
| c99ae0fc67b2 | pubmed | probe | n-HDP from DP | 2 | 9 |
| bef77549362f | pubmed | probe | text smoothed 4 | 2 | 9 |
| ef915f122d1c | photo | probe | n-HDP from DP | 2 | 0 |
| c8671cad0b69 | photo | probe | random | 2 | 0 |
| c03f607dea7d | photo | probe | 16 atoms | 2 | 0 |
| 70da95eb50be | photo | probe | HDP | 2 | 1 |
| 77f4609428fe | photo | probe | 16 atoms | 2 | 1 |
| 85b51165e1cf | photo | probe | text smoothed 2 | 2 | 1 |
| 1df7867b737a | photo | probe | text smoothed 4 | 2 | 1 |
| 89c6eda21e61 | photo | probe | random | 2 | 2 |
| f50898f2c425 | photo | probe | text smoothed 4 | 2 | 2 |
| 60669fab0951 | photo | probe | n-HDP | 2 | 3 |
| dbb0cb791552 | photo | probe | HDP | 2 | 3 |
| a19a1c199b9d | photo | probe | text smoothed 2 | 2 | 3 |
| a5b3fed4a492 | photo | probe | HDP | 2 | 4 |
| 634f4d568e33 | photo | probe | Louvain | 2 | 4 |
| fa594c80d481 | photo | probe | random | 2 | 4 |
| 7fb8e1b55ea9 | photo | probe | n-HDP | 2 | 5 |
| addcd4fbbe19 | photo | probe | random | 2 | 5 |
| 5c5094cd26bd | photo | probe | text smoothed 1 | 2 | 5 |
| 4b75b5e6caab | photo | probe | text smoothed 2 | 2 | 5 |
| 942ff94c497c | photo | probe | Louvain | 2 | 6 |
| 9e19ca5ee5f9 | photo | probe | text smoothed 2 | 2 | 6 |
| 711fa0ac9ca5 | photo | probe | text smoothed 2 with 16 atoms | 2 | 6 |
| cbcf89da695c | photo | probe | n-HDP | 2 | 7 |
| a90d4cf88d16 | photo | probe | text smoothed 1 | 2 | 7 |
| 1a91efe7c592 | photo | probe | n-HDP | 2 | 8 |
| 362d81360b82 | photo | probe | n-HDP from DP | 2 | 8 |
| 4943f77b2fb6 | photo | probe | Louvain | 2 | 8 |
| e0b6a2312351 | photo | probe | text smoothed 2 with 16 atoms | 2 | 8 |
| 813433ec9528 | photo | probe | Louvain | 2 | 9 |
| f07ee2cd1ed7 | photo | probe | 16 atoms | 2 | 9 |
| d71cfa5327eb | photo | probe | text smoothed 1 | 2 | 9 |
