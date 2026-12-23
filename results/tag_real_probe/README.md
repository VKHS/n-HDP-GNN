# tag_real_probe

Sweep `configs/tag_real_probe.toml`: 400 runs expected, 308 completed, 0 failed, 92 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 74cc7b0404bfee46976a9299d7e9f8ee44577f97

## test (accuracy in %)

**test**

| tag | citeseer | cora | photo | pubmed |
|---|---|---|---|---|
| 16 atoms | 72.47 ± 0.22 (n=7) | 80.51 ± 0.73 (n=7) | 90.29 ± 0.77 (n=8) | 79.48 ± 0.27 (n=8) |
| HDP | 72.81 ± 0.25 (n=8) | 79.91 ± 1.06 (n=7) | 90.17 ± 1.33 (n=8) | 79.39 ± 0.37 (n=8) |
| Louvain | 72.19 ± 0.26 (n=8) | 79.93 ± 0.64 (n=9) | 89.43 ± 1.69 (n=7) | 79.10 ± 0.58 (n=7) |
| n-HDP | 72.60 ± 0.34 (n=9) | 80.21 ± 0.97 (n=8) | 90.57 ± 1.69 (n=7) | 79.79 ± 0.30 (n=7) |
| n-HDP from DP | 72.29 ± 0.42 (n=7) | 79.66 ± 1.16 (n=8) | 90.10 ± 1.35 (n=9) | 79.46 ± 0.32 (n=7) |
| random | 72.38 ± 0.30 (n=8) | 80.60 ± 1.11 (n=7) | 90.30 ± 1.24 (n=7) | 79.53 ± 0.21 (n=9) |
| text smoothed 1 | 72.38 ± 0.25 (n=8) | 79.90 ± 0.69 (n=8) | 89.85 ± 1.60 (n=7) | 79.34 ± 0.34 (n=7) |
| text smoothed 2 | 72.36 ± 0.29 (n=9) | 80.53 ± 0.52 (n=7) | 90.01 ± 1.87 (n=7) | 78.94 ± 0.37 (n=8) |
| text smoothed 2 with 16 atoms | 72.24 ± 0.45 (n=7) | 79.89 ± 0.75 (n=9) | 89.68 ± 1.43 (n=8) | 78.74 ± 0.61 (n=7) |
| text smoothed 4 | 72.16 ± 0.18 (n=7) | 80.39 ± 0.86 (n=7) | 89.88 ± 1.41 (n=9) | 79.03 ± 0.14 (n=8) |

## probe.plain.test (accuracy in %: the same probe without a gate)

**probe.plain.test**

| tag | citeseer | cora | photo | pubmed |
|---|---|---|---|---|
| 16 atoms | 72.50 ± 0.00 (n=7) | 80.70 ± 0.00 (n=7) | 90.16 ± 1.03 (n=8) | 79.40 ± 0.00 (n=8) |
| HDP | 72.50 ± 0.00 (n=8) | 80.70 ± 0.00 (n=7) | 89.91 ± 1.59 (n=8) | 79.40 ± 0.00 (n=8) |
| Louvain | 72.50 ± 0.00 (n=8) | 80.70 ± 0.00 (n=9) | 89.68 ± 1.65 (n=7) | 79.40 ± 0.00 (n=7) |
| n-HDP | 72.50 ± 0.00 (n=9) | 80.70 ± 0.00 (n=8) | 90.19 ± 1.93 (n=7) | 79.40 ± 0.00 (n=7) |
| n-HDP from DP | 72.50 ± 0.00 (n=7) | 80.70 ± 0.00 (n=8) | 90.10 ± 1.37 (n=9) | 79.40 ± 0.00 (n=7) |
| random | 72.50 ± 0.00 (n=8) | 80.70 ± 0.00 (n=7) | 90.28 ± 1.35 (n=7) | 79.40 ± 0.00 (n=9) |
| text smoothed 1 | 72.50 ± 0.00 (n=8) | 80.70 ± 0.00 (n=8) | 89.78 ± 1.83 (n=7) | 79.40 ± 0.00 (n=7) |
| text smoothed 2 | 72.50 ± 0.00 (n=9) | 80.70 ± 0.00 (n=7) | 89.97 ± 1.89 (n=7) | 79.40 ± 0.00 (n=8) |
| text smoothed 2 with 16 atoms | 72.50 ± 0.00 (n=7) | 80.70 ± 0.00 (n=9) | 89.84 ± 1.43 (n=8) | 79.40 ± 0.00 (n=7) |
| text smoothed 4 | 72.50 ± 0.00 (n=7) | 80.70 ± 0.00 (n=7) | 89.81 ± 1.39 (n=9) | 79.40 ± 0.00 (n=8) |

## by_class.gate_auc (chance that an edge inside a class has a larger gate than an edge between classes)

**by_class.gate_auc**

| tag | citeseer | cora | photo | pubmed |
|---|---|---|---|---|
| 16 atoms | 0.59 ± 0.01 (n=7) | 0.58 ± 0.01 (n=7) | 0.64 ± 0.01 (n=8) | 0.55 ± 0.01 (n=8) |
| HDP | 0.60 ± 0.01 (n=8) | 0.59 ± 0.01 (n=7) | 0.64 ± 0.00 (n=8) | 0.55 ± 0.00 (n=8) |
| Louvain | 0.51 ± 0.00 (n=8) | 0.59 ± 0.01 (n=9) | 0.70 ± 0.00 (n=7) | 0.52 ± 0.00 (n=7) |
| n-HDP | 0.56 ± 0.01 (n=9) | 0.60 ± 0.01 (n=8) | 0.65 ± 0.01 (n=7) | 0.54 ± 0.00 (n=7) |
| n-HDP from DP | 0.58 ± 0.01 (n=7) | 0.59 ± 0.01 (n=8) | 0.66 ± 0.01 (n=9) | 0.54 ± 0.01 (n=7) |
| random | 0.50 ± 0.00 (n=8) | 0.50 ± 0.01 (n=7) | 0.50 ± 0.00 (n=7) | 0.50 ± 0.00 (n=9) |
| text smoothed 1 | 0.50 ± 0.01 (n=8) | 0.63 ± 0.01 (n=8) | 0.74 ± 0.01 (n=7) | 0.49 ± 0.01 (n=7) |
| text smoothed 2 | 0.51 ± 0.02 (n=9) | 0.65 ± 0.02 (n=7) | 0.76 ± 0.01 (n=7) | 0.53 ± 0.01 (n=8) |
| text smoothed 2 with 16 atoms | 0.56 ± 0.01 (n=7) | 0.66 ± 0.02 (n=9) | 0.70 ± 0.03 (n=8) | 0.53 ± 0.01 (n=7) |
| text smoothed 4 | 0.49 ± 0.01 (n=7) | 0.68 ± 0.01 (n=7) | 0.75 ± 0.01 (n=9) | 0.52 ± 0.01 (n=8) |

## by_class.homophily_gated (share of the gated edge weight that stays inside a class)

**by_class.homophily_gated**

| tag | citeseer | cora | photo | pubmed |
|---|---|---|---|---|
| 16 atoms | 0.78 ± 0.01 (n=7) | 0.85 ± 0.01 (n=7) | 0.89 ± 0.01 (n=8) | 0.82 ± 0.00 (n=8) |
| HDP | 0.80 ± 0.01 (n=8) | 0.88 ± 0.01 (n=7) | 0.89 ± 0.00 (n=8) | 0.83 ± 0.00 (n=8) |
| Louvain | 0.74 ± 0.00 (n=8) | 0.84 ± 0.00 (n=9) | 0.89 ± 0.00 (n=7) | 0.81 ± 0.00 (n=7) |
| n-HDP | 0.77 ± 0.01 (n=9) | 0.87 ± 0.01 (n=8) | 0.89 ± 0.00 (n=7) | 0.82 ± 0.00 (n=7) |
| n-HDP from DP | 0.79 ± 0.01 (n=7) | 0.87 ± 0.01 (n=8) | 0.89 ± 0.00 (n=9) | 0.83 ± 0.00 (n=7) |
| random | 0.73 ± 0.02 (n=8) | 0.82 ± 0.03 (n=7) | 0.83 ± 0.01 (n=7) | 0.81 ± 0.01 (n=9) |
| text smoothed 1 | 0.74 ± 0.00 (n=8) | 0.86 ± 0.01 (n=8) | 0.93 ± 0.01 (n=7) | 0.80 ± 0.01 (n=7) |
| text smoothed 2 | 0.74 ± 0.01 (n=9) | 0.86 ± 0.01 (n=7) | 0.92 ± 0.00 (n=7) | 0.81 ± 0.01 (n=8) |
| text smoothed 2 with 16 atoms | 0.75 ± 0.00 (n=7) | 0.84 ± 0.00 (n=9) | 0.89 ± 0.01 (n=8) | 0.81 ± 0.01 (n=7) |
| text smoothed 4 | 0.73 ± 0.00 (n=7) | 0.86 ± 0.01 (n=7) | 0.92 ± 0.00 (n=9) | 0.81 ± 0.01 (n=8) |

## by_class.gate_same_class (mean gate of the edges inside a class)

**by_class.gate_same_class**

| tag | citeseer | cora | photo | pubmed |
|---|---|---|---|---|
| 16 atoms | 0.58 ± 0.03 (n=7) | 0.40 ± 0.02 (n=7) | 0.30 ± 0.01 (n=8) | 0.52 ± 0.02 (n=8) |
| HDP | 0.28 ± 0.01 (n=8) | 0.23 ± 0.00 (n=7) | 0.24 ± 0.00 (n=8) | 0.26 ± 0.01 (n=8) |
| Louvain | 0.94 ± 0.01 (n=8) | 0.91 ± 0.00 (n=9) | 0.95 ± 0.00 (n=7) | 0.86 ± 0.01 (n=7) |
| n-HDP | 0.38 ± 0.01 (n=9) | 0.31 ± 0.01 (n=8) | 0.25 ± 0.01 (n=7) | 0.31 ± 0.01 (n=7) |
| n-HDP from DP | 0.45 ± 0.01 (n=7) | 0.25 ± 0.01 (n=8) | 0.23 ± 0.00 (n=9) | 0.30 ± 0.01 (n=7) |
| random | 0.02 ± 0.00 (n=8) | 0.06 ± 0.01 (n=7) | 0.11 ± 0.00 (n=7) | 0.06 ± 0.00 (n=9) |
| text smoothed 1 | 0.71 ± 0.01 (n=8) | 0.59 ± 0.01 (n=8) | 0.46 ± 0.02 (n=7) | 0.30 ± 0.01 (n=7) |
| text smoothed 2 | 0.80 ± 0.02 (n=9) | 0.71 ± 0.01 (n=7) | 0.66 ± 0.01 (n=7) | 0.49 ± 0.01 (n=8) |
| text smoothed 2 with 16 atoms | 0.91 ± 0.01 (n=7) | 0.79 ± 0.03 (n=9) | 0.76 ± 0.03 (n=8) | 0.62 ± 0.02 (n=7) |
| text smoothed 4 | 0.78 ± 0.01 (n=7) | 0.77 ± 0.03 (n=7) | 0.63 ± 0.03 (n=9) | 0.47 ± 0.02 (n=8) |

## by_class.gate_cross_class (mean gate of the edges between classes)

**by_class.gate_cross_class**

| tag | citeseer | cora | photo | pubmed |
|---|---|---|---|---|
| 16 atoms | 0.45 ± 0.01 (n=7) | 0.29 ± 0.02 (n=7) | 0.19 ± 0.00 (n=8) | 0.45 ± 0.02 (n=8) |
| HDP | 0.20 ± 0.01 (n=8) | 0.14 ± 0.01 (n=7) | 0.14 ± 0.00 (n=8) | 0.22 ± 0.01 (n=8) |
| Louvain | 0.93 ± 0.00 (n=8) | 0.73 ± 0.01 (n=9) | 0.56 ± 0.01 (n=7) | 0.81 ± 0.01 (n=7) |
| n-HDP | 0.31 ± 0.01 (n=9) | 0.19 ± 0.01 (n=8) | 0.16 ± 0.01 (n=7) | 0.27 ± 0.01 (n=7) |
| n-HDP from DP | 0.33 ± 0.01 (n=7) | 0.16 ± 0.02 (n=8) | 0.13 ± 0.00 (n=9) | 0.26 ± 0.01 (n=7) |
| random | 0.02 ± 0.00 (n=8) | 0.05 ± 0.01 (n=7) | 0.10 ± 0.00 (n=7) | 0.06 ± 0.00 (n=9) |
| text smoothed 1 | 0.71 ± 0.01 (n=8) | 0.40 ± 0.03 (n=8) | 0.17 ± 0.01 (n=7) | 0.31 ± 0.01 (n=7) |
| text smoothed 2 | 0.79 ± 0.01 (n=9) | 0.50 ± 0.02 (n=7) | 0.26 ± 0.01 (n=7) | 0.45 ± 0.02 (n=8) |
| text smoothed 2 with 16 atoms | 0.85 ± 0.01 (n=7) | 0.62 ± 0.02 (n=9) | 0.44 ± 0.02 (n=8) | 0.59 ± 0.03 (n=7) |
| text smoothed 4 | 0.81 ± 0.01 (n=7) | 0.54 ± 0.03 (n=7) | 0.28 ± 0.01 (n=9) | 0.45 ± 0.01 (n=8) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 7b4d8cb10269 | cora | probe | 16 atoms | 2 | 0 |
| 5df36df3dbfd | cora | probe | text smoothed 1 | 2 | 0 |
| 37d2bb061cde | cora | probe | n-HDP from DP | 2 | 1 |
| 980086310d36 | cora | probe | text smoothed 4 | 2 | 1 |
| 2361988f8a1c | cora | probe | text smoothed 2 with 16 atoms | 2 | 1 |
| 9a88f42f85f2 | cora | probe | 16 atoms | 2 | 2 |
| bda1da06b1f4 | cora | probe | HDP | 2 | 3 |
| d91eeedb0248 | cora | probe | n-HDP from DP | 2 | 3 |
| db20ecfa0b40 | cora | probe | text smoothed 4 | 2 | 3 |
| 0c3ff82084f7 | cora | probe | random | 2 | 4 |
| 3a21b2885b91 | cora | probe | 16 atoms | 2 | 4 |
| aedd6289c165 | cora | probe | HDP | 2 | 5 |
| 7e53543d6086 | cora | probe | text smoothed 2 | 2 | 5 |
| 8cb847811e45 | cora | probe | text smoothed 4 | 2 | 5 |
| fa0188bd27ab | cora | probe | random | 2 | 6 |
| 81ca8ef04ad8 | cora | probe | n-HDP | 2 | 7 |
| 2890897187d6 | cora | probe | HDP | 2 | 7 |
| 4461a087328e | cora | probe | text smoothed 2 | 2 | 7 |
| e764c8d3279f | cora | probe | Louvain | 2 | 8 |
| 6d82560e5cc7 | cora | probe | random | 2 | 8 |
| 9954621a3453 | cora | probe | n-HDP | 2 | 9 |
| 4d4a0b0ef5bf | cora | probe | text smoothed 1 | 2 | 9 |
| aa288bb44148 | cora | probe | text smoothed 2 | 2 | 9 |
| 8c75a4a30208 | citeseer | probe | Louvain | 2 | 0 |
| 6819717250d4 | citeseer | probe | text smoothed 2 with 16 atoms | 2 | 0 |
| 4659fb6cec89 | citeseer | probe | n-HDP | 2 | 1 |
| f9dee6a92bbb | citeseer | probe | text smoothed 1 | 2 | 1 |
| 5af39c196505 | citeseer | probe | n-HDP from DP | 2 | 2 |
| 7814f68e772d | citeseer | probe | Louvain | 2 | 2 |
| 69ce1d1affd3 | citeseer | probe | text smoothed 2 with 16 atoms | 2 | 2 |
| 9df428675590 | citeseer | probe | 16 atoms | 2 | 3 |
| 39f2ba31d648 | citeseer | probe | text smoothed 1 | 2 | 3 |
| bcfa84a67a8a | citeseer | probe | n-HDP from DP | 2 | 4 |
| a3751d6da025 | citeseer | probe | text smoothed 4 | 2 | 4 |
| 9d819afeac1e | citeseer | probe | text smoothed 2 with 16 atoms | 2 | 4 |
| 76c1310bac4e | citeseer | probe | 16 atoms | 2 | 5 |
| 7b1bb2cfe77a | citeseer | probe | HDP | 2 | 6 |
| cf4d148a8541 | citeseer | probe | n-HDP from DP | 2 | 6 |
| 33cfac8d598f | citeseer | probe | text smoothed 4 | 2 | 6 |
| 897f79ae1a15 | citeseer | probe | random | 2 | 7 |
| 44ba413e6e56 | citeseer | probe | 16 atoms | 2 | 7 |
| 39eec80665cb | citeseer | probe | HDP | 2 | 8 |
| 502ee4a2bfc8 | citeseer | probe | text smoothed 2 | 2 | 8 |
| 27b40acead9f | citeseer | probe | text smoothed 4 | 2 | 8 |
| 5553a362ff9a | citeseer | probe | random | 2 | 9 |
| f4560a4c2ea0 | pubmed | probe | n-HDP | 2 | 0 |
| 13aa67e1a9ab | pubmed | probe | HDP | 2 | 0 |
| ba3e8ff18586 | pubmed | probe | text smoothed 2 | 2 | 0 |
| ee8c9c0114a0 | pubmed | probe | Louvain | 2 | 1 |
| 0359ab4f2ab8 | pubmed | probe | random | 2 | 1 |
| a99176803163 | pubmed | probe | n-HDP | 2 | 2 |
| 82060a750485 | pubmed | probe | text smoothed 1 | 2 | 2 |
| 25faf06caa9d | pubmed | probe | text smoothed 2 | 2 | 2 |
| 37c5221ce3bd | pubmed | probe | Louvain | 2 | 3 |
| f452f286e1a4 | pubmed | probe | text smoothed 2 with 16 atoms | 2 | 3 |
| d8d6bf211a94 | pubmed | probe | n-HDP | 2 | 4 |
| 2e4d95ca6dfd | pubmed | probe | text smoothed 1 | 2 | 4 |
| 154c3cd682dd | pubmed | probe | n-HDP from DP | 2 | 5 |
| a4feaf7fee25 | pubmed | probe | Louvain | 2 | 5 |
| 8054df40bc19 | pubmed | probe | text smoothed 2 with 16 atoms | 2 | 5 |
| ad9d4ae3d009 | pubmed | probe | 16 atoms | 2 | 6 |
| 127ba7c116a1 | pubmed | probe | text smoothed 1 | 2 | 6 |
| 5574620aa746 | pubmed | probe | n-HDP from DP | 2 | 7 |
| a0bdd968ffd6 | pubmed | probe | text smoothed 4 | 2 | 7 |
| 4e976dfdcf05 | pubmed | probe | text smoothed 2 with 16 atoms | 2 | 7 |
| d1db868cce98 | pubmed | probe | 16 atoms | 2 | 8 |
| 6f0752c33b9f | pubmed | probe | HDP | 2 | 9 |
| c99ae0fc67b2 | pubmed | probe | n-HDP from DP | 2 | 9 |
| bef77549362f | pubmed | probe | text smoothed 4 | 2 | 9 |
| c8671cad0b69 | photo | probe | random | 2 | 0 |
| c03f607dea7d | photo | probe | 16 atoms | 2 | 0 |
| 70da95eb50be | photo | probe | HDP | 2 | 1 |
| 85b51165e1cf | photo | probe | text smoothed 2 | 2 | 1 |
| 1df7867b737a | photo | probe | text smoothed 4 | 2 | 1 |
| 89c6eda21e61 | photo | probe | random | 2 | 2 |
| 60669fab0951 | photo | probe | n-HDP | 2 | 3 |
| dbb0cb791552 | photo | probe | HDP | 2 | 3 |
| a19a1c199b9d | photo | probe | text smoothed 2 | 2 | 3 |
| 634f4d568e33 | photo | probe | Louvain | 2 | 4 |
| fa594c80d481 | photo | probe | random | 2 | 4 |
| 7fb8e1b55ea9 | photo | probe | n-HDP | 2 | 5 |
| 5c5094cd26bd | photo | probe | text smoothed 1 | 2 | 5 |
| 4b75b5e6caab | photo | probe | text smoothed 2 | 2 | 5 |
| 942ff94c497c | photo | probe | Louvain | 2 | 6 |
| 711fa0ac9ca5 | photo | probe | text smoothed 2 with 16 atoms | 2 | 6 |
| cbcf89da695c | photo | probe | n-HDP | 2 | 7 |
| a90d4cf88d16 | photo | probe | text smoothed 1 | 2 | 7 |
| 362d81360b82 | photo | probe | n-HDP from DP | 2 | 8 |
| 4943f77b2fb6 | photo | probe | Louvain | 2 | 8 |
| e0b6a2312351 | photo | probe | text smoothed 2 with 16 atoms | 2 | 8 |
| f07ee2cd1ed7 | photo | probe | 16 atoms | 2 | 9 |
| d71cfa5327eb | photo | probe | text smoothed 1 | 2 | 9 |
