# tag_real_probe

Sweep `configs/tag_real_probe.toml`: 400 runs expected, 369 completed, 0 failed, 31 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 74cc7b0404bfee46976a9299d7e9f8ee44577f97

## test (accuracy in %)

**test**

| tag | citeseer | cora | photo | pubmed |
|---|---|---|---|---|
| 16 atoms | 72.33 ± 0.27 (n=9) | 80.63 ± 0.64 (n=9) | 89.87 ± 1.17 (n=9) | 79.29 ± 0.49 (n=9) |
| HDP | 72.74 ± 0.27 (n=9) | 79.99 ± 0.77 (n=9) | 90.09 ± 1.06 (n=10) | 79.40 ± 0.32 (n=9) |
| Louvain | 72.24 ± 0.21 (n=10) | 79.93 ± 0.64 (n=9) | 89.59 ± 1.38 (n=9) | 79.22 ± 0.48 (n=9) |
| n-HDP | 72.63 ± 0.30 (n=10) | 80.31 ± 0.86 (n=9) | 90.30 ± 1.30 (n=9) | 79.60 ± 0.36 (n=9) |
| n-HDP from DP | 72.32 ± 0.31 (n=9) | 79.85 ± 0.92 (n=10) | 90.10 ± 1.35 (n=9) | 79.54 ± 0.27 (n=9) |
| random | 72.44 ± 0.31 (n=9) | 80.48 ± 0.84 (n=9) | 90.41 ± 0.92 (n=9) | 79.57 ± 0.21 (n=10) |
| text smoothed 1 | 72.39 ± 0.24 (n=10) | 79.76 ± 0.68 (n=9) | 90.04 ± 1.23 (n=9) | 79.38 ± 0.25 (n=9) |
| text smoothed 2 | 72.36 ± 0.29 (n=9) | 80.34 ± 0.61 (n=9) | 89.92 ± 1.35 (n=9) | 78.92 ± 0.29 (n=10) |
| text smoothed 2 with 16 atoms | 72.03 ± 0.46 (n=9) | 79.99 ± 0.69 (n=10) | 89.54 ± 1.27 (n=9) | 78.88 ± 0.50 (n=9) |
| text smoothed 4 | 72.06 ± 0.20 (n=9) | 80.57 ± 0.68 (n=9) | 89.91 ± 1.24 (n=10) | 79.08 ± 0.17 (n=9) |

## probe.plain.test (accuracy in %: the same probe without a gate)

**probe.plain.test**

| tag | citeseer | cora | photo | pubmed |
|---|---|---|---|---|
| 16 atoms | 72.50 ± 0.00 (n=9) | 80.70 ± 0.00 (n=9) | 89.73 ± 1.32 (n=9) | 79.40 ± 0.00 (n=9) |
| HDP | 72.50 ± 0.00 (n=9) | 80.70 ± 0.00 (n=9) | 89.95 ± 1.26 (n=10) | 79.40 ± 0.00 (n=9) |
| Louvain | 72.50 ± 0.00 (n=10) | 80.70 ± 0.00 (n=9) | 89.83 ± 1.40 (n=9) | 79.40 ± 0.00 (n=9) |
| n-HDP | 72.50 ± 0.00 (n=10) | 80.70 ± 0.00 (n=9) | 90.05 ± 1.41 (n=9) | 79.40 ± 0.00 (n=9) |
| n-HDP from DP | 72.50 ± 0.00 (n=9) | 80.70 ± 0.00 (n=10) | 90.10 ± 1.37 (n=9) | 79.40 ± 0.00 (n=9) |
| random | 72.50 ± 0.00 (n=9) | 80.70 ± 0.00 (n=9) | 90.35 ± 0.99 (n=9) | 79.40 ± 0.00 (n=10) |
| text smoothed 1 | 72.50 ± 0.00 (n=10) | 80.70 ± 0.00 (n=9) | 90.00 ± 1.42 (n=9) | 79.40 ± 0.00 (n=9) |
| text smoothed 2 | 72.50 ± 0.00 (n=9) | 80.70 ± 0.00 (n=9) | 89.81 ± 1.39 (n=9) | 79.40 ± 0.00 (n=10) |
| text smoothed 2 with 16 atoms | 72.50 ± 0.00 (n=9) | 80.70 ± 0.00 (n=10) | 89.70 ± 1.28 (n=9) | 79.40 ± 0.00 (n=9) |
| text smoothed 4 | 72.50 ± 0.00 (n=9) | 80.70 ± 0.00 (n=9) | 89.95 ± 1.26 (n=10) | 79.40 ± 0.00 (n=9) |

## by_class.gate_auc (chance that an edge inside a class has a larger gate than an edge between classes)

**by_class.gate_auc**

| tag | citeseer | cora | photo | pubmed |
|---|---|---|---|---|
| 16 atoms | 0.59 ± 0.01 (n=9) | 0.58 ± 0.00 (n=9) | 0.64 ± 0.01 (n=9) | 0.55 ± 0.01 (n=9) |
| HDP | 0.60 ± 0.01 (n=9) | 0.59 ± 0.01 (n=9) | 0.63 ± 0.00 (n=10) | 0.55 ± 0.00 (n=9) |
| Louvain | 0.50 ± 0.00 (n=10) | 0.59 ± 0.01 (n=9) | 0.70 ± 0.00 (n=9) | 0.52 ± 0.00 (n=9) |
| n-HDP | 0.56 ± 0.01 (n=10) | 0.60 ± 0.01 (n=9) | 0.65 ± 0.01 (n=9) | 0.54 ± 0.00 (n=9) |
| n-HDP from DP | 0.58 ± 0.01 (n=9) | 0.59 ± 0.01 (n=10) | 0.66 ± 0.01 (n=9) | 0.54 ± 0.00 (n=9) |
| random | 0.50 ± 0.00 (n=9) | 0.50 ± 0.00 (n=9) | 0.50 ± 0.00 (n=9) | 0.50 ± 0.00 (n=10) |
| text smoothed 1 | 0.50 ± 0.01 (n=10) | 0.63 ± 0.01 (n=9) | 0.74 ± 0.01 (n=9) | 0.49 ± 0.01 (n=9) |
| text smoothed 2 | 0.51 ± 0.02 (n=9) | 0.65 ± 0.01 (n=9) | 0.77 ± 0.01 (n=9) | 0.53 ± 0.01 (n=10) |
| text smoothed 2 with 16 atoms | 0.56 ± 0.01 (n=9) | 0.66 ± 0.02 (n=10) | 0.71 ± 0.03 (n=9) | 0.52 ± 0.01 (n=9) |
| text smoothed 4 | 0.50 ± 0.02 (n=9) | 0.68 ± 0.02 (n=9) | 0.75 ± 0.01 (n=10) | 0.52 ± 0.01 (n=9) |

## by_class.homophily_gated (share of the gated edge weight that stays inside a class)

**by_class.homophily_gated**

| tag | citeseer | cora | photo | pubmed |
|---|---|---|---|---|
| 16 atoms | 0.78 ± 0.00 (n=9) | 0.85 ± 0.00 (n=9) | 0.89 ± 0.01 (n=9) | 0.82 ± 0.00 (n=9) |
| HDP | 0.80 ± 0.00 (n=9) | 0.88 ± 0.01 (n=9) | 0.89 ± 0.00 (n=10) | 0.83 ± 0.00 (n=9) |
| Louvain | 0.74 ± 0.00 (n=10) | 0.84 ± 0.00 (n=9) | 0.89 ± 0.00 (n=9) | 0.81 ± 0.00 (n=9) |
| n-HDP | 0.78 ± 0.01 (n=10) | 0.87 ± 0.01 (n=9) | 0.89 ± 0.00 (n=9) | 0.82 ± 0.00 (n=9) |
| n-HDP from DP | 0.79 ± 0.01 (n=9) | 0.87 ± 0.01 (n=10) | 0.89 ± 0.00 (n=9) | 0.83 ± 0.00 (n=9) |
| random | 0.73 ± 0.02 (n=9) | 0.82 ± 0.02 (n=9) | 0.83 ± 0.01 (n=9) | 0.80 ± 0.01 (n=10) |
| text smoothed 1 | 0.74 ± 0.00 (n=10) | 0.86 ± 0.01 (n=9) | 0.93 ± 0.00 (n=9) | 0.80 ± 0.01 (n=9) |
| text smoothed 2 | 0.74 ± 0.01 (n=9) | 0.86 ± 0.00 (n=9) | 0.92 ± 0.00 (n=9) | 0.81 ± 0.01 (n=10) |
| text smoothed 2 with 16 atoms | 0.75 ± 0.00 (n=9) | 0.84 ± 0.00 (n=10) | 0.89 ± 0.01 (n=9) | 0.81 ± 0.00 (n=9) |
| text smoothed 4 | 0.73 ± 0.01 (n=9) | 0.86 ± 0.01 (n=9) | 0.92 ± 0.00 (n=10) | 0.81 ± 0.00 (n=9) |

## by_class.gate_same_class (mean gate of the edges inside a class)

**by_class.gate_same_class**

| tag | citeseer | cora | photo | pubmed |
|---|---|---|---|---|
| 16 atoms | 0.58 ± 0.02 (n=9) | 0.41 ± 0.02 (n=9) | 0.31 ± 0.01 (n=9) | 0.52 ± 0.02 (n=9) |
| HDP | 0.29 ± 0.01 (n=9) | 0.23 ± 0.00 (n=9) | 0.24 ± 0.00 (n=10) | 0.27 ± 0.00 (n=9) |
| Louvain | 0.94 ± 0.00 (n=10) | 0.91 ± 0.00 (n=9) | 0.95 ± 0.00 (n=9) | 0.86 ± 0.01 (n=9) |
| n-HDP | 0.38 ± 0.01 (n=10) | 0.31 ± 0.01 (n=9) | 0.25 ± 0.00 (n=9) | 0.31 ± 0.01 (n=9) |
| n-HDP from DP | 0.45 ± 0.01 (n=9) | 0.25 ± 0.01 (n=10) | 0.23 ± 0.00 (n=9) | 0.30 ± 0.01 (n=9) |
| random | 0.02 ± 0.00 (n=9) | 0.06 ± 0.01 (n=9) | 0.10 ± 0.00 (n=9) | 0.06 ± 0.00 (n=10) |
| text smoothed 1 | 0.71 ± 0.01 (n=10) | 0.59 ± 0.01 (n=9) | 0.46 ± 0.02 (n=9) | 0.30 ± 0.01 (n=9) |
| text smoothed 2 | 0.80 ± 0.02 (n=9) | 0.71 ± 0.01 (n=9) | 0.66 ± 0.01 (n=9) | 0.49 ± 0.01 (n=10) |
| text smoothed 2 with 16 atoms | 0.91 ± 0.01 (n=9) | 0.79 ± 0.03 (n=10) | 0.76 ± 0.02 (n=9) | 0.62 ± 0.01 (n=9) |
| text smoothed 4 | 0.80 ± 0.02 (n=9) | 0.77 ± 0.03 (n=9) | 0.63 ± 0.02 (n=10) | 0.47 ± 0.01 (n=9) |

## by_class.gate_cross_class (mean gate of the edges between classes)

**by_class.gate_cross_class**

| tag | citeseer | cora | photo | pubmed |
|---|---|---|---|---|
| 16 atoms | 0.45 ± 0.01 (n=9) | 0.30 ± 0.02 (n=9) | 0.19 ± 0.00 (n=9) | 0.45 ± 0.02 (n=9) |
| HDP | 0.20 ± 0.01 (n=9) | 0.14 ± 0.01 (n=9) | 0.14 ± 0.00 (n=10) | 0.22 ± 0.00 (n=9) |
| Louvain | 0.93 ± 0.00 (n=10) | 0.73 ± 0.01 (n=9) | 0.56 ± 0.01 (n=9) | 0.81 ± 0.01 (n=9) |
| n-HDP | 0.30 ± 0.01 (n=10) | 0.19 ± 0.01 (n=9) | 0.16 ± 0.01 (n=9) | 0.27 ± 0.01 (n=9) |
| n-HDP from DP | 0.33 ± 0.01 (n=9) | 0.16 ± 0.01 (n=10) | 0.13 ± 0.00 (n=9) | 0.26 ± 0.01 (n=9) |
| random | 0.02 ± 0.00 (n=9) | 0.05 ± 0.01 (n=9) | 0.10 ± 0.00 (n=9) | 0.06 ± 0.00 (n=10) |
| text smoothed 1 | 0.71 ± 0.01 (n=10) | 0.40 ± 0.02 (n=9) | 0.17 ± 0.01 (n=9) | 0.31 ± 0.01 (n=9) |
| text smoothed 2 | 0.79 ± 0.01 (n=9) | 0.51 ± 0.01 (n=9) | 0.26 ± 0.01 (n=9) | 0.45 ± 0.01 (n=10) |
| text smoothed 2 with 16 atoms | 0.84 ± 0.01 (n=9) | 0.62 ± 0.02 (n=10) | 0.43 ± 0.02 (n=9) | 0.59 ± 0.02 (n=9) |
| text smoothed 4 | 0.81 ± 0.01 (n=9) | 0.55 ± 0.03 (n=9) | 0.28 ± 0.01 (n=10) | 0.45 ± 0.01 (n=9) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 7b4d8cb10269 | cora | probe | 16 atoms | 2 | 0 |
| 980086310d36 | cora | probe | text smoothed 4 | 2 | 1 |
| bda1da06b1f4 | cora | probe | HDP | 2 | 3 |
| 0c3ff82084f7 | cora | probe | random | 2 | 4 |
| 7e53543d6086 | cora | probe | text smoothed 2 | 2 | 5 |
| 81ca8ef04ad8 | cora | probe | n-HDP | 2 | 7 |
| e764c8d3279f | cora | probe | Louvain | 2 | 8 |
| 4d4a0b0ef5bf | cora | probe | text smoothed 1 | 2 | 9 |
| 6819717250d4 | citeseer | probe | text smoothed 2 with 16 atoms | 2 | 0 |
| 5af39c196505 | citeseer | probe | n-HDP from DP | 2 | 2 |
| 9df428675590 | citeseer | probe | 16 atoms | 2 | 3 |
| a3751d6da025 | citeseer | probe | text smoothed 4 | 2 | 4 |
| 7b1bb2cfe77a | citeseer | probe | HDP | 2 | 6 |
| 897f79ae1a15 | citeseer | probe | random | 2 | 7 |
| 502ee4a2bfc8 | citeseer | probe | text smoothed 2 | 2 | 8 |
| f4560a4c2ea0 | pubmed | probe | n-HDP | 2 | 0 |
| ee8c9c0114a0 | pubmed | probe | Louvain | 2 | 1 |
| 82060a750485 | pubmed | probe | text smoothed 1 | 2 | 2 |
| f452f286e1a4 | pubmed | probe | text smoothed 2 with 16 atoms | 2 | 3 |
| 154c3cd682dd | pubmed | probe | n-HDP from DP | 2 | 5 |
| ad9d4ae3d009 | pubmed | probe | 16 atoms | 2 | 6 |
| a0bdd968ffd6 | pubmed | probe | text smoothed 4 | 2 | 7 |
| 6f0752c33b9f | pubmed | probe | HDP | 2 | 9 |
| c8671cad0b69 | photo | probe | random | 2 | 0 |
| 85b51165e1cf | photo | probe | text smoothed 2 | 2 | 1 |
| 60669fab0951 | photo | probe | n-HDP | 2 | 3 |
| 634f4d568e33 | photo | probe | Louvain | 2 | 4 |
| 5c5094cd26bd | photo | probe | text smoothed 1 | 2 | 5 |
| 711fa0ac9ca5 | photo | probe | text smoothed 2 with 16 atoms | 2 | 6 |
| 362d81360b82 | photo | probe | n-HDP from DP | 2 | 8 |
| f07ee2cd1ed7 | photo | probe | 16 atoms | 2 | 9 |
