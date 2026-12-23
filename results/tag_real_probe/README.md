# tag_real_probe

Sweep `configs/tag_real_probe.toml`: 440 runs expected, 405 completed, 0 failed, 35 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 74cc7b0404bfee46976a9299d7e9f8ee44577f97, ae9b3a03cb12851fbb4bb3c6c22ca743aa467e55

## test (accuracy in %)

**test**

| tag | citeseer | cora | photo | pubmed |
|---|---|---|---|---|
| 16 atoms | 72.32 ± 0.24 (n=10) | 80.66 ± 0.57 (n=10) | 90.14 ± 1.19 (n=10) | 79.25 ± 0.44 (n=10) |
| HDP | 72.63 ± 0.35 (n=10) | 80.06 ± 0.70 (n=10) | 90.09 ± 1.06 (n=10) | 79.35 ± 0.30 (n=10) |
| Louvain | 72.24 ± 0.21 (n=10) | 79.98 ± 0.57 (n=10) | 89.73 ± 1.25 (n=10) | 79.15 ± 0.45 (n=10) |
| cosine | 72.80 (n=1) | 81.20 (n=1) | 90.32 (n=1) | 79.55 ± 1.91 (n=2) |
| n-HDP | 72.63 ± 0.30 (n=10) | 80.24 ± 0.77 (n=10) | 90.13 ± 1.20 (n=10) | 79.56 ± 0.33 (n=10) |
| n-HDP from DP | 72.33 ± 0.27 (n=10) | 79.85 ± 0.92 (n=10) | 89.98 ± 1.21 (n=10) | 79.50 ± 0.26 (n=10) |
| random | 72.52 ± 0.32 (n=10) | 80.56 ± 0.76 (n=10) | 90.05 ± 1.16 (n=10) | 79.57 ± 0.21 (n=10) |
| text smoothed 1 | 72.39 ± 0.24 (n=10) | 79.79 ± 0.60 (n=10) | 90.01 ± 1.08 (n=10) | 79.35 ± 0.23 (n=10) |
| text smoothed 2 | 72.34 ± 0.26 (n=10) | 80.34 ± 0.53 (n=10) | 90.01 ± 1.20 (n=10) | 78.92 ± 0.29 (n=10) |
| text smoothed 2 with 16 atoms | 72.08 ± 0.42 (n=10) | 79.99 ± 0.69 (n=10) | 89.82 ± 1.27 (n=10) | 78.91 ± 0.45 (n=10) |
| text smoothed 4 | 72.07 ± 0.18 (n=10) | 80.62 ± 0.61 (n=10) | 89.91 ± 1.24 (n=10) | 79.05 ± 0.16 (n=10) |

## probe.plain.test (accuracy in %: the same probe without a gate)

**probe.plain.test**

| tag | citeseer | cora | photo | pubmed |
|---|---|---|---|---|
| 16 atoms | 72.50 ± 0.00 (n=10) | 80.70 ± 0.00 (n=10) | 89.95 ± 1.26 (n=10) | 79.40 ± 0.00 (n=10) |
| HDP | 72.50 ± 0.00 (n=10) | 80.70 ± 0.00 (n=10) | 89.95 ± 1.26 (n=10) | 79.40 ± 0.00 (n=10) |
| Louvain | 72.50 ± 0.00 (n=10) | 80.70 ± 0.00 (n=10) | 89.95 ± 1.26 (n=10) | 79.40 ± 0.00 (n=10) |
| cosine | 72.50 (n=1) | 80.70 (n=1) | 89.67 (n=1) | 79.40 ± 0.00 (n=2) |
| n-HDP | 72.50 ± 0.00 (n=10) | 80.70 ± 0.00 (n=10) | 89.95 ± 1.26 (n=10) | 79.40 ± 0.00 (n=10) |
| n-HDP from DP | 72.50 ± 0.00 (n=10) | 80.70 ± 0.00 (n=10) | 89.95 ± 1.26 (n=10) | 79.40 ± 0.00 (n=10) |
| random | 72.50 ± 0.00 (n=10) | 80.70 ± 0.00 (n=10) | 89.95 ± 1.26 (n=10) | 79.40 ± 0.00 (n=10) |
| text smoothed 1 | 72.50 ± 0.00 (n=10) | 80.70 ± 0.00 (n=10) | 89.95 ± 1.26 (n=10) | 79.40 ± 0.00 (n=10) |
| text smoothed 2 | 72.50 ± 0.00 (n=10) | 80.70 ± 0.00 (n=10) | 89.95 ± 1.26 (n=10) | 79.40 ± 0.00 (n=10) |
| text smoothed 2 with 16 atoms | 72.50 ± 0.00 (n=10) | 80.70 ± 0.00 (n=10) | 89.95 ± 1.26 (n=10) | 79.40 ± 0.00 (n=10) |
| text smoothed 4 | 72.50 ± 0.00 (n=10) | 80.70 ± 0.00 (n=10) | 89.95 ± 1.26 (n=10) | 79.40 ± 0.00 (n=10) |

## by_class.gate_auc (chance that an edge inside a class has a larger gate than an edge between classes)

**by_class.gate_auc**

| tag | citeseer | cora | photo | pubmed |
|---|---|---|---|---|
| 16 atoms | 0.59 ± 0.01 (n=10) | 0.58 ± 0.00 (n=10) | 0.64 ± 0.01 (n=10) | 0.55 ± 0.01 (n=10) |
| HDP | 0.60 ± 0.01 (n=10) | 0.59 ± 0.01 (n=10) | 0.63 ± 0.00 (n=10) | 0.55 ± 0.00 (n=10) |
| Louvain | 0.50 ± 0.00 (n=10) | 0.59 ± 0.01 (n=10) | 0.70 ± 0.00 (n=10) | 0.52 ± 0.00 (n=10) |
| cosine | 0.58 (n=1) | 0.60 (n=1) | 0.59 (n=1) | 0.55 ± 0.02 (n=2) |
| n-HDP | 0.56 ± 0.01 (n=10) | 0.60 ± 0.01 (n=10) | 0.66 ± 0.01 (n=10) | 0.54 ± 0.00 (n=10) |
| n-HDP from DP | 0.58 ± 0.01 (n=10) | 0.59 ± 0.01 (n=10) | 0.66 ± 0.01 (n=10) | 0.54 ± 0.00 (n=10) |
| random | 0.50 ± 0.00 (n=10) | 0.50 ± 0.00 (n=10) | 0.50 ± 0.00 (n=10) | 0.50 ± 0.00 (n=10) |
| text smoothed 1 | 0.50 ± 0.01 (n=10) | 0.63 ± 0.01 (n=10) | 0.74 ± 0.01 (n=10) | 0.49 ± 0.01 (n=10) |
| text smoothed 2 | 0.51 ± 0.02 (n=10) | 0.65 ± 0.01 (n=10) | 0.77 ± 0.01 (n=10) | 0.53 ± 0.01 (n=10) |
| text smoothed 2 with 16 atoms | 0.57 ± 0.01 (n=10) | 0.66 ± 0.02 (n=10) | 0.71 ± 0.02 (n=10) | 0.52 ± 0.01 (n=10) |
| text smoothed 4 | 0.49 ± 0.01 (n=10) | 0.68 ± 0.02 (n=10) | 0.75 ± 0.01 (n=10) | 0.52 ± 0.01 (n=10) |

## by_class.homophily_gated (share of the gated edge weight that stays inside a class)

**by_class.homophily_gated**

| tag | citeseer | cora | photo | pubmed |
|---|---|---|---|---|
| 16 atoms | 0.78 ± 0.00 (n=10) | 0.85 ± 0.00 (n=10) | 0.89 ± 0.00 (n=10) | 0.82 ± 0.00 (n=10) |
| HDP | 0.80 ± 0.00 (n=10) | 0.88 ± 0.00 (n=10) | 0.89 ± 0.00 (n=10) | 0.83 ± 0.00 (n=10) |
| Louvain | 0.74 ± 0.00 (n=10) | 0.84 ± 0.00 (n=10) | 0.89 ± 0.00 (n=10) | 0.81 ± 0.00 (n=10) |
| cosine | 0.78 (n=1) | 0.86 (n=1) | 0.85 (n=1) | 0.82 ± 0.01 (n=2) |
| n-HDP | 0.78 ± 0.01 (n=10) | 0.87 ± 0.01 (n=10) | 0.89 ± 0.00 (n=10) | 0.82 ± 0.00 (n=10) |
| n-HDP from DP | 0.79 ± 0.00 (n=10) | 0.87 ± 0.01 (n=10) | 0.89 ± 0.00 (n=10) | 0.83 ± 0.00 (n=10) |
| random | 0.73 ± 0.02 (n=10) | 0.82 ± 0.02 (n=10) | 0.83 ± 0.01 (n=10) | 0.80 ± 0.01 (n=10) |
| text smoothed 1 | 0.74 ± 0.00 (n=10) | 0.86 ± 0.01 (n=10) | 0.93 ± 0.00 (n=10) | 0.80 ± 0.01 (n=10) |
| text smoothed 2 | 0.74 ± 0.00 (n=10) | 0.86 ± 0.00 (n=10) | 0.92 ± 0.00 (n=10) | 0.81 ± 0.01 (n=10) |
| text smoothed 2 with 16 atoms | 0.75 ± 0.00 (n=10) | 0.84 ± 0.00 (n=10) | 0.89 ± 0.00 (n=10) | 0.81 ± 0.01 (n=10) |
| text smoothed 4 | 0.73 ± 0.00 (n=10) | 0.86 ± 0.01 (n=10) | 0.92 ± 0.00 (n=10) | 0.81 ± 0.00 (n=10) |

## by_class.gate_same_class (mean gate of the edges inside a class)

**by_class.gate_same_class**

| tag | citeseer | cora | photo | pubmed |
|---|---|---|---|---|
| 16 atoms | 0.58 ± 0.02 (n=10) | 0.40 ± 0.02 (n=10) | 0.31 ± 0.01 (n=10) | 0.52 ± 0.01 (n=10) |
| HDP | 0.29 ± 0.01 (n=10) | 0.23 ± 0.00 (n=10) | 0.24 ± 0.00 (n=10) | 0.27 ± 0.00 (n=10) |
| Louvain | 0.94 ± 0.00 (n=10) | 0.92 ± 0.00 (n=10) | 0.95 ± 0.00 (n=10) | 0.86 ± 0.01 (n=10) |
| cosine | 0.30 (n=1) | 0.27 (n=1) | 0.35 (n=1) | 0.43 ± 0.00 (n=2) |
| n-HDP | 0.38 ± 0.01 (n=10) | 0.31 ± 0.01 (n=10) | 0.25 ± 0.00 (n=10) | 0.31 ± 0.01 (n=10) |
| n-HDP from DP | 0.46 ± 0.02 (n=10) | 0.25 ± 0.01 (n=10) | 0.23 ± 0.00 (n=10) | 0.30 ± 0.01 (n=10) |
| random | 0.02 ± 0.00 (n=10) | 0.06 ± 0.00 (n=10) | 0.11 ± 0.00 (n=10) | 0.06 ± 0.00 (n=10) |
| text smoothed 1 | 0.71 ± 0.01 (n=10) | 0.59 ± 0.01 (n=10) | 0.46 ± 0.01 (n=10) | 0.30 ± 0.01 (n=10) |
| text smoothed 2 | 0.81 ± 0.02 (n=10) | 0.70 ± 0.01 (n=10) | 0.66 ± 0.01 (n=10) | 0.49 ± 0.01 (n=10) |
| text smoothed 2 with 16 atoms | 0.91 ± 0.01 (n=10) | 0.79 ± 0.03 (n=10) | 0.76 ± 0.02 (n=10) | 0.62 ± 0.01 (n=10) |
| text smoothed 4 | 0.80 ± 0.02 (n=10) | 0.77 ± 0.03 (n=10) | 0.63 ± 0.02 (n=10) | 0.47 ± 0.01 (n=10) |

## by_class.gate_cross_class (mean gate of the edges between classes)

**by_class.gate_cross_class**

| tag | citeseer | cora | photo | pubmed |
|---|---|---|---|---|
| 16 atoms | 0.45 ± 0.01 (n=10) | 0.29 ± 0.02 (n=10) | 0.19 ± 0.00 (n=10) | 0.45 ± 0.02 (n=10) |
| HDP | 0.20 ± 0.01 (n=10) | 0.14 ± 0.01 (n=10) | 0.14 ± 0.00 (n=10) | 0.22 ± 0.00 (n=10) |
| Louvain | 0.93 ± 0.00 (n=10) | 0.73 ± 0.01 (n=10) | 0.56 ± 0.01 (n=10) | 0.81 ± 0.01 (n=10) |
| cosine | 0.24 (n=1) | 0.19 (n=1) | 0.30 (n=1) | 0.38 ± 0.02 (n=2) |
| n-HDP | 0.30 ± 0.01 (n=10) | 0.19 ± 0.01 (n=10) | 0.15 ± 0.01 (n=10) | 0.27 ± 0.00 (n=10) |
| n-HDP from DP | 0.33 ± 0.01 (n=10) | 0.16 ± 0.01 (n=10) | 0.13 ± 0.00 (n=10) | 0.26 ± 0.01 (n=10) |
| random | 0.02 ± 0.00 (n=10) | 0.05 ± 0.01 (n=10) | 0.10 ± 0.00 (n=10) | 0.06 ± 0.00 (n=10) |
| text smoothed 1 | 0.71 ± 0.01 (n=10) | 0.40 ± 0.02 (n=10) | 0.17 ± 0.01 (n=10) | 0.31 ± 0.01 (n=10) |
| text smoothed 2 | 0.79 ± 0.01 (n=10) | 0.51 ± 0.01 (n=10) | 0.26 ± 0.01 (n=10) | 0.45 ± 0.01 (n=10) |
| text smoothed 2 with 16 atoms | 0.84 ± 0.01 (n=10) | 0.62 ± 0.02 (n=10) | 0.43 ± 0.02 (n=10) | 0.60 ± 0.02 (n=10) |
| text smoothed 4 | 0.81 ± 0.01 (n=10) | 0.55 ± 0.03 (n=10) | 0.28 ± 0.01 (n=10) | 0.45 ± 0.01 (n=10) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| acfda58616e4 | cora | probe | cosine | 2 | 0 |
| c70ea38b809f | cora | probe | cosine | 2 | 1 |
| e9f92f3c98bf | cora | probe | cosine | 2 | 2 |
| 3ebcebd105d2 | cora | probe | cosine | 2 | 3 |
| cd11771ce0ee | cora | probe | cosine | 2 | 4 |
| 704649e2e547 | cora | probe | cosine | 2 | 5 |
| 98a6123c96d5 | cora | probe | cosine | 2 | 6 |
| 0f59feb66970 | cora | probe | cosine | 2 | 7 |
| 99b1160561ae | cora | probe | cosine | 2 | 8 |
| 588e4e82a3f8 | citeseer | probe | cosine | 2 | 0 |
| c279a9bbdb0d | citeseer | probe | cosine | 2 | 1 |
| b71ee6ad1410 | citeseer | probe | cosine | 2 | 3 |
| a722c9db94f5 | citeseer | probe | cosine | 2 | 4 |
| 9ef359d611cb | citeseer | probe | cosine | 2 | 5 |
| 7658d115ea4e | citeseer | probe | cosine | 2 | 6 |
| 57e54a0fe84e | citeseer | probe | cosine | 2 | 7 |
| c8edf1f08153 | citeseer | probe | cosine | 2 | 8 |
| 40852c2f9f2f | citeseer | probe | cosine | 2 | 9 |
| ae9fc4b4bef4 | pubmed | probe | cosine | 2 | 0 |
| 5602ec01f014 | pubmed | probe | cosine | 2 | 1 |
| 14f274d2074a | pubmed | probe | cosine | 2 | 2 |
| d6e8e3458b1b | pubmed | probe | cosine | 2 | 4 |
| 3bcf1f1e302c | pubmed | probe | cosine | 2 | 5 |
| 7f08262ba49a | pubmed | probe | cosine | 2 | 7 |
| 913df9d293b2 | pubmed | probe | cosine | 2 | 8 |
| 9ccad3526adb | pubmed | probe | cosine | 2 | 9 |
| 98097a65df3a | photo | probe | cosine | 2 | 0 |
| bdd44bf4288d | photo | probe | cosine | 2 | 1 |
| 01d201df679f | photo | probe | cosine | 2 | 2 |
| f514cb130724 | photo | probe | cosine | 2 | 3 |
| 5d9b54f505d0 | photo | probe | cosine | 2 | 4 |
| c2307d8ac36a | photo | probe | cosine | 2 | 5 |
| 656c069fa82d | photo | probe | cosine | 2 | 6 |
| b1f0615901a8 | photo | probe | cosine | 2 | 8 |
| 27d5e4d30da8 | photo | probe | cosine | 2 | 9 |
