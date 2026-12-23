# tag_development

Sweep `configs/tag_development.toml`: 20 runs expected, 10 completed, 0 failed, 10 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: c7a4e0a78fc653ae705f0b8ec15ecd647fa6e1ae

## test (accuracy in %)

**test**

| tag | tag | tag+noise=0.4 |
|---|---|---|
| HDP | 86.05 (n=1) | 76.94 (n=1) |
| Louvain | 81.72 (n=1) | 71.12 (n=1) |
| n-HDP | 87.08 (n=1) | 77.42 (n=1) |
| n-HDP from DP | 87.22 (n=1) | 78.60 (n=1) |
| random | 83.65 (n=1) | 72.28 (n=1) |

## probe.plain.test (accuracy in %: the same probe without a gate)

**probe.plain.test**

| tag | tag | tag+noise=0.4 |
|---|---|---|
| HDP | 81.60 (n=1) | 70.29 (n=1) |
| Louvain | 81.60 (n=1) | 70.29 (n=1) |
| n-HDP | 83.88 (n=1) | 72.17 (n=1) |
| n-HDP from DP | 83.88 (n=1) | 72.17 (n=1) |
| random | 83.88 (n=1) | 72.17 (n=1) |

## planted.gate_auc (chance that an edge inside a class has a larger gate than an edge between classes)

**planted.gate_auc**

| tag | tag | tag+noise=0.4 |
|---|---|---|
| HDP | 0.82 (n=1) | 0.77 (n=1) |
| Louvain | 0.59 (n=1) | 0.66 (n=1) |
| n-HDP | 0.85 (n=1) | 0.76 (n=1) |
| n-HDP from DP | 0.86 (n=1) | 0.80 (n=1) |
| random | 0.50 (n=1) | 0.50 (n=1) |

## planted.homophily_gated (share of the gated edge weight that stays inside a class)

**planted.homophily_gated**

| tag | tag | tag+noise=0.4 |
|---|---|---|
| HDP | 0.93 (n=1) | 0.87 (n=1) |
| Louvain | 0.65 (n=1) | 0.57 (n=1) |
| n-HDP | 0.92 (n=1) | 0.80 (n=1) |
| n-HDP from DP | 0.92 (n=1) | 0.79 (n=1) |
| random | 0.62 (n=1) | 0.44 (n=1) |

## planted.gate_same_class (mean gate of the edges inside a class)

**planted.gate_same_class**

| tag | tag | tag+noise=0.4 |
|---|---|---|
| HDP | 0.36 (n=1) | 0.28 (n=1) |
| Louvain | 0.97 (n=1) | 0.76 (n=1) |
| n-HDP | 0.46 (n=1) | 0.39 (n=1) |
| n-HDP from DP | 0.44 (n=1) | 0.40 (n=1) |
| random | 0.05 (n=1) | 0.05 (n=1) |

## planted.gate_cross_class (mean gate of the edges between classes)

**planted.gate_cross_class**

| tag | tag | tag+noise=0.4 |
|---|---|---|
| HDP | 0.04 (n=1) | 0.03 (n=1) |
| Louvain | 0.79 (n=1) | 0.44 (n=1) |
| n-HDP | 0.07 (n=1) | 0.08 (n=1) |
| n-HDP from DP | 0.06 (n=1) | 0.09 (n=1) |
| random | 0.05 (n=1) | 0.05 (n=1) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 9a02672c15fe | tag | probe | HDP | 2 | 900 |
| 1b5fdfd4dfb2 | tag | probe | Louvain | 2 | 900 |
| e4386c5debb3 | tag | probe | n-HDP | 2 | 901 |
| d13e0238f059 | tag | probe | n-HDP from DP | 2 | 901 |
| 73dea07a4cdb | tag | probe | random | 2 | 901 |
| d3f374f7ac50 | tag+noise=0.4 | probe | HDP | 2 | 900 |
| 8f8ac9e67b0f | tag+noise=0.4 | probe | Louvain | 2 | 900 |
| e02502dcb5c8 | tag+noise=0.4 | probe | n-HDP | 2 | 901 |
| dcbe6b6a7b31 | tag+noise=0.4 | probe | n-HDP from DP | 2 | 901 |
| a95812afc386 | tag+noise=0.4 | probe | random | 2 | 901 |
