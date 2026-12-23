# tag_development

Sweep `configs/tag_development.toml`: 24 runs expected, 24 completed, 0 failed, 0 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 1c2d38fbccc4e60d506deb228ea1c8143a0d3ea3, c7a4e0a78fc653ae705f0b8ec15ecd647fa6e1ae

## test (accuracy in %)

**test**

| tag | tag | tag+noise=0.4 |
|---|---|---|
| HDP | 86.80 ± 9.55 (n=2) | 78.16 ± 15.44 (n=2) |
| Louvain | 82.91 ± 15.12 (n=2) | 72.65 ± 19.42 (n=2) |
| cosine | 84.84 ± 6.22 (n=2) | 76.71 ± 15.13 (n=2) |
| n-HDP | 86.66 ± 5.26 (n=2) | 76.25 ± 14.97 (n=2) |
| n-HDP from DP | 87.14 ± 1.13 (n=2) | 77.11 ± 18.94 (n=2) |
| random | 82.65 ± 12.74 (n=2) | 71.22 ± 13.39 (n=2) |

## probe.plain.test (accuracy in %: the same probe without a gate)

**probe.plain.test**

| tag | tag | tag+noise=0.4 |
|---|---|---|
| HDP | 82.74 ± 14.48 (n=2) | 71.23 ± 11.96 (n=2) |
| Louvain | 82.74 ± 14.48 (n=2) | 71.23 ± 11.96 (n=2) |
| cosine | 82.74 ± 14.48 (n=2) | 71.23 ± 11.96 (n=2) |
| n-HDP | 82.74 ± 14.48 (n=2) | 71.23 ± 11.96 (n=2) |
| n-HDP from DP | 82.74 ± 14.48 (n=2) | 71.23 ± 11.96 (n=2) |
| random | 82.74 ± 14.48 (n=2) | 71.23 ± 11.96 (n=2) |

## planted.gate_auc (chance that an edge inside a class has a larger gate than an edge between classes)

**planted.gate_auc**

| tag | tag | tag+noise=0.4 |
|---|---|---|
| HDP | 0.83 ± 0.14 (n=2) | 0.78 ± 0.13 (n=2) |
| Louvain | 0.60 ± 0.06 (n=2) | 0.66 ± 0.02 (n=2) |
| cosine | 0.73 ± 0.03 (n=2) | 0.72 ± 0.02 (n=2) |
| n-HDP | 0.85 ± 0.08 (n=2) | 0.76 ± 0.03 (n=2) |
| n-HDP from DP | 0.85 ± 0.15 (n=2) | 0.79 ± 0.09 (n=2) |
| random | 0.50 ± 0.00 (n=2) | 0.50 ± 0.01 (n=2) |

## planted.homophily_gated (share of the gated edge weight that stays inside a class)

**planted.homophily_gated**

| tag | tag | tag+noise=0.4 |
|---|---|---|
| HDP | 0.94 ± 0.08 (n=2) | 0.88 ± 0.12 (n=2) |
| Louvain | 0.66 ± 0.20 (n=2) | 0.58 ± 0.14 (n=2) |
| cosine | 0.83 ± 0.12 (n=2) | 0.70 ± 0.11 (n=2) |
| n-HDP | 0.91 ± 0.10 (n=2) | 0.78 ± 0.19 (n=2) |
| n-HDP from DP | 0.90 ± 0.30 (n=2) | 0.75 ± 0.47 (n=2) |
| random | 0.61 ± 0.14 (n=2) | 0.44 ± 0.02 (n=2) |

## planted.gate_same_class (mean gate of the edges inside a class)

**planted.gate_same_class**

| tag | tag | tag+noise=0.4 |
|---|---|---|
| HDP | 0.36 ± 0.06 (n=2) | 0.29 ± 0.15 (n=2) |
| Louvain | 0.97 ± 0.02 (n=2) | 0.76 ± 0.04 (n=2) |
| cosine | 0.19 ± 0.02 (n=2) | 0.19 ± 0.01 (n=2) |
| n-HDP | 0.46 ± 0.08 (n=2) | 0.39 ± 0.06 (n=2) |
| n-HDP from DP | 0.47 ± 0.35 (n=2) | 0.42 ± 0.30 (n=2) |
| random | 0.05 ± 0.00 (n=2) | 0.05 ± 0.03 (n=2) |

## planted.gate_cross_class (mean gate of the edges between classes)

**planted.gate_cross_class**

| tag | tag | tag+noise=0.4 |
|---|---|---|
| HDP | 0.04 ± 0.02 (n=2) | 0.03 ± 0.01 (n=2) |
| Louvain | 0.78 ± 0.11 (n=2) | 0.44 ± 0.09 (n=2) |
| cosine | 0.06 ± 0.00 (n=2) | 0.06 ± 0.00 (n=2) |
| n-HDP | 0.07 ± 0.02 (n=2) | 0.08 ± 0.05 (n=2) |
| n-HDP from DP | 0.09 ± 0.28 (n=2) | 0.11 ± 0.31 (n=2) |
| random | 0.05 ± 0.00 (n=2) | 0.05 ± 0.05 (n=2) |

