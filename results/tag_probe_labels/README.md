# tag_probe_labels

Sweep `configs/tag_probe_labels.toml`: 200 runs expected, 200 completed, 0 failed, 0 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: c7a4e0a78fc653ae705f0b8ec15ecd647fa6e1ae

## test (accuracy in %)

**test**

| tag | 1 | 5 | 100 | 500 |
|---|---|---|---|---|
| HDP | 51.88 ± 4.79 (n=10) | 81.99 ± 2.36 (n=10) | 87.39 ± 0.73 (n=10) | 87.88 ± 0.80 (n=10) |
| Louvain | 42.93 ± 4.17 (n=10) | 76.06 ± 2.74 (n=10) | 83.83 ± 1.22 (n=10) | 84.09 ± 1.16 (n=10) |
| n-HDP | 54.04 ± 6.19 (n=10) | 82.86 ± 1.77 (n=10) | 87.46 ± 0.92 (n=10) | 87.76 ± 0.88 (n=10) |
| n-HDP from DP | 56.74 ± 7.42 (n=10) | 82.08 ± 2.04 (n=10) | 87.36 ± 0.89 (n=10) | 87.70 ± 0.75 (n=10) |
| random | 41.23 ± 3.76 (n=10) | 74.20 ± 3.04 (n=10) | 84.63 ± 0.97 (n=10) | 85.29 ± 0.89 (n=10) |

## probe.plain.test (accuracy in %: the same probe without a gate)

**probe.plain.test**

| tag | 1 | 5 | 100 | 500 |
|---|---|---|---|---|
| HDP | 40.04 ± 3.27 (n=10) | 74.78 ± 3.06 (n=10) | 83.67 ± 1.17 (n=10) | 84.01 ± 1.18 (n=10) |
| Louvain | 40.04 ± 3.27 (n=10) | 74.78 ± 3.06 (n=10) | 83.67 ± 1.17 (n=10) | 84.01 ± 1.18 (n=10) |
| n-HDP | 40.04 ± 3.27 (n=10) | 74.78 ± 3.06 (n=10) | 83.67 ± 1.17 (n=10) | 84.01 ± 1.18 (n=10) |
| n-HDP from DP | 40.04 ± 3.27 (n=10) | 74.78 ± 3.06 (n=10) | 83.67 ± 1.17 (n=10) | 84.01 ± 1.18 (n=10) |
| random | 40.04 ± 3.27 (n=10) | 74.78 ± 3.06 (n=10) | 83.67 ± 1.17 (n=10) | 84.01 ± 1.18 (n=10) |

