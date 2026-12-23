# tag_probe_labels

Sweep `configs/tag_probe_labels.toml`: 200 runs expected, 185 completed, 0 failed, 15 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: c7a4e0a78fc653ae705f0b8ec15ecd647fa6e1ae

## test (accuracy in %)

**test**

| tag | 1 | 5 | 100 | 500 |
|---|---|---|---|---|
| HDP | 52.19 ± 5.39 (n=9) | 81.64 ± 2.53 (n=9) | 87.39 ± 0.73 (n=10) | 87.80 ± 0.89 (n=9) |
| Louvain | 42.86 ± 4.75 (n=9) | 75.74 ± 3.02 (n=9) | 83.75 ± 1.37 (n=9) | 84.09 ± 1.16 (n=10) |
| n-HDP | 54.04 ± 6.19 (n=10) | 82.47 ± 1.75 (n=9) | 87.67 ± 0.89 (n=9) | 87.87 ± 0.96 (n=9) |
| n-HDP from DP | 56.19 ± 8.34 (n=9) | 82.08 ± 2.04 (n=10) | 87.17 ± 0.89 (n=9) | 87.87 ± 0.74 (n=9) |
| random | 42.18 ± 3.51 (n=9) | 74.05 ± 3.44 (n=9) | 84.63 ± 0.97 (n=10) | 85.08 ± 0.86 (n=9) |

## probe.plain.test (accuracy in %: the same probe without a gate)

**probe.plain.test**

| tag | 1 | 5 | 100 | 500 |
|---|---|---|---|---|
| HDP | 39.38 ± 3.31 (n=9) | 74.34 ± 3.30 (n=9) | 83.67 ± 1.17 (n=10) | 84.08 ± 1.33 (n=9) |
| Louvain | 40.07 ± 3.72 (n=9) | 74.43 ± 3.37 (n=9) | 83.60 ± 1.32 (n=9) | 84.01 ± 1.18 (n=10) |
| n-HDP | 40.04 ± 3.27 (n=10) | 74.02 ± 2.87 (n=9) | 83.99 ± 1.04 (n=9) | 84.12 ± 1.31 (n=9) |
| n-HDP from DP | 40.35 ± 3.64 (n=9) | 74.78 ± 3.06 (n=10) | 83.34 ± 1.03 (n=9) | 84.31 ± 1.10 (n=9) |
| random | 40.84 ± 3.10 (n=9) | 74.71 ± 3.49 (n=9) | 83.67 ± 1.17 (n=10) | 83.69 ± 1.07 (n=9) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 56b260caa764 | tag | probe | Louvain | 2 | 1 |
| 4fef4aa7d737 | tag | probe | HDP | 2 | 4 |
| f5292caac6a5 | tag | probe | random | 2 | 6 |
| 8d662b074aec | tag | probe | n-HDP from DP | 2 | 9 |
| 560f8a6bf480 | tag | probe | n-HDP | 2 | 2 |
| 02f78166ff49 | tag | probe | Louvain | 2 | 4 |
| faff921ef1e2 | tag | probe | HDP | 2 | 7 |
| f603e8900ce3 | tag | probe | random | 2 | 9 |
| 6b5dae437fa8 | tag | probe | n-HDP from DP | 2 | 2 |
| 89023990ae63 | tag | probe | n-HDP | 2 | 5 |
| cd6232f631a5 | tag | probe | Louvain | 2 | 7 |
| 60e1468932fe | tag | probe | HDP | 2 | 0 |
| d0f8223d9412 | tag | probe | random | 2 | 2 |
| fa82bb5853e9 | tag | probe | n-HDP from DP | 2 | 5 |
| 8f6f47753672 | tag | probe | n-HDP | 2 | 8 |
