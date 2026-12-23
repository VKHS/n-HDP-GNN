# tag_probe_labels

Sweep `configs/tag_probe_labels.toml`: 200 runs expected, 170 completed, 0 failed, 30 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: c7a4e0a78fc653ae705f0b8ec15ecd647fa6e1ae

## test (accuracy in %)

**test**

| tag | 1 | 5 | 100 | 500 |
|---|---|---|---|---|
| HDP | 51.60 ± 6.07 (n=8) | 81.64 ± 2.53 (n=9) | 87.22 ± 0.72 (n=9) | 88.00 ± 0.89 (n=8) |
| Louvain | 44.13 ± 4.36 (n=8) | 75.59 ± 3.48 (n=8) | 83.75 ± 1.37 (n=9) | 83.77 ± 1.03 (n=9) |
| n-HDP | 53.30 ± 6.79 (n=9) | 82.13 ± 1.82 (n=8) | 87.67 ± 0.89 (n=9) | 87.78 ± 1.09 (n=8) |
| n-HDP from DP | 56.05 ± 9.69 (n=8) | 81.74 ± 2.16 (n=9) | 87.03 ± 0.97 (n=8) | 87.87 ± 0.74 (n=9) |
| random | 42.18 ± 3.51 (n=9) | 74.49 ± 3.83 (n=8) | 84.49 ± 1.05 (n=9) | 84.96 ± 0.94 (n=8) |

## probe.plain.test (accuracy in %: the same probe without a gate)

**probe.plain.test**

| tag | 1 | 5 | 100 | 500 |
|---|---|---|---|---|
| HDP | 39.65 ± 3.78 (n=8) | 74.34 ± 3.30 (n=9) | 83.34 ± 1.03 (n=9) | 84.42 ± 1.24 (n=8) |
| Louvain | 40.97 ± 3.58 (n=8) | 74.30 ± 3.90 (n=8) | 83.60 ± 1.32 (n=9) | 83.69 ± 1.07 (n=9) |
| n-HDP | 39.38 ± 3.31 (n=9) | 73.42 ± 2.93 (n=8) | 83.99 ± 1.04 (n=9) | 84.21 ± 1.51 (n=8) |
| n-HDP from DP | 40.42 ± 4.22 (n=8) | 74.43 ± 3.37 (n=9) | 83.22 ± 1.16 (n=8) | 84.31 ± 1.10 (n=9) |
| random | 40.84 ± 3.10 (n=9) | 75.10 ± 3.92 (n=8) | 83.47 ± 1.23 (n=9) | 83.50 ± 1.13 (n=8) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 2b2aa4dae31b | tag | probe | n-HDP from DP | 2 | 1 |
| 56b260caa764 | tag | probe | Louvain | 2 | 1 |
| c19a170feb54 | tag | probe | n-HDP | 2 | 4 |
| 4fef4aa7d737 | tag | probe | HDP | 2 | 4 |
| 730bd39ef1c6 | tag | probe | Louvain | 2 | 6 |
| f5292caac6a5 | tag | probe | random | 2 | 6 |
| 77b47050c7e4 | tag | probe | HDP | 2 | 9 |
| 8d662b074aec | tag | probe | n-HDP from DP | 2 | 9 |
| 433479444ecd | tag | probe | random | 2 | 1 |
| 560f8a6bf480 | tag | probe | n-HDP | 2 | 2 |
| 59a9c542eb6f | tag | probe | n-HDP from DP | 2 | 4 |
| 02f78166ff49 | tag | probe | Louvain | 2 | 4 |
| 7da7e95c6786 | tag | probe | n-HDP | 2 | 7 |
| faff921ef1e2 | tag | probe | HDP | 2 | 7 |
| 3907b607b3c2 | tag | probe | Louvain | 2 | 9 |
| f603e8900ce3 | tag | probe | random | 2 | 9 |
| 0a4c88145ebf | tag | probe | HDP | 2 | 2 |
| 6b5dae437fa8 | tag | probe | n-HDP from DP | 2 | 2 |
| 5a03b135330d | tag | probe | random | 2 | 4 |
| 89023990ae63 | tag | probe | n-HDP | 2 | 5 |
| dec66fba08b5 | tag | probe | n-HDP from DP | 2 | 7 |
| cd6232f631a5 | tag | probe | Louvain | 2 | 7 |
| 006706487136 | tag | probe | n-HDP | 2 | 0 |
| 60e1468932fe | tag | probe | HDP | 2 | 0 |
| 4f5788892a41 | tag | probe | Louvain | 2 | 2 |
| d0f8223d9412 | tag | probe | random | 2 | 2 |
| 86f410194b2d | tag | probe | HDP | 2 | 5 |
| fa82bb5853e9 | tag | probe | n-HDP from DP | 2 | 5 |
| fb1716f5470b | tag | probe | random | 2 | 7 |
| 8f6f47753672 | tag | probe | n-HDP | 2 | 8 |
