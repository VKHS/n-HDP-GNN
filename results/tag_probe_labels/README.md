# tag_probe_labels

Sweep `configs/tag_probe_labels.toml`: 200 runs expected, 154 completed, 0 failed, 46 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: c7a4e0a78fc653ae705f0b8ec15ecd647fa6e1ae

## test (accuracy in %)

**test**

| tag | 1 | 5 | 100 | 500 |
|---|---|---|---|---|
| HDP | 52.82 ± 6.36 (n=7) | 82.08 ± 2.69 (n=8) | 87.22 ± 0.72 (n=9) | 88.13 ± 0.99 (n=7) |
| Louvain | 43.98 ± 5.20 (n=7) | 76.19 ± 3.80 (n=7) | 83.90 ± 1.54 (n=8) | 83.77 ± 1.03 (n=9) |
| n-HDP | 51.98 ± 7.06 (n=8) | 82.39 ± 2.05 (n=7) | 87.62 ± 1.03 (n=8) | 87.75 ± 1.30 (n=7) |
| n-HDP from DP | 56.05 ± 9.69 (n=8) | 81.50 ± 2.42 (n=8) | 87.12 ± 1.13 (n=7) | 87.85 ± 0.85 (n=8) |
| random | 41.80 ± 3.94 (n=8) | 74.49 ± 3.83 (n=8) | 84.48 ± 1.23 (n=8) | 85.05 ± 1.10 (n=7) |

## probe.plain.test (accuracy in %: the same probe without a gate)

**probe.plain.test**

| tag | 1 | 5 | 100 | 500 |
|---|---|---|---|---|
| HDP | 39.69 ± 4.52 (n=7) | 75.13 ± 3.20 (n=8) | 83.34 ± 1.03 (n=9) | 84.60 ± 1.40 (n=7) |
| Louvain | 40.43 ± 4.00 (n=7) | 74.92 ± 4.33 (n=7) | 83.77 ± 1.47 (n=8) | 83.69 ± 1.07 (n=9) |
| n-HDP | 38.80 ± 3.53 (n=8) | 73.49 ± 3.50 (n=7) | 83.97 ± 1.21 (n=8) | 84.22 ± 1.80 (n=7) |
| n-HDP from DP | 40.42 ± 4.22 (n=8) | 74.04 ± 3.77 (n=8) | 83.29 ± 1.37 (n=7) | 84.36 ± 1.27 (n=8) |
| random | 40.70 ± 3.58 (n=8) | 75.10 ± 3.92 (n=8) | 83.47 ± 1.43 (n=8) | 83.58 ± 1.33 (n=7) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 7d1c7b7f4442 | tag | probe | n-HDP | 2 | 0 |
| 2b2aa4dae31b | tag | probe | n-HDP from DP | 2 | 1 |
| 56b260caa764 | tag | probe | Louvain | 2 | 1 |
| 241ce89ad3ed | tag | probe | Louvain | 2 | 2 |
| c19a170feb54 | tag | probe | n-HDP | 2 | 4 |
| 4fef4aa7d737 | tag | probe | HDP | 2 | 4 |
| 411a208ea398 | tag | probe | HDP | 2 | 5 |
| 730bd39ef1c6 | tag | probe | Louvain | 2 | 6 |
| f5292caac6a5 | tag | probe | random | 2 | 6 |
| 7c890de31f5d | tag | probe | random | 2 | 7 |
| 77b47050c7e4 | tag | probe | HDP | 2 | 9 |
| 8d662b074aec | tag | probe | n-HDP from DP | 2 | 9 |
| 785dccb4a6b5 | tag | probe | n-HDP from DP | 2 | 0 |
| 433479444ecd | tag | probe | random | 2 | 1 |
| 560f8a6bf480 | tag | probe | n-HDP | 2 | 2 |
| 068f996cda09 | tag | probe | n-HDP | 2 | 3 |
| 59a9c542eb6f | tag | probe | n-HDP from DP | 2 | 4 |
| 02f78166ff49 | tag | probe | Louvain | 2 | 4 |
| e97b7679f446 | tag | probe | Louvain | 2 | 5 |
| 7da7e95c6786 | tag | probe | n-HDP | 2 | 7 |
| faff921ef1e2 | tag | probe | HDP | 2 | 7 |
| ca1a261ec029 | tag | probe | HDP | 2 | 8 |
| 3907b607b3c2 | tag | probe | Louvain | 2 | 9 |
| f603e8900ce3 | tag | probe | random | 2 | 9 |
| 225987e3bd92 | tag | probe | random | 2 | 0 |
| 0a4c88145ebf | tag | probe | HDP | 2 | 2 |
| 6b5dae437fa8 | tag | probe | n-HDP from DP | 2 | 2 |
| f712290aa9d9 | tag | probe | n-HDP from DP | 2 | 3 |
| 5a03b135330d | tag | probe | random | 2 | 4 |
| 89023990ae63 | tag | probe | n-HDP | 2 | 5 |
| 0031b9a2d3c2 | tag | probe | n-HDP | 2 | 6 |
| dec66fba08b5 | tag | probe | n-HDP from DP | 2 | 7 |
| cd6232f631a5 | tag | probe | Louvain | 2 | 7 |
| d4a99ddfe383 | tag | probe | Louvain | 2 | 8 |
| 006706487136 | tag | probe | n-HDP | 2 | 0 |
| 60e1468932fe | tag | probe | HDP | 2 | 0 |
| 2ca4b35049b3 | tag | probe | HDP | 2 | 1 |
| 4f5788892a41 | tag | probe | Louvain | 2 | 2 |
| d0f8223d9412 | tag | probe | random | 2 | 2 |
| 5c0744edc2a1 | tag | probe | random | 2 | 3 |
| 86f410194b2d | tag | probe | HDP | 2 | 5 |
| fa82bb5853e9 | tag | probe | n-HDP from DP | 2 | 5 |
| e08f521911f0 | tag | probe | n-HDP from DP | 2 | 6 |
| fb1716f5470b | tag | probe | random | 2 | 7 |
| 8f6f47753672 | tag | probe | n-HDP | 2 | 8 |
| e481ab2ab304 | tag | probe | n-HDP | 2 | 9 |
