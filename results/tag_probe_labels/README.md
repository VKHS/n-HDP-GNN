# tag_probe_labels

Sweep `configs/tag_probe_labels.toml`: 200 runs expected, 139 completed, 0 failed, 61 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: c7a4e0a78fc653ae705f0b8ec15ecd647fa6e1ae

## test (accuracy in %)

**test**

| tag | 1 | 5 | 100 | 500 |
|---|---|---|---|---|
| HDP | 53.51 ± 7.63 (n=6) | 81.64 ± 2.96 (n=7) | 87.11 ± 0.78 (n=8) | 88.13 ± 0.99 (n=7) |
| Louvain | 43.98 ± 5.20 (n=7) | 76.72 ± 4.44 (n=6) | 83.65 ± 1.69 (n=7) | 83.59 ± 1.10 (n=8) |
| n-HDP | 50.26 ± 6.91 (n=7) | 82.39 ± 2.05 (n=7) | 87.37 ± 1.00 (n=7) | 88.00 ± 1.43 (n=6) |
| n-HDP from DP | 57.52 ± 10.80 (n=7) | 81.38 ± 2.88 (n=7) | 87.12 ± 1.13 (n=7) | 87.66 ± 0.88 (n=7) |
| random | 42.83 ± 3.69 (n=7) | 74.79 ± 4.49 (n=7) | 84.36 ± 1.43 (n=7) | 85.05 ± 1.10 (n=7) |

## probe.plain.test (accuracy in %: the same probe without a gate)

**probe.plain.test**

| tag | 1 | 5 | 100 | 500 |
|---|---|---|---|---|
| HDP | 39.68 ± 5.62 (n=6) | 74.72 ± 3.65 (n=7) | 83.22 ± 1.16 (n=8) | 84.60 ± 1.40 (n=7) |
| Louvain | 40.43 ± 4.00 (n=7) | 75.47 ± 5.11 (n=6) | 83.53 ± 1.61 (n=7) | 83.50 ± 1.13 (n=8) |
| n-HDP | 39.03 ± 4.16 (n=7) | 73.49 ± 3.50 (n=7) | 83.60 ± 0.99 (n=7) | 84.70 ± 1.68 (n=6) |
| n-HDP from DP | 41.51 ± 4.01 (n=7) | 73.84 ± 4.47 (n=7) | 83.29 ± 1.37 (n=7) | 84.00 ± 1.13 (n=7) |
| random | 41.78 ± 2.98 (n=7) | 75.29 ± 4.65 (n=7) | 83.41 ± 1.70 (n=7) | 83.58 ± 1.33 (n=7) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 7d1c7b7f4442 | tag | probe | n-HDP | 2 | 0 |
| d04e5f67e0b1 | tag | probe | HDP | 2 | 1 |
| 2b2aa4dae31b | tag | probe | n-HDP from DP | 2 | 1 |
| 56b260caa764 | tag | probe | Louvain | 2 | 1 |
| 241ce89ad3ed | tag | probe | Louvain | 2 | 2 |
| 72eaddf6c022 | tag | probe | random | 2 | 3 |
| c19a170feb54 | tag | probe | n-HDP | 2 | 4 |
| 4fef4aa7d737 | tag | probe | HDP | 2 | 4 |
| 411a208ea398 | tag | probe | HDP | 2 | 5 |
| 339a8b2d28da | tag | probe | n-HDP from DP | 2 | 6 |
| 730bd39ef1c6 | tag | probe | Louvain | 2 | 6 |
| f5292caac6a5 | tag | probe | random | 2 | 6 |
| 7c890de31f5d | tag | probe | random | 2 | 7 |
| a625bc667462 | tag | probe | n-HDP | 2 | 9 |
| 77b47050c7e4 | tag | probe | HDP | 2 | 9 |
| 8d662b074aec | tag | probe | n-HDP from DP | 2 | 9 |
| 785dccb4a6b5 | tag | probe | n-HDP from DP | 2 | 0 |
| f26b48c43af9 | tag | probe | Louvain | 2 | 1 |
| 433479444ecd | tag | probe | random | 2 | 1 |
| 560f8a6bf480 | tag | probe | n-HDP | 2 | 2 |
| 068f996cda09 | tag | probe | n-HDP | 2 | 3 |
| 8ad68079a0b4 | tag | probe | HDP | 2 | 4 |
| 59a9c542eb6f | tag | probe | n-HDP from DP | 2 | 4 |
| 02f78166ff49 | tag | probe | Louvain | 2 | 4 |
| e97b7679f446 | tag | probe | Louvain | 2 | 5 |
| 75a654c40c29 | tag | probe | random | 2 | 6 |
| 7da7e95c6786 | tag | probe | n-HDP | 2 | 7 |
| faff921ef1e2 | tag | probe | HDP | 2 | 7 |
| ca1a261ec029 | tag | probe | HDP | 2 | 8 |
| ed6e1f1361c1 | tag | probe | n-HDP from DP | 2 | 9 |
| 3907b607b3c2 | tag | probe | Louvain | 2 | 9 |
| f603e8900ce3 | tag | probe | random | 2 | 9 |
| 225987e3bd92 | tag | probe | random | 2 | 0 |
| 77cab35dc372 | tag | probe | n-HDP | 2 | 2 |
| 0a4c88145ebf | tag | probe | HDP | 2 | 2 |
| 6b5dae437fa8 | tag | probe | n-HDP from DP | 2 | 2 |
| f712290aa9d9 | tag | probe | n-HDP from DP | 2 | 3 |
| 7213d6c60b7f | tag | probe | Louvain | 2 | 4 |
| 5a03b135330d | tag | probe | random | 2 | 4 |
| 89023990ae63 | tag | probe | n-HDP | 2 | 5 |
| 0031b9a2d3c2 | tag | probe | n-HDP | 2 | 6 |
| 87227c49ad18 | tag | probe | HDP | 2 | 7 |
| dec66fba08b5 | tag | probe | n-HDP from DP | 2 | 7 |
| cd6232f631a5 | tag | probe | Louvain | 2 | 7 |
| d4a99ddfe383 | tag | probe | Louvain | 2 | 8 |
| 2e294c4e8657 | tag | probe | random | 2 | 9 |
| 006706487136 | tag | probe | n-HDP | 2 | 0 |
| 60e1468932fe | tag | probe | HDP | 2 | 0 |
| 2ca4b35049b3 | tag | probe | HDP | 2 | 1 |
| f8e5598a60ab | tag | probe | n-HDP from DP | 2 | 2 |
| 4f5788892a41 | tag | probe | Louvain | 2 | 2 |
| d0f8223d9412 | tag | probe | random | 2 | 2 |
| 5c0744edc2a1 | tag | probe | random | 2 | 3 |
| ed4f994b1ea5 | tag | probe | n-HDP | 2 | 5 |
| 86f410194b2d | tag | probe | HDP | 2 | 5 |
| fa82bb5853e9 | tag | probe | n-HDP from DP | 2 | 5 |
| e08f521911f0 | tag | probe | n-HDP from DP | 2 | 6 |
| 90c7d5ada083 | tag | probe | Louvain | 2 | 7 |
| fb1716f5470b | tag | probe | random | 2 | 7 |
| 8f6f47753672 | tag | probe | n-HDP | 2 | 8 |
| e481ab2ab304 | tag | probe | n-HDP | 2 | 9 |
