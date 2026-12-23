# tag_probe_labels

Sweep `configs/tag_probe_labels.toml`: 200 runs expected, 93 completed, 0 failed, 107 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: c7a4e0a78fc653ae705f0b8ec15ecd647fa6e1ae

## test (accuracy in %)

**test**

| tag | 1 | 5 | 100 | 500 |
|---|---|---|---|---|
| HDP | 53.97 ± 14.25 (n=4) | 81.04 ± 4.58 (n=5) | 87.22 ± 1.14 (n=6) | 87.60 ± 1.77 (n=4) |
| Louvain | 46.42 ± 7.39 (n=4) | 78.74 ± 5.35 (n=4) | 83.70 ± 2.77 (n=5) | 83.75 ± 1.58 (n=6) |
| n-HDP | 53.20 ± 8.35 (n=4) | 82.13 ± 2.76 (n=4) | 87.13 ± 1.44 (n=5) | 88.24 ± 1.70 (n=5) |
| n-HDP from DP | 54.44 ± 15.71 (n=5) | 82.90 ± 4.94 (n=4) | 86.77 ± 1.78 (n=4) | 87.40 ± 1.27 (n=5) |
| random | 43.08 ± 4.52 (n=6) | 73.21 ± 5.82 (n=5) | 84.97 ± 2.90 (n=4) | 84.73 ± 1.54 (n=4) |

## probe.plain.test (accuracy in %: the same probe without a gate)

**probe.plain.test**

| tag | 1 | 5 | 100 | 500 |
|---|---|---|---|---|
| HDP | 40.97 ± 8.56 (n=4) | 74.00 ± 5.62 (n=5) | 83.32 ± 1.70 (n=6) | 83.83 ± 1.71 (n=4) |
| Louvain | 42.15 ± 6.02 (n=4) | 77.76 ± 5.78 (n=4) | 83.47 ± 2.64 (n=5) | 83.65 ± 1.64 (n=6) |
| n-HDP | 40.24 ± 8.21 (n=4) | 73.66 ± 5.52 (n=4) | 83.41 ± 1.54 (n=5) | 85.01 ± 1.97 (n=5) |
| n-HDP from DP | 40.36 ± 5.86 (n=5) | 75.57 ± 9.54 (n=4) | 82.81 ± 2.21 (n=4) | 83.73 ± 1.65 (n=5) |
| random | 41.85 ± 3.70 (n=6) | 73.55 ± 5.90 (n=5) | 84.30 ± 2.84 (n=4) | 83.02 ± 1.93 (n=4) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 7d1c7b7f4442 | tag | probe | n-HDP | 2 | 0 |
| 76c4d77dc29f | tag | probe | n-HDP from DP | 2 | 0 |
| 93a735ad682a | tag | probe | n-HDP | 2 | 1 |
| d04e5f67e0b1 | tag | probe | HDP | 2 | 1 |
| 2b2aa4dae31b | tag | probe | n-HDP from DP | 2 | 1 |
| 56b260caa764 | tag | probe | Louvain | 2 | 1 |
| 2d1759a94b87 | tag | probe | n-HDP from DP | 2 | 2 |
| 241ce89ad3ed | tag | probe | Louvain | 2 | 2 |
| c92d0439b2e9 | tag | probe | n-HDP | 2 | 3 |
| 2599f829e80c | tag | probe | Louvain | 2 | 3 |
| 72eaddf6c022 | tag | probe | random | 2 | 3 |
| c19a170feb54 | tag | probe | n-HDP | 2 | 4 |
| 4fef4aa7d737 | tag | probe | HDP | 2 | 4 |
| dbc318b3cedc | tag | probe | n-HDP | 2 | 5 |
| 411a208ea398 | tag | probe | HDP | 2 | 5 |
| 208678fedf16 | tag | probe | Louvain | 2 | 5 |
| 62b318eb9575 | tag | probe | HDP | 2 | 6 |
| 339a8b2d28da | tag | probe | n-HDP from DP | 2 | 6 |
| 730bd39ef1c6 | tag | probe | Louvain | 2 | 6 |
| f5292caac6a5 | tag | probe | random | 2 | 6 |
| 0a6b90bb38ee | tag | probe | Louvain | 2 | 7 |
| 7c890de31f5d | tag | probe | random | 2 | 7 |
| aa76e12f4188 | tag | probe | HDP | 2 | 8 |
| 5455826c220e | tag | probe | random | 2 | 8 |
| a625bc667462 | tag | probe | n-HDP | 2 | 9 |
| 77b47050c7e4 | tag | probe | HDP | 2 | 9 |
| 8d662b074aec | tag | probe | n-HDP from DP | 2 | 9 |
| 9a3d597a868f | tag | probe | HDP | 2 | 0 |
| 785dccb4a6b5 | tag | probe | n-HDP from DP | 2 | 0 |
| a4cb8e085fed | tag | probe | random | 2 | 0 |
| 2a1a0947a21d | tag | probe | n-HDP from DP | 2 | 1 |
| f26b48c43af9 | tag | probe | Louvain | 2 | 1 |
| 433479444ecd | tag | probe | random | 2 | 1 |
| 560f8a6bf480 | tag | probe | n-HDP | 2 | 2 |
| 0d99123a510d | tag | probe | random | 2 | 2 |
| 068f996cda09 | tag | probe | n-HDP | 2 | 3 |
| 375691a0b7c0 | tag | probe | n-HDP from DP | 2 | 3 |
| d702411accf0 | tag | probe | n-HDP | 2 | 4 |
| 8ad68079a0b4 | tag | probe | HDP | 2 | 4 |
| 59a9c542eb6f | tag | probe | n-HDP from DP | 2 | 4 |
| 02f78166ff49 | tag | probe | Louvain | 2 | 4 |
| cad723eb3dc3 | tag | probe | n-HDP from DP | 2 | 5 |
| e97b7679f446 | tag | probe | Louvain | 2 | 5 |
| 0ad65293cd6d | tag | probe | n-HDP | 2 | 6 |
| de4e50d25fc6 | tag | probe | Louvain | 2 | 6 |
| 75a654c40c29 | tag | probe | random | 2 | 6 |
| 7da7e95c6786 | tag | probe | n-HDP | 2 | 7 |
| faff921ef1e2 | tag | probe | HDP | 2 | 7 |
| 1cdd3867a93e | tag | probe | n-HDP | 2 | 8 |
| ca1a261ec029 | tag | probe | HDP | 2 | 8 |
| c1ed3767b815 | tag | probe | Louvain | 2 | 8 |
| 87deccac1864 | tag | probe | HDP | 2 | 9 |
| ed6e1f1361c1 | tag | probe | n-HDP from DP | 2 | 9 |
| 3907b607b3c2 | tag | probe | Louvain | 2 | 9 |
| f603e8900ce3 | tag | probe | random | 2 | 9 |
| b3214300d902 | tag | probe | Louvain | 2 | 0 |
| 225987e3bd92 | tag | probe | random | 2 | 0 |
| 638ca8b8be95 | tag | probe | HDP | 2 | 1 |
| 95380ab257bb | tag | probe | random | 2 | 1 |
| 77cab35dc372 | tag | probe | n-HDP | 2 | 2 |
| 0a4c88145ebf | tag | probe | HDP | 2 | 2 |
| 6b5dae437fa8 | tag | probe | n-HDP from DP | 2 | 2 |
| 28cc4bc6005e | tag | probe | HDP | 2 | 3 |
| f712290aa9d9 | tag | probe | n-HDP from DP | 2 | 3 |
| 6f941c10efa8 | tag | probe | random | 2 | 3 |
| 4fdb85f23998 | tag | probe | n-HDP from DP | 2 | 4 |
| 7213d6c60b7f | tag | probe | Louvain | 2 | 4 |
| 5a03b135330d | tag | probe | random | 2 | 4 |
| 89023990ae63 | tag | probe | n-HDP | 2 | 5 |
| 459245fc2854 | tag | probe | random | 2 | 5 |
| 0031b9a2d3c2 | tag | probe | n-HDP | 2 | 6 |
| 903cc332559e | tag | probe | n-HDP from DP | 2 | 6 |
| 71de8d90d926 | tag | probe | n-HDP | 2 | 7 |
| 87227c49ad18 | tag | probe | HDP | 2 | 7 |
| dec66fba08b5 | tag | probe | n-HDP from DP | 2 | 7 |
| cd6232f631a5 | tag | probe | Louvain | 2 | 7 |
| 08909c2ca828 | tag | probe | n-HDP from DP | 2 | 8 |
| d4a99ddfe383 | tag | probe | Louvain | 2 | 8 |
| 5a6125c5f239 | tag | probe | n-HDP | 2 | 9 |
| 221f4c3e28e9 | tag | probe | Louvain | 2 | 9 |
| 2e294c4e8657 | tag | probe | random | 2 | 9 |
| 006706487136 | tag | probe | n-HDP | 2 | 0 |
| 60e1468932fe | tag | probe | HDP | 2 | 0 |
| 5b6e31772fb4 | tag | probe | n-HDP | 2 | 1 |
| 2ca4b35049b3 | tag | probe | HDP | 2 | 1 |
| 1bcb7b109448 | tag | probe | Louvain | 2 | 1 |
| 7f4f48da22f1 | tag | probe | HDP | 2 | 2 |
| f8e5598a60ab | tag | probe | n-HDP from DP | 2 | 2 |
| 4f5788892a41 | tag | probe | Louvain | 2 | 2 |
| d0f8223d9412 | tag | probe | random | 2 | 2 |
| 1c3d10be86c2 | tag | probe | Louvain | 2 | 3 |
| 5c0744edc2a1 | tag | probe | random | 2 | 3 |
| 859a75e194c2 | tag | probe | HDP | 2 | 4 |
| 0bc8d9cfb1df | tag | probe | random | 2 | 4 |
| ed4f994b1ea5 | tag | probe | n-HDP | 2 | 5 |
| 86f410194b2d | tag | probe | HDP | 2 | 5 |
| fa82bb5853e9 | tag | probe | n-HDP from DP | 2 | 5 |
| 2e140f05268c | tag | probe | HDP | 2 | 6 |
| e08f521911f0 | tag | probe | n-HDP from DP | 2 | 6 |
| 9d06c9df9c12 | tag | probe | random | 2 | 6 |
| 4f17e70a1ca2 | tag | probe | n-HDP from DP | 2 | 7 |
| 90c7d5ada083 | tag | probe | Louvain | 2 | 7 |
| fb1716f5470b | tag | probe | random | 2 | 7 |
| 8f6f47753672 | tag | probe | n-HDP | 2 | 8 |
| 51b010de8f52 | tag | probe | random | 2 | 8 |
| e481ab2ab304 | tag | probe | n-HDP | 2 | 9 |
| b055b2ab8cb1 | tag | probe | n-HDP from DP | 2 | 9 |
