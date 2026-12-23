# tag_real_probe

Sweep `configs/tag_real_probe.toml`: 400 runs expected, 31 completed, 0 failed, 369 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 74cc7b0404bfee46976a9299d7e9f8ee44577f97

## test (accuracy in %)

**test**

| tag | citeseer | cora | photo | pubmed |
|---|---|---|---|---|
| 16 atoms | 72.20 (n=1) | 80.30 (n=1) |  | 79.40 (n=1) |
| HDP | 72.40 (n=1) | 78.60 (n=1) | 90.32 (n=1) |  |
| Louvain | 72.60 (n=1) |  | 88.62 (n=1) | 79.50 (n=1) |
| n-HDP | 72.90 (n=1) |  | 91.63 (n=1) | 79.50 (n=1) |
| n-HDP from DP | 72.00 (n=1) | 79.40 (n=1) |  | 79.70 (n=1) |
| random |  | 81.80 (n=1) | 88.88 (n=1) | 79.70 (n=1) |
| text smoothed 1 | 72.20 (n=1) |  | 89.01 (n=1) | 79.30 (n=1) |
| text smoothed 2 |  | 80.90 (n=1) | 90.45 (n=1) | 79.10 (n=1) |
| text smoothed 2 with 16 atoms | 72.40 (n=1) | 79.30 (n=1) | 91.76 (n=1) | 78.00 (n=1) |
| text smoothed 4 | 72.10 (n=1) | 80.80 (n=1) | 86.27 (n=1) |  |

## probe.plain.test (accuracy in %: the same probe without a gate)

**probe.plain.test**

| tag | citeseer | cora | photo | pubmed |
|---|---|---|---|---|
| 16 atoms | 72.50 (n=1) | 80.70 (n=1) |  | 79.40 (n=1) |
| HDP | 72.50 (n=1) | 80.70 (n=1) | 90.19 (n=1) |  |
| Louvain | 72.50 (n=1) |  | 89.67 (n=1) | 79.40 (n=1) |
| n-HDP | 72.50 (n=1) |  | 92.22 (n=1) | 79.40 (n=1) |
| n-HDP from DP | 72.50 (n=1) | 80.70 (n=1) |  | 79.40 (n=1) |
| random |  | 80.70 (n=1) | 89.01 (n=1) | 79.40 (n=1) |
| text smoothed 1 | 72.50 (n=1) |  | 88.55 (n=1) | 79.40 (n=1) |
| text smoothed 2 |  | 80.70 (n=1) | 90.97 (n=1) | 79.40 (n=1) |
| text smoothed 2 with 16 atoms | 72.50 (n=1) | 80.70 (n=1) | 91.89 (n=1) | 79.40 (n=1) |
| text smoothed 4 | 72.50 (n=1) | 80.70 (n=1) | 86.33 (n=1) |  |

## by_class.gate_auc (chance that an edge inside a class has a larger gate than an edge between classes)

**by_class.gate_auc**

| tag | citeseer | cora | photo | pubmed |
|---|---|---|---|---|
| 16 atoms | 0.59 (n=1) | 0.59 (n=1) |  | 0.56 (n=1) |
| HDP | 0.60 (n=1) | 0.58 (n=1) | 0.63 (n=1) |  |
| Louvain | 0.50 (n=1) |  | 0.69 (n=1) | 0.52 (n=1) |
| n-HDP | 0.57 (n=1) |  | 0.64 (n=1) | 0.54 (n=1) |
| n-HDP from DP | 0.58 (n=1) | 0.57 (n=1) |  | 0.53 (n=1) |
| random |  | 0.50 (n=1) | 0.50 (n=1) | 0.50 (n=1) |
| text smoothed 1 | 0.50 (n=1) |  | 0.74 (n=1) | 0.49 (n=1) |
| text smoothed 2 |  | 0.64 (n=1) | 0.77 (n=1) | 0.50 (n=1) |
| text smoothed 2 with 16 atoms | 0.55 (n=1) | 0.68 (n=1) | 0.71 (n=1) | 0.55 (n=1) |
| text smoothed 4 | 0.48 (n=1) | 0.68 (n=1) | 0.75 (n=1) |  |

## by_class.homophily_gated (share of the gated edge weight that stays inside a class)

**by_class.homophily_gated**

| tag | citeseer | cora | photo | pubmed |
|---|---|---|---|---|
| 16 atoms | 0.78 (n=1) | 0.85 (n=1) |  | 0.83 (n=1) |
| HDP | 0.80 (n=1) | 0.87 (n=1) | 0.89 (n=1) |  |
| Louvain | 0.74 (n=1) |  | 0.89 (n=1) | 0.81 (n=1) |
| n-HDP | 0.77 (n=1) |  | 0.89 (n=1) | 0.83 (n=1) |
| n-HDP from DP | 0.79 (n=1) | 0.86 (n=1) |  | 0.82 (n=1) |
| random |  | 0.83 (n=1) | 0.83 (n=1) | 0.80 (n=1) |
| text smoothed 1 | 0.73 (n=1) |  | 0.93 (n=1) | 0.80 (n=1) |
| text smoothed 2 |  | 0.86 (n=1) | 0.93 (n=1) | 0.80 (n=1) |
| text smoothed 2 with 16 atoms | 0.75 (n=1) | 0.85 (n=1) | 0.90 (n=1) | 0.82 (n=1) |
| text smoothed 4 | 0.73 (n=1) | 0.86 (n=1) | 0.92 (n=1) |  |

## by_class.gate_same_class (mean gate of the edges inside a class)

**by_class.gate_same_class**

| tag | citeseer | cora | photo | pubmed |
|---|---|---|---|---|
| 16 atoms | 0.58 (n=1) | 0.45 (n=1) |  | 0.51 (n=1) |
| HDP | 0.28 (n=1) | 0.23 (n=1) | 0.23 (n=1) |  |
| Louvain | 0.93 (n=1) |  | 0.95 (n=1) | 0.86 (n=1) |
| n-HDP | 0.37 (n=1) |  | 0.25 (n=1) | 0.31 (n=1) |
| n-HDP from DP | 0.44 (n=1) | 0.24 (n=1) |  | 0.29 (n=1) |
| random |  | 0.06 (n=1) | 0.10 (n=1) | 0.07 (n=1) |
| text smoothed 1 | 0.71 (n=1) |  | 0.47 (n=1) | 0.28 (n=1) |
| text smoothed 2 |  | 0.70 (n=1) | 0.68 (n=1) | 0.48 (n=1) |
| text smoothed 2 with 16 atoms | 0.90 (n=1) | 0.85 (n=1) | 0.78 (n=1) | 0.61 (n=1) |
| text smoothed 4 | 0.77 (n=1) | 0.75 (n=1) | 0.66 (n=1) |  |

## by_class.gate_cross_class (mean gate of the edges between classes)

**by_class.gate_cross_class**

| tag | citeseer | cora | photo | pubmed |
|---|---|---|---|---|
| 16 atoms | 0.45 (n=1) | 0.33 (n=1) |  | 0.43 (n=1) |
| HDP | 0.19 (n=1) | 0.15 (n=1) | 0.14 (n=1) |  |
| Louvain | 0.93 (n=1) |  | 0.56 (n=1) | 0.81 (n=1) |
| n-HDP | 0.32 (n=1) |  | 0.15 (n=1) | 0.26 (n=1) |
| n-HDP from DP | 0.32 (n=1) | 0.17 (n=1) |  | 0.26 (n=1) |
| random |  | 0.05 (n=1) | 0.10 (n=1) | 0.07 (n=1) |
| text smoothed 1 | 0.73 (n=1) |  | 0.17 (n=1) | 0.30 (n=1) |
| text smoothed 2 |  | 0.51 (n=1) | 0.26 (n=1) | 0.48 (n=1) |
| text smoothed 2 with 16 atoms | 0.85 (n=1) | 0.66 (n=1) | 0.43 (n=1) | 0.54 (n=1) |
| text smoothed 4 | 0.81 (n=1) | 0.54 (n=1) | 0.29 (n=1) |  |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 9fb70d821d03 | cora | probe | n-HDP | 2 | 0 |
| 2ba683d62241 | cora | probe | HDP | 2 | 0 |
| a2637bb67433 | cora | probe | n-HDP from DP | 2 | 0 |
| 351b69b70603 | cora | probe | Louvain | 2 | 0 |
| 2b1544da38f0 | cora | probe | random | 2 | 0 |
| 7b4d8cb10269 | cora | probe | 16 atoms | 2 | 0 |
| 5df36df3dbfd | cora | probe | text smoothed 1 | 2 | 0 |
| 40b03d484a3d | cora | probe | text smoothed 2 | 2 | 0 |
| e038177622cc | cora | probe | text smoothed 4 | 2 | 0 |
| 14555cb17fd4 | cora | probe | n-HDP | 2 | 1 |
| f30ab40ca19a | cora | probe | HDP | 2 | 1 |
| 37d2bb061cde | cora | probe | n-HDP from DP | 2 | 1 |
| ae0f6f6a6544 | cora | probe | Louvain | 2 | 1 |
| bdf06f6d82d5 | cora | probe | random | 2 | 1 |
| 341a5198f2ba | cora | probe | 16 atoms | 2 | 1 |
| 4ad764532245 | cora | probe | text smoothed 1 | 2 | 1 |
| e680c5fac91c | cora | probe | text smoothed 2 | 2 | 1 |
| 980086310d36 | cora | probe | text smoothed 4 | 2 | 1 |
| 2361988f8a1c | cora | probe | text smoothed 2 with 16 atoms | 2 | 1 |
| ebbd0aa68752 | cora | probe | n-HDP | 2 | 2 |
| 5d2efaa1a219 | cora | probe | HDP | 2 | 2 |
| 90a93f4379a8 | cora | probe | Louvain | 2 | 2 |
| a72a8bda415d | cora | probe | random | 2 | 2 |
| 9a88f42f85f2 | cora | probe | 16 atoms | 2 | 2 |
| bc8dde195589 | cora | probe | text smoothed 1 | 2 | 2 |
| fbaf3c95c51e | cora | probe | text smoothed 2 | 2 | 2 |
| 56abf17141a5 | cora | probe | text smoothed 4 | 2 | 2 |
| b4147401bb32 | cora | probe | text smoothed 2 with 16 atoms | 2 | 2 |
| b2fa0bd80076 | cora | probe | n-HDP | 2 | 3 |
| bda1da06b1f4 | cora | probe | HDP | 2 | 3 |
| d91eeedb0248 | cora | probe | n-HDP from DP | 2 | 3 |
| 900c630256a2 | cora | probe | Louvain | 2 | 3 |
| 628a921a9d4e | cora | probe | random | 2 | 3 |
| af5842febe18 | cora | probe | text smoothed 1 | 2 | 3 |
| 57c01660052d | cora | probe | text smoothed 2 | 2 | 3 |
| db20ecfa0b40 | cora | probe | text smoothed 4 | 2 | 3 |
| 378744b91150 | cora | probe | text smoothed 2 with 16 atoms | 2 | 3 |
| 91ec714a0613 | cora | probe | n-HDP | 2 | 4 |
| 5c42f7bb98d5 | cora | probe | HDP | 2 | 4 |
| 83ef844f521a | cora | probe | n-HDP from DP | 2 | 4 |
| 8bcaf1140b3d | cora | probe | Louvain | 2 | 4 |
| 0c3ff82084f7 | cora | probe | random | 2 | 4 |
| 3a21b2885b91 | cora | probe | 16 atoms | 2 | 4 |
| a397a92ca173 | cora | probe | text smoothed 1 | 2 | 4 |
| 1b59b3556a62 | cora | probe | text smoothed 2 | 2 | 4 |
| 2733d25a1a66 | cora | probe | text smoothed 2 with 16 atoms | 2 | 4 |
| 5193e3481506 | cora | probe | n-HDP | 2 | 5 |
| aedd6289c165 | cora | probe | HDP | 2 | 5 |
| 20ed9e87bb36 | cora | probe | n-HDP from DP | 2 | 5 |
| 61baf6f410e2 | cora | probe | Louvain | 2 | 5 |
| eea5417dcf7a | cora | probe | random | 2 | 5 |
| c88ca819e01a | cora | probe | 16 atoms | 2 | 5 |
| b4d4ca87cec0 | cora | probe | text smoothed 1 | 2 | 5 |
| 7e53543d6086 | cora | probe | text smoothed 2 | 2 | 5 |
| 8cb847811e45 | cora | probe | text smoothed 4 | 2 | 5 |
| fa6d5ecd484a | cora | probe | text smoothed 2 with 16 atoms | 2 | 5 |
| 22dc70699366 | cora | probe | n-HDP | 2 | 6 |
| 32a4656e0e80 | cora | probe | n-HDP from DP | 2 | 6 |
| 8530c212fbea | cora | probe | Louvain | 2 | 6 |
| fa0188bd27ab | cora | probe | random | 2 | 6 |
| 9ed11bdc170b | cora | probe | 16 atoms | 2 | 6 |
| f2956a3b6425 | cora | probe | text smoothed 1 | 2 | 6 |
| 8b242da4c3ff | cora | probe | text smoothed 2 | 2 | 6 |
| ef6636ee27a2 | cora | probe | text smoothed 4 | 2 | 6 |
| 6bcf66efcbad | cora | probe | text smoothed 2 with 16 atoms | 2 | 6 |
| 81ca8ef04ad8 | cora | probe | n-HDP | 2 | 7 |
| 2890897187d6 | cora | probe | HDP | 2 | 7 |
| a5f9d3e05f37 | cora | probe | n-HDP from DP | 2 | 7 |
| 785b14b9d9db | cora | probe | Louvain | 2 | 7 |
| 700e3931b0fe | cora | probe | 16 atoms | 2 | 7 |
| 896d18a96f01 | cora | probe | text smoothed 1 | 2 | 7 |
| 4461a087328e | cora | probe | text smoothed 2 | 2 | 7 |
| ab2566b2cac1 | cora | probe | text smoothed 4 | 2 | 7 |
| 30abd1bf056a | cora | probe | text smoothed 2 with 16 atoms | 2 | 7 |
| a380b8c54420 | cora | probe | n-HDP | 2 | 8 |
| c909a8d3253e | cora | probe | HDP | 2 | 8 |
| cd6925972ec2 | cora | probe | n-HDP from DP | 2 | 8 |
| e764c8d3279f | cora | probe | Louvain | 2 | 8 |
| 6d82560e5cc7 | cora | probe | random | 2 | 8 |
| ee8ffbdea98c | cora | probe | 16 atoms | 2 | 8 |
| 15b812bd8683 | cora | probe | text smoothed 1 | 2 | 8 |
| f7e6851df315 | cora | probe | text smoothed 4 | 2 | 8 |
| 8051162e2940 | cora | probe | text smoothed 2 with 16 atoms | 2 | 8 |
| 9954621a3453 | cora | probe | n-HDP | 2 | 9 |
| d010965a1ada | cora | probe | HDP | 2 | 9 |
| a58c52545b1c | cora | probe | n-HDP from DP | 2 | 9 |
| e61502af8a7c | cora | probe | Louvain | 2 | 9 |
| 213b829a93d2 | cora | probe | random | 2 | 9 |
| a864f23b5044 | cora | probe | 16 atoms | 2 | 9 |
| 4d4a0b0ef5bf | cora | probe | text smoothed 1 | 2 | 9 |
| aa288bb44148 | cora | probe | text smoothed 2 | 2 | 9 |
| e1ab424e60a5 | cora | probe | text smoothed 4 | 2 | 9 |
| 9b4dfb8d0b35 | cora | probe | text smoothed 2 with 16 atoms | 2 | 9 |
| 8511d69383b5 | citeseer | probe | HDP | 2 | 0 |
| 892afc3f7c9e | citeseer | probe | n-HDP from DP | 2 | 0 |
| 8c75a4a30208 | citeseer | probe | Louvain | 2 | 0 |
| 948c0556cf39 | citeseer | probe | random | 2 | 0 |
| ba9b0e71ebde | citeseer | probe | 16 atoms | 2 | 0 |
| 654d50d66a94 | citeseer | probe | text smoothed 1 | 2 | 0 |
| 15a27cede400 | citeseer | probe | text smoothed 2 | 2 | 0 |
| 701b639c5381 | citeseer | probe | text smoothed 4 | 2 | 0 |
| 6819717250d4 | citeseer | probe | text smoothed 2 with 16 atoms | 2 | 0 |
| 4659fb6cec89 | citeseer | probe | n-HDP | 2 | 1 |
| 4d683cf6c628 | citeseer | probe | HDP | 2 | 1 |
| 44ca4b189632 | citeseer | probe | n-HDP from DP | 2 | 1 |
| 5eebf69a34a3 | citeseer | probe | random | 2 | 1 |
| 0abf7a1145b3 | citeseer | probe | 16 atoms | 2 | 1 |
| f9dee6a92bbb | citeseer | probe | text smoothed 1 | 2 | 1 |
| 761fc75efb93 | citeseer | probe | text smoothed 2 | 2 | 1 |
| 04e2c4955507 | citeseer | probe | text smoothed 4 | 2 | 1 |
| bf6905833891 | citeseer | probe | text smoothed 2 with 16 atoms | 2 | 1 |
| 17f41ba8c609 | citeseer | probe | n-HDP | 2 | 2 |
| 2381ac1b0743 | citeseer | probe | HDP | 2 | 2 |
| 5af39c196505 | citeseer | probe | n-HDP from DP | 2 | 2 |
| 7814f68e772d | citeseer | probe | Louvain | 2 | 2 |
| dfd452513793 | citeseer | probe | random | 2 | 2 |
| 733bfad949d4 | citeseer | probe | 16 atoms | 2 | 2 |
| 01ef15ed77e2 | citeseer | probe | text smoothed 2 | 2 | 2 |
| 86694b6d76c9 | citeseer | probe | text smoothed 4 | 2 | 2 |
| 69ce1d1affd3 | citeseer | probe | text smoothed 2 with 16 atoms | 2 | 2 |
| 311692af9e78 | citeseer | probe | n-HDP | 2 | 3 |
| a12864c20109 | citeseer | probe | HDP | 2 | 3 |
| 13f6799920e0 | citeseer | probe | n-HDP from DP | 2 | 3 |
| 30c999470e4c | citeseer | probe | Louvain | 2 | 3 |
| 6d6dd4236d79 | citeseer | probe | random | 2 | 3 |
| 9df428675590 | citeseer | probe | 16 atoms | 2 | 3 |
| 39f2ba31d648 | citeseer | probe | text smoothed 1 | 2 | 3 |
| d572a1767368 | citeseer | probe | text smoothed 2 | 2 | 3 |
| a6e5f17bf207 | citeseer | probe | text smoothed 4 | 2 | 3 |
| 41e7e8fb3803 | citeseer | probe | n-HDP | 2 | 4 |
| d2feb66aac60 | citeseer | probe | HDP | 2 | 4 |
| bcfa84a67a8a | citeseer | probe | n-HDP from DP | 2 | 4 |
| a96ae1bffeb3 | citeseer | probe | Louvain | 2 | 4 |
| 3c58321373bc | citeseer | probe | random | 2 | 4 |
| 5921477410a8 | citeseer | probe | 16 atoms | 2 | 4 |
| 8790ff3e54cf | citeseer | probe | text smoothed 1 | 2 | 4 |
| 1a487ff25080 | citeseer | probe | text smoothed 2 | 2 | 4 |
| a3751d6da025 | citeseer | probe | text smoothed 4 | 2 | 4 |
| 9d819afeac1e | citeseer | probe | text smoothed 2 with 16 atoms | 2 | 4 |
| e11c8ba42adf | citeseer | probe | n-HDP | 2 | 5 |
| 915b5443338d | citeseer | probe | HDP | 2 | 5 |
| 29adea4a4318 | citeseer | probe | Louvain | 2 | 5 |
| 80173885913a | citeseer | probe | random | 2 | 5 |
| 76c1310bac4e | citeseer | probe | 16 atoms | 2 | 5 |
| 0892ae853a38 | citeseer | probe | text smoothed 1 | 2 | 5 |
| 348c1dcb9ddf | citeseer | probe | text smoothed 2 | 2 | 5 |
| 91cf47bcb8d5 | citeseer | probe | text smoothed 4 | 2 | 5 |
| fc0efb7e4cab | citeseer | probe | text smoothed 2 with 16 atoms | 2 | 5 |
| 966a3e8fe108 | citeseer | probe | n-HDP | 2 | 6 |
| 7b1bb2cfe77a | citeseer | probe | HDP | 2 | 6 |
| cf4d148a8541 | citeseer | probe | n-HDP from DP | 2 | 6 |
| f4539d5f0117 | citeseer | probe | Louvain | 2 | 6 |
| 7a1a597c1454 | citeseer | probe | random | 2 | 6 |
| d857e9688c6e | citeseer | probe | text smoothed 1 | 2 | 6 |
| c41e2740aecf | citeseer | probe | text smoothed 2 | 2 | 6 |
| 33cfac8d598f | citeseer | probe | text smoothed 4 | 2 | 6 |
| db1b712c23ae | citeseer | probe | text smoothed 2 with 16 atoms | 2 | 6 |
| 06e2f8285fe8 | citeseer | probe | n-HDP | 2 | 7 |
| 616dd10fa0c2 | citeseer | probe | HDP | 2 | 7 |
| 2272fee39bd7 | citeseer | probe | n-HDP from DP | 2 | 7 |
| e8a28aa933fa | citeseer | probe | Louvain | 2 | 7 |
| 897f79ae1a15 | citeseer | probe | random | 2 | 7 |
| 44ba413e6e56 | citeseer | probe | 16 atoms | 2 | 7 |
| cac677098b32 | citeseer | probe | text smoothed 1 | 2 | 7 |
| 3b764cc5f5ba | citeseer | probe | text smoothed 2 | 2 | 7 |
| 3b88a836c583 | citeseer | probe | text smoothed 2 with 16 atoms | 2 | 7 |
| 593a1fc2e7c4 | citeseer | probe | n-HDP | 2 | 8 |
| 39eec80665cb | citeseer | probe | HDP | 2 | 8 |
| 909c18c91a30 | citeseer | probe | n-HDP from DP | 2 | 8 |
| dca4995f2035 | citeseer | probe | Louvain | 2 | 8 |
| ebbe5efa505e | citeseer | probe | random | 2 | 8 |
| 83ffe8169bf9 | citeseer | probe | 16 atoms | 2 | 8 |
| 81c7b5601f9f | citeseer | probe | text smoothed 1 | 2 | 8 |
| 502ee4a2bfc8 | citeseer | probe | text smoothed 2 | 2 | 8 |
| 27b40acead9f | citeseer | probe | text smoothed 4 | 2 | 8 |
| 95f3c836b1fe | citeseer | probe | text smoothed 2 with 16 atoms | 2 | 8 |
| cad472e1dae6 | citeseer | probe | n-HDP | 2 | 9 |
| dca9afeb8adc | citeseer | probe | n-HDP from DP | 2 | 9 |
| cc054be8f75c | citeseer | probe | Louvain | 2 | 9 |
| 5553a362ff9a | citeseer | probe | random | 2 | 9 |
| d8b704fd1096 | citeseer | probe | 16 atoms | 2 | 9 |
| 9904a478327e | citeseer | probe | text smoothed 1 | 2 | 9 |
| 9e0bf1a2d471 | citeseer | probe | text smoothed 2 | 2 | 9 |
| df8a73987503 | citeseer | probe | text smoothed 4 | 2 | 9 |
| cff9427284dc | citeseer | probe | text smoothed 2 with 16 atoms | 2 | 9 |
| f4560a4c2ea0 | pubmed | probe | n-HDP | 2 | 0 |
| 13aa67e1a9ab | pubmed | probe | HDP | 2 | 0 |
| 22c922ade622 | pubmed | probe | n-HDP from DP | 2 | 0 |
| 3f0b2047e8b0 | pubmed | probe | Louvain | 2 | 0 |
| cb17fc5b002e | pubmed | probe | 16 atoms | 2 | 0 |
| a150ffbe7cd7 | pubmed | probe | text smoothed 1 | 2 | 0 |
| ba3e8ff18586 | pubmed | probe | text smoothed 2 | 2 | 0 |
| ef1f316996e8 | pubmed | probe | text smoothed 4 | 2 | 0 |
| 1e159de909d8 | pubmed | probe | text smoothed 2 with 16 atoms | 2 | 0 |
| 004741ac1321 | pubmed | probe | n-HDP | 2 | 1 |
| 1fbd8cae5acd | pubmed | probe | HDP | 2 | 1 |
| a653d4751c48 | pubmed | probe | n-HDP from DP | 2 | 1 |
| ee8c9c0114a0 | pubmed | probe | Louvain | 2 | 1 |
| 0359ab4f2ab8 | pubmed | probe | random | 2 | 1 |
| 89c751a5b72d | pubmed | probe | 16 atoms | 2 | 1 |
| db714fd5a9be | pubmed | probe | text smoothed 1 | 2 | 1 |
| 628f65b5963d | pubmed | probe | text smoothed 4 | 2 | 1 |
| 145f5c3a34b8 | pubmed | probe | text smoothed 2 with 16 atoms | 2 | 1 |
| a99176803163 | pubmed | probe | n-HDP | 2 | 2 |
| 47775eb7b0dd | pubmed | probe | HDP | 2 | 2 |
| 846275832060 | pubmed | probe | n-HDP from DP | 2 | 2 |
| e139e4668f04 | pubmed | probe | Louvain | 2 | 2 |
| 8e741e56c30e | pubmed | probe | random | 2 | 2 |
| 236e464f2108 | pubmed | probe | 16 atoms | 2 | 2 |
| 82060a750485 | pubmed | probe | text smoothed 1 | 2 | 2 |
| 25faf06caa9d | pubmed | probe | text smoothed 2 | 2 | 2 |
| 3865004ffdd3 | pubmed | probe | text smoothed 4 | 2 | 2 |
| 8c50336acf2e | pubmed | probe | text smoothed 2 with 16 atoms | 2 | 2 |
| 0f2c03f262c9 | pubmed | probe | HDP | 2 | 3 |
| 7e7efc6ba1bc | pubmed | probe | n-HDP from DP | 2 | 3 |
| 37c5221ce3bd | pubmed | probe | Louvain | 2 | 3 |
| b0ed944d70a6 | pubmed | probe | random | 2 | 3 |
| 9d224915c70c | pubmed | probe | 16 atoms | 2 | 3 |
| 92b8f4544999 | pubmed | probe | text smoothed 1 | 2 | 3 |
| 1f91174a94b9 | pubmed | probe | text smoothed 2 | 2 | 3 |
| 5f609c42bcf6 | pubmed | probe | text smoothed 4 | 2 | 3 |
| f452f286e1a4 | pubmed | probe | text smoothed 2 with 16 atoms | 2 | 3 |
| d8d6bf211a94 | pubmed | probe | n-HDP | 2 | 4 |
| eda21cdbb65d | pubmed | probe | HDP | 2 | 4 |
| d92a24dd3485 | pubmed | probe | n-HDP from DP | 2 | 4 |
| aabf5f712e7a | pubmed | probe | random | 2 | 4 |
| bf234fb19da0 | pubmed | probe | 16 atoms | 2 | 4 |
| 2e4d95ca6dfd | pubmed | probe | text smoothed 1 | 2 | 4 |
| 8da212acf3b6 | pubmed | probe | text smoothed 2 | 2 | 4 |
| 7d1d59c67273 | pubmed | probe | text smoothed 4 | 2 | 4 |
| fd9e4143ce74 | pubmed | probe | text smoothed 2 with 16 atoms | 2 | 4 |
| 4c783a60c1d8 | pubmed | probe | n-HDP | 2 | 5 |
| cbb5325db281 | pubmed | probe | HDP | 2 | 5 |
| 154c3cd682dd | pubmed | probe | n-HDP from DP | 2 | 5 |
| a4feaf7fee25 | pubmed | probe | Louvain | 2 | 5 |
| 56ef76b07e36 | pubmed | probe | random | 2 | 5 |
| f317e859842d | pubmed | probe | 16 atoms | 2 | 5 |
| 1f430e33d67e | pubmed | probe | text smoothed 2 | 2 | 5 |
| 37d9bc68650d | pubmed | probe | text smoothed 4 | 2 | 5 |
| 8054df40bc19 | pubmed | probe | text smoothed 2 with 16 atoms | 2 | 5 |
| fce6cb3bcd4b | pubmed | probe | n-HDP | 2 | 6 |
| c9f09685d9fa | pubmed | probe | HDP | 2 | 6 |
| db51507f6555 | pubmed | probe | n-HDP from DP | 2 | 6 |
| 1ab13575dd75 | pubmed | probe | Louvain | 2 | 6 |
| 02a8b667150f | pubmed | probe | random | 2 | 6 |
| ad9d4ae3d009 | pubmed | probe | 16 atoms | 2 | 6 |
| 127ba7c116a1 | pubmed | probe | text smoothed 1 | 2 | 6 |
| 11626bda8122 | pubmed | probe | text smoothed 2 | 2 | 6 |
| bb3679e481fd | pubmed | probe | text smoothed 4 | 2 | 6 |
| b66fa0a57ed3 | pubmed | probe | n-HDP | 2 | 7 |
| b7c4d13d0d9b | pubmed | probe | HDP | 2 | 7 |
| 5574620aa746 | pubmed | probe | n-HDP from DP | 2 | 7 |
| a56dfab6de68 | pubmed | probe | Louvain | 2 | 7 |
| 30366baf8277 | pubmed | probe | random | 2 | 7 |
| 307b3f954388 | pubmed | probe | 16 atoms | 2 | 7 |
| 1737a9d2704a | pubmed | probe | text smoothed 1 | 2 | 7 |
| 963255bba021 | pubmed | probe | text smoothed 2 | 2 | 7 |
| a0bdd968ffd6 | pubmed | probe | text smoothed 4 | 2 | 7 |
| 4e976dfdcf05 | pubmed | probe | text smoothed 2 with 16 atoms | 2 | 7 |
| 824b8bdfbf8d | pubmed | probe | n-HDP | 2 | 8 |
| 1a78ccba6de8 | pubmed | probe | HDP | 2 | 8 |
| d61935fb4f7d | pubmed | probe | Louvain | 2 | 8 |
| aa4c6180ee36 | pubmed | probe | random | 2 | 8 |
| d1db868cce98 | pubmed | probe | 16 atoms | 2 | 8 |
| f721688bef53 | pubmed | probe | text smoothed 1 | 2 | 8 |
| dd64f38f98af | pubmed | probe | text smoothed 2 | 2 | 8 |
| 6dc688663c28 | pubmed | probe | text smoothed 4 | 2 | 8 |
| 680cd9d4dd3b | pubmed | probe | text smoothed 2 with 16 atoms | 2 | 8 |
| 0f28433ed4d7 | pubmed | probe | n-HDP | 2 | 9 |
| 6f0752c33b9f | pubmed | probe | HDP | 2 | 9 |
| c99ae0fc67b2 | pubmed | probe | n-HDP from DP | 2 | 9 |
| e41a4e32618d | pubmed | probe | Louvain | 2 | 9 |
| 091d52cb7af2 | pubmed | probe | random | 2 | 9 |
| 435a75cc793e | pubmed | probe | text smoothed 1 | 2 | 9 |
| 6258491cb211 | pubmed | probe | text smoothed 2 | 2 | 9 |
| bef77549362f | pubmed | probe | text smoothed 4 | 2 | 9 |
| 3b1734bd050a | pubmed | probe | text smoothed 2 with 16 atoms | 2 | 9 |
| c4bcb9f05b93 | photo | probe | n-HDP | 2 | 0 |
| 3fb3276f53e7 | photo | probe | HDP | 2 | 0 |
| ef915f122d1c | photo | probe | n-HDP from DP | 2 | 0 |
| 6969d522945e | photo | probe | Louvain | 2 | 0 |
| c8671cad0b69 | photo | probe | random | 2 | 0 |
| c03f607dea7d | photo | probe | 16 atoms | 2 | 0 |
| 2a6445390516 | photo | probe | text smoothed 1 | 2 | 0 |
| 4fff6458c8d6 | photo | probe | text smoothed 2 | 2 | 0 |
| 3a0b63d2a8c5 | photo | probe | text smoothed 2 with 16 atoms | 2 | 0 |
| 5a78ff9b7e47 | photo | probe | n-HDP | 2 | 1 |
| 70da95eb50be | photo | probe | HDP | 2 | 1 |
| 04e47faadc50 | photo | probe | n-HDP from DP | 2 | 1 |
| 26b2321ce6af | photo | probe | Louvain | 2 | 1 |
| d34600fd42a5 | photo | probe | random | 2 | 1 |
| 77f4609428fe | photo | probe | 16 atoms | 2 | 1 |
| ea20827be5a7 | photo | probe | text smoothed 1 | 2 | 1 |
| 85b51165e1cf | photo | probe | text smoothed 2 | 2 | 1 |
| 1df7867b737a | photo | probe | text smoothed 4 | 2 | 1 |
| c67fc2416aff | photo | probe | text smoothed 2 with 16 atoms | 2 | 1 |
| 2992ee0beb72 | photo | probe | n-HDP | 2 | 2 |
| 960b6766f2ff | photo | probe | n-HDP from DP | 2 | 2 |
| 354ef9843f2f | photo | probe | Louvain | 2 | 2 |
| 89c6eda21e61 | photo | probe | random | 2 | 2 |
| bde4a8b25011 | photo | probe | 16 atoms | 2 | 2 |
| a8365c1779f6 | photo | probe | text smoothed 1 | 2 | 2 |
| 3fcc37917601 | photo | probe | text smoothed 2 | 2 | 2 |
| f50898f2c425 | photo | probe | text smoothed 4 | 2 | 2 |
| 17e2952d08f4 | photo | probe | text smoothed 2 with 16 atoms | 2 | 2 |
| 60669fab0951 | photo | probe | n-HDP | 2 | 3 |
| dbb0cb791552 | photo | probe | HDP | 2 | 3 |
| f10f695dcd0e | photo | probe | n-HDP from DP | 2 | 3 |
| 39e9a05600c0 | photo | probe | Louvain | 2 | 3 |
| 0ebec0fa9479 | photo | probe | 16 atoms | 2 | 3 |
| 5a0c0f618492 | photo | probe | text smoothed 1 | 2 | 3 |
| a19a1c199b9d | photo | probe | text smoothed 2 | 2 | 3 |
| 02e0d08e090b | photo | probe | text smoothed 4 | 2 | 3 |
| dbe0d113e52e | photo | probe | text smoothed 2 with 16 atoms | 2 | 3 |
| 757f3c9b79de | photo | probe | n-HDP | 2 | 4 |
| a5b3fed4a492 | photo | probe | HDP | 2 | 4 |
| 7f51a8ebc1d8 | photo | probe | n-HDP from DP | 2 | 4 |
| 634f4d568e33 | photo | probe | Louvain | 2 | 4 |
| fa594c80d481 | photo | probe | random | 2 | 4 |
| cdc0912b9b41 | photo | probe | 16 atoms | 2 | 4 |
| 4feadb3f6bec | photo | probe | text smoothed 1 | 2 | 4 |
| d418b7a4e63e | photo | probe | text smoothed 4 | 2 | 4 |
| f3afd3f20a39 | photo | probe | text smoothed 2 with 16 atoms | 2 | 4 |
| 7fb8e1b55ea9 | photo | probe | n-HDP | 2 | 5 |
| 4d3d351f9d8f | photo | probe | HDP | 2 | 5 |
| 14e7ac154ecf | photo | probe | n-HDP from DP | 2 | 5 |
| 1679c291f9b1 | photo | probe | Louvain | 2 | 5 |
| addcd4fbbe19 | photo | probe | random | 2 | 5 |
| 28e9c9569ad0 | photo | probe | 16 atoms | 2 | 5 |
| 5c5094cd26bd | photo | probe | text smoothed 1 | 2 | 5 |
| 4b75b5e6caab | photo | probe | text smoothed 2 | 2 | 5 |
| 98a2e357fe9f | photo | probe | text smoothed 4 | 2 | 5 |
| db0be9289ae1 | photo | probe | text smoothed 2 with 16 atoms | 2 | 5 |
| fbc516455021 | photo | probe | HDP | 2 | 6 |
| 77d41e3edb2d | photo | probe | n-HDP from DP | 2 | 6 |
| 942ff94c497c | photo | probe | Louvain | 2 | 6 |
| 07ec888bc303 | photo | probe | random | 2 | 6 |
| 426b3480fdf1 | photo | probe | 16 atoms | 2 | 6 |
| d2e9d6cbf16c | photo | probe | text smoothed 1 | 2 | 6 |
| 9e19ca5ee5f9 | photo | probe | text smoothed 2 | 2 | 6 |
| 7e8c219df1ec | photo | probe | text smoothed 4 | 2 | 6 |
| 711fa0ac9ca5 | photo | probe | text smoothed 2 with 16 atoms | 2 | 6 |
| cbcf89da695c | photo | probe | n-HDP | 2 | 7 |
| 9bca2dcd53b5 | photo | probe | HDP | 2 | 7 |
| 48ceede00f9b | photo | probe | n-HDP from DP | 2 | 7 |
| d68a8187ef57 | photo | probe | random | 2 | 7 |
| 83d792f18b73 | photo | probe | 16 atoms | 2 | 7 |
| a90d4cf88d16 | photo | probe | text smoothed 1 | 2 | 7 |
| 0a353a93e869 | photo | probe | text smoothed 2 | 2 | 7 |
| a37bc83543c3 | photo | probe | text smoothed 4 | 2 | 7 |
| 2bbdad244ff4 | photo | probe | text smoothed 2 with 16 atoms | 2 | 7 |
| 1a91efe7c592 | photo | probe | n-HDP | 2 | 8 |
| ac376db4839b | photo | probe | HDP | 2 | 8 |
| 362d81360b82 | photo | probe | n-HDP from DP | 2 | 8 |
| 4943f77b2fb6 | photo | probe | Louvain | 2 | 8 |
| 94d36491328c | photo | probe | random | 2 | 8 |
| f599fa4cea7f | photo | probe | 16 atoms | 2 | 8 |
| be69ac53e08e | photo | probe | text smoothed 2 | 2 | 8 |
| c0e5eacffb69 | photo | probe | text smoothed 4 | 2 | 8 |
| e0b6a2312351 | photo | probe | text smoothed 2 with 16 atoms | 2 | 8 |
| 80aed03c09a0 | photo | probe | n-HDP | 2 | 9 |
| 3731180bd405 | photo | probe | HDP | 2 | 9 |
| c7cfc8a9535e | photo | probe | n-HDP from DP | 2 | 9 |
| 813433ec9528 | photo | probe | Louvain | 2 | 9 |
| 8d5104852e5e | photo | probe | random | 2 | 9 |
| f07ee2cd1ed7 | photo | probe | 16 atoms | 2 | 9 |
| d71cfa5327eb | photo | probe | text smoothed 1 | 2 | 9 |
| 37f6bfcbd508 | photo | probe | text smoothed 2 | 2 | 9 |
| aeaccfa529bf | photo | probe | text smoothed 4 | 2 | 9 |
