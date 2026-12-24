# tag_imbalance

Sweep `configs/tag_imbalance.toml`: 640 runs expected, 544 completed, 0 failed, 96 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 08528dcac7cd2615ffc73e2087b84b7cc06d1adc

## test_macro_f1 (macro-F1 in %)

**test_macro_f1**

| tag | tag+imbalance=1 | tag+imbalance=10 | tag+imbalance=30 | tag+imbalance=100 |
|---|---|---|---|---|
| appnp | 85.50 ± 1.24 (n=8) | 77.10 ± 2.90 (n=8) | 63.81 ± 3.46 (n=8) | 53.06 ± 4.02 (n=8) |
| appnp+cosine | 85.93 ± 1.10 (n=8) | 78.14 ± 2.75 (n=8) | 63.55 ± 1.68 (n=8) | 52.28 ± 3.46 (n=8) |
| appnp+gate | 86.91 ± 1.10 (n=8) | 78.95 ± 2.55 (n=8) | 67.62 ± 3.39 (n=8) | 54.64 ± 3.75 (n=8) |
| gat | 81.09 ± 1.76 (n=8) | 39.99 ± 3.47 (n=8) | 30.84 ± 1.84 (n=8) | 26.22 ± 2.42 (n=8) |
| gcn | 82.34 ± 1.26 (n=10) | 70.75 ± 2.73 (n=10) | 54.26 ± 1.59 (n=10) | 44.66 ± 1.99 (n=10) |
| gcn+cosine | 83.81 ± 1.09 (n=10) | 71.06 ± 2.31 (n=10) | 54.21 ± 1.56 (n=10) | 45.11 ± 2.22 (n=10) |
| gcn+gate | 85.18 ± 1.03 (n=10) | 74.04 ± 2.37 (n=10) | 56.84 ± 1.82 (n=10) | 47.51 ± 2.15 (n=10) |
| gcnii | 82.79 ± 1.33 (n=6) | 70.55 ± 5.07 (n=6) | 59.17 ± 1.32 (n=6) | 49.32 ± 2.20 (n=6) |
| gcnii+cosine | 81.81 ± 1.87 (n=6) | 72.56 ± 1.35 (n=6) | 56.42 ± 1.75 (n=6) | 48.71 ± 3.92 (n=6) |
| gcnii+gate | 83.73 ± 1.97 (n=6) | 72.35 ± 2.98 (n=6) | 60.80 ± 2.65 (n=6) | 49.23 ± 2.78 (n=6) |
| mlp | 56.72 ± 1.90 (n=6) | 37.49 ± 1.72 (n=6) | 30.34 ± 2.34 (n=6) | 24.93 ± 2.04 (n=6) |
| nhdp | 80.39 ± 1.23 (n=10) | 71.31 ± 1.93 (n=10) | 56.85 ± 1.97 (n=10) | 47.22 ± 2.37 (n=10) |
| nhdp-published | 75.67 ± 1.34 (n=10) | 70.87 ± 1.91 (n=10) | 59.08 ± 2.37 (n=10) | 48.37 ± 2.01 (n=10) |
| sgc | 77.02 ± 1.77 (n=10) | 64.31 ± 2.45 (n=10) | 50.94 ± 1.92 (n=10) | 41.43 ± 2.71 (n=10) |
| sgc+cosine | 79.62 ± 1.46 (n=10) | 61.26 ± 2.93 (n=10) | 46.53 ± 1.14 (n=10) | 33.00 ± 7.60 (n=10) |
| sgc+gate | 81.60 ± 1.36 (n=10) | 66.44 ± 3.17 (n=10) | 50.63 ± 1.65 (n=10) | 35.77 ± 8.66 (n=10) |

## test (accuracy in %)

**test**

| tag | tag+imbalance=1 | tag+imbalance=10 | tag+imbalance=30 | tag+imbalance=100 |
|---|---|---|---|---|
| appnp | 85.50 ± 1.24 (n=8) | 84.36 ± 1.15 (n=8) | 83.54 ± 1.04 (n=8) | 85.15 ± 1.02 (n=8) |
| appnp+cosine | 85.95 ± 1.11 (n=8) | 85.10 ± 1.55 (n=8) | 83.87 ± 0.83 (n=8) | 84.88 ± 1.04 (n=8) |
| appnp+gate | 86.92 ± 1.11 (n=8) | 85.68 ± 1.37 (n=8) | 85.58 ± 1.07 (n=8) | 86.65 ± 0.98 (n=8) |
| gat | 81.16 ± 1.76 (n=8) | 66.08 ± 3.08 (n=8) | 67.49 ± 1.76 (n=8) | 70.94 ± 1.90 (n=8) |
| gcn | 82.38 ± 1.27 (n=10) | 80.70 ± 1.26 (n=10) | 79.74 ± 0.65 (n=10) | 81.41 ± 0.91 (n=10) |
| gcn+cosine | 83.83 ± 1.09 (n=10) | 81.54 ± 1.21 (n=10) | 80.92 ± 0.76 (n=10) | 82.77 ± 1.02 (n=10) |
| gcn+gate | 85.18 ± 1.04 (n=10) | 83.53 ± 1.38 (n=10) | 82.71 ± 0.68 (n=10) | 84.18 ± 0.94 (n=10) |
| gcnii | 82.82 ± 1.34 (n=6) | 80.48 ± 2.40 (n=6) | 81.01 ± 1.25 (n=6) | 83.64 ± 1.46 (n=6) |
| gcnii+cosine | 81.79 ± 1.90 (n=6) | 81.80 ± 1.25 (n=6) | 81.01 ± 1.25 (n=6) | 82.95 ± 1.88 (n=6) |
| gcnii+gate | 83.72 ± 2.02 (n=6) | 81.69 ± 1.50 (n=6) | 82.71 ± 1.16 (n=6) | 84.45 ± 1.93 (n=6) |
| mlp | 56.66 ± 1.89 (n=6) | 55.83 ± 1.44 (n=6) | 60.78 ± 1.69 (n=6) | 64.32 ± 2.01 (n=6) |
| nhdp | 80.34 ± 1.22 (n=10) | 80.95 ± 1.33 (n=10) | 81.08 ± 0.90 (n=10) | 83.30 ± 1.02 (n=10) |
| nhdp-published | 75.59 ± 1.36 (n=10) | 78.94 ± 1.15 (n=10) | 80.45 ± 0.93 (n=10) | 82.32 ± 0.89 (n=10) |
| sgc | 77.07 ± 1.78 (n=10) | 76.14 ± 1.63 (n=10) | 76.19 ± 0.65 (n=10) | 78.22 ± 1.28 (n=10) |
| sgc+cosine | 79.65 ± 1.46 (n=10) | 76.42 ± 1.62 (n=10) | 76.01 ± 0.69 (n=10) | 73.43 ± 6.80 (n=10) |
| sgc+gate | 81.61 ± 1.37 (n=10) | 79.29 ± 1.74 (n=10) | 78.71 ± 0.89 (n=10) | 75.64 ± 7.31 (n=10) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| c674b79f0327 | tag+imbalance=1 | gcnii | gcnii+cosine | 16 | 0 |
| c368c9ad604c | tag+imbalance=1 | appnp | appnp+gate | 8 | 1 |
| 5c0bed9a750d | tag+imbalance=1 | gcnii | gcnii+gate | 16 | 1 |
| 32d35b994f31 | tag+imbalance=1 | gcnii | gcnii | 8 | 1 |
| 8e264f2a3785 | tag+imbalance=1 | appnp | appnp+cosine | 8 | 2 |
| 85395eab20d5 | tag+imbalance=1 | gcnii | gcnii+cosine | 16 | 2 |
| cbbcd36c5deb | tag+imbalance=1 | mlp | mlp | 2 | 2 |
| 5aa139a927bc | tag+imbalance=1 | appnp | appnp | 8 | 3 |
| 5507d8de86af | tag+imbalance=1 | gcnii | gcnii | 8 | 3 |
| a1f8c5c45cd2 | tag+imbalance=1 | gcnii | gcnii+gate | 16 | 4 |
| 95f36f39c2c2 | tag+imbalance=1 | gat | gat | 2 | 4 |
| 6c97b2bbbfa6 | tag+imbalance=1 | mlp | mlp | 2 | 4 |
| 196b594e5b50 | tag+imbalance=1 | gcnii | gcnii+cosine | 16 | 5 |
| 51a2373d4b83 | tag+imbalance=1 | appnp | appnp+gate | 8 | 6 |
| 37256355aef4 | tag+imbalance=1 | gcnii | gcnii+gate | 16 | 6 |
| a672c5fe0bec | tag+imbalance=1 | gcnii | gcnii | 8 | 6 |
| 4e4dad8f358a | tag+imbalance=1 | appnp | appnp+cosine | 8 | 7 |
| 678befa7113d | tag+imbalance=1 | gcnii | gcnii+cosine | 16 | 7 |
| 273984fd841d | tag+imbalance=1 | mlp | mlp | 2 | 7 |
| 134ff8738c1e | tag+imbalance=1 | appnp | appnp | 8 | 8 |
| 9e6294b987f1 | tag+imbalance=1 | gcnii | gcnii | 8 | 8 |
| a29025408c3a | tag+imbalance=1 | gcnii | gcnii+gate | 16 | 9 |
| ca3c62180365 | tag+imbalance=1 | gat | gat | 2 | 9 |
| 1eebae2a9489 | tag+imbalance=1 | mlp | mlp | 2 | 9 |
| c8db47c73c24 | tag+imbalance=10 | gcnii | gcnii+cosine | 16 | 0 |
| e246246c7e0e | tag+imbalance=10 | appnp | appnp+gate | 8 | 1 |
| 5f51b702aa4c | tag+imbalance=10 | gcnii | gcnii+gate | 16 | 1 |
| 68303129a97d | tag+imbalance=10 | gcnii | gcnii | 8 | 1 |
| 2e2f95f8fc41 | tag+imbalance=10 | appnp | appnp+cosine | 8 | 2 |
| 1325f56104f5 | tag+imbalance=10 | gcnii | gcnii+cosine | 16 | 2 |
| 4dfcc53053f9 | tag+imbalance=10 | mlp | mlp | 2 | 2 |
| 4b85c5d7e76e | tag+imbalance=10 | appnp | appnp | 8 | 3 |
| bd36b9435bb2 | tag+imbalance=10 | gcnii | gcnii | 8 | 3 |
| 5a74812c41e5 | tag+imbalance=10 | gcnii | gcnii+gate | 16 | 4 |
| 6a879f3aeca3 | tag+imbalance=10 | gat | gat | 2 | 4 |
| 9fce7676e966 | tag+imbalance=10 | mlp | mlp | 2 | 4 |
| 537fe9f56ce3 | tag+imbalance=10 | gcnii | gcnii+cosine | 16 | 5 |
| fdda28657c12 | tag+imbalance=10 | appnp | appnp+gate | 8 | 6 |
| d276ee82633b | tag+imbalance=10 | gcnii | gcnii+gate | 16 | 6 |
| 2e84a2217c2b | tag+imbalance=10 | gcnii | gcnii | 8 | 6 |
| 6c016729c721 | tag+imbalance=10 | appnp | appnp+cosine | 8 | 7 |
| fb786a9bdc1f | tag+imbalance=10 | gcnii | gcnii+cosine | 16 | 7 |
| d97c1a5a3046 | tag+imbalance=10 | mlp | mlp | 2 | 7 |
| 619dd9359f5a | tag+imbalance=10 | appnp | appnp | 8 | 8 |
| 9eb9b1ac5202 | tag+imbalance=10 | gcnii | gcnii | 8 | 8 |
| 87df38be1fbd | tag+imbalance=10 | gcnii | gcnii+gate | 16 | 9 |
| 8234ed16bb7b | tag+imbalance=10 | gat | gat | 2 | 9 |
| 698ee5d95b51 | tag+imbalance=10 | mlp | mlp | 2 | 9 |
| 1638ab3cdab0 | tag+imbalance=30 | gcnii | gcnii+cosine | 16 | 0 |
| 0c59affc66b8 | tag+imbalance=30 | appnp | appnp+gate | 8 | 1 |
| 684499ea071c | tag+imbalance=30 | gcnii | gcnii+gate | 16 | 1 |
| c1df772a6ecd | tag+imbalance=30 | gcnii | gcnii | 8 | 1 |
| 6454cd899354 | tag+imbalance=30 | appnp | appnp+cosine | 8 | 2 |
| 28d431854904 | tag+imbalance=30 | gcnii | gcnii+cosine | 16 | 2 |
| 6e3492270670 | tag+imbalance=30 | mlp | mlp | 2 | 2 |
| 89bddfc50bed | tag+imbalance=30 | appnp | appnp | 8 | 3 |
| 840d54f98c87 | tag+imbalance=30 | gcnii | gcnii | 8 | 3 |
| 6b688068b1aa | tag+imbalance=30 | gcnii | gcnii+gate | 16 | 4 |
| dfd5d28873f5 | tag+imbalance=30 | gat | gat | 2 | 4 |
| fc02e9869ffa | tag+imbalance=30 | mlp | mlp | 2 | 4 |
| fdb2b464b35b | tag+imbalance=30 | gcnii | gcnii+cosine | 16 | 5 |
| 9096049e9fdd | tag+imbalance=30 | appnp | appnp+gate | 8 | 6 |
| 140298008cc8 | tag+imbalance=30 | gcnii | gcnii+gate | 16 | 6 |
| 3c788c00235c | tag+imbalance=30 | gcnii | gcnii | 8 | 6 |
| 06b7e7edc11d | tag+imbalance=30 | appnp | appnp+cosine | 8 | 7 |
| dc24a7604942 | tag+imbalance=30 | gcnii | gcnii+cosine | 16 | 7 |
| 626f870bb53b | tag+imbalance=30 | mlp | mlp | 2 | 7 |
| 88ea850b257c | tag+imbalance=30 | appnp | appnp | 8 | 8 |
| 066e164dbbb4 | tag+imbalance=30 | gcnii | gcnii | 8 | 8 |
| c3c9d98c0138 | tag+imbalance=30 | gcnii | gcnii+gate | 16 | 9 |
| 1be5bf684cbc | tag+imbalance=30 | gat | gat | 2 | 9 |
| e78f5dcbc0d1 | tag+imbalance=30 | mlp | mlp | 2 | 9 |
| aeb82698c0ca | tag+imbalance=100 | gcnii | gcnii+cosine | 16 | 0 |
| d41c4cbbe527 | tag+imbalance=100 | appnp | appnp+gate | 8 | 1 |
| 3771c488058e | tag+imbalance=100 | gcnii | gcnii+gate | 16 | 1 |
| c9d038efd1a3 | tag+imbalance=100 | gcnii | gcnii | 8 | 1 |
| 52be806a8d29 | tag+imbalance=100 | appnp | appnp+cosine | 8 | 2 |
| 2d6f87acde50 | tag+imbalance=100 | gcnii | gcnii+cosine | 16 | 2 |
| bc7944ac26aa | tag+imbalance=100 | mlp | mlp | 2 | 2 |
| c36628d488e7 | tag+imbalance=100 | appnp | appnp | 8 | 3 |
| 1813f09a7e5f | tag+imbalance=100 | gcnii | gcnii | 8 | 3 |
| a42688f3c113 | tag+imbalance=100 | gcnii | gcnii+gate | 16 | 4 |
| 3a9d807a6f93 | tag+imbalance=100 | gat | gat | 2 | 4 |
| be6c17b988e4 | tag+imbalance=100 | mlp | mlp | 2 | 4 |
| 2be16c3e0ed9 | tag+imbalance=100 | gcnii | gcnii+cosine | 16 | 5 |
| 7e8bf6b3e923 | tag+imbalance=100 | appnp | appnp+gate | 8 | 6 |
| df939cbc206b | tag+imbalance=100 | gcnii | gcnii+gate | 16 | 6 |
| ad3238c6bb54 | tag+imbalance=100 | gcnii | gcnii | 8 | 6 |
| 045784b6b24d | tag+imbalance=100 | appnp | appnp+cosine | 8 | 7 |
| 4fb4607e0d43 | tag+imbalance=100 | gcnii | gcnii+cosine | 16 | 7 |
| 20f6502702fb | tag+imbalance=100 | mlp | mlp | 2 | 7 |
| 6d9611b6c38a | tag+imbalance=100 | appnp | appnp | 8 | 8 |
| 568b003b3b69 | tag+imbalance=100 | gcnii | gcnii | 8 | 8 |
| 67b9ad272314 | tag+imbalance=100 | gcnii | gcnii+gate | 16 | 9 |
| c7c77ac81987 | tag+imbalance=100 | gat | gat | 2 | 9 |
| a7b135275c7f | tag+imbalance=100 | mlp | mlp | 2 | 9 |
