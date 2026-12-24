# tag_communities

Sweep `configs/tag_communities.toml`: 640 runs expected, 608 completed, 0 failed, 32 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 08528dcac7cd2615ffc73e2087b84b7cc06d1adc

## test (accuracy in %)

**test**

| tag | tag+community_size=10 | tag+community_size=30 | tag+community_size=300 | tag+community_size=1000 |
|---|---|---|---|---|
| appnp | 85.14 ± 0.65 (n=10) | 87.93 ± 0.47 (n=10) | 75.81 ± 1.72 (n=10) | 59.32 ± 1.01 (n=10) |
| appnp+cosine | 86.61 ± 0.63 (n=10) | 88.69 ± 0.61 (n=10) | 76.08 ± 1.78 (n=10) | 59.27 ± 1.23 (n=10) |
| appnp+gate | 88.81 ± 0.40 (n=10) | 89.86 ± 0.42 (n=10) | 76.86 ± 1.77 (n=10) | 59.89 ± 1.20 (n=10) |
| gat | 82.44 ± 0.73 (n=10) | 84.42 ± 0.67 (n=10) | 67.70 ± 2.20 (n=10) | 43.99 ± 1.38 (n=10) |
| gcn | 84.08 ± 0.51 (n=10) | 85.83 ± 0.45 (n=10) | 69.70 ± 2.13 (n=10) | 47.06 ± 1.74 (n=10) |
| gcn+cosine | 86.20 ± 0.58 (n=10) | 87.08 ± 0.30 (n=10) | 73.13 ± 1.83 (n=10) | 53.90 ± 1.72 (n=10) |
| gcn+gate | 88.53 ± 0.40 (n=10) | 88.71 ± 0.40 (n=10) | 74.56 ± 1.86 (n=10) | 55.06 ± 1.52 (n=10) |
| gcnii | 82.94 ± 1.18 (n=8) | 85.06 ± 0.66 (n=8) | 72.82 ± 2.21 (n=8) | 56.01 ± 1.49 (n=8) |
| gcnii+cosine | 81.60 ± 1.09 (n=8) | 84.35 ± 0.69 (n=8) | 73.02 ± 2.08 (n=8) | 58.97 ± 1.18 (n=8) |
| gcnii+gate | 83.58 ± 0.79 (n=8) | 86.37 ± 0.59 (n=8) | 73.86 ± 1.66 (n=8) | 59.91 ± 1.43 (n=8) |
| mlp | 56.36 ± 1.41 (n=8) | 55.98 ± 1.42 (n=8) | 56.08 ± 1.46 (n=8) | 56.23 ± 1.08 (n=8) |
| nhdp | 84.11 ± 0.96 (n=10) | 83.76 ± 1.18 (n=10) | 67.83 ± 1.98 (n=10) | 48.32 ± 1.91 (n=10) |
| nhdp-published | 79.91 ± 1.11 (n=10) | 79.68 ± 0.75 (n=10) | 67.30 ± 1.73 (n=10) | 51.20 ± 1.17 (n=10) |
| sgc | 76.64 ± 0.90 (n=10) | 80.41 ± 0.71 (n=10) | 61.69 ± 2.66 (n=10) | 37.30 ± 1.85 (n=10) |
| sgc+cosine | 80.45 ± 0.74 (n=10) | 83.26 ± 0.58 (n=10) | 66.76 ± 2.25 (n=10) | 43.06 ± 1.94 (n=10) |
| sgc+gate | 83.97 ± 0.64 (n=10) | 85.64 ± 0.38 (n=10) | 68.77 ± 2.21 (n=10) | 44.75 ± 1.80 (n=10) |

## test_macro_f1 (macro-F1 in %)

**test_macro_f1**

| tag | tag+community_size=10 | tag+community_size=30 | tag+community_size=300 | tag+community_size=1000 |
|---|---|---|---|---|
| appnp | 84.83 ± 0.64 (n=10) | 87.62 ± 0.53 (n=10) | 74.30 ± 1.69 (n=10) | 57.58 ± 1.04 (n=10) |
| appnp+cosine | 86.33 ± 0.61 (n=10) | 88.36 ± 0.68 (n=10) | 74.51 ± 1.83 (n=10) | 57.52 ± 1.25 (n=10) |
| appnp+gate | 88.54 ± 0.39 (n=10) | 89.57 ± 0.44 (n=10) | 75.30 ± 1.78 (n=10) | 58.15 ± 1.31 (n=10) |
| gat | 82.14 ± 0.66 (n=10) | 84.13 ± 0.73 (n=10) | 65.27 ± 2.40 (n=10) | 40.82 ± 1.56 (n=10) |
| gcn | 83.85 ± 0.51 (n=10) | 85.51 ± 0.50 (n=10) | 67.63 ± 2.23 (n=10) | 44.77 ± 1.68 (n=10) |
| gcn+cosine | 85.89 ± 0.59 (n=10) | 86.72 ± 0.33 (n=10) | 71.35 ± 1.93 (n=10) | 52.18 ± 1.59 (n=10) |
| gcn+gate | 88.19 ± 0.43 (n=10) | 88.32 ± 0.37 (n=10) | 72.68 ± 1.92 (n=10) | 53.07 ± 1.52 (n=10) |
| gcnii | 82.61 ± 1.32 (n=8) | 84.72 ± 0.64 (n=8) | 71.06 ± 2.20 (n=8) | 54.12 ± 1.94 (n=8) |
| gcnii+cosine | 81.14 ± 1.01 (n=8) | 83.90 ± 0.71 (n=8) | 71.54 ± 2.10 (n=8) | 57.53 ± 1.35 (n=8) |
| gcnii+gate | 83.18 ± 0.91 (n=8) | 85.91 ± 0.61 (n=8) | 72.36 ± 1.70 (n=8) | 58.32 ± 1.41 (n=8) |
| mlp | 55.27 ± 1.50 (n=8) | 54.98 ± 1.47 (n=8) | 55.29 ± 1.38 (n=8) | 55.24 ± 1.13 (n=8) |
| nhdp | 83.67 ± 0.92 (n=10) | 83.36 ± 1.08 (n=10) | 66.13 ± 2.14 (n=10) | 46.52 ± 1.81 (n=10) |
| nhdp-published | 79.36 ± 1.18 (n=10) | 79.17 ± 0.79 (n=10) | 65.73 ± 1.76 (n=10) | 49.06 ± 1.24 (n=10) |
| sgc | 76.03 ± 0.97 (n=10) | 79.88 ± 0.71 (n=10) | 59.42 ± 2.69 (n=10) | 35.64 ± 1.79 (n=10) |
| sgc+cosine | 79.92 ± 0.76 (n=10) | 82.73 ± 0.55 (n=10) | 64.60 ± 2.29 (n=10) | 40.99 ± 1.77 (n=10) |
| sgc+gate | 83.35 ± 0.67 (n=10) | 85.16 ± 0.42 (n=10) | 66.62 ± 2.18 (n=10) | 42.52 ± 1.76 (n=10) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| f85b610c92f7 | tag+community_size=10 | gcnii | gcnii+gate | 16 | 1 |
| aac8cd212307 | tag+community_size=10 | gcnii | gcnii+cosine | 16 | 2 |
| 759e95a90e04 | tag+community_size=10 | gcnii | gcnii | 8 | 3 |
| 55cccfc682c0 | tag+community_size=10 | mlp | mlp | 2 | 4 |
| 111682418e73 | tag+community_size=10 | gcnii | gcnii+gate | 16 | 6 |
| ec62e81e20cc | tag+community_size=10 | gcnii | gcnii+cosine | 16 | 7 |
| 2675e90d6163 | tag+community_size=10 | gcnii | gcnii | 8 | 8 |
| 0afb65e58fcf | tag+community_size=10 | mlp | mlp | 2 | 9 |
| 0be2ce75c0ff | tag+community_size=30 | gcnii | gcnii+gate | 16 | 1 |
| 5ee2cc76d226 | tag+community_size=30 | gcnii | gcnii+cosine | 16 | 2 |
| 8aeeb189f934 | tag+community_size=30 | gcnii | gcnii | 8 | 3 |
| 3ca3ecdaf160 | tag+community_size=30 | mlp | mlp | 2 | 4 |
| 771bf81dbb6f | tag+community_size=30 | gcnii | gcnii+gate | 16 | 6 |
| 4409021d01ff | tag+community_size=30 | gcnii | gcnii+cosine | 16 | 7 |
| 499d68de3eb7 | tag+community_size=30 | gcnii | gcnii | 8 | 8 |
| 0aa5fd0cf6de | tag+community_size=30 | mlp | mlp | 2 | 9 |
| 1536c8f47106 | tag+community_size=300 | gcnii | gcnii+gate | 16 | 1 |
| 5fcb5b7abaf4 | tag+community_size=300 | gcnii | gcnii+cosine | 16 | 2 |
| 2fce64aa5935 | tag+community_size=300 | gcnii | gcnii | 8 | 3 |
| 5b410178785a | tag+community_size=300 | mlp | mlp | 2 | 4 |
| f3b4945c3469 | tag+community_size=300 | gcnii | gcnii+gate | 16 | 6 |
| 16c73de36437 | tag+community_size=300 | gcnii | gcnii+cosine | 16 | 7 |
| 21650ed4da18 | tag+community_size=300 | gcnii | gcnii | 8 | 8 |
| 3f57b51b3743 | tag+community_size=300 | mlp | mlp | 2 | 9 |
| f435ba3e6875 | tag+community_size=1000 | gcnii | gcnii+gate | 16 | 1 |
| 197ae1825604 | tag+community_size=1000 | gcnii | gcnii+cosine | 16 | 2 |
| 78a847dff691 | tag+community_size=1000 | gcnii | gcnii | 8 | 3 |
| 8a8941f8da12 | tag+community_size=1000 | mlp | mlp | 2 | 4 |
| f02d4ec4e881 | tag+community_size=1000 | gcnii | gcnii+gate | 16 | 6 |
| e411ad23ab0d | tag+community_size=1000 | gcnii | gcnii+cosine | 16 | 7 |
| 7121b0c2210f | tag+community_size=1000 | gcnii | gcnii | 8 | 8 |
| f6433767ee06 | tag+community_size=1000 | mlp | mlp | 2 | 9 |
