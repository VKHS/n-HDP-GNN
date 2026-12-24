# tag_topics

Sweep `configs/tag_topics.toml`: 640 runs expected, 608 completed, 0 failed, 32 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 08528dcac7cd2615ffc73e2087b84b7cc06d1adc

## test (accuracy in %)

**test**

| tag | tag+topics_per_class=1 | tag+topics_per_class=2 | tag+topics_per_class=8 | tag+topics_per_class=16 |
|---|---|---|---|---|
| appnp | 91.19 ± 0.28 (n=10) | 88.99 ± 0.70 (n=10) | 78.19 ± 1.29 (n=10) | 66.98 ± 1.10 (n=10) |
| appnp+cosine | 90.86 ± 0.33 (n=10) | 89.09 ± 0.66 (n=10) | 79.20 ± 1.18 (n=10) | 68.02 ± 1.17 (n=10) |
| appnp+gate | 91.64 ± 0.25 (n=10) | 89.80 ± 0.66 (n=10) | 80.45 ± 1.11 (n=10) | 69.26 ± 1.06 (n=10) |
| gat | 86.30 ± 0.57 (n=10) | 84.27 ± 0.91 (n=10) | 73.63 ± 1.36 (n=10) | 60.45 ± 1.55 (n=10) |
| gcn | 87.68 ± 0.59 (n=10) | 85.53 ± 0.87 (n=10) | 75.09 ± 1.14 (n=10) | 61.84 ± 1.58 (n=10) |
| gcn+cosine | 90.17 ± 0.29 (n=10) | 87.83 ± 0.76 (n=10) | 76.31 ± 1.10 (n=10) | 64.04 ± 1.64 (n=10) |
| gcn+gate | 91.14 ± 0.24 (n=10) | 89.12 ± 0.65 (n=10) | 77.92 ± 1.14 (n=10) | 65.83 ± 1.36 (n=10) |
| gcnii | 89.42 ± 0.53 (n=8) | 86.54 ± 0.87 (n=8) | 74.73 ± 0.90 (n=8) | 63.54 ± 0.95 (n=8) |
| gcnii+cosine | 90.66 ± 0.43 (n=8) | 87.09 ± 0.79 (n=8) | 74.00 ± 1.52 (n=8) | 62.51 ± 1.61 (n=8) |
| gcnii+gate | 91.16 ± 0.60 (n=8) | 87.89 ± 0.97 (n=8) | 74.84 ± 1.48 (n=8) | 63.34 ± 1.37 (n=8) |
| mlp | 70.25 ± 1.55 (n=8) | 62.45 ± 1.75 (n=8) | 52.20 ± 1.26 (n=8) | 49.41 ± 1.50 (n=8) |
| nhdp | 88.31 ± 0.71 (n=10) | 85.61 ± 0.93 (n=10) | 70.13 ± 1.25 (n=10) | 56.69 ± 1.41 (n=10) |
| nhdp-published | 85.56 ± 0.79 (n=10) | 81.90 ± 0.89 (n=10) | 68.49 ± 2.17 (n=10) | 57.04 ± 1.28 (n=10) |
| sgc | 84.67 ± 0.75 (n=10) | 81.71 ± 1.07 (n=10) | 64.59 ± 1.37 (n=10) | 48.22 ± 1.69 (n=10) |
| sgc+cosine | 86.73 ± 0.69 (n=10) | 84.63 ± 0.75 (n=10) | 68.05 ± 1.20 (n=10) | 52.43 ± 1.71 (n=10) |
| sgc+gate | 88.58 ± 0.41 (n=10) | 86.32 ± 0.67 (n=10) | 71.26 ± 1.21 (n=10) | 55.79 ± 1.29 (n=10) |

## test_macro_f1 (macro-F1 in %)

**test_macro_f1**

| tag | tag+topics_per_class=1 | tag+topics_per_class=2 | tag+topics_per_class=8 | tag+topics_per_class=16 |
|---|---|---|---|---|
| appnp | 91.00 ± 0.34 (n=10) | 88.45 ± 0.83 (n=10) | 76.82 ± 1.40 (n=10) | 64.84 ± 1.15 (n=10) |
| appnp+cosine | 90.63 ± 0.39 (n=10) | 88.53 ± 0.74 (n=10) | 77.87 ± 1.33 (n=10) | 66.00 ± 1.21 (n=10) |
| appnp+gate | 91.45 ± 0.28 (n=10) | 89.24 ± 0.74 (n=10) | 79.13 ± 1.20 (n=10) | 67.13 ± 1.14 (n=10) |
| gat | 86.00 ± 0.56 (n=10) | 83.58 ± 0.96 (n=10) | 72.07 ± 1.48 (n=10) | 57.59 ± 1.65 (n=10) |
| gcn | 87.39 ± 0.64 (n=10) | 84.83 ± 0.95 (n=10) | 73.47 ± 1.27 (n=10) | 59.14 ± 1.52 (n=10) |
| gcn+cosine | 89.90 ± 0.32 (n=10) | 87.16 ± 0.87 (n=10) | 74.83 ± 1.16 (n=10) | 61.86 ± 1.63 (n=10) |
| gcn+gate | 90.88 ± 0.26 (n=10) | 88.53 ± 0.72 (n=10) | 76.50 ± 1.22 (n=10) | 63.44 ± 1.42 (n=10) |
| gcnii | 89.17 ± 0.50 (n=8) | 85.94 ± 0.99 (n=8) | 73.27 ± 1.31 (n=8) | 61.47 ± 0.95 (n=8) |
| gcnii+cosine | 90.44 ± 0.48 (n=8) | 86.46 ± 0.92 (n=8) | 72.66 ± 1.62 (n=8) | 60.65 ± 1.59 (n=8) |
| gcnii+gate | 90.91 ± 0.65 (n=8) | 87.21 ± 1.06 (n=8) | 73.52 ± 1.71 (n=8) | 61.57 ± 1.32 (n=8) |
| mlp | 69.11 ± 1.44 (n=8) | 61.23 ± 1.96 (n=8) | 51.31 ± 1.31 (n=8) | 48.47 ± 1.44 (n=8) |
| nhdp | 88.06 ± 0.74 (n=10) | 84.93 ± 1.06 (n=10) | 68.63 ± 1.24 (n=10) | 54.12 ± 1.91 (n=10) |
| nhdp-published | 85.25 ± 0.85 (n=10) | 81.14 ± 0.91 (n=10) | 67.20 ± 2.08 (n=10) | 54.99 ± 1.49 (n=10) |
| sgc | 84.29 ± 0.81 (n=10) | 80.81 ± 1.20 (n=10) | 62.75 ± 1.32 (n=10) | 45.86 ± 1.52 (n=10) |
| sgc+cosine | 86.34 ± 0.71 (n=10) | 83.82 ± 0.82 (n=10) | 66.37 ± 1.23 (n=10) | 50.07 ± 1.45 (n=10) |
| sgc+gate | 88.19 ± 0.44 (n=10) | 85.57 ± 0.74 (n=10) | 69.42 ± 1.25 (n=10) | 53.24 ± 1.09 (n=10) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| d202b39cdbdf | tag+topics_per_class=1 | gcnii | gcnii+gate | 16 | 1 |
| dca8fe132afa | tag+topics_per_class=1 | gcnii | gcnii+cosine | 16 | 2 |
| ec4325a28bcc | tag+topics_per_class=1 | gcnii | gcnii | 8 | 3 |
| aa846f1ea6c3 | tag+topics_per_class=1 | mlp | mlp | 2 | 4 |
| f96ef8191064 | tag+topics_per_class=1 | gcnii | gcnii+gate | 16 | 6 |
| 0cda53cfac73 | tag+topics_per_class=1 | gcnii | gcnii+cosine | 16 | 7 |
| a1aa06348214 | tag+topics_per_class=1 | gcnii | gcnii | 8 | 8 |
| 3593995c0384 | tag+topics_per_class=1 | mlp | mlp | 2 | 9 |
| f8fb2c14a3ff | tag+topics_per_class=2 | gcnii | gcnii+gate | 16 | 1 |
| f9228d239369 | tag+topics_per_class=2 | gcnii | gcnii+cosine | 16 | 2 |
| 2e0e40293f45 | tag+topics_per_class=2 | gcnii | gcnii | 8 | 3 |
| fee4b7bb4e17 | tag+topics_per_class=2 | mlp | mlp | 2 | 4 |
| f5b0a58b1895 | tag+topics_per_class=2 | gcnii | gcnii+gate | 16 | 6 |
| e3da014c62d7 | tag+topics_per_class=2 | gcnii | gcnii+cosine | 16 | 7 |
| ad55588ac7bc | tag+topics_per_class=2 | gcnii | gcnii | 8 | 8 |
| efa0abc7f33e | tag+topics_per_class=2 | mlp | mlp | 2 | 9 |
| 7d21c048ac9a | tag+topics_per_class=8 | gcnii | gcnii+gate | 16 | 1 |
| 86cfe6d0e1d2 | tag+topics_per_class=8 | gcnii | gcnii+cosine | 16 | 2 |
| 1b1dd1a25a92 | tag+topics_per_class=8 | gcnii | gcnii | 8 | 3 |
| e3c5d3e19b61 | tag+topics_per_class=8 | mlp | mlp | 2 | 4 |
| 821009ae14ce | tag+topics_per_class=8 | gcnii | gcnii+gate | 16 | 6 |
| 652bb4a21870 | tag+topics_per_class=8 | gcnii | gcnii+cosine | 16 | 7 |
| faccad0d1f44 | tag+topics_per_class=8 | gcnii | gcnii | 8 | 8 |
| f226cf854524 | tag+topics_per_class=8 | mlp | mlp | 2 | 9 |
| b2e7921ac38c | tag+topics_per_class=16 | gcnii | gcnii+gate | 16 | 1 |
| 0f34ab18bbc9 | tag+topics_per_class=16 | gcnii | gcnii+cosine | 16 | 2 |
| c8a791e066bb | tag+topics_per_class=16 | gcnii | gcnii | 8 | 3 |
| 37fecf7f0422 | tag+topics_per_class=16 | mlp | mlp | 2 | 4 |
| e7833b2e3620 | tag+topics_per_class=16 | gcnii | gcnii+gate | 16 | 6 |
| 180a570579f5 | tag+topics_per_class=16 | gcnii | gcnii+cosine | 16 | 7 |
| b6d456ebd104 | tag+topics_per_class=16 | gcnii | gcnii | 8 | 8 |
| 718bea9ff2e9 | tag+topics_per_class=16 | mlp | mlp | 2 | 9 |
