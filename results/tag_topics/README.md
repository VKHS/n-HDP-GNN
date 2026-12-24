# tag_topics

Sweep `configs/tag_topics.toml`: 640 runs expected, 544 completed, 0 failed, 96 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 08528dcac7cd2615ffc73e2087b84b7cc06d1adc

## test (accuracy in %)

**test**

| tag | tag+topics_per_class=1 | tag+topics_per_class=2 | tag+topics_per_class=8 | tag+topics_per_class=16 |
|---|---|---|---|---|
| appnp | 91.08 ± 0.29 (n=8) | 89.04 ± 0.91 (n=8) | 78.80 ± 1.19 (n=8) | 67.27 ± 1.28 (n=8) |
| appnp+cosine | 90.77 ± 0.39 (n=8) | 89.21 ± 0.77 (n=8) | 79.36 ± 1.34 (n=8) | 67.94 ± 1.48 (n=8) |
| appnp+gate | 91.67 ± 0.28 (n=8) | 89.92 ± 0.83 (n=8) | 80.15 ± 1.34 (n=8) | 68.92 ± 1.22 (n=8) |
| gat | 86.43 ± 0.64 (n=8) | 84.30 ± 1.10 (n=8) | 73.43 ± 1.70 (n=8) | 60.55 ± 1.74 (n=8) |
| gcn | 87.68 ± 0.59 (n=10) | 85.53 ± 0.87 (n=10) | 75.09 ± 1.14 (n=10) | 61.84 ± 1.58 (n=10) |
| gcn+cosine | 90.17 ± 0.29 (n=10) | 87.83 ± 0.76 (n=10) | 76.31 ± 1.10 (n=10) | 64.04 ± 1.64 (n=10) |
| gcn+gate | 91.14 ± 0.24 (n=10) | 89.12 ± 0.65 (n=10) | 77.92 ± 1.14 (n=10) | 65.83 ± 1.36 (n=10) |
| gcnii | 89.57 ± 0.69 (n=6) | 86.62 ± 1.11 (n=6) | 75.02 ± 1.02 (n=6) | 63.87 ± 0.98 (n=6) |
| gcnii+cosine | 90.56 ± 0.53 (n=6) | 86.95 ± 1.10 (n=6) | 74.87 ± 1.07 (n=6) | 62.84 ± 2.10 (n=6) |
| gcnii+gate | 91.22 ± 0.71 (n=6) | 88.02 ± 1.16 (n=6) | 74.64 ± 1.67 (n=6) | 62.99 ± 1.86 (n=6) |
| mlp | 70.63 ± 1.86 (n=6) | 62.08 ± 1.68 (n=6) | 52.25 ± 1.86 (n=6) | 49.23 ± 2.13 (n=6) |
| nhdp | 88.31 ± 0.71 (n=10) | 85.61 ± 0.93 (n=10) | 70.13 ± 1.25 (n=10) | 56.69 ± 1.41 (n=10) |
| nhdp-published | 85.56 ± 0.79 (n=10) | 81.90 ± 0.89 (n=10) | 68.49 ± 2.17 (n=10) | 57.04 ± 1.28 (n=10) |
| sgc | 84.67 ± 0.75 (n=10) | 81.71 ± 1.07 (n=10) | 64.59 ± 1.37 (n=10) | 48.22 ± 1.69 (n=10) |
| sgc+cosine | 86.73 ± 0.69 (n=10) | 84.63 ± 0.75 (n=10) | 68.05 ± 1.20 (n=10) | 52.43 ± 1.71 (n=10) |
| sgc+gate | 88.58 ± 0.41 (n=10) | 86.32 ± 0.67 (n=10) | 71.26 ± 1.21 (n=10) | 55.79 ± 1.29 (n=10) |

## test_macro_f1 (macro-F1 in %)

**test_macro_f1**

| tag | tag+topics_per_class=1 | tag+topics_per_class=2 | tag+topics_per_class=8 | tag+topics_per_class=16 |
|---|---|---|---|---|
| appnp | 90.88 ± 0.38 (n=8) | 88.47 ± 1.07 (n=8) | 77.41 ± 1.41 (n=8) | 65.21 ± 1.32 (n=8) |
| appnp+cosine | 90.55 ± 0.48 (n=8) | 88.69 ± 0.86 (n=8) | 78.01 ± 1.48 (n=8) | 65.87 ± 1.52 (n=8) |
| appnp+gate | 91.49 ± 0.29 (n=8) | 89.34 ± 0.94 (n=8) | 78.87 ± 1.48 (n=8) | 66.88 ± 1.43 (n=8) |
| gat | 86.12 ± 0.60 (n=8) | 83.67 ± 1.13 (n=8) | 71.88 ± 1.83 (n=8) | 57.71 ± 1.73 (n=8) |
| gcn | 87.39 ± 0.64 (n=10) | 84.83 ± 0.95 (n=10) | 73.47 ± 1.27 (n=10) | 59.14 ± 1.52 (n=10) |
| gcn+cosine | 89.90 ± 0.32 (n=10) | 87.16 ± 0.87 (n=10) | 74.83 ± 1.16 (n=10) | 61.86 ± 1.63 (n=10) |
| gcn+gate | 90.88 ± 0.26 (n=10) | 88.53 ± 0.72 (n=10) | 76.50 ± 1.22 (n=10) | 63.44 ± 1.42 (n=10) |
| gcnii | 89.25 ± 0.70 (n=6) | 86.08 ± 1.32 (n=6) | 73.59 ± 1.65 (n=6) | 61.84 ± 1.03 (n=6) |
| gcnii+cosine | 90.32 ± 0.61 (n=6) | 86.31 ± 1.30 (n=6) | 73.50 ± 1.42 (n=6) | 61.05 ± 2.11 (n=6) |
| gcnii+gate | 91.03 ± 0.73 (n=6) | 87.40 ± 1.28 (n=6) | 73.35 ± 1.89 (n=6) | 61.19 ± 1.76 (n=6) |
| mlp | 69.45 ± 1.86 (n=6) | 60.84 ± 1.55 (n=6) | 51.32 ± 1.94 (n=6) | 48.24 ± 2.01 (n=6) |
| nhdp | 88.06 ± 0.74 (n=10) | 84.93 ± 1.06 (n=10) | 68.63 ± 1.24 (n=10) | 54.12 ± 1.91 (n=10) |
| nhdp-published | 85.25 ± 0.85 (n=10) | 81.14 ± 0.91 (n=10) | 67.20 ± 2.08 (n=10) | 54.99 ± 1.49 (n=10) |
| sgc | 84.29 ± 0.81 (n=10) | 80.81 ± 1.20 (n=10) | 62.75 ± 1.32 (n=10) | 45.86 ± 1.52 (n=10) |
| sgc+cosine | 86.34 ± 0.71 (n=10) | 83.82 ± 0.82 (n=10) | 66.37 ± 1.23 (n=10) | 50.07 ± 1.45 (n=10) |
| sgc+gate | 88.19 ± 0.44 (n=10) | 85.57 ± 0.74 (n=10) | 69.42 ± 1.25 (n=10) | 53.24 ± 1.09 (n=10) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| f94b76b13f37 | tag+topics_per_class=1 | mlp | mlp | 2 | 0 |
| be8a73a3e485 | tag+topics_per_class=1 | appnp | appnp+gate | 8 | 1 |
| d202b39cdbdf | tag+topics_per_class=1 | gcnii | gcnii+gate | 16 | 1 |
| 3fb059ea2800 | tag+topics_per_class=1 | gcnii | gcnii+gate | 16 | 2 |
| a1f53181ecf1 | tag+topics_per_class=1 | appnp | appnp+cosine | 8 | 2 |
| dca8fe132afa | tag+topics_per_class=1 | gcnii | gcnii+cosine | 16 | 2 |
| 28e3af7839be | tag+topics_per_class=1 | gcnii | gcnii+cosine | 16 | 3 |
| b8f365ec3f1d | tag+topics_per_class=1 | appnp | appnp | 8 | 3 |
| ec4325a28bcc | tag+topics_per_class=1 | gcnii | gcnii | 8 | 3 |
| 628a528fb53c | tag+topics_per_class=1 | gcnii | gcnii | 8 | 4 |
| 9ccfbc2ca355 | tag+topics_per_class=1 | gat | gat | 2 | 4 |
| aa846f1ea6c3 | tag+topics_per_class=1 | mlp | mlp | 2 | 4 |
| b9f19aa5abc9 | tag+topics_per_class=1 | mlp | mlp | 2 | 5 |
| 099f8b81a927 | tag+topics_per_class=1 | appnp | appnp+gate | 8 | 6 |
| f96ef8191064 | tag+topics_per_class=1 | gcnii | gcnii+gate | 16 | 6 |
| d31be2d5f606 | tag+topics_per_class=1 | gcnii | gcnii+gate | 16 | 7 |
| 394a27661fe5 | tag+topics_per_class=1 | appnp | appnp+cosine | 8 | 7 |
| 0cda53cfac73 | tag+topics_per_class=1 | gcnii | gcnii+cosine | 16 | 7 |
| b009b4de5bd5 | tag+topics_per_class=1 | gcnii | gcnii+cosine | 16 | 8 |
| b46ae29600df | tag+topics_per_class=1 | appnp | appnp | 8 | 8 |
| a1aa06348214 | tag+topics_per_class=1 | gcnii | gcnii | 8 | 8 |
| 7d13232fb5ef | tag+topics_per_class=1 | gcnii | gcnii | 8 | 9 |
| 03076e3d3c92 | tag+topics_per_class=1 | gat | gat | 2 | 9 |
| 3593995c0384 | tag+topics_per_class=1 | mlp | mlp | 2 | 9 |
| 2abeb264f121 | tag+topics_per_class=2 | mlp | mlp | 2 | 0 |
| d1c82891e579 | tag+topics_per_class=2 | appnp | appnp+gate | 8 | 1 |
| f8fb2c14a3ff | tag+topics_per_class=2 | gcnii | gcnii+gate | 16 | 1 |
| 35c04fab9f13 | tag+topics_per_class=2 | gcnii | gcnii+gate | 16 | 2 |
| c44d5338f9a9 | tag+topics_per_class=2 | appnp | appnp+cosine | 8 | 2 |
| f9228d239369 | tag+topics_per_class=2 | gcnii | gcnii+cosine | 16 | 2 |
| b260d9dec350 | tag+topics_per_class=2 | gcnii | gcnii+cosine | 16 | 3 |
| 606317703e8c | tag+topics_per_class=2 | appnp | appnp | 8 | 3 |
| 2e0e40293f45 | tag+topics_per_class=2 | gcnii | gcnii | 8 | 3 |
| 45e2fa46661a | tag+topics_per_class=2 | gcnii | gcnii | 8 | 4 |
| cf0e05e8273c | tag+topics_per_class=2 | gat | gat | 2 | 4 |
| fee4b7bb4e17 | tag+topics_per_class=2 | mlp | mlp | 2 | 4 |
| 5046389bf412 | tag+topics_per_class=2 | mlp | mlp | 2 | 5 |
| a3f8df2feee0 | tag+topics_per_class=2 | appnp | appnp+gate | 8 | 6 |
| f5b0a58b1895 | tag+topics_per_class=2 | gcnii | gcnii+gate | 16 | 6 |
| 6a9b62f08d6e | tag+topics_per_class=2 | gcnii | gcnii+gate | 16 | 7 |
| ab510e18a431 | tag+topics_per_class=2 | appnp | appnp+cosine | 8 | 7 |
| e3da014c62d7 | tag+topics_per_class=2 | gcnii | gcnii+cosine | 16 | 7 |
| be81379566c8 | tag+topics_per_class=2 | gcnii | gcnii+cosine | 16 | 8 |
| 6c00563cb369 | tag+topics_per_class=2 | appnp | appnp | 8 | 8 |
| ad55588ac7bc | tag+topics_per_class=2 | gcnii | gcnii | 8 | 8 |
| ca5fef63f2bf | tag+topics_per_class=2 | gcnii | gcnii | 8 | 9 |
| 0c969500093b | tag+topics_per_class=2 | gat | gat | 2 | 9 |
| efa0abc7f33e | tag+topics_per_class=2 | mlp | mlp | 2 | 9 |
| 7c92b223bfe8 | tag+topics_per_class=8 | mlp | mlp | 2 | 0 |
| 6ce6355ab0c2 | tag+topics_per_class=8 | appnp | appnp+gate | 8 | 1 |
| 7d21c048ac9a | tag+topics_per_class=8 | gcnii | gcnii+gate | 16 | 1 |
| 2aa7592ee26e | tag+topics_per_class=8 | gcnii | gcnii+gate | 16 | 2 |
| ee17f815b02b | tag+topics_per_class=8 | appnp | appnp+cosine | 8 | 2 |
| 86cfe6d0e1d2 | tag+topics_per_class=8 | gcnii | gcnii+cosine | 16 | 2 |
| 0e82ed81bbde | tag+topics_per_class=8 | gcnii | gcnii+cosine | 16 | 3 |
| 155a159949c4 | tag+topics_per_class=8 | appnp | appnp | 8 | 3 |
| 1b1dd1a25a92 | tag+topics_per_class=8 | gcnii | gcnii | 8 | 3 |
| f4e839e8a58b | tag+topics_per_class=8 | gcnii | gcnii | 8 | 4 |
| 4467ff7d3387 | tag+topics_per_class=8 | gat | gat | 2 | 4 |
| e3c5d3e19b61 | tag+topics_per_class=8 | mlp | mlp | 2 | 4 |
| e4a7012c5e62 | tag+topics_per_class=8 | mlp | mlp | 2 | 5 |
| c0c3a29fc0ad | tag+topics_per_class=8 | appnp | appnp+gate | 8 | 6 |
| 821009ae14ce | tag+topics_per_class=8 | gcnii | gcnii+gate | 16 | 6 |
| b3313312b9f2 | tag+topics_per_class=8 | gcnii | gcnii+gate | 16 | 7 |
| fd6bdc791331 | tag+topics_per_class=8 | appnp | appnp+cosine | 8 | 7 |
| 652bb4a21870 | tag+topics_per_class=8 | gcnii | gcnii+cosine | 16 | 7 |
| f3b9756274e4 | tag+topics_per_class=8 | gcnii | gcnii+cosine | 16 | 8 |
| 1e74eaabd09e | tag+topics_per_class=8 | appnp | appnp | 8 | 8 |
| faccad0d1f44 | tag+topics_per_class=8 | gcnii | gcnii | 8 | 8 |
| 4e3f30fe4687 | tag+topics_per_class=8 | gcnii | gcnii | 8 | 9 |
| 431f8b1f6188 | tag+topics_per_class=8 | gat | gat | 2 | 9 |
| f226cf854524 | tag+topics_per_class=8 | mlp | mlp | 2 | 9 |
| f479f93c6379 | tag+topics_per_class=16 | mlp | mlp | 2 | 0 |
| 335936ecc9a8 | tag+topics_per_class=16 | appnp | appnp+gate | 8 | 1 |
| b2e7921ac38c | tag+topics_per_class=16 | gcnii | gcnii+gate | 16 | 1 |
| 52410c8ecef9 | tag+topics_per_class=16 | gcnii | gcnii+gate | 16 | 2 |
| c0de7f589441 | tag+topics_per_class=16 | appnp | appnp+cosine | 8 | 2 |
| 0f34ab18bbc9 | tag+topics_per_class=16 | gcnii | gcnii+cosine | 16 | 2 |
| 98ef6246a568 | tag+topics_per_class=16 | gcnii | gcnii+cosine | 16 | 3 |
| 8305d69744ba | tag+topics_per_class=16 | appnp | appnp | 8 | 3 |
| c8a791e066bb | tag+topics_per_class=16 | gcnii | gcnii | 8 | 3 |
| 0386362c4381 | tag+topics_per_class=16 | gcnii | gcnii | 8 | 4 |
| 5e13ba8b31c6 | tag+topics_per_class=16 | gat | gat | 2 | 4 |
| 37fecf7f0422 | tag+topics_per_class=16 | mlp | mlp | 2 | 4 |
| ddc03dc4434a | tag+topics_per_class=16 | mlp | mlp | 2 | 5 |
| ab718bacda51 | tag+topics_per_class=16 | appnp | appnp+gate | 8 | 6 |
| e7833b2e3620 | tag+topics_per_class=16 | gcnii | gcnii+gate | 16 | 6 |
| cc5376a6514a | tag+topics_per_class=16 | gcnii | gcnii+gate | 16 | 7 |
| 39d8ec421f71 | tag+topics_per_class=16 | appnp | appnp+cosine | 8 | 7 |
| 180a570579f5 | tag+topics_per_class=16 | gcnii | gcnii+cosine | 16 | 7 |
| a9db9c7355ba | tag+topics_per_class=16 | gcnii | gcnii+cosine | 16 | 8 |
| 9003366e32b2 | tag+topics_per_class=16 | appnp | appnp | 8 | 8 |
| b6d456ebd104 | tag+topics_per_class=16 | gcnii | gcnii | 8 | 8 |
| 09c20f1a4580 | tag+topics_per_class=16 | gcnii | gcnii | 8 | 9 |
| 8303f7864eea | tag+topics_per_class=16 | gat | gat | 2 | 9 |
| 718bea9ff2e9 | tag+topics_per_class=16 | mlp | mlp | 2 | 9 |
