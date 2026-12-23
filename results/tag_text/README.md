# tag_text

Sweep `configs/tag_text.toml`: 640 runs expected, 608 completed, 0 failed, 32 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 68acb45d589a218180030d51492e29e40e43f8c8

## test (accuracy in %)

**test**

| tag | tag+words=10 | tag+words=25 | tag+words=100 | tag+words=200 |
|---|---|---|---|---|
| appnp | 54.48 ± 2.34 (n=10) | 75.20 ± 1.39 (n=10) | 88.86 ± 1.03 (n=10) | 90.72 ± 0.92 (n=10) |
| appnp+cosine | 56.65 ± 2.22 (n=10) | 77.07 ± 1.20 (n=10) | 89.06 ± 0.97 (n=10) | 90.98 ± 0.71 (n=10) |
| appnp+gate | 56.40 ± 2.15 (n=10) | 78.60 ± 1.30 (n=10) | 89.68 ± 0.93 (n=10) | 91.12 ± 0.71 (n=10) |
| gat | 60.61 ± 2.97 (n=10) | 76.16 ± 1.86 (n=10) | 82.29 ± 1.43 (n=10) | 83.09 ± 1.19 (n=10) |
| gcn | 60.94 ± 2.41 (n=10) | 76.61 ± 1.54 (n=10) | 83.92 ± 1.19 (n=10) | 84.87 ± 1.05 (n=10) |
| gcn+cosine | 48.14 ± 2.17 (n=10) | 71.96 ± 1.60 (n=10) | 89.21 ± 0.93 (n=10) | 91.62 ± 0.70 (n=10) |
| gcn+gate | 47.36 ± 2.23 (n=10) | 73.67 ± 1.68 (n=10) | 89.87 ± 0.95 (n=10) | 92.15 ± 0.72 (n=10) |
| gcnii | 51.27 ± 2.65 (n=8) | 72.77 ± 1.79 (n=8) | 87.54 ± 1.19 (n=8) | 90.52 ± 0.87 (n=8) |
| gcnii+cosine | 43.17 ± 1.98 (n=8) | 66.57 ± 2.12 (n=8) | 89.56 ± 0.71 (n=8) | 93.57 ± 0.53 (n=8) |
| gcnii+gate | 44.67 ± 2.69 (n=8) | 69.00 ± 2.12 (n=8) | 90.46 ± 0.90 (n=8) | 93.87 ± 0.66 (n=8) |
| mlp | 21.71 ± 0.74 (n=8) | 36.37 ± 1.17 (n=8) | 73.93 ± 1.35 (n=8) | 86.76 ± 0.72 (n=8) |
| nhdp | 34.66 ± 2.07 (n=10) | 61.35 ± 2.37 (n=10) | 87.81 ± 0.96 (n=10) | 91.85 ± 0.84 (n=10) |
| nhdp-published | 22.97 ± 0.95 (n=10) | 53.40 ± 1.69 (n=10) | 86.90 ± 0.87 (n=10) | 91.96 ± 0.76 (n=10) |
| sgc | 47.85 ± 2.82 (n=10) | 66.22 ± 2.46 (n=10) | 81.01 ± 1.49 (n=10) | 83.30 ± 1.44 (n=10) |
| sgc+cosine | 42.43 ± 2.11 (n=10) | 65.56 ± 2.02 (n=10) | 86.51 ± 1.19 (n=10) | 89.52 ± 0.95 (n=10) |
| sgc+gate | 40.58 ± 2.05 (n=10) | 67.54 ± 2.04 (n=10) | 87.09 ± 1.17 (n=10) | 90.16 ± 0.92 (n=10) |

## test_macro_f1 (macro-F1 in %)

**test_macro_f1**

| tag | tag+words=10 | tag+words=25 | tag+words=100 | tag+words=200 |
|---|---|---|---|---|
| appnp | 52.80 ± 2.28 (n=10) | 74.10 ± 1.51 (n=10) | 88.28 ± 1.11 (n=10) | 90.24 ± 1.00 (n=10) |
| appnp+cosine | 55.29 ± 2.18 (n=10) | 75.97 ± 1.35 (n=10) | 88.46 ± 1.05 (n=10) | 90.47 ± 0.77 (n=10) |
| appnp+gate | 54.99 ± 2.14 (n=10) | 77.50 ± 1.45 (n=10) | 89.08 ± 1.00 (n=10) | 90.61 ± 0.77 (n=10) |
| gat | 59.32 ± 3.04 (n=10) | 75.02 ± 2.04 (n=10) | 81.40 ± 1.60 (n=10) | 82.16 ± 1.37 (n=10) |
| gcn | 59.60 ± 2.42 (n=10) | 75.45 ± 1.73 (n=10) | 83.07 ± 1.29 (n=10) | 84.05 ± 1.18 (n=10) |
| gcn+cosine | 46.87 ± 2.11 (n=10) | 70.63 ± 1.71 (n=10) | 88.56 ± 1.00 (n=10) | 91.10 ± 0.82 (n=10) |
| gcn+gate | 45.97 ± 2.18 (n=10) | 72.37 ± 1.90 (n=10) | 89.24 ± 1.04 (n=10) | 91.66 ± 0.85 (n=10) |
| gcnii | 49.76 ± 2.71 (n=8) | 71.62 ± 1.87 (n=8) | 86.91 ± 1.36 (n=8) | 90.04 ± 0.95 (n=8) |
| gcnii+cosine | 41.92 ± 1.86 (n=8) | 65.45 ± 2.45 (n=8) | 89.05 ± 0.87 (n=8) | 93.19 ± 0.57 (n=8) |
| gcnii+gate | 43.45 ± 2.41 (n=8) | 67.86 ± 2.26 (n=8) | 90.03 ± 0.96 (n=8) | 93.56 ± 0.73 (n=8) |
| mlp | 20.76 ± 1.01 (n=8) | 35.42 ± 1.15 (n=8) | 73.02 ± 1.24 (n=8) | 86.11 ± 0.63 (n=8) |
| nhdp | 33.26 ± 2.00 (n=10) | 60.02 ± 2.50 (n=10) | 87.14 ± 1.11 (n=10) | 91.39 ± 0.97 (n=10) |
| nhdp-published | 21.47 ± 0.91 (n=10) | 51.80 ± 2.29 (n=10) | 86.26 ± 1.03 (n=10) | 91.58 ± 0.92 (n=10) |
| sgc | 46.55 ± 2.57 (n=10) | 64.88 ± 2.59 (n=10) | 80.01 ± 1.60 (n=10) | 82.37 ± 1.51 (n=10) |
| sgc+cosine | 41.15 ± 1.91 (n=10) | 64.00 ± 2.02 (n=10) | 85.66 ± 1.28 (n=10) | 88.82 ± 1.04 (n=10) |
| sgc+gate | 39.18 ± 1.83 (n=10) | 65.89 ± 2.28 (n=10) | 86.27 ± 1.24 (n=10) | 89.54 ± 1.01 (n=10) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 9f2ee41020aa | tag+words=10 | gcnii | gcnii+gate | 16 | 1 |
| 48e4ba826d6d | tag+words=10 | gcnii | gcnii+cosine | 16 | 2 |
| f7a8bbbb5114 | tag+words=10 | gcnii | gcnii | 8 | 3 |
| c86307bb9650 | tag+words=10 | mlp | mlp | 2 | 4 |
| 57ee11c621d5 | tag+words=10 | gcnii | gcnii+gate | 16 | 6 |
| d6ba65ecb01b | tag+words=10 | gcnii | gcnii+cosine | 16 | 7 |
| 7cc4a6123ab2 | tag+words=10 | gcnii | gcnii | 8 | 8 |
| d0cc653a7bd2 | tag+words=10 | mlp | mlp | 2 | 9 |
| 5fa6f4470b57 | tag+words=25 | gcnii | gcnii+gate | 16 | 1 |
| 0b8ab3c8cd44 | tag+words=25 | gcnii | gcnii+cosine | 16 | 2 |
| 6915913b9087 | tag+words=25 | gcnii | gcnii | 8 | 3 |
| b0b3d1fe5052 | tag+words=25 | mlp | mlp | 2 | 4 |
| a8335557420b | tag+words=25 | gcnii | gcnii+gate | 16 | 6 |
| 1decdbb50eb6 | tag+words=25 | gcnii | gcnii+cosine | 16 | 7 |
| e474b2e44ef3 | tag+words=25 | gcnii | gcnii | 8 | 8 |
| 6de6c1d98d5e | tag+words=25 | mlp | mlp | 2 | 9 |
| 6c97c16547ce | tag+words=100 | gcnii | gcnii+gate | 16 | 1 |
| 70cf271e7a91 | tag+words=100 | gcnii | gcnii+cosine | 16 | 2 |
| e73efb11baf2 | tag+words=100 | gcnii | gcnii | 8 | 3 |
| 0caedc4da403 | tag+words=100 | mlp | mlp | 2 | 4 |
| 3f02402d16b0 | tag+words=100 | gcnii | gcnii+gate | 16 | 6 |
| 68b2146c55a1 | tag+words=100 | gcnii | gcnii+cosine | 16 | 7 |
| 27ae34138af2 | tag+words=100 | gcnii | gcnii | 8 | 8 |
| 514576428c44 | tag+words=100 | mlp | mlp | 2 | 9 |
| 3ce3f674e875 | tag+words=200 | gcnii | gcnii+gate | 16 | 1 |
| 18ec9fab3dea | tag+words=200 | gcnii | gcnii+cosine | 16 | 2 |
| 2411a23d5c4a | tag+words=200 | gcnii | gcnii | 8 | 3 |
| 6eed988b897f | tag+words=200 | mlp | mlp | 2 | 4 |
| bf7d91e8908a | tag+words=200 | gcnii | gcnii+gate | 16 | 6 |
| 94f18bb305fa | tag+words=200 | gcnii | gcnii+cosine | 16 | 7 |
| ff701f07c8ec | tag+words=200 | gcnii | gcnii | 8 | 8 |
| 31fd2d200f23 | tag+words=200 | mlp | mlp | 2 | 9 |
