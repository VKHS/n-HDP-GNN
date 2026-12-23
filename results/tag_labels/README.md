# tag_labels

Sweep `configs/tag_labels.toml`: 640 runs expected, 608 completed, 0 failed, 32 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 68acb45d589a218180030d51492e29e40e43f8c8

## test (accuracy in %)

**test**

| tag | 1 | 5 | 100 | 500 |
|---|---|---|---|---|
| appnp | 42.47 ± 4.05 (n=10) | 74.69 ± 2.62 (n=10) | 87.83 ± 0.86 (n=10) | 88.85 ± 0.88 (n=10) |
| appnp+cosine | 43.13 ± 3.81 (n=10) | 77.48 ± 2.72 (n=10) | 87.27 ± 0.85 (n=10) | 87.92 ± 0.96 (n=10) |
| appnp+gate | 48.00 ± 6.05 (n=10) | 80.21 ± 2.20 (n=10) | 87.74 ± 0.93 (n=10) | 88.22 ± 0.86 (n=10) |
| gat | 35.93 ± 5.27 (n=10) | 72.07 ± 3.07 (n=10) | 82.35 ± 1.21 (n=10) | 82.75 ± 1.24 (n=10) |
| gcn | 37.87 ± 3.87 (n=10) | 74.15 ± 2.74 (n=10) | 83.79 ± 1.16 (n=10) | 84.18 ± 1.11 (n=10) |
| gcn+cosine | 36.61 ± 2.79 (n=10) | 73.03 ± 2.49 (n=10) | 86.37 ± 1.11 (n=10) | 87.11 ± 1.11 (n=10) |
| gcn+gate | 40.87 ± 3.73 (n=10) | 75.71 ± 2.17 (n=10) | 87.16 ± 1.01 (n=10) | 87.78 ± 0.93 (n=10) |
| gcnii | 40.47 ± 3.72 (n=8) | 69.22 ± 2.62 (n=8) | 86.97 ± 0.96 (n=8) | 88.77 ± 0.75 (n=8) |
| gcnii+cosine | 32.60 ± 1.84 (n=8) | 65.10 ± 1.41 (n=8) | 86.60 ± 0.79 (n=8) | 88.50 ± 0.82 (n=8) |
| gcnii+gate | 36.50 ± 3.21 (n=8) | 69.73 ± 3.29 (n=8) | 87.54 ± 0.88 (n=8) | 89.22 ± 0.92 (n=8) |
| mlp | 21.91 ± 2.21 (n=8) | 35.94 ± 2.47 (n=8) | 70.64 ± 0.71 (n=8) | 75.11 ± 0.52 (n=8) |
| nhdp | 24.18 ± 2.31 (n=10) | 64.51 ± 4.43 (n=10) | 85.15 ± 1.19 (n=10) | 87.80 ± 1.06 (n=10) |
| nhdp-published | 36.40 ± 4.49 (n=10) | 64.47 ± 2.33 (n=10) | 81.72 ± 0.93 (n=10) | 84.72 ± 0.90 (n=10) |
| sgc | 29.83 ± 3.26 (n=10) | 61.09 ± 2.95 (n=10) | 81.57 ± 1.35 (n=10) | 82.64 ± 1.44 (n=10) |
| sgc+cosine | 32.60 ± 3.49 (n=10) | 66.41 ± 3.15 (n=10) | 83.17 ± 1.27 (n=10) | 84.27 ± 1.33 (n=10) |
| sgc+gate | 36.52 ± 5.06 (n=10) | 70.90 ± 2.90 (n=10) | 84.60 ± 1.19 (n=10) | 85.43 ± 1.18 (n=10) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 344590f90ea7 | tag | gcnii | gcnii+gate | 16 | 1 |
| 94010e8966d0 | tag | gcnii | gcnii+cosine | 16 | 2 |
| df8cdebc21dd | tag | gcnii | gcnii | 8 | 3 |
| 85025fa46480 | tag | mlp | mlp | 2 | 4 |
| af6372f3b0f9 | tag | gcnii | gcnii+gate | 16 | 6 |
| dea987fdb86b | tag | gcnii | gcnii+cosine | 16 | 7 |
| 91f93c4a7498 | tag | gcnii | gcnii | 8 | 8 |
| de03e9887acb | tag | mlp | mlp | 2 | 9 |
| 38928195b430 | tag | gcnii | gcnii+gate | 16 | 1 |
| 71cdd5643101 | tag | gcnii | gcnii+cosine | 16 | 2 |
| d3bcd4e4a13c | tag | gcnii | gcnii | 8 | 3 |
| 980b1671caae | tag | mlp | mlp | 2 | 4 |
| fe428a9414ba | tag | gcnii | gcnii+gate | 16 | 6 |
| 93755d8842be | tag | gcnii | gcnii+cosine | 16 | 7 |
| caee8f40b528 | tag | gcnii | gcnii | 8 | 8 |
| e6430c98b836 | tag | mlp | mlp | 2 | 9 |
| a3d02f8d09f8 | tag | gcnii | gcnii+gate | 16 | 1 |
| 3c6a397f2711 | tag | gcnii | gcnii+cosine | 16 | 2 |
| a5fc5e037b84 | tag | gcnii | gcnii | 8 | 3 |
| c0021ec0fab7 | tag | mlp | mlp | 2 | 4 |
| 903a4ff9b4ad | tag | gcnii | gcnii+gate | 16 | 6 |
| 4357bfa31b86 | tag | gcnii | gcnii+cosine | 16 | 7 |
| 40dfa71da12f | tag | gcnii | gcnii | 8 | 8 |
| a5573f4f0d36 | tag | mlp | mlp | 2 | 9 |
| a71379ad23d5 | tag | gcnii | gcnii+gate | 16 | 1 |
| a24c6dd24e17 | tag | gcnii | gcnii+cosine | 16 | 2 |
| 654c82ffaaf8 | tag | gcnii | gcnii | 8 | 3 |
| e67398ab9aad | tag | mlp | mlp | 2 | 4 |
| 324110ad9add | tag | gcnii | gcnii+gate | 16 | 6 |
| 341fa9355889 | tag | gcnii | gcnii+cosine | 16 | 7 |
| 05b583270539 | tag | gcnii | gcnii | 8 | 8 |
| 04cff510886e | tag | mlp | mlp | 2 | 9 |
