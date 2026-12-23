# tag_labels

Sweep `configs/tag_labels.toml`: 640 runs expected, 576 completed, 0 failed, 64 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 68acb45d589a218180030d51492e29e40e43f8c8

## test (accuracy in %)

**test**

| tag | 1 | 5 | 100 | 500 |
|---|---|---|---|---|
| appnp | 43.83 ± 4.20 (n=8) | 75.83 ± 2.62 (n=8) | 88.08 ± 1.03 (n=8) | 89.12 ± 1.04 (n=8) |
| appnp+cosine | 41.50 ± 3.86 (n=8) | 76.03 ± 2.12 (n=8) | 86.89 ± 0.78 (n=8) | 87.50 ± 0.90 (n=8) |
| appnp+gate | 49.49 ± 7.43 (n=8) | 81.01 ± 2.44 (n=8) | 87.86 ± 1.15 (n=8) | 88.29 ± 1.10 (n=8) |
| gat | 34.75 ± 6.50 (n=8) | 71.55 ± 3.64 (n=8) | 82.06 ± 1.42 (n=8) | 82.47 ± 1.46 (n=8) |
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
| 1d9d4534675b | tag | appnp | appnp+gate | 8 | 1 |
| 344590f90ea7 | tag | gcnii | gcnii+gate | 16 | 1 |
| 331bae1932a9 | tag | appnp | appnp+cosine | 8 | 2 |
| 94010e8966d0 | tag | gcnii | gcnii+cosine | 16 | 2 |
| 176ff1970bca | tag | appnp | appnp | 8 | 3 |
| df8cdebc21dd | tag | gcnii | gcnii | 8 | 3 |
| 833a4638b3c1 | tag | gat | gat | 2 | 4 |
| 85025fa46480 | tag | mlp | mlp | 2 | 4 |
| b8f4fddaf767 | tag | appnp | appnp+gate | 8 | 6 |
| af6372f3b0f9 | tag | gcnii | gcnii+gate | 16 | 6 |
| 3c4ca36086d9 | tag | appnp | appnp+cosine | 8 | 7 |
| dea987fdb86b | tag | gcnii | gcnii+cosine | 16 | 7 |
| d02dc15769ac | tag | appnp | appnp | 8 | 8 |
| 91f93c4a7498 | tag | gcnii | gcnii | 8 | 8 |
| 0965943cd52a | tag | gat | gat | 2 | 9 |
| de03e9887acb | tag | mlp | mlp | 2 | 9 |
| bcf7c26533cf | tag | appnp | appnp+gate | 8 | 1 |
| 38928195b430 | tag | gcnii | gcnii+gate | 16 | 1 |
| 56637a3dc797 | tag | appnp | appnp+cosine | 8 | 2 |
| 71cdd5643101 | tag | gcnii | gcnii+cosine | 16 | 2 |
| 4df06c8d4332 | tag | appnp | appnp | 8 | 3 |
| d3bcd4e4a13c | tag | gcnii | gcnii | 8 | 3 |
| e632cc37ebde | tag | gat | gat | 2 | 4 |
| 980b1671caae | tag | mlp | mlp | 2 | 4 |
| aab0726212b5 | tag | appnp | appnp+gate | 8 | 6 |
| fe428a9414ba | tag | gcnii | gcnii+gate | 16 | 6 |
| bbd16328cd51 | tag | appnp | appnp+cosine | 8 | 7 |
| 93755d8842be | tag | gcnii | gcnii+cosine | 16 | 7 |
| bee1b04e4284 | tag | appnp | appnp | 8 | 8 |
| caee8f40b528 | tag | gcnii | gcnii | 8 | 8 |
| d7c1a3705845 | tag | gat | gat | 2 | 9 |
| e6430c98b836 | tag | mlp | mlp | 2 | 9 |
| c74070a05e4a | tag | appnp | appnp+gate | 8 | 1 |
| a3d02f8d09f8 | tag | gcnii | gcnii+gate | 16 | 1 |
| ef5f43182762 | tag | appnp | appnp+cosine | 8 | 2 |
| 3c6a397f2711 | tag | gcnii | gcnii+cosine | 16 | 2 |
| 6494ee3b70f1 | tag | appnp | appnp | 8 | 3 |
| a5fc5e037b84 | tag | gcnii | gcnii | 8 | 3 |
| e29cacbdba0d | tag | gat | gat | 2 | 4 |
| c0021ec0fab7 | tag | mlp | mlp | 2 | 4 |
| dce70bc0b6b9 | tag | appnp | appnp+gate | 8 | 6 |
| 903a4ff9b4ad | tag | gcnii | gcnii+gate | 16 | 6 |
| af9d10857b79 | tag | appnp | appnp+cosine | 8 | 7 |
| 4357bfa31b86 | tag | gcnii | gcnii+cosine | 16 | 7 |
| 4c8960c70588 | tag | appnp | appnp | 8 | 8 |
| 40dfa71da12f | tag | gcnii | gcnii | 8 | 8 |
| 7e89b282c80f | tag | gat | gat | 2 | 9 |
| a5573f4f0d36 | tag | mlp | mlp | 2 | 9 |
| 0145768ff7ed | tag | appnp | appnp+gate | 8 | 1 |
| a71379ad23d5 | tag | gcnii | gcnii+gate | 16 | 1 |
| 0f211fc84156 | tag | appnp | appnp+cosine | 8 | 2 |
| a24c6dd24e17 | tag | gcnii | gcnii+cosine | 16 | 2 |
| 7b606ea22dac | tag | appnp | appnp | 8 | 3 |
| 654c82ffaaf8 | tag | gcnii | gcnii | 8 | 3 |
| d60822416772 | tag | gat | gat | 2 | 4 |
| e67398ab9aad | tag | mlp | mlp | 2 | 4 |
| 16f5b3d543e8 | tag | appnp | appnp+gate | 8 | 6 |
| 324110ad9add | tag | gcnii | gcnii+gate | 16 | 6 |
| 452c7d0f596a | tag | appnp | appnp+cosine | 8 | 7 |
| 341fa9355889 | tag | gcnii | gcnii+cosine | 16 | 7 |
| 75337a278cbb | tag | appnp | appnp | 8 | 8 |
| 05b583270539 | tag | gcnii | gcnii | 8 | 8 |
| 03e41a4e1604 | tag | gat | gat | 2 | 9 |
| 04cff510886e | tag | mlp | mlp | 2 | 9 |
