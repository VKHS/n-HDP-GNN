# tag_labels

Sweep `configs/tag_labels.toml`: 640 runs expected, 544 completed, 0 failed, 96 missing.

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
| gcnii | 39.52 ± 5.07 (n=6) | 69.87 ± 3.59 (n=6) | 86.94 ± 1.36 (n=6) | 88.62 ± 1.05 (n=6) |
| gcnii+cosine | 33.37 ± 1.81 (n=6) | 65.37 ± 1.85 (n=6) | 86.79 ± 1.04 (n=6) | 88.70 ± 1.13 (n=6) |
| gcnii+gate | 35.15 ± 3.53 (n=6) | 67.77 ± 1.87 (n=6) | 87.23 ± 0.90 (n=6) | 88.86 ± 1.03 (n=6) |
| mlp | 22.63 ± 2.27 (n=6) | 34.92 ± 2.70 (n=6) | 70.56 ± 0.95 (n=6) | 74.89 ± 0.56 (n=6) |
| nhdp | 24.18 ± 2.31 (n=10) | 64.51 ± 4.43 (n=10) | 85.15 ± 1.19 (n=10) | 87.80 ± 1.06 (n=10) |
| nhdp-published | 36.40 ± 4.49 (n=10) | 64.47 ± 2.33 (n=10) | 81.72 ± 0.93 (n=10) | 84.72 ± 0.90 (n=10) |
| sgc | 29.83 ± 3.26 (n=10) | 61.09 ± 2.95 (n=10) | 81.57 ± 1.35 (n=10) | 82.64 ± 1.44 (n=10) |
| sgc+cosine | 32.60 ± 3.49 (n=10) | 66.41 ± 3.15 (n=10) | 83.17 ± 1.27 (n=10) | 84.27 ± 1.33 (n=10) |
| sgc+gate | 36.52 ± 5.06 (n=10) | 70.90 ± 2.90 (n=10) | 84.60 ± 1.19 (n=10) | 85.43 ± 1.18 (n=10) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| bb514c5cef8a | tag | mlp | mlp | 2 | 0 |
| 1d9d4534675b | tag | appnp | appnp+gate | 8 | 1 |
| 344590f90ea7 | tag | gcnii | gcnii+gate | 16 | 1 |
| 32bbe2fdf8f6 | tag | gcnii | gcnii+gate | 16 | 2 |
| 331bae1932a9 | tag | appnp | appnp+cosine | 8 | 2 |
| 94010e8966d0 | tag | gcnii | gcnii+cosine | 16 | 2 |
| 1eb0c5fe39b1 | tag | gcnii | gcnii+cosine | 16 | 3 |
| 176ff1970bca | tag | appnp | appnp | 8 | 3 |
| df8cdebc21dd | tag | gcnii | gcnii | 8 | 3 |
| c79ea97d151f | tag | gcnii | gcnii | 8 | 4 |
| 833a4638b3c1 | tag | gat | gat | 2 | 4 |
| 85025fa46480 | tag | mlp | mlp | 2 | 4 |
| 80bbd79a4c19 | tag | mlp | mlp | 2 | 5 |
| b8f4fddaf767 | tag | appnp | appnp+gate | 8 | 6 |
| af6372f3b0f9 | tag | gcnii | gcnii+gate | 16 | 6 |
| cfc71b760381 | tag | gcnii | gcnii+gate | 16 | 7 |
| 3c4ca36086d9 | tag | appnp | appnp+cosine | 8 | 7 |
| dea987fdb86b | tag | gcnii | gcnii+cosine | 16 | 7 |
| 2c2fbfe235af | tag | gcnii | gcnii+cosine | 16 | 8 |
| d02dc15769ac | tag | appnp | appnp | 8 | 8 |
| 91f93c4a7498 | tag | gcnii | gcnii | 8 | 8 |
| c8c4aa343a10 | tag | gcnii | gcnii | 8 | 9 |
| 0965943cd52a | tag | gat | gat | 2 | 9 |
| de03e9887acb | tag | mlp | mlp | 2 | 9 |
| 209463dd0317 | tag | mlp | mlp | 2 | 0 |
| bcf7c26533cf | tag | appnp | appnp+gate | 8 | 1 |
| 38928195b430 | tag | gcnii | gcnii+gate | 16 | 1 |
| 4666a226cc03 | tag | gcnii | gcnii+gate | 16 | 2 |
| 56637a3dc797 | tag | appnp | appnp+cosine | 8 | 2 |
| 71cdd5643101 | tag | gcnii | gcnii+cosine | 16 | 2 |
| a535fa81c7e3 | tag | gcnii | gcnii+cosine | 16 | 3 |
| 4df06c8d4332 | tag | appnp | appnp | 8 | 3 |
| d3bcd4e4a13c | tag | gcnii | gcnii | 8 | 3 |
| 35a3e108f375 | tag | gcnii | gcnii | 8 | 4 |
| e632cc37ebde | tag | gat | gat | 2 | 4 |
| 980b1671caae | tag | mlp | mlp | 2 | 4 |
| 3d4b38b35548 | tag | mlp | mlp | 2 | 5 |
| aab0726212b5 | tag | appnp | appnp+gate | 8 | 6 |
| fe428a9414ba | tag | gcnii | gcnii+gate | 16 | 6 |
| ae82c388e7e5 | tag | gcnii | gcnii+gate | 16 | 7 |
| bbd16328cd51 | tag | appnp | appnp+cosine | 8 | 7 |
| 93755d8842be | tag | gcnii | gcnii+cosine | 16 | 7 |
| b9ddfe75e3dc | tag | gcnii | gcnii+cosine | 16 | 8 |
| bee1b04e4284 | tag | appnp | appnp | 8 | 8 |
| caee8f40b528 | tag | gcnii | gcnii | 8 | 8 |
| c40298ce01d5 | tag | gcnii | gcnii | 8 | 9 |
| d7c1a3705845 | tag | gat | gat | 2 | 9 |
| e6430c98b836 | tag | mlp | mlp | 2 | 9 |
| 5caf99f8f612 | tag | mlp | mlp | 2 | 0 |
| c74070a05e4a | tag | appnp | appnp+gate | 8 | 1 |
| a3d02f8d09f8 | tag | gcnii | gcnii+gate | 16 | 1 |
| 6344c39a5bd5 | tag | gcnii | gcnii+gate | 16 | 2 |
| ef5f43182762 | tag | appnp | appnp+cosine | 8 | 2 |
| 3c6a397f2711 | tag | gcnii | gcnii+cosine | 16 | 2 |
| 93171441a809 | tag | gcnii | gcnii+cosine | 16 | 3 |
| 6494ee3b70f1 | tag | appnp | appnp | 8 | 3 |
| a5fc5e037b84 | tag | gcnii | gcnii | 8 | 3 |
| 30ed7bbdc471 | tag | gcnii | gcnii | 8 | 4 |
| e29cacbdba0d | tag | gat | gat | 2 | 4 |
| c0021ec0fab7 | tag | mlp | mlp | 2 | 4 |
| 170de480a5a7 | tag | mlp | mlp | 2 | 5 |
| dce70bc0b6b9 | tag | appnp | appnp+gate | 8 | 6 |
| 903a4ff9b4ad | tag | gcnii | gcnii+gate | 16 | 6 |
| 514d3b42277b | tag | gcnii | gcnii+gate | 16 | 7 |
| af9d10857b79 | tag | appnp | appnp+cosine | 8 | 7 |
| 4357bfa31b86 | tag | gcnii | gcnii+cosine | 16 | 7 |
| b02211a983e9 | tag | gcnii | gcnii+cosine | 16 | 8 |
| 4c8960c70588 | tag | appnp | appnp | 8 | 8 |
| 40dfa71da12f | tag | gcnii | gcnii | 8 | 8 |
| 780a1ed21b55 | tag | gcnii | gcnii | 8 | 9 |
| 7e89b282c80f | tag | gat | gat | 2 | 9 |
| a5573f4f0d36 | tag | mlp | mlp | 2 | 9 |
| 8841a7111586 | tag | mlp | mlp | 2 | 0 |
| 0145768ff7ed | tag | appnp | appnp+gate | 8 | 1 |
| a71379ad23d5 | tag | gcnii | gcnii+gate | 16 | 1 |
| bc125a710b15 | tag | gcnii | gcnii+gate | 16 | 2 |
| 0f211fc84156 | tag | appnp | appnp+cosine | 8 | 2 |
| a24c6dd24e17 | tag | gcnii | gcnii+cosine | 16 | 2 |
| a83a02cebab7 | tag | gcnii | gcnii+cosine | 16 | 3 |
| 7b606ea22dac | tag | appnp | appnp | 8 | 3 |
| 654c82ffaaf8 | tag | gcnii | gcnii | 8 | 3 |
| 55ec4d87ac70 | tag | gcnii | gcnii | 8 | 4 |
| d60822416772 | tag | gat | gat | 2 | 4 |
| e67398ab9aad | tag | mlp | mlp | 2 | 4 |
| da62f80fb1fe | tag | mlp | mlp | 2 | 5 |
| 16f5b3d543e8 | tag | appnp | appnp+gate | 8 | 6 |
| 324110ad9add | tag | gcnii | gcnii+gate | 16 | 6 |
| e581642ae9b9 | tag | gcnii | gcnii+gate | 16 | 7 |
| 452c7d0f596a | tag | appnp | appnp+cosine | 8 | 7 |
| 341fa9355889 | tag | gcnii | gcnii+cosine | 16 | 7 |
| 818fddc0224f | tag | gcnii | gcnii+cosine | 16 | 8 |
| 75337a278cbb | tag | appnp | appnp | 8 | 8 |
| 05b583270539 | tag | gcnii | gcnii | 8 | 8 |
| a74706d18055 | tag | gcnii | gcnii | 8 | 9 |
| 03e41a4e1604 | tag | gat | gat | 2 | 9 |
| 04cff510886e | tag | mlp | mlp | 2 | 9 |
