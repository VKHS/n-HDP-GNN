# tag_labels

Sweep `configs/tag_labels.toml`: 640 runs expected, 512 completed, 0 failed, 128 missing.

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
| gcnii | 41.17 ± 7.90 (n=4) | 71.02 ± 5.50 (n=4) | 87.10 ± 2.50 (n=4) | 88.85 ± 1.82 (n=4) |
| gcnii+cosine | 32.41 ± 1.80 (n=4) | 65.12 ± 2.39 (n=4) | 86.94 ± 1.57 (n=4) | 88.97 ± 1.58 (n=4) |
| gcnii+gate | 34.56 ± 6.53 (n=4) | 67.70 ± 3.66 (n=4) | 86.85 ± 1.15 (n=4) | 88.37 ± 1.24 (n=4) |
| mlp | 23.08 ± 0.38 (n=4) | 33.93 ± 4.19 (n=4) | 70.70 ± 1.35 (n=4) | 74.83 ± 1.00 (n=4) |
| nhdp | 24.18 ± 2.31 (n=10) | 64.51 ± 4.43 (n=10) | 85.15 ± 1.19 (n=10) | 87.80 ± 1.06 (n=10) |
| nhdp-published | 36.40 ± 4.49 (n=10) | 64.47 ± 2.33 (n=10) | 81.72 ± 0.93 (n=10) | 84.72 ± 0.90 (n=10) |
| sgc | 29.83 ± 3.26 (n=10) | 61.09 ± 2.95 (n=10) | 81.57 ± 1.35 (n=10) | 82.64 ± 1.44 (n=10) |
| sgc+cosine | 32.60 ± 3.49 (n=10) | 66.41 ± 3.15 (n=10) | 83.17 ± 1.27 (n=10) | 84.27 ± 1.33 (n=10) |
| sgc+gate | 36.52 ± 5.06 (n=10) | 70.90 ± 2.90 (n=10) | 84.60 ± 1.19 (n=10) | 85.43 ± 1.18 (n=10) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 7609e365c733 | tag | gcnii | gcnii+cosine | 16 | 0 |
| bb514c5cef8a | tag | mlp | mlp | 2 | 0 |
| 1d9d4534675b | tag | appnp | appnp+gate | 8 | 1 |
| 344590f90ea7 | tag | gcnii | gcnii+gate | 16 | 1 |
| efc9e796cfd3 | tag | gcnii | gcnii | 8 | 1 |
| 32bbe2fdf8f6 | tag | gcnii | gcnii+gate | 16 | 2 |
| 331bae1932a9 | tag | appnp | appnp+cosine | 8 | 2 |
| 94010e8966d0 | tag | gcnii | gcnii+cosine | 16 | 2 |
| a2d5f4e5ce1d | tag | mlp | mlp | 2 | 2 |
| 1eb0c5fe39b1 | tag | gcnii | gcnii+cosine | 16 | 3 |
| 176ff1970bca | tag | appnp | appnp | 8 | 3 |
| df8cdebc21dd | tag | gcnii | gcnii | 8 | 3 |
| 117a9a92aabd | tag | gcnii | gcnii+gate | 16 | 4 |
| c79ea97d151f | tag | gcnii | gcnii | 8 | 4 |
| 833a4638b3c1 | tag | gat | gat | 2 | 4 |
| 85025fa46480 | tag | mlp | mlp | 2 | 4 |
| 0953128fd9ee | tag | gcnii | gcnii+cosine | 16 | 5 |
| 80bbd79a4c19 | tag | mlp | mlp | 2 | 5 |
| b8f4fddaf767 | tag | appnp | appnp+gate | 8 | 6 |
| af6372f3b0f9 | tag | gcnii | gcnii+gate | 16 | 6 |
| d096b7c7a33a | tag | gcnii | gcnii | 8 | 6 |
| cfc71b760381 | tag | gcnii | gcnii+gate | 16 | 7 |
| 3c4ca36086d9 | tag | appnp | appnp+cosine | 8 | 7 |
| dea987fdb86b | tag | gcnii | gcnii+cosine | 16 | 7 |
| cc033e3e8af2 | tag | mlp | mlp | 2 | 7 |
| 2c2fbfe235af | tag | gcnii | gcnii+cosine | 16 | 8 |
| d02dc15769ac | tag | appnp | appnp | 8 | 8 |
| 91f93c4a7498 | tag | gcnii | gcnii | 8 | 8 |
| 444657956706 | tag | gcnii | gcnii+gate | 16 | 9 |
| c8c4aa343a10 | tag | gcnii | gcnii | 8 | 9 |
| 0965943cd52a | tag | gat | gat | 2 | 9 |
| de03e9887acb | tag | mlp | mlp | 2 | 9 |
| 687e56ecffb6 | tag | gcnii | gcnii+cosine | 16 | 0 |
| 209463dd0317 | tag | mlp | mlp | 2 | 0 |
| bcf7c26533cf | tag | appnp | appnp+gate | 8 | 1 |
| 38928195b430 | tag | gcnii | gcnii+gate | 16 | 1 |
| df600da829a0 | tag | gcnii | gcnii | 8 | 1 |
| 4666a226cc03 | tag | gcnii | gcnii+gate | 16 | 2 |
| 56637a3dc797 | tag | appnp | appnp+cosine | 8 | 2 |
| 71cdd5643101 | tag | gcnii | gcnii+cosine | 16 | 2 |
| e7a95c6a7514 | tag | mlp | mlp | 2 | 2 |
| a535fa81c7e3 | tag | gcnii | gcnii+cosine | 16 | 3 |
| 4df06c8d4332 | tag | appnp | appnp | 8 | 3 |
| d3bcd4e4a13c | tag | gcnii | gcnii | 8 | 3 |
| 51a2184d92f2 | tag | gcnii | gcnii+gate | 16 | 4 |
| 35a3e108f375 | tag | gcnii | gcnii | 8 | 4 |
| e632cc37ebde | tag | gat | gat | 2 | 4 |
| 980b1671caae | tag | mlp | mlp | 2 | 4 |
| 2cc9492f8b80 | tag | gcnii | gcnii+cosine | 16 | 5 |
| 3d4b38b35548 | tag | mlp | mlp | 2 | 5 |
| aab0726212b5 | tag | appnp | appnp+gate | 8 | 6 |
| fe428a9414ba | tag | gcnii | gcnii+gate | 16 | 6 |
| 893afdc38b11 | tag | gcnii | gcnii | 8 | 6 |
| ae82c388e7e5 | tag | gcnii | gcnii+gate | 16 | 7 |
| bbd16328cd51 | tag | appnp | appnp+cosine | 8 | 7 |
| 93755d8842be | tag | gcnii | gcnii+cosine | 16 | 7 |
| 96f25827e59c | tag | mlp | mlp | 2 | 7 |
| b9ddfe75e3dc | tag | gcnii | gcnii+cosine | 16 | 8 |
| bee1b04e4284 | tag | appnp | appnp | 8 | 8 |
| caee8f40b528 | tag | gcnii | gcnii | 8 | 8 |
| 7dd7a0ffc951 | tag | gcnii | gcnii+gate | 16 | 9 |
| c40298ce01d5 | tag | gcnii | gcnii | 8 | 9 |
| d7c1a3705845 | tag | gat | gat | 2 | 9 |
| e6430c98b836 | tag | mlp | mlp | 2 | 9 |
| 7b763b420ee0 | tag | gcnii | gcnii+cosine | 16 | 0 |
| 5caf99f8f612 | tag | mlp | mlp | 2 | 0 |
| c74070a05e4a | tag | appnp | appnp+gate | 8 | 1 |
| a3d02f8d09f8 | tag | gcnii | gcnii+gate | 16 | 1 |
| f0371a239417 | tag | gcnii | gcnii | 8 | 1 |
| 6344c39a5bd5 | tag | gcnii | gcnii+gate | 16 | 2 |
| ef5f43182762 | tag | appnp | appnp+cosine | 8 | 2 |
| 3c6a397f2711 | tag | gcnii | gcnii+cosine | 16 | 2 |
| cdc157c4ec80 | tag | mlp | mlp | 2 | 2 |
| 93171441a809 | tag | gcnii | gcnii+cosine | 16 | 3 |
| 6494ee3b70f1 | tag | appnp | appnp | 8 | 3 |
| a5fc5e037b84 | tag | gcnii | gcnii | 8 | 3 |
| 4f902b026cb0 | tag | gcnii | gcnii+gate | 16 | 4 |
| 30ed7bbdc471 | tag | gcnii | gcnii | 8 | 4 |
| e29cacbdba0d | tag | gat | gat | 2 | 4 |
| c0021ec0fab7 | tag | mlp | mlp | 2 | 4 |
| 4d2c4ca6bc4b | tag | gcnii | gcnii+cosine | 16 | 5 |
| 170de480a5a7 | tag | mlp | mlp | 2 | 5 |
| dce70bc0b6b9 | tag | appnp | appnp+gate | 8 | 6 |
| 903a4ff9b4ad | tag | gcnii | gcnii+gate | 16 | 6 |
| cf05df99507d | tag | gcnii | gcnii | 8 | 6 |
| 514d3b42277b | tag | gcnii | gcnii+gate | 16 | 7 |
| af9d10857b79 | tag | appnp | appnp+cosine | 8 | 7 |
| 4357bfa31b86 | tag | gcnii | gcnii+cosine | 16 | 7 |
| 5775d32c0737 | tag | mlp | mlp | 2 | 7 |
| b02211a983e9 | tag | gcnii | gcnii+cosine | 16 | 8 |
| 4c8960c70588 | tag | appnp | appnp | 8 | 8 |
| 40dfa71da12f | tag | gcnii | gcnii | 8 | 8 |
| 311f84123269 | tag | gcnii | gcnii+gate | 16 | 9 |
| 780a1ed21b55 | tag | gcnii | gcnii | 8 | 9 |
| 7e89b282c80f | tag | gat | gat | 2 | 9 |
| a5573f4f0d36 | tag | mlp | mlp | 2 | 9 |
| d6832c1111af | tag | gcnii | gcnii+cosine | 16 | 0 |
| 8841a7111586 | tag | mlp | mlp | 2 | 0 |
| 0145768ff7ed | tag | appnp | appnp+gate | 8 | 1 |
| a71379ad23d5 | tag | gcnii | gcnii+gate | 16 | 1 |
| 8e0c3f3c6124 | tag | gcnii | gcnii | 8 | 1 |
| bc125a710b15 | tag | gcnii | gcnii+gate | 16 | 2 |
| 0f211fc84156 | tag | appnp | appnp+cosine | 8 | 2 |
| a24c6dd24e17 | tag | gcnii | gcnii+cosine | 16 | 2 |
| 314fd26e9d60 | tag | mlp | mlp | 2 | 2 |
| a83a02cebab7 | tag | gcnii | gcnii+cosine | 16 | 3 |
| 7b606ea22dac | tag | appnp | appnp | 8 | 3 |
| 654c82ffaaf8 | tag | gcnii | gcnii | 8 | 3 |
| b89d65799b0e | tag | gcnii | gcnii+gate | 16 | 4 |
| 55ec4d87ac70 | tag | gcnii | gcnii | 8 | 4 |
| d60822416772 | tag | gat | gat | 2 | 4 |
| e67398ab9aad | tag | mlp | mlp | 2 | 4 |
| ae44f7bc0bcf | tag | gcnii | gcnii+cosine | 16 | 5 |
| da62f80fb1fe | tag | mlp | mlp | 2 | 5 |
| 16f5b3d543e8 | tag | appnp | appnp+gate | 8 | 6 |
| 324110ad9add | tag | gcnii | gcnii+gate | 16 | 6 |
| 3628397fc36c | tag | gcnii | gcnii | 8 | 6 |
| e581642ae9b9 | tag | gcnii | gcnii+gate | 16 | 7 |
| 452c7d0f596a | tag | appnp | appnp+cosine | 8 | 7 |
| 341fa9355889 | tag | gcnii | gcnii+cosine | 16 | 7 |
| 50d3a5250bae | tag | mlp | mlp | 2 | 7 |
| 818fddc0224f | tag | gcnii | gcnii+cosine | 16 | 8 |
| 75337a278cbb | tag | appnp | appnp | 8 | 8 |
| 05b583270539 | tag | gcnii | gcnii | 8 | 8 |
| d1375cf3735c | tag | gcnii | gcnii+gate | 16 | 9 |
| a74706d18055 | tag | gcnii | gcnii | 8 | 9 |
| 03e41a4e1604 | tag | gat | gat | 2 | 9 |
| 04cff510886e | tag | mlp | mlp | 2 | 9 |
