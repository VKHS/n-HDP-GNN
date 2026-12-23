# tag_noise

Sweep `configs/tag_noise.toml`: 800 runs expected, 640 completed, 0 failed, 160 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 68acb45d589a218180030d51492e29e40e43f8c8

## test (accuracy in %)

**test**

| tag | tag+noise=0 | tag+noise=0.2 | tag+noise=0.4 | tag+noise=0.6 | tag+noise=0.8 |
|---|---|---|---|---|---|
| appnp | 85.74 ± 1.09 (n=9) | 82.25 ± 1.29 (n=7) | 73.49 ± 1.51 (n=8) | 63.75 ± 0.69 (n=8) | 55.63 ± 1.27 (n=8) |
| appnp+cosine | 85.72 ± 1.20 (n=8) | 83.67 ± 1.00 (n=8) | 77.07 ± 1.38 (n=8) | 66.88 ± 1.30 (n=8) | 57.32 ± 1.01 (n=8) |
| appnp+gate | 87.39 ± 1.55 (n=7) | 84.64 ± 0.99 (n=9) | 77.45 ± 1.40 (n=8) | 66.25 ± 1.86 (n=8) | 55.70 ± 0.89 (n=8) |
| gat | 82.05 ± 1.57 (n=9) | 77.42 ± 2.51 (n=7) | 67.95 ± 1.72 (n=8) | 51.46 ± 2.73 (n=9) | 37.34 ± 2.45 (n=7) |
| gcn | 83.52 ± 1.22 (n=8) | 79.47 ± 1.63 (n=8) | 70.59 ± 1.78 (n=8) | 56.81 ± 1.74 (n=7) | 41.51 ± 1.32 (n=9) |
| gcn+cosine | 84.54 ± 1.50 (n=8) | 81.79 ± 1.38 (n=9) | 75.05 ± 1.84 (n=7) | 65.00 ± 1.24 (n=9) | 52.74 ± 1.61 (n=7) |
| gcn+gate | 86.64 ± 1.49 (n=8) | 83.19 ± 1.08 (n=8) | 75.42 ± 1.33 (n=8) | 63.10 ± 1.51 (n=9) | 51.11 ± 2.16 (n=7) |
| gcnii | 82.67 ± 1.41 (n=8) | 78.92 ± 0.91 (n=8) | 69.44 ± 1.41 (n=8) | 60.67 ± 0.96 (n=8) | 53.65 ± 1.14 (n=8) |
| gcnii+cosine | 83.69 ± 1.12 (n=8) | 78.08 ± 0.79 (n=8) | 69.93 ± 1.39 (n=7) | 63.05 ± 1.02 (n=9) | 56.90 ± 1.25 (n=8) |
| gcnii+gate | 84.53 ± 1.23 (n=9) | 79.17 ± 1.16 (n=8) | 71.04 ± 1.13 (n=8) | 63.41 ± 1.29 (n=8) | 56.94 ± 1.40 (n=7) |
| mlp | 56.41 ± 1.30 (n=8) | 56.11 ± 1.19 (n=8) | 56.44 ± 1.15 (n=9) | 56.01 ± 1.21 (n=7) | 56.46 ± 1.18 (n=8) |
| nhdp | 81.24 ± 1.85 (n=8) | 75.46 ± 2.37 (n=8) | 67.99 ± 1.11 (n=8) | 55.54 ± 2.53 (n=8) | 44.89 ± 1.25 (n=8) |
| nhdp-published | 78.72 ± 1.26 (n=8) | 72.41 ± 1.44 (n=9) | 65.26 ± 1.27 (n=7) | 53.83 ± 2.22 (n=8) | 46.26 ± 2.77 (n=8) |
| sgc | 78.90 ± 1.89 (n=9) | 71.45 ± 2.37 (n=8) | 58.11 ± 2.08 (n=8) | 43.29 ± 1.14 (n=8) | 30.30 ± 1.35 (n=7) |
| sgc+cosine | 81.48 ± 2.06 (n=8) | 76.60 ± 1.81 (n=7) | 65.71 ± 2.21 (n=9) | 52.16 ± 2.05 (n=8) | 38.83 ± 1.33 (n=8) |
| sgc+gate | 83.24 ± 2.04 (n=7) | 77.16 ± 1.31 (n=9) | 66.83 ± 2.32 (n=7) | 49.80 ± 1.41 (n=8) | 36.37 ± 1.74 (n=9) |

## test_macro_f1 (macro-F1 in %)

**test_macro_f1**

| tag | tag+noise=0 | tag+noise=0.2 | tag+noise=0.4 | tag+noise=0.6 | tag+noise=0.8 |
|---|---|---|---|---|---|
| appnp | 84.92 ± 1.22 (n=9) | 81.31 ± 1.28 (n=7) | 72.42 ± 1.57 (n=8) | 62.37 ± 0.64 (n=8) | 54.18 ± 1.27 (n=8) |
| appnp+cosine | 84.77 ± 1.29 (n=8) | 82.91 ± 1.33 (n=8) | 75.99 ± 1.58 (n=8) | 65.69 ± 1.35 (n=8) | 56.17 ± 0.72 (n=8) |
| appnp+gate | 86.66 ± 1.71 (n=7) | 83.73 ± 1.12 (n=9) | 76.40 ± 1.55 (n=8) | 65.01 ± 1.77 (n=8) | 54.62 ± 0.84 (n=8) |
| gat | 81.03 ± 1.87 (n=9) | 76.32 ± 2.78 (n=7) | 66.57 ± 1.89 (n=8) | 49.92 ± 2.79 (n=9) | 35.71 ± 1.96 (n=7) |
| gcn | 82.56 ± 1.61 (n=8) | 78.31 ± 1.79 (n=8) | 69.46 ± 1.95 (n=8) | 55.66 ± 1.72 (n=7) | 40.25 ± 1.17 (n=9) |
| gcn+cosine | 83.58 ± 1.55 (n=8) | 80.84 ± 1.55 (n=9) | 73.86 ± 1.98 (n=7) | 63.89 ± 1.47 (n=9) | 51.53 ± 1.67 (n=7) |
| gcn+gate | 85.79 ± 1.68 (n=8) | 82.31 ± 1.12 (n=8) | 74.08 ± 1.46 (n=8) | 61.81 ± 1.49 (n=9) | 49.71 ± 1.91 (n=7) |
| gcnii | 81.60 ± 1.82 (n=8) | 78.04 ± 0.88 (n=8) | 68.04 ± 1.69 (n=8) | 59.49 ± 1.25 (n=8) | 52.38 ± 1.21 (n=8) |
| gcnii+cosine | 82.76 ± 1.38 (n=8) | 77.27 ± 1.03 (n=8) | 68.74 ± 1.56 (n=7) | 61.82 ± 0.94 (n=9) | 55.77 ± 1.06 (n=8) |
| gcnii+gate | 83.62 ± 1.39 (n=9) | 78.28 ± 1.56 (n=8) | 69.83 ± 1.20 (n=8) | 62.17 ± 1.21 (n=8) | 55.84 ± 1.11 (n=7) |
| mlp | 55.25 ± 1.22 (n=8) | 55.05 ± 1.18 (n=8) | 55.28 ± 1.14 (n=9) | 54.88 ± 1.09 (n=7) | 55.28 ± 1.18 (n=8) |
| nhdp | 80.15 ± 2.16 (n=8) | 74.51 ± 2.66 (n=8) | 66.76 ± 1.10 (n=8) | 54.21 ± 2.41 (n=8) | 43.39 ± 1.29 (n=8) |
| nhdp-published | 77.85 ± 1.62 (n=8) | 71.55 ± 1.47 (n=9) | 63.99 ± 1.15 (n=7) | 52.59 ± 2.09 (n=8) | 45.00 ± 2.30 (n=8) |
| sgc | 77.64 ± 2.05 (n=9) | 70.17 ± 2.59 (n=8) | 56.76 ± 2.07 (n=8) | 42.24 ± 1.29 (n=8) | 29.37 ± 1.22 (n=7) |
| sgc+cosine | 80.39 ± 2.19 (n=8) | 75.48 ± 1.78 (n=7) | 64.48 ± 2.38 (n=9) | 50.92 ± 2.23 (n=8) | 37.64 ± 1.28 (n=8) |
| sgc+gate | 82.24 ± 2.14 (n=7) | 76.04 ± 1.39 (n=9) | 65.31 ± 2.49 (n=7) | 48.41 ± 1.33 (n=8) | 35.19 ± 1.57 (n=9) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 5d1ab5c80eac | tag+noise=0 | appnp | appnp+gate | 8 | 1 |
| c9990fcaeee6 | tag+noise=0 | sgc | sgc+gate | 4 | 1 |
| a8726ef4eb23 | tag+noise=0 | gcn | gcn+gate | 2 | 1 |
| 480eeaf68ac1 | tag+noise=0 | gcnii | gcnii+cosine | 16 | 1 |
| 1017cf49de5c | tag+noise=0 | sgc | sgc+cosine | 4 | 1 |
| cfbc730d130a | tag+noise=0 | gcnii | gcnii | 8 | 2 |
| 894136c558be | tag+noise=0 | gcn | gcn | 2 | 2 |
| d89c07c96766 | tag+noise=0 | gat | gat | 2 | 2 |
| 8c49d4d9e710 | tag+noise=0 | nhdp | nhdp-published | 2 | 3 |
| e1591552d85d | tag+noise=0 | nhdp | nhdp | 2 | 3 |
| 0e5e4613fe50 | tag+noise=0 | sgc | sgc+gate | 4 | 4 |
| d13e7107066f | tag+noise=0 | appnp | appnp+cosine | 8 | 4 |
| 625c1530e2bb | tag+noise=0 | gcnii | gcnii+cosine | 16 | 4 |
| 20e1711d7a27 | tag+noise=0 | gcn | gcn+cosine | 2 | 4 |
| 820fb6cfc06a | tag+noise=0 | appnp | appnp | 8 | 4 |
| 99330b3e2768 | tag+noise=0 | gcn | gcn | 2 | 5 |
| d96989467887 | tag+noise=0 | mlp | mlp | 2 | 5 |
| 593b483cdc5e | tag+noise=0 | nhdp | nhdp-published | 2 | 6 |
| bc01079234d0 | tag+noise=0 | appnp | appnp+gate | 8 | 6 |
| 2f63e68c2675 | tag+noise=0 | gcnii | gcnii+gate | 16 | 6 |
| f88d85030d0e | tag+noise=0 | appnp | appnp+cosine | 8 | 7 |
| d99b1b64505e | tag+noise=0 | sgc | sgc+cosine | 4 | 7 |
| 52532fddcdcb | tag+noise=0 | gcn | gcn+cosine | 2 | 7 |
| 62c91ddd4f6b | tag+noise=0 | gcnii | gcnii | 8 | 7 |
| 5e978c886e72 | tag+noise=0 | sgc | sgc | 2 | 7 |
| a2d93780d69a | tag+noise=0 | mlp | mlp | 2 | 8 |
| 972c82748f26 | tag+noise=0 | nhdp | nhdp | 2 | 9 |
| 75f88b93d2f7 | tag+noise=0 | appnp | appnp+gate | 8 | 9 |
| a018deae76e8 | tag+noise=0 | sgc | sgc+gate | 4 | 9 |
| d762319823d8 | tag+noise=0 | gcn | gcn+gate | 2 | 9 |
| 0a12faba4c25 | tag+noise=0.2 | sgc | sgc+cosine | 4 | 0 |
| 6b17ca370f8e | tag+noise=0.2 | appnp | appnp | 8 | 0 |
| 0baed9a14b86 | tag+noise=0.2 | gcnii | gcnii | 8 | 0 |
| 99b78c0698d1 | tag+noise=0.2 | gcn | gcn | 2 | 0 |
| 3eb2a7cc85ef | tag+noise=0.2 | gat | gat | 2 | 0 |
| e565a5558895 | tag+noise=0.2 | nhdp | nhdp | 2 | 2 |
| bc33a997dd4b | tag+noise=0.2 | gcnii | gcnii+gate | 16 | 2 |
| 41d6b1ecb677 | tag+noise=0.2 | sgc | sgc+gate | 4 | 2 |
| f20e98da2734 | tag+noise=0.2 | appnp | appnp+cosine | 8 | 2 |
| 515c79eee6f7 | tag+noise=0.2 | gcnii | gcnii+cosine | 16 | 2 |
| fdbb0add058e | tag+noise=0.2 | appnp | appnp | 8 | 3 |
| 3b6efda068be | tag+noise=0.2 | sgc | sgc | 2 | 3 |
| bb810fa730ff | tag+noise=0.2 | gcn | gcn | 2 | 3 |
| c0eca5a7ffa1 | tag+noise=0.2 | mlp | mlp | 2 | 3 |
| 0b175e61c512 | tag+noise=0.2 | nhdp | nhdp-published | 2 | 4 |
| 4046229bdd3f | tag+noise=0.2 | gcnii | gcnii+gate | 16 | 5 |
| 7986303c0830 | tag+noise=0.2 | gcn | gcn+gate | 2 | 5 |
| dd70815ea0df | tag+noise=0.2 | appnp | appnp+cosine | 8 | 5 |
| e9cb463c1764 | tag+noise=0.2 | sgc | sgc+cosine | 4 | 5 |
| e50e8dde1095 | tag+noise=0.2 | gcn | gcn+cosine | 2 | 5 |
| f423a4e2ebc9 | tag+noise=0.2 | sgc | sgc | 2 | 6 |
| 15978f738bd7 | tag+noise=0.2 | gat | gat | 2 | 6 |
| 50afcc116134 | tag+noise=0.2 | mlp | mlp | 2 | 6 |
| 6d030ff2590e | tag+noise=0.2 | nhdp | nhdp | 2 | 7 |
| 6b2d7638c08a | tag+noise=0.2 | appnp | appnp+gate | 8 | 7 |
| 8c190cdec408 | tag+noise=0.2 | gcn | gcn+gate | 2 | 8 |
| 71ef7b37d734 | tag+noise=0.2 | gcnii | gcnii+cosine | 16 | 8 |
| 61a87f0baf14 | tag+noise=0.2 | sgc | sgc+cosine | 4 | 8 |
| cafb3a95bc7b | tag+noise=0.2 | appnp | appnp | 8 | 8 |
| 277f40bc638f | tag+noise=0.2 | gcnii | gcnii | 8 | 8 |
| 67d4e8093291 | tag+noise=0.2 | gat | gat | 2 | 9 |
| f0681411ec1d | tag+noise=0.4 | nhdp | nhdp-published | 2 | 0 |
| b78fded47b53 | tag+noise=0.4 | nhdp | nhdp | 2 | 0 |
| 958595944d81 | tag+noise=0.4 | gcnii | gcnii+gate | 16 | 0 |
| c00981b3eda9 | tag+noise=0.4 | sgc | sgc+gate | 4 | 0 |
| e9f4142d8a27 | tag+noise=0.4 | gcnii | gcnii+cosine | 16 | 1 |
| 0fa1c18471bc | tag+noise=0.4 | gcn | gcn+cosine | 2 | 1 |
| 002619d58112 | tag+noise=0.4 | appnp | appnp | 8 | 1 |
| 5851efdfa853 | tag+noise=0.4 | sgc | sgc | 2 | 1 |
| b1e0d4b6da03 | tag+noise=0.4 | gcn | gcn | 2 | 1 |
| 9432bf1d465c | tag+noise=0.4 | nhdp | nhdp-published | 2 | 3 |
| d4badede68dc | tag+noise=0.4 | appnp | appnp+gate | 8 | 3 |
| 64b22db2e5ec | tag+noise=0.4 | gcnii | gcnii+gate | 16 | 3 |
| b3d6891bc467 | tag+noise=0.4 | gcn | gcn+gate | 2 | 3 |
| 838c30b1a63e | tag+noise=0.4 | appnp | appnp+cosine | 8 | 3 |
| 111199d0cfc0 | tag+noise=0.4 | gcn | gcn+cosine | 2 | 4 |
| 5cb90dbe063f | tag+noise=0.4 | gcnii | gcnii | 8 | 4 |
| 26aede3b3961 | tag+noise=0.4 | sgc | sgc | 2 | 4 |
| 3aca2b562470 | tag+noise=0.4 | gat | gat | 2 | 4 |
| 61bfb0b01506 | tag+noise=0.4 | mlp | mlp | 2 | 4 |
| af549ff99d67 | tag+noise=0.4 | appnp | appnp+gate | 8 | 6 |
| b702dad5f151 | tag+noise=0.4 | sgc | sgc+gate | 4 | 6 |
| 94cf254a7419 | tag+noise=0.4 | gcn | gcn+gate | 2 | 6 |
| 2b6d8c24b97e | tag+noise=0.4 | gcnii | gcnii+cosine | 16 | 6 |
| 3f13c260d56d | tag+noise=0.4 | sgc | sgc+cosine | 4 | 6 |
| 969a45bce11d | tag+noise=0.4 | gcnii | gcnii | 8 | 7 |
| 5717981ed9de | tag+noise=0.4 | gcn | gcn | 2 | 7 |
| 9bca75b3e5d4 | tag+noise=0.4 | gat | gat | 2 | 7 |
| 80b3fe3adbc7 | tag+noise=0.4 | nhdp | nhdp-published | 2 | 8 |
| 886f18d1b7fe | tag+noise=0.4 | nhdp | nhdp | 2 | 8 |
| 83cabfacba2e | tag+noise=0.4 | sgc | sgc+gate | 4 | 9 |
| b17ddf0f8fe5 | tag+noise=0.4 | appnp | appnp+cosine | 8 | 9 |
| 1bf4174e9bdd | tag+noise=0.4 | gcnii | gcnii+cosine | 16 | 9 |
| a0a8a8c2b001 | tag+noise=0.4 | gcn | gcn+cosine | 2 | 9 |
| 40bd77c34a1d | tag+noise=0.4 | appnp | appnp | 8 | 9 |
| 00819627525d | tag+noise=0.6 | gcn | gcn | 2 | 0 |
| 9d8b7f0016e9 | tag+noise=0.6 | mlp | mlp | 2 | 0 |
| 60506164d0cb | tag+noise=0.6 | nhdp | nhdp-published | 2 | 1 |
| aaa469cdcf57 | tag+noise=0.6 | appnp | appnp+gate | 8 | 1 |
| 46c26b5efb1f | tag+noise=0.6 | gcnii | gcnii+gate | 16 | 1 |
| 6098b0bc4a71 | tag+noise=0.6 | appnp | appnp+cosine | 8 | 2 |
| 21baa3ba677b | tag+noise=0.6 | sgc | sgc+cosine | 4 | 2 |
| 982c716db966 | tag+noise=0.6 | gcn | gcn+cosine | 2 | 2 |
| 348d2b0d72bb | tag+noise=0.6 | gcnii | gcnii | 8 | 2 |
| 856d25101032 | tag+noise=0.6 | sgc | sgc | 2 | 2 |
| 4f0369f5afc5 | tag+noise=0.6 | mlp | mlp | 2 | 3 |
| ac192414dfd2 | tag+noise=0.6 | nhdp | nhdp | 2 | 4 |
| 92be86047aa9 | tag+noise=0.6 | appnp | appnp+gate | 8 | 4 |
| 545faad9d1b1 | tag+noise=0.6 | sgc | sgc+gate | 4 | 4 |
| fef63679cec7 | tag+noise=0.6 | gcn | gcn+gate | 2 | 4 |
| 46ed40a8638c | tag+noise=0.6 | sgc | sgc+cosine | 4 | 5 |
| 2abcfbd0b4f7 | tag+noise=0.6 | appnp | appnp | 8 | 5 |
| 9b582ff12607 | tag+noise=0.6 | gcnii | gcnii | 8 | 5 |
| 12acafc53c27 | tag+noise=0.6 | gcn | gcn | 2 | 5 |
| 4f32b0b865c0 | tag+noise=0.6 | gat | gat | 2 | 5 |
| 35c9505933d0 | tag+noise=0.6 | nhdp | nhdp | 2 | 7 |
| 2bafd3a185b9 | tag+noise=0.6 | gcnii | gcnii+gate | 16 | 7 |
| 2f5a1569e816 | tag+noise=0.6 | sgc | sgc+gate | 4 | 7 |
| fafda1d60a69 | tag+noise=0.6 | appnp | appnp+cosine | 8 | 7 |
| 0ed6bfd6996e | tag+noise=0.6 | gcnii | gcnii+cosine | 16 | 7 |
| 977d94da082a | tag+noise=0.6 | appnp | appnp | 8 | 8 |
| 73734e068d31 | tag+noise=0.6 | sgc | sgc | 2 | 8 |
| 997372be30dd | tag+noise=0.6 | gcn | gcn | 2 | 8 |
| 41f271c6d736 | tag+noise=0.6 | mlp | mlp | 2 | 8 |
| ecc6dbfd89cd | tag+noise=0.6 | nhdp | nhdp-published | 2 | 9 |
| 4350522f8077 | tag+noise=0.8 | gcnii | gcnii+gate | 16 | 0 |
| 370dd61d51b5 | tag+noise=0.8 | gcn | gcn+gate | 2 | 0 |
| 92f684736cf1 | tag+noise=0.8 | appnp | appnp+cosine | 8 | 0 |
| 364f14f5e163 | tag+noise=0.8 | sgc | sgc+cosine | 4 | 0 |
| 93a0849698df | tag+noise=0.8 | gcn | gcn+cosine | 2 | 0 |
| 616d609d8c31 | tag+noise=0.8 | sgc | sgc | 2 | 1 |
| 9dd35a61e10d | tag+noise=0.8 | gat | gat | 2 | 1 |
| 253c2d25b3e9 | tag+noise=0.8 | mlp | mlp | 2 | 1 |
| d0434f5cf480 | tag+noise=0.8 | nhdp | nhdp | 2 | 2 |
| 5b922779a073 | tag+noise=0.8 | appnp | appnp+gate | 8 | 2 |
| 452657e12305 | tag+noise=0.8 | gcn | gcn+gate | 2 | 3 |
| 318d29a7b951 | tag+noise=0.8 | gcnii | gcnii+cosine | 16 | 3 |
| a088c45e57ce | tag+noise=0.8 | sgc | sgc+cosine | 4 | 3 |
| 894d8fdeeaf8 | tag+noise=0.8 | appnp | appnp | 8 | 3 |
| 0b4cf71b41d7 | tag+noise=0.8 | gcnii | gcnii | 8 | 3 |
| 3f21d5537455 | tag+noise=0.8 | gat | gat | 2 | 4 |
| 7a73428fecaa | tag+noise=0.8 | nhdp | nhdp-published | 2 | 5 |
| ccc75a09bb75 | tag+noise=0.8 | nhdp | nhdp | 2 | 5 |
| f6dc61c337c4 | tag+noise=0.8 | gcnii | gcnii+gate | 16 | 5 |
| cdc0e5dc5db8 | tag+noise=0.8 | sgc | sgc+gate | 4 | 5 |
| eaa132236ff0 | tag+noise=0.8 | gcnii | gcnii+cosine | 16 | 6 |
| 88075ff19c45 | tag+noise=0.8 | gcn | gcn+cosine | 2 | 6 |
| af7526ea6a74 | tag+noise=0.8 | appnp | appnp | 8 | 6 |
| 90d295da46cb | tag+noise=0.8 | sgc | sgc | 2 | 6 |
| 544d9f70510c | tag+noise=0.8 | gcn | gcn | 2 | 6 |
| 02378da00a1b | tag+noise=0.8 | nhdp | nhdp-published | 2 | 8 |
| e23cbeba2712 | tag+noise=0.8 | appnp | appnp+gate | 8 | 8 |
| 3e28c6e92bc2 | tag+noise=0.8 | gcnii | gcnii+gate | 16 | 8 |
| c2039039ff6a | tag+noise=0.8 | gcn | gcn+gate | 2 | 8 |
| f04df5a8d413 | tag+noise=0.8 | appnp | appnp+cosine | 8 | 8 |
| 3fcd27064205 | tag+noise=0.8 | gcn | gcn+cosine | 2 | 9 |
| 1a5103c924d0 | tag+noise=0.8 | gcnii | gcnii | 8 | 9 |
| 11e4ba7b2406 | tag+noise=0.8 | sgc | sgc | 2 | 9 |
| 199bb6ae99f5 | tag+noise=0.8 | gat | gat | 2 | 9 |
| 9bb92c191661 | tag+noise=0.8 | mlp | mlp | 2 | 9 |
