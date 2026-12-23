# tag_noise

Sweep `configs/tag_noise.toml`: 800 runs expected, 704 completed, 0 failed, 96 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 68acb45d589a218180030d51492e29e40e43f8c8

## test (accuracy in %)

**test**

| tag | tag+noise=0 | tag+noise=0.2 | tag+noise=0.4 | tag+noise=0.6 | tag+noise=0.8 |
|---|---|---|---|---|---|
| appnp | 85.99 ± 1.12 (n=10) | 82.15 ± 1.10 (n=8) | 73.41 ± 1.31 (n=9) | 63.34 ± 1.13 (n=9) | 55.63 ± 1.27 (n=8) |
| appnp+cosine | 85.93 ± 1.14 (n=9) | 83.67 ± 1.00 (n=8) | 77.17 ± 1.21 (n=9) | 67.23 ± 1.39 (n=9) | 56.89 ± 1.32 (n=9) |
| appnp+gate | 87.20 ± 1.37 (n=8) | 84.75 ± 0.90 (n=10) | 77.58 ± 1.24 (n=9) | 66.25 ± 1.86 (n=8) | 56.01 ± 1.05 (n=9) |
| gat | 82.05 ± 1.57 (n=9) | 77.59 ± 1.87 (n=9) | 67.95 ± 1.72 (n=8) | 51.58 ± 2.41 (n=10) | 37.60 ± 2.14 (n=8) |
| gcn | 83.14 ± 1.37 (n=9) | 79.47 ± 1.63 (n=8) | 70.58 ± 1.53 (n=9) | 56.74 ± 1.47 (n=8) | 41.46 ± 1.17 (n=10) |
| gcn+cosine | 84.54 ± 1.50 (n=8) | 81.50 ± 1.38 (n=10) | 75.30 ± 1.65 (n=8) | 65.00 ± 1.24 (n=9) | 52.94 ± 1.24 (n=9) |
| gcn+gate | 86.52 ± 1.31 (n=9) | 82.88 ± 1.17 (n=9) | 75.42 ± 1.33 (n=8) | 63.38 ± 1.48 (n=10) | 51.23 ± 1.83 (n=8) |
| gcnii | 83.00 ± 1.44 (n=9) | 78.55 ± 1.15 (n=9) | 69.52 ± 1.23 (n=9) | 60.67 ± 0.96 (n=8) | 53.67 ± 0.98 (n=9) |
| gcnii+cosine | 83.69 ± 1.12 (n=8) | 78.12 ± 0.69 (n=9) | 69.90 ± 1.16 (n=8) | 63.02 ± 0.90 (n=10) | 56.85 ± 1.08 (n=9) |
| gcnii+gate | 84.58 ± 1.08 (n=10) | 79.15 ± 1.00 (n=9) | 71.04 ± 1.13 (n=8) | 63.29 ± 1.14 (n=9) | 56.98 ± 1.18 (n=8) |
| mlp | 56.26 ± 1.16 (n=9) | 56.11 ± 1.19 (n=8) | 56.34 ± 1.03 (n=10) | 56.31 ± 1.23 (n=8) | 56.56 ± 1.03 (n=9) |
| nhdp | 81.13 ± 1.61 (n=9) | 75.59 ± 2.06 (n=9) | 67.54 ± 1.41 (n=9) | 55.82 ± 2.27 (n=9) | 44.89 ± 1.25 (n=8) |
| nhdp-published | 78.72 ± 1.26 (n=8) | 72.75 ± 1.48 (n=10) | 65.37 ± 1.10 (n=8) | 54.14 ± 2.04 (n=9) | 46.19 ± 2.39 (n=9) |
| sgc | 79.06 ± 1.69 (n=10) | 71.53 ± 2.05 (n=9) | 58.11 ± 2.08 (n=8) | 43.44 ± 1.03 (n=9) | 30.39 ± 1.15 (n=8) |
| sgc+cosine | 81.25 ± 1.85 (n=9) | 76.64 ± 1.52 (n=8) | 65.92 ± 2.00 (n=10) | 51.99 ± 1.80 (n=9) | 38.83 ± 1.33 (n=8) |
| sgc+gate | 83.56 ± 1.87 (n=8) | 77.16 ± 1.31 (n=9) | 66.48 ± 1.75 (n=9) | 49.80 ± 1.41 (n=8) | 36.27 ± 1.54 (n=10) |

## test_macro_f1 (macro-F1 in %)

**test_macro_f1**

| tag | tag+noise=0 | tag+noise=0.2 | tag+noise=0.4 | tag+noise=0.6 | tag+noise=0.8 |
|---|---|---|---|---|---|
| appnp | 85.21 ± 1.26 (n=10) | 81.25 ± 1.08 (n=8) | 72.32 ± 1.38 (n=9) | 61.99 ± 1.04 (n=9) | 54.18 ± 1.27 (n=8) |
| appnp+cosine | 85.04 ± 1.28 (n=9) | 82.91 ± 1.33 (n=8) | 76.13 ± 1.40 (n=9) | 65.98 ± 1.34 (n=9) | 55.74 ± 1.17 (n=9) |
| appnp+gate | 86.45 ± 1.52 (n=8) | 83.87 ± 1.03 (n=10) | 76.53 ± 1.36 (n=9) | 65.01 ± 1.77 (n=8) | 54.84 ± 0.87 (n=9) |
| gat | 81.03 ± 1.87 (n=9) | 76.55 ± 2.13 (n=9) | 66.57 ± 1.89 (n=8) | 49.97 ± 2.45 (n=10) | 35.91 ± 1.70 (n=8) |
| gcn | 82.17 ± 1.65 (n=9) | 78.31 ± 1.79 (n=8) | 69.43 ± 1.68 (n=9) | 55.66 ± 1.44 (n=8) | 40.19 ± 1.03 (n=10) |
| gcn+cosine | 83.58 ± 1.55 (n=8) | 80.54 ± 1.52 (n=10) | 74.18 ± 1.82 (n=8) | 63.89 ± 1.47 (n=9) | 51.75 ± 1.32 (n=9) |
| gcn+gate | 85.64 ± 1.48 (n=9) | 81.92 ± 1.32 (n=9) | 74.08 ± 1.46 (n=8) | 62.10 ± 1.47 (n=10) | 49.89 ± 1.65 (n=8) |
| gcnii | 81.93 ± 1.74 (n=9) | 77.56 ± 1.34 (n=9) | 68.21 ± 1.50 (n=9) | 59.49 ± 1.25 (n=8) | 52.41 ± 1.05 (n=9) |
| gcnii+cosine | 82.76 ± 1.38 (n=8) | 77.22 ± 0.89 (n=9) | 68.71 ± 1.31 (n=8) | 61.80 ± 0.82 (n=10) | 55.71 ± 0.93 (n=9) |
| gcnii+gate | 83.65 ± 1.22 (n=10) | 78.26 ± 1.34 (n=9) | 69.83 ± 1.20 (n=8) | 62.07 ± 1.06 (n=9) | 55.87 ± 0.93 (n=8) |
| mlp | 55.09 ± 1.12 (n=9) | 55.05 ± 1.18 (n=8) | 55.20 ± 1.01 (n=10) | 55.15 ± 1.12 (n=8) | 55.39 ± 1.05 (n=9) |
| nhdp | 80.10 ± 1.87 (n=9) | 74.57 ± 2.29 (n=9) | 66.26 ± 1.50 (n=9) | 54.45 ± 2.14 (n=9) | 43.39 ± 1.29 (n=8) |
| nhdp-published | 77.85 ± 1.62 (n=8) | 71.95 ± 1.58 (n=10) | 64.10 ± 0.99 (n=8) | 52.84 ± 1.89 (n=9) | 44.86 ± 2.00 (n=9) |
| sgc | 77.87 ± 1.87 (n=10) | 70.23 ± 2.23 (n=9) | 56.76 ± 2.07 (n=8) | 42.29 ± 1.11 (n=9) | 29.47 ± 1.04 (n=8) |
| sgc+cosine | 80.14 ± 1.97 (n=9) | 75.64 ± 1.54 (n=8) | 64.65 ± 2.13 (n=10) | 50.70 ± 1.98 (n=9) | 37.64 ± 1.28 (n=8) |
| sgc+gate | 82.60 ± 1.98 (n=8) | 76.04 ± 1.39 (n=9) | 65.05 ± 1.84 (n=9) | 48.41 ± 1.33 (n=8) | 35.03 ± 1.43 (n=10) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| c9990fcaeee6 | tag+noise=0 | sgc | sgc+gate | 4 | 1 |
| a8726ef4eb23 | tag+noise=0 | gcn | gcn+gate | 2 | 1 |
| 480eeaf68ac1 | tag+noise=0 | gcnii | gcnii+cosine | 16 | 1 |
| 894136c558be | tag+noise=0 | gcn | gcn | 2 | 2 |
| d89c07c96766 | tag+noise=0 | gat | gat | 2 | 2 |
| 8c49d4d9e710 | tag+noise=0 | nhdp | nhdp-published | 2 | 3 |
| d13e7107066f | tag+noise=0 | appnp | appnp+cosine | 8 | 4 |
| 625c1530e2bb | tag+noise=0 | gcnii | gcnii+cosine | 16 | 4 |
| 20e1711d7a27 | tag+noise=0 | gcn | gcn+cosine | 2 | 4 |
| d96989467887 | tag+noise=0 | mlp | mlp | 2 | 5 |
| 593b483cdc5e | tag+noise=0 | nhdp | nhdp-published | 2 | 6 |
| bc01079234d0 | tag+noise=0 | appnp | appnp+gate | 8 | 6 |
| d99b1b64505e | tag+noise=0 | sgc | sgc+cosine | 4 | 7 |
| 52532fddcdcb | tag+noise=0 | gcn | gcn+cosine | 2 | 7 |
| 62c91ddd4f6b | tag+noise=0 | gcnii | gcnii | 8 | 7 |
| 972c82748f26 | tag+noise=0 | nhdp | nhdp | 2 | 9 |
| 75f88b93d2f7 | tag+noise=0 | appnp | appnp+gate | 8 | 9 |
| a018deae76e8 | tag+noise=0 | sgc | sgc+gate | 4 | 9 |
| 6b17ca370f8e | tag+noise=0.2 | appnp | appnp | 8 | 0 |
| 0baed9a14b86 | tag+noise=0.2 | gcnii | gcnii | 8 | 0 |
| 99b78c0698d1 | tag+noise=0.2 | gcn | gcn | 2 | 0 |
| bc33a997dd4b | tag+noise=0.2 | gcnii | gcnii+gate | 16 | 2 |
| 41d6b1ecb677 | tag+noise=0.2 | sgc | sgc+gate | 4 | 2 |
| f20e98da2734 | tag+noise=0.2 | appnp | appnp+cosine | 8 | 2 |
| 3b6efda068be | tag+noise=0.2 | sgc | sgc | 2 | 3 |
| bb810fa730ff | tag+noise=0.2 | gcn | gcn | 2 | 3 |
| c0eca5a7ffa1 | tag+noise=0.2 | mlp | mlp | 2 | 3 |
| 7986303c0830 | tag+noise=0.2 | gcn | gcn+gate | 2 | 5 |
| dd70815ea0df | tag+noise=0.2 | appnp | appnp+cosine | 8 | 5 |
| e9cb463c1764 | tag+noise=0.2 | sgc | sgc+cosine | 4 | 5 |
| 15978f738bd7 | tag+noise=0.2 | gat | gat | 2 | 6 |
| 50afcc116134 | tag+noise=0.2 | mlp | mlp | 2 | 6 |
| 6d030ff2590e | tag+noise=0.2 | nhdp | nhdp | 2 | 7 |
| 71ef7b37d734 | tag+noise=0.2 | gcnii | gcnii+cosine | 16 | 8 |
| 61a87f0baf14 | tag+noise=0.2 | sgc | sgc+cosine | 4 | 8 |
| cafb3a95bc7b | tag+noise=0.2 | appnp | appnp | 8 | 8 |
| f0681411ec1d | tag+noise=0.4 | nhdp | nhdp-published | 2 | 0 |
| b78fded47b53 | tag+noise=0.4 | nhdp | nhdp | 2 | 0 |
| 958595944d81 | tag+noise=0.4 | gcnii | gcnii+gate | 16 | 0 |
| 0fa1c18471bc | tag+noise=0.4 | gcn | gcn+cosine | 2 | 1 |
| 002619d58112 | tag+noise=0.4 | appnp | appnp | 8 | 1 |
| 5851efdfa853 | tag+noise=0.4 | sgc | sgc | 2 | 1 |
| d4badede68dc | tag+noise=0.4 | appnp | appnp+gate | 8 | 3 |
| 64b22db2e5ec | tag+noise=0.4 | gcnii | gcnii+gate | 16 | 3 |
| b3d6891bc467 | tag+noise=0.4 | gcn | gcn+gate | 2 | 3 |
| 5cb90dbe063f | tag+noise=0.4 | gcnii | gcnii | 8 | 4 |
| 26aede3b3961 | tag+noise=0.4 | sgc | sgc | 2 | 4 |
| 3aca2b562470 | tag+noise=0.4 | gat | gat | 2 | 4 |
| b702dad5f151 | tag+noise=0.4 | sgc | sgc+gate | 4 | 6 |
| 94cf254a7419 | tag+noise=0.4 | gcn | gcn+gate | 2 | 6 |
| 2b6d8c24b97e | tag+noise=0.4 | gcnii | gcnii+cosine | 16 | 6 |
| 5717981ed9de | tag+noise=0.4 | gcn | gcn | 2 | 7 |
| 9bca75b3e5d4 | tag+noise=0.4 | gat | gat | 2 | 7 |
| 80b3fe3adbc7 | tag+noise=0.4 | nhdp | nhdp-published | 2 | 8 |
| b17ddf0f8fe5 | tag+noise=0.4 | appnp | appnp+cosine | 8 | 9 |
| 1bf4174e9bdd | tag+noise=0.4 | gcnii | gcnii+cosine | 16 | 9 |
| a0a8a8c2b001 | tag+noise=0.4 | gcn | gcn+cosine | 2 | 9 |
| 9d8b7f0016e9 | tag+noise=0.6 | mlp | mlp | 2 | 0 |
| 60506164d0cb | tag+noise=0.6 | nhdp | nhdp-published | 2 | 1 |
| aaa469cdcf57 | tag+noise=0.6 | appnp | appnp+gate | 8 | 1 |
| 21baa3ba677b | tag+noise=0.6 | sgc | sgc+cosine | 4 | 2 |
| 982c716db966 | tag+noise=0.6 | gcn | gcn+cosine | 2 | 2 |
| 348d2b0d72bb | tag+noise=0.6 | gcnii | gcnii | 8 | 2 |
| ac192414dfd2 | tag+noise=0.6 | nhdp | nhdp | 2 | 4 |
| 92be86047aa9 | tag+noise=0.6 | appnp | appnp+gate | 8 | 4 |
| 545faad9d1b1 | tag+noise=0.6 | sgc | sgc+gate | 4 | 4 |
| 2abcfbd0b4f7 | tag+noise=0.6 | appnp | appnp | 8 | 5 |
| 9b582ff12607 | tag+noise=0.6 | gcnii | gcnii | 8 | 5 |
| 12acafc53c27 | tag+noise=0.6 | gcn | gcn | 2 | 5 |
| 2bafd3a185b9 | tag+noise=0.6 | gcnii | gcnii+gate | 16 | 7 |
| 2f5a1569e816 | tag+noise=0.6 | sgc | sgc+gate | 4 | 7 |
| fafda1d60a69 | tag+noise=0.6 | appnp | appnp+cosine | 8 | 7 |
| 73734e068d31 | tag+noise=0.6 | sgc | sgc | 2 | 8 |
| 997372be30dd | tag+noise=0.6 | gcn | gcn | 2 | 8 |
| 41f271c6d736 | tag+noise=0.6 | mlp | mlp | 2 | 8 |
| 370dd61d51b5 | tag+noise=0.8 | gcn | gcn+gate | 2 | 0 |
| 92f684736cf1 | tag+noise=0.8 | appnp | appnp+cosine | 8 | 0 |
| 364f14f5e163 | tag+noise=0.8 | sgc | sgc+cosine | 4 | 0 |
| 9dd35a61e10d | tag+noise=0.8 | gat | gat | 2 | 1 |
| 253c2d25b3e9 | tag+noise=0.8 | mlp | mlp | 2 | 1 |
| d0434f5cf480 | tag+noise=0.8 | nhdp | nhdp | 2 | 2 |
| 318d29a7b951 | tag+noise=0.8 | gcnii | gcnii+cosine | 16 | 3 |
| a088c45e57ce | tag+noise=0.8 | sgc | sgc+cosine | 4 | 3 |
| 894d8fdeeaf8 | tag+noise=0.8 | appnp | appnp | 8 | 3 |
| 7a73428fecaa | tag+noise=0.8 | nhdp | nhdp-published | 2 | 5 |
| ccc75a09bb75 | tag+noise=0.8 | nhdp | nhdp | 2 | 5 |
| f6dc61c337c4 | tag+noise=0.8 | gcnii | gcnii+gate | 16 | 5 |
| 88075ff19c45 | tag+noise=0.8 | gcn | gcn+cosine | 2 | 6 |
| af7526ea6a74 | tag+noise=0.8 | appnp | appnp | 8 | 6 |
| 90d295da46cb | tag+noise=0.8 | sgc | sgc | 2 | 6 |
| e23cbeba2712 | tag+noise=0.8 | appnp | appnp+gate | 8 | 8 |
| 3e28c6e92bc2 | tag+noise=0.8 | gcnii | gcnii+gate | 16 | 8 |
| c2039039ff6a | tag+noise=0.8 | gcn | gcn+gate | 2 | 8 |
| 1a5103c924d0 | tag+noise=0.8 | gcnii | gcnii | 8 | 9 |
| 11e4ba7b2406 | tag+noise=0.8 | sgc | sgc | 2 | 9 |
| 199bb6ae99f5 | tag+noise=0.8 | gat | gat | 2 | 9 |
