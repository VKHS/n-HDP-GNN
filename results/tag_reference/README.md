# tag_reference

Sweep `configs/tag_reference.toml`: 180 runs expected, 150 completed, 0 failed, 30 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 68acb45d589a218180030d51492e29e40e43f8c8

## test (accuracy in %)

**test**

| tag | tag |
|---|---|
| appnp | 84.64 ± 1.01 (n=10) |
| appnp+cosine | 85.52 ± 1.04 (n=10) |
| appnp+gate | 86.42 ± 0.99 (n=10) |
| dropedge | 81.86 ± 1.28 (n=10) |
| gat | 80.62 ± 1.49 (n=10) |
| gcn+cosine | 83.40 ± 1.27 (n=10) |
| gcn+gate | 84.95 ± 1.04 (n=10) |
| gcnii | 81.81 ± 1.18 (n=10) |
| gcnii+gate | 82.62 ± 0.93 (n=10) |
| mlp | 56.34 ± 1.03 (n=10) |
| nhdp-published | 76.53 ± 1.05 (n=10) |
| pairnorm | 79.63 ± 1.63 (n=10) |
| sgc | 75.66 ± 1.87 (n=10) |
| sgc+cosine | 79.12 ± 1.72 (n=10) |
| sgc+gate | 80.77 ± 1.32 (n=10) |

## test_macro_f1 (macro-F1 in %)

**test_macro_f1**

| tag | tag |
|---|---|
| appnp | 83.85 ± 1.10 (n=10) |
| appnp+cosine | 84.69 ± 1.15 (n=10) |
| appnp+gate | 85.54 ± 1.08 (n=10) |
| dropedge | 80.87 ± 1.43 (n=10) |
| gat | 79.58 ± 1.64 (n=10) |
| gcn+cosine | 82.45 ± 1.40 (n=10) |
| gcn+gate | 84.02 ± 1.14 (n=10) |
| gcnii | 80.80 ± 1.47 (n=10) |
| gcnii+gate | 81.65 ± 1.11 (n=10) |
| mlp | 55.20 ± 1.01 (n=10) |
| nhdp-published | 75.53 ± 1.14 (n=10) |
| pairnorm | 78.65 ± 1.71 (n=10) |
| sgc | 74.42 ± 1.97 (n=10) |
| sgc+cosine | 78.00 ± 1.80 (n=10) |
| sgc+gate | 79.62 ± 1.39 (n=10) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| e8fa35435927 | tag | nhdp | nhdp | 2 | 0 |
| 4878dad8c168 | tag | gcnii | gcnii+cosine | 16 | 0 |
| 559d3221223d | tag | gcn | gcn | 2 | 0 |
| 9ea56cadbd40 | tag | nhdp | nhdp | 2 | 1 |
| 84386ef33e52 | tag | gcnii | gcnii+cosine | 16 | 1 |
| d0f69a111b33 | tag | gcn | gcn | 2 | 1 |
| 06716c23a754 | tag | nhdp | nhdp | 2 | 2 |
| 98faed3ac472 | tag | gcnii | gcnii+cosine | 16 | 2 |
| b61f1937d462 | tag | gcn | gcn | 2 | 2 |
| 5f07257766b1 | tag | nhdp | nhdp | 2 | 3 |
| ebd287ba1d03 | tag | gcnii | gcnii+cosine | 16 | 3 |
| 2137aa4d29b2 | tag | gcn | gcn | 2 | 3 |
| d6e418f2acfc | tag | nhdp | nhdp | 2 | 4 |
| fefac95e2f75 | tag | gcnii | gcnii+cosine | 16 | 4 |
| 9e53f6730b6c | tag | gcn | gcn | 2 | 4 |
| 6a685a04d163 | tag | nhdp | nhdp | 2 | 5 |
| b6a736b93e81 | tag | gcnii | gcnii+cosine | 16 | 5 |
| 036eb4509fd5 | tag | gcn | gcn | 2 | 5 |
| 7830618d1d2c | tag | nhdp | nhdp | 2 | 6 |
| 83747a6b086e | tag | gcnii | gcnii+cosine | 16 | 6 |
| 26c7589d4ed0 | tag | gcn | gcn | 2 | 6 |
| 439bd14c7c52 | tag | nhdp | nhdp | 2 | 7 |
| 75c129135698 | tag | gcnii | gcnii+cosine | 16 | 7 |
| 38a9e4409a8f | tag | gcn | gcn | 2 | 7 |
| a1330435d0d7 | tag | nhdp | nhdp | 2 | 8 |
| b4f81dcbd95b | tag | gcnii | gcnii+cosine | 16 | 8 |
| 7a267155ede4 | tag | gcn | gcn | 2 | 8 |
| b6fa022e5302 | tag | nhdp | nhdp | 2 | 9 |
| b571fa620a97 | tag | gcnii | gcnii+cosine | 16 | 9 |
| 64a21e5d5f4b | tag | gcn | gcn | 2 | 9 |
