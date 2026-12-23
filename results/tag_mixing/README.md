# tag_mixing

Sweep `configs/tag_mixing.toml`: 480 runs expected, 448 completed, 0 failed, 32 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 68acb45d589a218180030d51492e29e40e43f8c8

## test (accuracy in %)

**test**

| tag | tag+a0=1 | tag+a0=3 | tag+a0=10 |
|---|---|---|---|
| appnp | 78.52 ± 1.35 (n=10) | 69.14 ± 1.01 (n=9) | 61.29 ± 1.81 (n=9) |
| appnp+cosine | 79.04 ± 1.39 (n=9) | 69.22 ± 0.95 (n=9) | 60.93 ± 1.22 (n=10) |
| appnp+gate | 80.58 ± 1.35 (n=9) | 71.36 ± 0.75 (n=10) | 62.55 ± 1.15 (n=9) |
| gat | 71.19 ± 1.21 (n=10) | 56.74 ± 1.68 (n=9) | 45.77 ± 1.46 (n=9) |
| gcn | 73.09 ± 1.14 (n=10) | 60.15 ± 0.76 (n=9) | 48.10 ± 1.39 (n=9) |
| gcn+cosine | 76.34 ± 1.37 (n=9) | 65.71 ± 1.15 (n=9) | 55.68 ± 1.06 (n=10) |
| gcn+gate | 79.04 ± 1.25 (n=9) | 68.95 ± 0.80 (n=9) | 58.48 ± 1.10 (n=10) |
| gcnii | 74.89 ± 1.47 (n=10) | 64.85 ± 1.25 (n=9) | 57.83 ± 1.72 (n=9) |
| gcnii+cosine | 75.91 ± 1.14 (n=9) | 67.69 ± 1.25 (n=9) | 61.53 ± 1.36 (n=10) |
| gcnii+gate | 76.99 ± 1.09 (n=9) | 68.75 ± 1.02 (n=10) | 62.24 ± 1.46 (n=9) |
| mlp | 57.02 ± 0.58 (n=9) | 56.34 ± 0.97 (n=10) | 56.18 ± 1.57 (n=9) |
| nhdp | 72.87 ± 1.09 (n=9) | 62.26 ± 1.28 (n=10) | 52.13 ± 2.28 (n=9) |
| nhdp-published | 72.65 ± 1.15 (n=9) | 64.86 ± 0.96 (n=10) | 56.75 ± 1.52 (n=9) |
| sgc | 65.07 ± 1.61 (n=10) | 50.31 ± 1.33 (n=9) | 38.79 ± 1.29 (n=9) |
| sgc+cosine | 70.39 ± 1.21 (n=9) | 56.16 ± 1.61 (n=9) | 44.97 ± 1.14 (n=10) |
| sgc+gate | 73.36 ± 1.49 (n=9) | 60.89 ± 0.97 (n=10) | 48.88 ± 0.99 (n=9) |

## test_macro_f1 (macro-F1 in %)

**test_macro_f1**

| tag | tag+a0=1 | tag+a0=3 | tag+a0=10 |
|---|---|---|---|
| appnp | 77.85 ± 1.28 (n=10) | 68.25 ± 1.23 (n=9) | 60.48 ± 1.70 (n=9) |
| appnp+cosine | 78.38 ± 1.30 (n=9) | 68.44 ± 0.98 (n=9) | 60.21 ± 1.18 (n=10) |
| appnp+gate | 79.88 ± 1.33 (n=9) | 70.63 ± 0.78 (n=10) | 61.88 ± 1.28 (n=9) |
| gat | 70.39 ± 1.10 (n=10) | 55.81 ± 1.25 (n=9) | 44.53 ± 1.53 (n=9) |
| gcn | 72.40 ± 1.02 (n=10) | 59.29 ± 0.72 (n=9) | 47.34 ± 1.42 (n=9) |
| gcn+cosine | 75.48 ± 1.34 (n=9) | 64.92 ± 1.09 (n=9) | 54.85 ± 0.95 (n=10) |
| gcn+gate | 78.26 ± 1.21 (n=9) | 68.15 ± 0.82 (n=9) | 57.58 ± 1.04 (n=10) |
| gcnii | 74.13 ± 1.38 (n=10) | 64.07 ± 1.27 (n=9) | 56.85 ± 1.56 (n=9) |
| gcnii+cosine | 75.04 ± 1.09 (n=9) | 66.64 ± 1.31 (n=9) | 60.66 ± 1.29 (n=10) |
| gcnii+gate | 76.19 ± 1.11 (n=9) | 67.75 ± 1.02 (n=10) | 61.29 ± 1.37 (n=9) |
| mlp | 55.78 ± 0.59 (n=9) | 55.15 ± 0.96 (n=10) | 55.09 ± 1.52 (n=9) |
| nhdp | 71.92 ± 1.22 (n=9) | 61.49 ± 1.08 (n=10) | 51.12 ± 1.83 (n=9) |
| nhdp-published | 71.97 ± 1.16 (n=9) | 64.07 ± 0.85 (n=10) | 55.95 ± 1.43 (n=9) |
| sgc | 64.26 ± 1.32 (n=10) | 49.62 ± 1.37 (n=9) | 38.01 ± 1.22 (n=9) |
| sgc+cosine | 69.47 ± 1.16 (n=9) | 55.33 ± 1.50 (n=9) | 44.22 ± 1.03 (n=10) |
| sgc+gate | 72.43 ± 1.42 (n=9) | 59.85 ± 0.92 (n=10) | 47.99 ± 0.94 (n=9) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| da9d937587a0 | tag+a0=1 | gcn | gcn+cosine | 2 | 0 |
| 123cb7ed8141 | tag+a0=1 | sgc | sgc+cosine | 4 | 1 |
| 37b255f31671 | tag+a0=1 | gcnii | gcnii+cosine | 16 | 2 |
| ad51197449b1 | tag+a0=1 | appnp | appnp+cosine | 8 | 3 |
| de7866b58dfd | tag+a0=1 | gcn | gcn+gate | 2 | 4 |
| fde9e3b28dfa | tag+a0=1 | sgc | sgc+gate | 4 | 5 |
| b4f216869134 | tag+a0=1 | gcnii | gcnii+gate | 16 | 6 |
| 64611e9b1461 | tag+a0=1 | appnp | appnp+gate | 8 | 7 |
| 7cef7a828286 | tag+a0=1 | nhdp | nhdp | 2 | 8 |
| eac385c90691 | tag+a0=1 | nhdp | nhdp-published | 2 | 9 |
| 5ae164b78619 | tag+a0=1 | mlp | mlp | 2 | 9 |
| 0294bfb30e80 | tag+a0=3 | gat | gat | 2 | 0 |
| 7e9ee775be1d | tag+a0=3 | gcn | gcn | 2 | 1 |
| 5fc5de152e0c | tag+a0=3 | sgc | sgc | 2 | 2 |
| 7ed321bb2fc3 | tag+a0=3 | gcnii | gcnii | 8 | 3 |
| 0be4ba8b44eb | tag+a0=3 | appnp | appnp | 8 | 4 |
| 4bd8d297d202 | tag+a0=3 | gcn | gcn+cosine | 2 | 5 |
| 8ec1302907ed | tag+a0=3 | sgc | sgc+cosine | 4 | 6 |
| 0fc46abceaa9 | tag+a0=3 | gcnii | gcnii+cosine | 16 | 7 |
| 4e2b98f1e0b3 | tag+a0=3 | appnp | appnp+cosine | 8 | 8 |
| 99e72cf48219 | tag+a0=3 | gcn | gcn+gate | 2 | 9 |
| 9d83866f6bae | tag+a0=10 | sgc | sgc+gate | 4 | 0 |
| fb5b2b9033cc | tag+a0=10 | gcnii | gcnii+gate | 16 | 1 |
| 5aaa928583ae | tag+a0=10 | appnp | appnp+gate | 8 | 2 |
| 36a03ca5e5ff | tag+a0=10 | nhdp | nhdp | 2 | 3 |
| be975320342c | tag+a0=10 | nhdp | nhdp-published | 2 | 4 |
| 3e8cf31a7665 | tag+a0=10 | mlp | mlp | 2 | 4 |
| 9ac0e545d392 | tag+a0=10 | gat | gat | 2 | 5 |
| a15766c97d5b | tag+a0=10 | gcn | gcn | 2 | 6 |
| fe325a558988 | tag+a0=10 | sgc | sgc | 2 | 7 |
| f6864fc77570 | tag+a0=10 | gcnii | gcnii | 8 | 8 |
| 3c411011be21 | tag+a0=10 | appnp | appnp | 8 | 9 |
