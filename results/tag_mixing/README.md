# tag_mixing

Sweep `configs/tag_mixing.toml`: 480 runs expected, 416 completed, 0 failed, 64 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 68acb45d589a218180030d51492e29e40e43f8c8

## test (accuracy in %)

**test**

| tag | tag+a0=1 | tag+a0=3 | tag+a0=10 |
|---|---|---|---|
| appnp | 78.29 ± 1.42 (n=9) | 69.14 ± 1.18 (n=8) | 61.29 ± 1.81 (n=9) |
| appnp+cosine | 78.74 ± 1.40 (n=8) | 69.22 ± 0.95 (n=9) | 60.71 ± 1.26 (n=9) |
| appnp+gate | 80.58 ± 1.35 (n=9) | 71.19 ± 0.74 (n=9) | 62.86 ± 1.05 (n=8) |
| gat | 71.19 ± 1.21 (n=10) | 56.92 ± 1.89 (n=8) | 46.19 ± 1.26 (n=8) |
| gcn | 73.09 ± 1.14 (n=10) | 60.14 ± 0.88 (n=8) | 47.78 ± 1.37 (n=8) |
| gcn+cosine | 76.25 ± 1.58 (n=8) | 65.64 ± 1.33 (n=8) | 55.68 ± 1.06 (n=10) |
| gcn+gate | 78.88 ± 1.38 (n=8) | 68.95 ± 0.80 (n=9) | 58.28 ± 1.15 (n=9) |
| gcnii | 75.09 ± 1.60 (n=9) | 64.76 ± 1.43 (n=8) | 57.83 ± 1.72 (n=9) |
| gcnii+cosine | 75.87 ± 1.32 (n=8) | 67.69 ± 1.25 (n=9) | 61.52 ± 1.56 (n=9) |
| gcnii+gate | 77.22 ± 1.11 (n=8) | 68.75 ± 1.02 (n=10) | 61.99 ± 1.57 (n=8) |
| mlp | 57.02 ± 0.58 (n=9) | 56.21 ± 1.06 (n=9) | 56.43 ± 1.70 (n=8) |
| nhdp | 72.87 ± 1.09 (n=9) | 62.60 ± 1.17 (n=9) | 52.15 ± 2.65 (n=8) |
| nhdp-published | 72.65 ± 1.15 (n=9) | 64.78 ± 1.07 (n=9) | 56.51 ± 1.64 (n=8) |
| sgc | 65.23 ± 1.79 (n=9) | 50.41 ± 1.52 (n=8) | 38.79 ± 1.29 (n=9) |
| sgc+cosine | 70.57 ± 1.33 (n=8) | 55.92 ± 1.76 (n=8) | 44.97 ± 1.14 (n=10) |
| sgc+gate | 73.42 ± 1.73 (n=8) | 60.89 ± 0.97 (n=10) | 48.98 ± 1.11 (n=8) |

## test_macro_f1 (macro-F1 in %)

**test_macro_f1**

| tag | tag+a0=1 | tag+a0=3 | tag+a0=10 |
|---|---|---|---|
| appnp | 77.60 ± 1.31 (n=9) | 68.18 ± 1.43 (n=8) | 60.48 ± 1.70 (n=9) |
| appnp+cosine | 78.14 ± 1.37 (n=8) | 68.44 ± 0.98 (n=9) | 59.92 ± 1.12 (n=9) |
| appnp+gate | 79.88 ± 1.33 (n=9) | 70.45 ± 0.75 (n=9) | 62.21 ± 1.20 (n=8) |
| gat | 70.39 ± 1.10 (n=10) | 55.95 ± 1.40 (n=8) | 44.87 ± 1.53 (n=8) |
| gcn | 72.40 ± 1.02 (n=10) | 59.29 ± 0.84 (n=8) | 47.11 ± 1.52 (n=8) |
| gcn+cosine | 75.38 ± 1.54 (n=8) | 64.80 ± 1.22 (n=8) | 54.85 ± 0.95 (n=10) |
| gcn+gate | 78.06 ± 1.31 (n=8) | 68.15 ± 0.82 (n=9) | 57.44 ± 1.14 (n=9) |
| gcnii | 74.30 ± 1.51 (n=9) | 64.06 ± 1.48 (n=8) | 56.85 ± 1.56 (n=9) |
| gcnii+cosine | 75.05 ± 1.27 (n=8) | 66.64 ± 1.31 (n=9) | 60.56 ± 1.44 (n=9) |
| gcnii+gate | 76.48 ± 1.03 (n=8) | 67.75 ± 1.02 (n=10) | 61.11 ± 1.53 (n=8) |
| mlp | 55.78 ± 0.59 (n=9) | 55.10 ± 1.09 (n=9) | 55.32 ± 1.65 (n=8) |
| nhdp | 71.92 ± 1.22 (n=9) | 61.72 ± 1.08 (n=9) | 51.16 ± 2.12 (n=8) |
| nhdp-published | 71.97 ± 1.16 (n=9) | 64.03 ± 0.96 (n=9) | 55.77 ± 1.59 (n=8) |
| sgc | 64.40 ± 1.46 (n=9) | 49.86 ± 1.45 (n=8) | 38.01 ± 1.22 (n=9) |
| sgc+cosine | 69.71 ± 1.19 (n=8) | 55.11 ± 1.64 (n=8) | 44.22 ± 1.03 (n=10) |
| sgc+gate | 72.37 ± 1.64 (n=8) | 59.85 ± 0.92 (n=10) | 48.07 ± 1.07 (n=8) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| da9d937587a0 | tag+a0=1 | gcn | gcn+cosine | 2 | 0 |
| 5582e4f1d475 | tag+a0=1 | sgc | sgc | 2 | 0 |
| 123cb7ed8141 | tag+a0=1 | sgc | sgc+cosine | 4 | 1 |
| 50ca13a7c375 | tag+a0=1 | gcnii | gcnii | 8 | 1 |
| 37b255f31671 | tag+a0=1 | gcnii | gcnii+cosine | 16 | 2 |
| 92b48f1b844c | tag+a0=1 | appnp | appnp | 8 | 2 |
| ad51197449b1 | tag+a0=1 | appnp | appnp+cosine | 8 | 3 |
| 2ce732f7b351 | tag+a0=1 | gcn | gcn+cosine | 2 | 3 |
| de7866b58dfd | tag+a0=1 | gcn | gcn+gate | 2 | 4 |
| 587e5767a310 | tag+a0=1 | sgc | sgc+cosine | 4 | 4 |
| fde9e3b28dfa | tag+a0=1 | sgc | sgc+gate | 4 | 5 |
| 5fa06f424167 | tag+a0=1 | gcnii | gcnii+cosine | 16 | 5 |
| b4f216869134 | tag+a0=1 | gcnii | gcnii+gate | 16 | 6 |
| b611dc5df5f0 | tag+a0=1 | appnp | appnp+cosine | 8 | 6 |
| 64611e9b1461 | tag+a0=1 | appnp | appnp+gate | 8 | 7 |
| bc04d0f725bc | tag+a0=1 | gcn | gcn+gate | 2 | 7 |
| 7cef7a828286 | tag+a0=1 | nhdp | nhdp | 2 | 8 |
| a554cea466b3 | tag+a0=1 | sgc | sgc+gate | 4 | 8 |
| eac385c90691 | tag+a0=1 | nhdp | nhdp-published | 2 | 9 |
| 2867251f0cf7 | tag+a0=1 | gcnii | gcnii+gate | 16 | 9 |
| 5ae164b78619 | tag+a0=1 | mlp | mlp | 2 | 9 |
| cf58770a383b | tag+a0=3 | appnp | appnp+gate | 8 | 0 |
| 0294bfb30e80 | tag+a0=3 | gat | gat | 2 | 0 |
| 080f19de1fbc | tag+a0=3 | nhdp | nhdp | 2 | 1 |
| 7e9ee775be1d | tag+a0=3 | gcn | gcn | 2 | 1 |
| 8cbdb795b2e9 | tag+a0=3 | nhdp | nhdp-published | 2 | 2 |
| 5fc5de152e0c | tag+a0=3 | sgc | sgc | 2 | 2 |
| 9eaa5619daf9 | tag+a0=3 | mlp | mlp | 2 | 2 |
| 7ed321bb2fc3 | tag+a0=3 | gcnii | gcnii | 8 | 3 |
| 8fac4f9756d3 | tag+a0=3 | gat | gat | 2 | 3 |
| 0be4ba8b44eb | tag+a0=3 | appnp | appnp | 8 | 4 |
| b267932eff57 | tag+a0=3 | gcn | gcn | 2 | 4 |
| 4bd8d297d202 | tag+a0=3 | gcn | gcn+cosine | 2 | 5 |
| 4ac0d07a88d8 | tag+a0=3 | sgc | sgc | 2 | 5 |
| 8ec1302907ed | tag+a0=3 | sgc | sgc+cosine | 4 | 6 |
| 82dee2a3bd17 | tag+a0=3 | gcnii | gcnii | 8 | 6 |
| 0fc46abceaa9 | tag+a0=3 | gcnii | gcnii+cosine | 16 | 7 |
| 68f098654844 | tag+a0=3 | appnp | appnp | 8 | 7 |
| 4e2b98f1e0b3 | tag+a0=3 | appnp | appnp+cosine | 8 | 8 |
| d2bfe3e6e2cb | tag+a0=3 | gcn | gcn+cosine | 2 | 8 |
| 99e72cf48219 | tag+a0=3 | gcn | gcn+gate | 2 | 9 |
| 62f1de6307a6 | tag+a0=3 | sgc | sgc+cosine | 4 | 9 |
| 9d83866f6bae | tag+a0=10 | sgc | sgc+gate | 4 | 0 |
| a7a7eb597671 | tag+a0=10 | gcnii | gcnii+cosine | 16 | 0 |
| fb5b2b9033cc | tag+a0=10 | gcnii | gcnii+gate | 16 | 1 |
| caefdf583628 | tag+a0=10 | appnp | appnp+cosine | 8 | 1 |
| 5aaa928583ae | tag+a0=10 | appnp | appnp+gate | 8 | 2 |
| e387e15ea775 | tag+a0=10 | gcn | gcn+gate | 2 | 2 |
| 36a03ca5e5ff | tag+a0=10 | nhdp | nhdp | 2 | 3 |
| 981708901dd1 | tag+a0=10 | sgc | sgc+gate | 4 | 3 |
| be975320342c | tag+a0=10 | nhdp | nhdp-published | 2 | 4 |
| a18ca30da8e6 | tag+a0=10 | gcnii | gcnii+gate | 16 | 4 |
| 3e8cf31a7665 | tag+a0=10 | mlp | mlp | 2 | 4 |
| 205f7878495d | tag+a0=10 | appnp | appnp+gate | 8 | 5 |
| 9ac0e545d392 | tag+a0=10 | gat | gat | 2 | 5 |
| 8e17649f5f27 | tag+a0=10 | nhdp | nhdp | 2 | 6 |
| a15766c97d5b | tag+a0=10 | gcn | gcn | 2 | 6 |
| bc69e0f65fb7 | tag+a0=10 | nhdp | nhdp-published | 2 | 7 |
| fe325a558988 | tag+a0=10 | sgc | sgc | 2 | 7 |
| f558f7144ba1 | tag+a0=10 | mlp | mlp | 2 | 7 |
| f6864fc77570 | tag+a0=10 | gcnii | gcnii | 8 | 8 |
| dc1567442d63 | tag+a0=10 | gat | gat | 2 | 8 |
| 3c411011be21 | tag+a0=10 | appnp | appnp | 8 | 9 |
| 704eedd874ec | tag+a0=10 | gcn | gcn | 2 | 9 |
