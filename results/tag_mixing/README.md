# tag_mixing

Sweep `configs/tag_mixing.toml`: 480 runs expected, 384 completed, 0 failed, 96 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 68acb45d589a218180030d51492e29e40e43f8c8

## test (accuracy in %)

**test**

| tag | tag+a0=1 | tag+a0=3 | tag+a0=10 |
|---|---|---|---|
| appnp | 78.58 ± 1.46 (n=8) | 69.14 ± 1.18 (n=8) | 61.07 ± 2.02 (n=8) |
| appnp+cosine | 78.74 ± 1.40 (n=8) | 69.29 ± 1.09 (n=8) | 60.85 ± 1.43 (n=8) |
| appnp+gate | 80.32 ± 1.41 (n=8) | 71.15 ± 0.85 (n=8) | 62.86 ± 1.05 (n=8) |
| gat | 70.99 ± 1.28 (n=9) | 56.92 ± 1.89 (n=8) | 46.36 ± 1.43 (n=7) |
| gcn | 72.90 ± 1.19 (n=9) | 60.14 ± 0.88 (n=8) | 47.45 ± 1.35 (n=7) |
| gcn+cosine | 76.25 ± 1.58 (n=8) | 65.28 ± 1.22 (n=7) | 55.98 ± 0.93 (n=9) |
| gcn+gate | 78.88 ± 1.38 (n=8) | 68.98 ± 0.92 (n=8) | 58.07 ± 1.20 (n=8) |
| gcnii | 75.56 ± 1.35 (n=8) | 64.76 ± 1.43 (n=8) | 57.68 ± 1.95 (n=8) |
| gcnii+cosine | 75.87 ± 1.32 (n=8) | 67.71 ± 1.46 (n=8) | 61.67 ± 1.77 (n=8) |
| gcnii+gate | 77.51 ± 1.02 (n=7) | 68.64 ± 1.13 (n=9) | 61.99 ± 1.57 (n=8) |
| mlp | 56.94 ± 0.64 (n=8) | 56.28 ± 1.22 (n=8) | 56.43 ± 1.70 (n=8) |
| nhdp | 72.86 ± 1.27 (n=8) | 62.74 ± 1.31 (n=8) | 52.15 ± 2.65 (n=8) |
| nhdp-published | 72.53 ± 1.30 (n=8) | 64.68 ± 1.22 (n=8) | 56.51 ± 1.64 (n=8) |
| sgc | 65.19 ± 2.07 (n=8) | 50.41 ± 1.52 (n=8) | 38.64 ± 1.45 (n=8) |
| sgc+cosine | 70.57 ± 1.33 (n=8) | 56.37 ± 1.68 (n=7) | 44.78 ± 1.20 (n=9) |
| sgc+gate | 73.52 ± 2.04 (n=7) | 61.04 ± 1.04 (n=9) | 48.98 ± 1.11 (n=8) |

## test_macro_f1 (macro-F1 in %)

**test_macro_f1**

| tag | tag+a0=1 | tag+a0=3 | tag+a0=10 |
|---|---|---|---|
| appnp | 77.94 ± 1.22 (n=8) | 68.18 ± 1.43 (n=8) | 60.31 ± 1.93 (n=8) |
| appnp+cosine | 78.14 ± 1.37 (n=8) | 68.50 ± 1.13 (n=8) | 59.98 ± 1.29 (n=8) |
| appnp+gate | 79.60 ± 1.35 (n=8) | 70.38 ± 0.85 (n=8) | 62.21 ± 1.20 (n=8) |
| gat | 70.29 ± 1.23 (n=9) | 55.95 ± 1.40 (n=8) | 45.07 ± 1.74 (n=7) |
| gcn | 72.26 ± 1.10 (n=9) | 59.29 ± 0.84 (n=8) | 46.66 ± 1.31 (n=7) |
| gcn+cosine | 75.38 ± 1.54 (n=8) | 64.41 ± 0.94 (n=7) | 55.15 ± 0.76 (n=9) |
| gcn+gate | 78.06 ± 1.31 (n=8) | 68.23 ± 0.93 (n=8) | 57.29 ± 1.25 (n=8) |
| gcnii | 74.71 ± 1.38 (n=8) | 64.06 ± 1.48 (n=8) | 56.65 ± 1.74 (n=8) |
| gcnii+cosine | 75.05 ± 1.27 (n=8) | 66.74 ± 1.50 (n=8) | 60.72 ± 1.62 (n=8) |
| gcnii+gate | 76.78 ± 0.88 (n=7) | 67.65 ± 1.13 (n=9) | 61.11 ± 1.53 (n=8) |
| mlp | 55.73 ± 0.67 (n=8) | 55.19 ± 1.25 (n=8) | 55.32 ± 1.65 (n=8) |
| nhdp | 71.97 ± 1.41 (n=8) | 61.84 ± 1.21 (n=8) | 51.16 ± 2.12 (n=8) |
| nhdp-published | 71.81 ± 1.29 (n=8) | 64.02 ± 1.11 (n=8) | 55.77 ± 1.59 (n=8) |
| sgc | 64.29 ± 1.67 (n=8) | 49.86 ± 1.45 (n=8) | 37.91 ± 1.39 (n=8) |
| sgc+cosine | 69.71 ± 1.19 (n=8) | 55.45 ± 1.71 (n=7) | 44.04 ± 1.07 (n=9) |
| sgc+gate | 72.43 ± 1.96 (n=7) | 60.09 ± 0.85 (n=9) | 48.07 ± 1.07 (n=8) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 43a2a7703b78 | tag+a0=1 | sgc | sgc+gate | 4 | 0 |
| da9d937587a0 | tag+a0=1 | gcn | gcn+cosine | 2 | 0 |
| 5582e4f1d475 | tag+a0=1 | sgc | sgc | 2 | 0 |
| 2365723e4a89 | tag+a0=1 | gcnii | gcnii+gate | 16 | 1 |
| 123cb7ed8141 | tag+a0=1 | sgc | sgc+cosine | 4 | 1 |
| 50ca13a7c375 | tag+a0=1 | gcnii | gcnii | 8 | 1 |
| ef519ab9e6ef | tag+a0=1 | appnp | appnp+gate | 8 | 2 |
| 37b255f31671 | tag+a0=1 | gcnii | gcnii+cosine | 16 | 2 |
| 92b48f1b844c | tag+a0=1 | appnp | appnp | 8 | 2 |
| f4e8254ea1e8 | tag+a0=1 | nhdp | nhdp | 2 | 3 |
| ad51197449b1 | tag+a0=1 | appnp | appnp+cosine | 8 | 3 |
| 2ce732f7b351 | tag+a0=1 | gcn | gcn+cosine | 2 | 3 |
| 50e68f863151 | tag+a0=1 | nhdp | nhdp-published | 2 | 4 |
| de7866b58dfd | tag+a0=1 | gcn | gcn+gate | 2 | 4 |
| 587e5767a310 | tag+a0=1 | sgc | sgc+cosine | 4 | 4 |
| 397b109185a4 | tag+a0=1 | mlp | mlp | 2 | 4 |
| fde9e3b28dfa | tag+a0=1 | sgc | sgc+gate | 4 | 5 |
| 5fa06f424167 | tag+a0=1 | gcnii | gcnii+cosine | 16 | 5 |
| 7b79d1a7d43d | tag+a0=1 | gat | gat | 2 | 5 |
| b4f216869134 | tag+a0=1 | gcnii | gcnii+gate | 16 | 6 |
| b611dc5df5f0 | tag+a0=1 | appnp | appnp+cosine | 8 | 6 |
| 068292a48571 | tag+a0=1 | gcn | gcn | 2 | 6 |
| 64611e9b1461 | tag+a0=1 | appnp | appnp+gate | 8 | 7 |
| bc04d0f725bc | tag+a0=1 | gcn | gcn+gate | 2 | 7 |
| b27fc53b0d72 | tag+a0=1 | sgc | sgc | 2 | 7 |
| 7cef7a828286 | tag+a0=1 | nhdp | nhdp | 2 | 8 |
| a554cea466b3 | tag+a0=1 | sgc | sgc+gate | 4 | 8 |
| cd347eac885e | tag+a0=1 | gcnii | gcnii | 8 | 8 |
| eac385c90691 | tag+a0=1 | nhdp | nhdp-published | 2 | 9 |
| 2867251f0cf7 | tag+a0=1 | gcnii | gcnii+gate | 16 | 9 |
| 67115b179436 | tag+a0=1 | appnp | appnp | 8 | 9 |
| 5ae164b78619 | tag+a0=1 | mlp | mlp | 2 | 9 |
| cf58770a383b | tag+a0=3 | appnp | appnp+gate | 8 | 0 |
| 31291b753fa8 | tag+a0=3 | gcn | gcn+cosine | 2 | 0 |
| 0294bfb30e80 | tag+a0=3 | gat | gat | 2 | 0 |
| 080f19de1fbc | tag+a0=3 | nhdp | nhdp | 2 | 1 |
| 2702b59062c3 | tag+a0=3 | sgc | sgc+cosine | 4 | 1 |
| 7e9ee775be1d | tag+a0=3 | gcn | gcn | 2 | 1 |
| 8cbdb795b2e9 | tag+a0=3 | nhdp | nhdp-published | 2 | 2 |
| 8cf6a82c4820 | tag+a0=3 | gcnii | gcnii+cosine | 16 | 2 |
| 5fc5de152e0c | tag+a0=3 | sgc | sgc | 2 | 2 |
| 9eaa5619daf9 | tag+a0=3 | mlp | mlp | 2 | 2 |
| aaf718ef03d2 | tag+a0=3 | appnp | appnp+cosine | 8 | 3 |
| 7ed321bb2fc3 | tag+a0=3 | gcnii | gcnii | 8 | 3 |
| 8fac4f9756d3 | tag+a0=3 | gat | gat | 2 | 3 |
| 015f0f50ae60 | tag+a0=3 | gcn | gcn+gate | 2 | 4 |
| 0be4ba8b44eb | tag+a0=3 | appnp | appnp | 8 | 4 |
| b267932eff57 | tag+a0=3 | gcn | gcn | 2 | 4 |
| fc4ea33d8601 | tag+a0=3 | sgc | sgc+gate | 4 | 5 |
| 4bd8d297d202 | tag+a0=3 | gcn | gcn+cosine | 2 | 5 |
| 4ac0d07a88d8 | tag+a0=3 | sgc | sgc | 2 | 5 |
| dfcf2cbee836 | tag+a0=3 | gcnii | gcnii+gate | 16 | 6 |
| 8ec1302907ed | tag+a0=3 | sgc | sgc+cosine | 4 | 6 |
| 82dee2a3bd17 | tag+a0=3 | gcnii | gcnii | 8 | 6 |
| 42b1beb2ce6a | tag+a0=3 | appnp | appnp+gate | 8 | 7 |
| 0fc46abceaa9 | tag+a0=3 | gcnii | gcnii+cosine | 16 | 7 |
| 68f098654844 | tag+a0=3 | appnp | appnp | 8 | 7 |
| f69935cc5ec2 | tag+a0=3 | nhdp | nhdp | 2 | 8 |
| 4e2b98f1e0b3 | tag+a0=3 | appnp | appnp+cosine | 8 | 8 |
| d2bfe3e6e2cb | tag+a0=3 | gcn | gcn+cosine | 2 | 8 |
| acfc6781a2f4 | tag+a0=3 | nhdp | nhdp-published | 2 | 9 |
| 99e72cf48219 | tag+a0=3 | gcn | gcn+gate | 2 | 9 |
| 62f1de6307a6 | tag+a0=3 | sgc | sgc+cosine | 4 | 9 |
| e5733e564311 | tag+a0=3 | mlp | mlp | 2 | 9 |
| 9d83866f6bae | tag+a0=10 | sgc | sgc+gate | 4 | 0 |
| a7a7eb597671 | tag+a0=10 | gcnii | gcnii+cosine | 16 | 0 |
| b55948614f93 | tag+a0=10 | gat | gat | 2 | 0 |
| fb5b2b9033cc | tag+a0=10 | gcnii | gcnii+gate | 16 | 1 |
| caefdf583628 | tag+a0=10 | appnp | appnp+cosine | 8 | 1 |
| eab8e667ff8e | tag+a0=10 | gcn | gcn | 2 | 1 |
| 5aaa928583ae | tag+a0=10 | appnp | appnp+gate | 8 | 2 |
| e387e15ea775 | tag+a0=10 | gcn | gcn+gate | 2 | 2 |
| 92014b971766 | tag+a0=10 | sgc | sgc | 2 | 2 |
| 36a03ca5e5ff | tag+a0=10 | nhdp | nhdp | 2 | 3 |
| 981708901dd1 | tag+a0=10 | sgc | sgc+gate | 4 | 3 |
| 56a3944d81a6 | tag+a0=10 | gcnii | gcnii | 8 | 3 |
| be975320342c | tag+a0=10 | nhdp | nhdp-published | 2 | 4 |
| a18ca30da8e6 | tag+a0=10 | gcnii | gcnii+gate | 16 | 4 |
| 55e2427573c9 | tag+a0=10 | appnp | appnp | 8 | 4 |
| 3e8cf31a7665 | tag+a0=10 | mlp | mlp | 2 | 4 |
| 205f7878495d | tag+a0=10 | appnp | appnp+gate | 8 | 5 |
| ec58bf134d26 | tag+a0=10 | gcn | gcn+cosine | 2 | 5 |
| 9ac0e545d392 | tag+a0=10 | gat | gat | 2 | 5 |
| 8e17649f5f27 | tag+a0=10 | nhdp | nhdp | 2 | 6 |
| f5a8d043e1a7 | tag+a0=10 | sgc | sgc+cosine | 4 | 6 |
| a15766c97d5b | tag+a0=10 | gcn | gcn | 2 | 6 |
| bc69e0f65fb7 | tag+a0=10 | nhdp | nhdp-published | 2 | 7 |
| 0279c3bb352e | tag+a0=10 | gcnii | gcnii+cosine | 16 | 7 |
| fe325a558988 | tag+a0=10 | sgc | sgc | 2 | 7 |
| f558f7144ba1 | tag+a0=10 | mlp | mlp | 2 | 7 |
| 3c7c95895783 | tag+a0=10 | appnp | appnp+cosine | 8 | 8 |
| f6864fc77570 | tag+a0=10 | gcnii | gcnii | 8 | 8 |
| dc1567442d63 | tag+a0=10 | gat | gat | 2 | 8 |
| e0614ac8de50 | tag+a0=10 | gcn | gcn+gate | 2 | 9 |
| 3c411011be21 | tag+a0=10 | appnp | appnp | 8 | 9 |
| 704eedd874ec | tag+a0=10 | gcn | gcn | 2 | 9 |
