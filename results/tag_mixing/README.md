# tag_mixing

Sweep `configs/tag_mixing.toml`: 480 runs expected, 352 completed, 0 failed, 128 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 68acb45d589a218180030d51492e29e40e43f8c8

## test (accuracy in %)

**test**

| tag | tag+a0=1 | tag+a0=3 | tag+a0=10 |
|---|---|---|---|
| appnp | 78.58 ± 1.46 (n=8) | 69.17 ± 1.40 (n=7) | 61.11 ± 2.42 (n=7) |
| appnp+cosine | 79.02 ± 1.47 (n=7) | 69.23 ± 1.29 (n=7) | 60.85 ± 1.43 (n=8) |
| appnp+gate | 80.04 ± 1.49 (n=7) | 71.15 ± 0.85 (n=8) | 63.01 ± 1.18 (n=7) |
| gat | 71.29 ± 1.25 (n=8) | 56.92 ± 1.89 (n=8) | 46.74 ± 1.36 (n=6) |
| gcn | 73.07 ± 1.30 (n=8) | 60.14 ± 0.88 (n=8) | 47.32 ± 1.63 (n=6) |
| gcn+cosine | 76.25 ± 1.58 (n=8) | 65.52 ± 1.32 (n=6) | 56.29 ± 0.70 (n=8) |
| gcn+gate | 78.69 ± 1.56 (n=7) | 68.88 ± 1.06 (n=7) | 58.07 ± 1.20 (n=8) |
| gcnii | 75.56 ± 1.35 (n=8) | 65.10 ± 1.40 (n=7) | 57.34 ± 2.13 (n=7) |
| gcnii+cosine | 75.84 ± 1.58 (n=7) | 67.84 ± 1.70 (n=7) | 61.67 ± 1.77 (n=8) |
| gcnii+gate | 77.62 ± 1.23 (n=6) | 68.61 ± 1.31 (n=8) | 61.99 ± 1.57 (n=8) |
| mlp | 57.05 ± 0.69 (n=7) | 56.28 ± 1.22 (n=8) | 55.94 ± 1.49 (n=7) |
| nhdp | 72.44 ± 0.91 (n=7) | 62.74 ± 1.31 (n=8) | 52.61 ± 2.88 (n=7) |
| nhdp-published | 72.55 ± 1.55 (n=7) | 64.68 ± 1.22 (n=8) | 56.24 ± 1.80 (n=7) |
| sgc | 65.19 ± 2.07 (n=8) | 49.98 ± 1.36 (n=7) | 38.84 ± 1.63 (n=7) |
| sgc+cosine | 70.57 ± 1.33 (n=8) | 56.14 ± 1.96 (n=6) | 44.53 ± 1.23 (n=8) |
| sgc+gate | 73.66 ± 2.50 (n=6) | 60.96 ± 1.18 (n=8) | 48.98 ± 1.11 (n=8) |

## test_macro_f1 (macro-F1 in %)

**test_macro_f1**

| tag | tag+a0=1 | tag+a0=3 | tag+a0=10 |
|---|---|---|---|
| appnp | 77.94 ± 1.22 (n=8) | 68.24 ± 1.70 (n=7) | 60.37 ± 2.30 (n=7) |
| appnp+cosine | 78.39 ± 1.47 (n=7) | 68.50 ± 1.35 (n=7) | 59.98 ± 1.29 (n=8) |
| appnp+gate | 79.37 ± 1.48 (n=7) | 70.38 ± 0.85 (n=8) | 62.31 ± 1.41 (n=7) |
| gat | 70.46 ± 1.35 (n=8) | 55.95 ± 1.40 (n=8) | 45.29 ± 2.05 (n=6) |
| gcn | 72.52 ± 1.07 (n=8) | 59.29 ± 0.84 (n=8) | 46.64 ± 1.63 (n=6) |
| gcn+cosine | 75.38 ± 1.54 (n=8) | 64.60 ± 1.02 (n=6) | 55.38 ± 0.64 (n=8) |
| gcn+gate | 77.83 ± 1.42 (n=7) | 68.10 ± 1.05 (n=7) | 57.29 ± 1.25 (n=8) |
| gcnii | 74.71 ± 1.38 (n=8) | 64.31 ± 1.62 (n=7) | 56.37 ± 1.92 (n=7) |
| gcnii+cosine | 74.96 ± 1.50 (n=7) | 66.99 ± 1.66 (n=7) | 60.72 ± 1.62 (n=8) |
| gcnii+gate | 76.97 ± 0.92 (n=6) | 67.65 ± 1.32 (n=8) | 61.11 ± 1.53 (n=8) |
| mlp | 55.86 ± 0.72 (n=7) | 55.19 ± 1.25 (n=8) | 54.99 ± 1.72 (n=7) |
| nhdp | 71.57 ± 1.26 (n=7) | 61.84 ± 1.21 (n=8) | 51.46 ± 2.38 (n=7) |
| nhdp-published | 71.80 ± 1.54 (n=7) | 64.02 ± 1.11 (n=8) | 55.63 ± 1.85 (n=7) |
| sgc | 64.29 ± 1.67 (n=8) | 49.39 ± 1.14 (n=7) | 38.14 ± 1.53 (n=7) |
| sgc+cosine | 69.71 ± 1.19 (n=8) | 55.24 ± 2.03 (n=6) | 43.91 ± 1.19 (n=8) |
| sgc+gate | 72.61 ± 2.37 (n=6) | 59.96 ± 0.92 (n=8) | 48.07 ± 1.07 (n=8) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 43a2a7703b78 | tag+a0=1 | sgc | sgc+gate | 4 | 0 |
| 671a4e4c102a | tag+a0=1 | gcnii | gcnii+cosine | 16 | 0 |
| da9d937587a0 | tag+a0=1 | gcn | gcn+cosine | 2 | 0 |
| 5582e4f1d475 | tag+a0=1 | sgc | sgc | 2 | 0 |
| 2365723e4a89 | tag+a0=1 | gcnii | gcnii+gate | 16 | 1 |
| d77f46a2e146 | tag+a0=1 | appnp | appnp+cosine | 8 | 1 |
| 123cb7ed8141 | tag+a0=1 | sgc | sgc+cosine | 4 | 1 |
| 50ca13a7c375 | tag+a0=1 | gcnii | gcnii | 8 | 1 |
| ef519ab9e6ef | tag+a0=1 | appnp | appnp+gate | 8 | 2 |
| 4b2e2c9d3a0f | tag+a0=1 | gcn | gcn+gate | 2 | 2 |
| 37b255f31671 | tag+a0=1 | gcnii | gcnii+cosine | 16 | 2 |
| 92b48f1b844c | tag+a0=1 | appnp | appnp | 8 | 2 |
| f4e8254ea1e8 | tag+a0=1 | nhdp | nhdp | 2 | 3 |
| 4a16e06165fb | tag+a0=1 | sgc | sgc+gate | 4 | 3 |
| ad51197449b1 | tag+a0=1 | appnp | appnp+cosine | 8 | 3 |
| 2ce732f7b351 | tag+a0=1 | gcn | gcn+cosine | 2 | 3 |
| 50e68f863151 | tag+a0=1 | nhdp | nhdp-published | 2 | 4 |
| 1393baced004 | tag+a0=1 | gcnii | gcnii+gate | 16 | 4 |
| de7866b58dfd | tag+a0=1 | gcn | gcn+gate | 2 | 4 |
| 587e5767a310 | tag+a0=1 | sgc | sgc+cosine | 4 | 4 |
| 397b109185a4 | tag+a0=1 | mlp | mlp | 2 | 4 |
| a6052d1c3d28 | tag+a0=1 | appnp | appnp+gate | 8 | 5 |
| fde9e3b28dfa | tag+a0=1 | sgc | sgc+gate | 4 | 5 |
| 5fa06f424167 | tag+a0=1 | gcnii | gcnii+cosine | 16 | 5 |
| 7b79d1a7d43d | tag+a0=1 | gat | gat | 2 | 5 |
| e293f15d3669 | tag+a0=1 | nhdp | nhdp | 2 | 6 |
| b4f216869134 | tag+a0=1 | gcnii | gcnii+gate | 16 | 6 |
| b611dc5df5f0 | tag+a0=1 | appnp | appnp+cosine | 8 | 6 |
| 068292a48571 | tag+a0=1 | gcn | gcn | 2 | 6 |
| cbe8d9b04507 | tag+a0=1 | nhdp | nhdp-published | 2 | 7 |
| 64611e9b1461 | tag+a0=1 | appnp | appnp+gate | 8 | 7 |
| bc04d0f725bc | tag+a0=1 | gcn | gcn+gate | 2 | 7 |
| b27fc53b0d72 | tag+a0=1 | sgc | sgc | 2 | 7 |
| e7995dd64cca | tag+a0=1 | mlp | mlp | 2 | 7 |
| 7cef7a828286 | tag+a0=1 | nhdp | nhdp | 2 | 8 |
| a554cea466b3 | tag+a0=1 | sgc | sgc+gate | 4 | 8 |
| cd347eac885e | tag+a0=1 | gcnii | gcnii | 8 | 8 |
| 44a3fcbe70c7 | tag+a0=1 | gat | gat | 2 | 8 |
| eac385c90691 | tag+a0=1 | nhdp | nhdp-published | 2 | 9 |
| 2867251f0cf7 | tag+a0=1 | gcnii | gcnii+gate | 16 | 9 |
| 67115b179436 | tag+a0=1 | appnp | appnp | 8 | 9 |
| 0d44a04e9261 | tag+a0=1 | gcn | gcn | 2 | 9 |
| 5ae164b78619 | tag+a0=1 | mlp | mlp | 2 | 9 |
| cf58770a383b | tag+a0=3 | appnp | appnp+gate | 8 | 0 |
| 31291b753fa8 | tag+a0=3 | gcn | gcn+cosine | 2 | 0 |
| c4bb66421872 | tag+a0=3 | sgc | sgc | 2 | 0 |
| 0294bfb30e80 | tag+a0=3 | gat | gat | 2 | 0 |
| 080f19de1fbc | tag+a0=3 | nhdp | nhdp | 2 | 1 |
| 2702b59062c3 | tag+a0=3 | sgc | sgc+cosine | 4 | 1 |
| 52db1228c3c9 | tag+a0=3 | gcnii | gcnii | 8 | 1 |
| 7e9ee775be1d | tag+a0=3 | gcn | gcn | 2 | 1 |
| 8cbdb795b2e9 | tag+a0=3 | nhdp | nhdp-published | 2 | 2 |
| 8cf6a82c4820 | tag+a0=3 | gcnii | gcnii+cosine | 16 | 2 |
| aad57804cb6b | tag+a0=3 | appnp | appnp | 8 | 2 |
| 5fc5de152e0c | tag+a0=3 | sgc | sgc | 2 | 2 |
| 9eaa5619daf9 | tag+a0=3 | mlp | mlp | 2 | 2 |
| aaf718ef03d2 | tag+a0=3 | appnp | appnp+cosine | 8 | 3 |
| 127ce340aaf1 | tag+a0=3 | gcn | gcn+cosine | 2 | 3 |
| 7ed321bb2fc3 | tag+a0=3 | gcnii | gcnii | 8 | 3 |
| 8fac4f9756d3 | tag+a0=3 | gat | gat | 2 | 3 |
| 015f0f50ae60 | tag+a0=3 | gcn | gcn+gate | 2 | 4 |
| 0ea09a9cefc8 | tag+a0=3 | sgc | sgc+cosine | 4 | 4 |
| 0be4ba8b44eb | tag+a0=3 | appnp | appnp | 8 | 4 |
| b267932eff57 | tag+a0=3 | gcn | gcn | 2 | 4 |
| fc4ea33d8601 | tag+a0=3 | sgc | sgc+gate | 4 | 5 |
| 8c4932da6007 | tag+a0=3 | gcnii | gcnii+cosine | 16 | 5 |
| 4bd8d297d202 | tag+a0=3 | gcn | gcn+cosine | 2 | 5 |
| 4ac0d07a88d8 | tag+a0=3 | sgc | sgc | 2 | 5 |
| dfcf2cbee836 | tag+a0=3 | gcnii | gcnii+gate | 16 | 6 |
| 379d519e5e39 | tag+a0=3 | appnp | appnp+cosine | 8 | 6 |
| 8ec1302907ed | tag+a0=3 | sgc | sgc+cosine | 4 | 6 |
| 82dee2a3bd17 | tag+a0=3 | gcnii | gcnii | 8 | 6 |
| 42b1beb2ce6a | tag+a0=3 | appnp | appnp+gate | 8 | 7 |
| 8f8ecb4896c1 | tag+a0=3 | gcn | gcn+gate | 2 | 7 |
| 0fc46abceaa9 | tag+a0=3 | gcnii | gcnii+cosine | 16 | 7 |
| 68f098654844 | tag+a0=3 | appnp | appnp | 8 | 7 |
| f69935cc5ec2 | tag+a0=3 | nhdp | nhdp | 2 | 8 |
| ec5d018def32 | tag+a0=3 | sgc | sgc+gate | 4 | 8 |
| 4e2b98f1e0b3 | tag+a0=3 | appnp | appnp+cosine | 8 | 8 |
| d2bfe3e6e2cb | tag+a0=3 | gcn | gcn+cosine | 2 | 8 |
| acfc6781a2f4 | tag+a0=3 | nhdp | nhdp-published | 2 | 9 |
| b2a58d59c9e7 | tag+a0=3 | gcnii | gcnii+gate | 16 | 9 |
| 99e72cf48219 | tag+a0=3 | gcn | gcn+gate | 2 | 9 |
| 62f1de6307a6 | tag+a0=3 | sgc | sgc+cosine | 4 | 9 |
| e5733e564311 | tag+a0=3 | mlp | mlp | 2 | 9 |
| 1422fb74a9a9 | tag+a0=10 | appnp | appnp+gate | 8 | 0 |
| 9d83866f6bae | tag+a0=10 | sgc | sgc+gate | 4 | 0 |
| a7a7eb597671 | tag+a0=10 | gcnii | gcnii+cosine | 16 | 0 |
| b55948614f93 | tag+a0=10 | gat | gat | 2 | 0 |
| fe71a2e29160 | tag+a0=10 | nhdp | nhdp | 2 | 1 |
| fb5b2b9033cc | tag+a0=10 | gcnii | gcnii+gate | 16 | 1 |
| caefdf583628 | tag+a0=10 | appnp | appnp+cosine | 8 | 1 |
| eab8e667ff8e | tag+a0=10 | gcn | gcn | 2 | 1 |
| c561c5369f5a | tag+a0=10 | nhdp | nhdp-published | 2 | 2 |
| 5aaa928583ae | tag+a0=10 | appnp | appnp+gate | 8 | 2 |
| e387e15ea775 | tag+a0=10 | gcn | gcn+gate | 2 | 2 |
| 92014b971766 | tag+a0=10 | sgc | sgc | 2 | 2 |
| d997f1f76c0e | tag+a0=10 | mlp | mlp | 2 | 2 |
| 36a03ca5e5ff | tag+a0=10 | nhdp | nhdp | 2 | 3 |
| 981708901dd1 | tag+a0=10 | sgc | sgc+gate | 4 | 3 |
| 56a3944d81a6 | tag+a0=10 | gcnii | gcnii | 8 | 3 |
| 665d35d6a737 | tag+a0=10 | gat | gat | 2 | 3 |
| be975320342c | tag+a0=10 | nhdp | nhdp-published | 2 | 4 |
| a18ca30da8e6 | tag+a0=10 | gcnii | gcnii+gate | 16 | 4 |
| 55e2427573c9 | tag+a0=10 | appnp | appnp | 8 | 4 |
| e7c1600b5341 | tag+a0=10 | gcn | gcn | 2 | 4 |
| 3e8cf31a7665 | tag+a0=10 | mlp | mlp | 2 | 4 |
| 205f7878495d | tag+a0=10 | appnp | appnp+gate | 8 | 5 |
| ec58bf134d26 | tag+a0=10 | gcn | gcn+cosine | 2 | 5 |
| 1a93aa765430 | tag+a0=10 | sgc | sgc | 2 | 5 |
| 9ac0e545d392 | tag+a0=10 | gat | gat | 2 | 5 |
| 8e17649f5f27 | tag+a0=10 | nhdp | nhdp | 2 | 6 |
| f5a8d043e1a7 | tag+a0=10 | sgc | sgc+cosine | 4 | 6 |
| 9624744c6a75 | tag+a0=10 | gcnii | gcnii | 8 | 6 |
| a15766c97d5b | tag+a0=10 | gcn | gcn | 2 | 6 |
| bc69e0f65fb7 | tag+a0=10 | nhdp | nhdp-published | 2 | 7 |
| 0279c3bb352e | tag+a0=10 | gcnii | gcnii+cosine | 16 | 7 |
| 12bdbdb63357 | tag+a0=10 | appnp | appnp | 8 | 7 |
| fe325a558988 | tag+a0=10 | sgc | sgc | 2 | 7 |
| f558f7144ba1 | tag+a0=10 | mlp | mlp | 2 | 7 |
| 3c7c95895783 | tag+a0=10 | appnp | appnp+cosine | 8 | 8 |
| 28792b80e4ed | tag+a0=10 | gcn | gcn+cosine | 2 | 8 |
| f6864fc77570 | tag+a0=10 | gcnii | gcnii | 8 | 8 |
| dc1567442d63 | tag+a0=10 | gat | gat | 2 | 8 |
| e0614ac8de50 | tag+a0=10 | gcn | gcn+gate | 2 | 9 |
| 8fc06c67491f | tag+a0=10 | sgc | sgc+cosine | 4 | 9 |
| 3c411011be21 | tag+a0=10 | appnp | appnp | 8 | 9 |
| 704eedd874ec | tag+a0=10 | gcn | gcn | 2 | 9 |
