# tag_mixing

Sweep `configs/tag_mixing.toml`: 480 runs expected, 320 completed, 0 failed, 160 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 68acb45d589a218180030d51492e29e40e43f8c8

## test (accuracy in %)

**test**

| tag | tag+a0=1 | tag+a0=3 | tag+a0=10 |
|---|---|---|---|
| appnp | 78.45 ± 1.71 (n=7) | 69.17 ± 1.40 (n=7) | 60.71 ± 2.75 (n=6) |
| appnp+cosine | 79.02 ± 1.47 (n=7) | 69.54 ± 1.29 (n=6) | 60.58 ± 1.54 (n=7) |
| appnp+gate | 80.13 ± 1.84 (n=6) | 71.37 ± 0.81 (n=7) | 63.01 ± 1.18 (n=7) |
| gat | 71.31 ± 1.50 (n=7) | 57.43 ± 1.74 (n=7) | 46.74 ± 1.36 (n=6) |
| gcn | 73.11 ± 1.55 (n=7) | 59.95 ± 0.91 (n=7) | 47.32 ± 1.63 (n=6) |
| gcn+cosine | 76.51 ± 1.75 (n=7) | 65.52 ± 1.32 (n=6) | 56.47 ± 0.65 (n=7) |
| gcn+gate | 78.69 ± 1.56 (n=7) | 68.80 ± 1.30 (n=6) | 57.82 ± 1.25 (n=7) |
| gcnii | 75.35 ± 1.50 (n=7) | 65.10 ± 1.40 (n=7) | 57.11 ± 2.55 (n=6) |
| gcnii+cosine | 75.84 ± 1.58 (n=7) | 67.42 ± 1.68 (n=6) | 62.20 ± 1.48 (n=7) |
| gcnii+gate | 77.62 ± 1.23 (n=6) | 68.65 ± 1.56 (n=7) | 61.66 ± 1.63 (n=7) |
| mlp | 57.04 ± 0.85 (n=6) | 56.36 ± 1.44 (n=7) | 55.94 ± 1.49 (n=7) |
| nhdp | 72.65 ± 0.94 (n=6) | 62.87 ± 1.52 (n=7) | 52.61 ± 2.88 (n=7) |
| nhdp-published | 72.19 ± 1.60 (n=6) | 64.39 ± 1.20 (n=7) | 56.24 ± 1.80 (n=7) |
| sgc | 64.67 ± 1.98 (n=7) | 49.98 ± 1.36 (n=7) | 39.21 ± 1.71 (n=6) |
| sgc+cosine | 70.79 ± 1.46 (n=7) | 56.14 ± 1.96 (n=6) | 44.38 ± 1.40 (n=7) |
| sgc+gate | 73.66 ± 2.50 (n=6) | 61.08 ± 1.38 (n=7) | 49.30 ± 0.99 (n=7) |

## test_macro_f1 (macro-F1 in %)

**test_macro_f1**

| tag | tag+a0=1 | tag+a0=3 | tag+a0=10 |
|---|---|---|---|
| appnp | 77.78 ± 1.38 (n=7) | 68.24 ± 1.70 (n=7) | 60.15 ± 2.78 (n=6) |
| appnp+cosine | 78.39 ± 1.47 (n=7) | 68.74 ± 1.50 (n=6) | 59.73 ± 1.37 (n=7) |
| appnp+gate | 79.36 ± 1.84 (n=6) | 70.63 ± 0.72 (n=7) | 62.31 ± 1.41 (n=7) |
| gat | 70.50 ± 1.61 (n=7) | 56.23 ± 1.48 (n=7) | 45.29 ± 2.05 (n=6) |
| gcn | 72.64 ± 1.23 (n=7) | 59.17 ± 0.94 (n=7) | 46.64 ± 1.63 (n=6) |
| gcn+cosine | 75.51 ± 1.80 (n=7) | 64.60 ± 1.02 (n=6) | 55.57 ± 0.53 (n=7) |
| gcn+gate | 77.83 ± 1.42 (n=7) | 68.06 ± 1.30 (n=6) | 57.06 ± 1.35 (n=7) |
| gcnii | 74.53 ± 1.57 (n=7) | 64.31 ± 1.62 (n=7) | 56.04 ± 2.17 (n=6) |
| gcnii+cosine | 74.96 ± 1.50 (n=7) | 66.59 ± 1.67 (n=6) | 61.28 ± 1.14 (n=7) |
| gcnii+gate | 76.97 ± 0.92 (n=6) | 67.69 ± 1.57 (n=7) | 60.82 ± 1.62 (n=7) |
| mlp | 55.89 ± 0.89 (n=6) | 55.22 ± 1.49 (n=7) | 54.99 ± 1.72 (n=7) |
| nhdp | 71.76 ± 1.46 (n=6) | 62.04 ± 1.34 (n=7) | 51.46 ± 2.38 (n=7) |
| nhdp-published | 71.43 ± 1.55 (n=6) | 63.72 ± 1.01 (n=7) | 55.63 ± 1.85 (n=7) |
| sgc | 63.92 ± 1.71 (n=7) | 49.39 ± 1.14 (n=7) | 38.39 ± 1.75 (n=6) |
| sgc+cosine | 69.99 ± 1.18 (n=7) | 55.24 ± 2.03 (n=6) | 43.83 ± 1.41 (n=7) |
| sgc+gate | 72.61 ± 2.37 (n=6) | 60.05 ± 1.07 (n=7) | 48.33 ± 1.05 (n=7) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 7930909581c2 | tag+a0=1 | appnp | appnp+gate | 8 | 0 |
| 43a2a7703b78 | tag+a0=1 | sgc | sgc+gate | 4 | 0 |
| 671a4e4c102a | tag+a0=1 | gcnii | gcnii+cosine | 16 | 0 |
| da9d937587a0 | tag+a0=1 | gcn | gcn+cosine | 2 | 0 |
| 5582e4f1d475 | tag+a0=1 | sgc | sgc | 2 | 0 |
| 5f1bb146ba48 | tag+a0=1 | nhdp | nhdp | 2 | 1 |
| 2365723e4a89 | tag+a0=1 | gcnii | gcnii+gate | 16 | 1 |
| d77f46a2e146 | tag+a0=1 | appnp | appnp+cosine | 8 | 1 |
| 123cb7ed8141 | tag+a0=1 | sgc | sgc+cosine | 4 | 1 |
| 50ca13a7c375 | tag+a0=1 | gcnii | gcnii | 8 | 1 |
| b1f71442ae05 | tag+a0=1 | nhdp | nhdp-published | 2 | 2 |
| ef519ab9e6ef | tag+a0=1 | appnp | appnp+gate | 8 | 2 |
| 4b2e2c9d3a0f | tag+a0=1 | gcn | gcn+gate | 2 | 2 |
| 37b255f31671 | tag+a0=1 | gcnii | gcnii+cosine | 16 | 2 |
| 92b48f1b844c | tag+a0=1 | appnp | appnp | 8 | 2 |
| 95b0abddb527 | tag+a0=1 | mlp | mlp | 2 | 2 |
| f4e8254ea1e8 | tag+a0=1 | nhdp | nhdp | 2 | 3 |
| 4a16e06165fb | tag+a0=1 | sgc | sgc+gate | 4 | 3 |
| ad51197449b1 | tag+a0=1 | appnp | appnp+cosine | 8 | 3 |
| 2ce732f7b351 | tag+a0=1 | gcn | gcn+cosine | 2 | 3 |
| 8827547f2a2f | tag+a0=1 | gat | gat | 2 | 3 |
| 50e68f863151 | tag+a0=1 | nhdp | nhdp-published | 2 | 4 |
| 1393baced004 | tag+a0=1 | gcnii | gcnii+gate | 16 | 4 |
| de7866b58dfd | tag+a0=1 | gcn | gcn+gate | 2 | 4 |
| 587e5767a310 | tag+a0=1 | sgc | sgc+cosine | 4 | 4 |
| f7eb4c1c2286 | tag+a0=1 | gcn | gcn | 2 | 4 |
| 397b109185a4 | tag+a0=1 | mlp | mlp | 2 | 4 |
| a6052d1c3d28 | tag+a0=1 | appnp | appnp+gate | 8 | 5 |
| fde9e3b28dfa | tag+a0=1 | sgc | sgc+gate | 4 | 5 |
| 5fa06f424167 | tag+a0=1 | gcnii | gcnii+cosine | 16 | 5 |
| c6e5250d2332 | tag+a0=1 | sgc | sgc | 2 | 5 |
| 7b79d1a7d43d | tag+a0=1 | gat | gat | 2 | 5 |
| e293f15d3669 | tag+a0=1 | nhdp | nhdp | 2 | 6 |
| b4f216869134 | tag+a0=1 | gcnii | gcnii+gate | 16 | 6 |
| b611dc5df5f0 | tag+a0=1 | appnp | appnp+cosine | 8 | 6 |
| 1f492d2e7202 | tag+a0=1 | gcnii | gcnii | 8 | 6 |
| 068292a48571 | tag+a0=1 | gcn | gcn | 2 | 6 |
| cbe8d9b04507 | tag+a0=1 | nhdp | nhdp-published | 2 | 7 |
| 64611e9b1461 | tag+a0=1 | appnp | appnp+gate | 8 | 7 |
| bc04d0f725bc | tag+a0=1 | gcn | gcn+gate | 2 | 7 |
| 699e20b2a8c6 | tag+a0=1 | appnp | appnp | 8 | 7 |
| b27fc53b0d72 | tag+a0=1 | sgc | sgc | 2 | 7 |
| e7995dd64cca | tag+a0=1 | mlp | mlp | 2 | 7 |
| 7cef7a828286 | tag+a0=1 | nhdp | nhdp | 2 | 8 |
| a554cea466b3 | tag+a0=1 | sgc | sgc+gate | 4 | 8 |
| 8afe72505e87 | tag+a0=1 | gcn | gcn+cosine | 2 | 8 |
| cd347eac885e | tag+a0=1 | gcnii | gcnii | 8 | 8 |
| 44a3fcbe70c7 | tag+a0=1 | gat | gat | 2 | 8 |
| eac385c90691 | tag+a0=1 | nhdp | nhdp-published | 2 | 9 |
| 2867251f0cf7 | tag+a0=1 | gcnii | gcnii+gate | 16 | 9 |
| 1a186a33ecc7 | tag+a0=1 | sgc | sgc+cosine | 4 | 9 |
| 67115b179436 | tag+a0=1 | appnp | appnp | 8 | 9 |
| 0d44a04e9261 | tag+a0=1 | gcn | gcn | 2 | 9 |
| 5ae164b78619 | tag+a0=1 | mlp | mlp | 2 | 9 |
| cf58770a383b | tag+a0=3 | appnp | appnp+gate | 8 | 0 |
| 61b72eb53f0a | tag+a0=3 | gcnii | gcnii+cosine | 16 | 0 |
| 31291b753fa8 | tag+a0=3 | gcn | gcn+cosine | 2 | 0 |
| c4bb66421872 | tag+a0=3 | sgc | sgc | 2 | 0 |
| 0294bfb30e80 | tag+a0=3 | gat | gat | 2 | 0 |
| 080f19de1fbc | tag+a0=3 | nhdp | nhdp | 2 | 1 |
| b7edc5c96716 | tag+a0=3 | appnp | appnp+cosine | 8 | 1 |
| 2702b59062c3 | tag+a0=3 | sgc | sgc+cosine | 4 | 1 |
| 52db1228c3c9 | tag+a0=3 | gcnii | gcnii | 8 | 1 |
| 7e9ee775be1d | tag+a0=3 | gcn | gcn | 2 | 1 |
| 8cbdb795b2e9 | tag+a0=3 | nhdp | nhdp-published | 2 | 2 |
| 4231756d75ba | tag+a0=3 | gcn | gcn+gate | 2 | 2 |
| 8cf6a82c4820 | tag+a0=3 | gcnii | gcnii+cosine | 16 | 2 |
| aad57804cb6b | tag+a0=3 | appnp | appnp | 8 | 2 |
| 5fc5de152e0c | tag+a0=3 | sgc | sgc | 2 | 2 |
| 9eaa5619daf9 | tag+a0=3 | mlp | mlp | 2 | 2 |
| 1f3dc56ed8d4 | tag+a0=3 | sgc | sgc+gate | 4 | 3 |
| aaf718ef03d2 | tag+a0=3 | appnp | appnp+cosine | 8 | 3 |
| 127ce340aaf1 | tag+a0=3 | gcn | gcn+cosine | 2 | 3 |
| 7ed321bb2fc3 | tag+a0=3 | gcnii | gcnii | 8 | 3 |
| 8fac4f9756d3 | tag+a0=3 | gat | gat | 2 | 3 |
| 5c188d06a9b7 | tag+a0=3 | gcnii | gcnii+gate | 16 | 4 |
| 015f0f50ae60 | tag+a0=3 | gcn | gcn+gate | 2 | 4 |
| 0ea09a9cefc8 | tag+a0=3 | sgc | sgc+cosine | 4 | 4 |
| 0be4ba8b44eb | tag+a0=3 | appnp | appnp | 8 | 4 |
| b267932eff57 | tag+a0=3 | gcn | gcn | 2 | 4 |
| 4412ec21f4b9 | tag+a0=3 | appnp | appnp+gate | 8 | 5 |
| fc4ea33d8601 | tag+a0=3 | sgc | sgc+gate | 4 | 5 |
| 8c4932da6007 | tag+a0=3 | gcnii | gcnii+cosine | 16 | 5 |
| 4bd8d297d202 | tag+a0=3 | gcn | gcn+cosine | 2 | 5 |
| 4ac0d07a88d8 | tag+a0=3 | sgc | sgc | 2 | 5 |
| 5dca9a666b9b | tag+a0=3 | nhdp | nhdp | 2 | 6 |
| dfcf2cbee836 | tag+a0=3 | gcnii | gcnii+gate | 16 | 6 |
| 379d519e5e39 | tag+a0=3 | appnp | appnp+cosine | 8 | 6 |
| 8ec1302907ed | tag+a0=3 | sgc | sgc+cosine | 4 | 6 |
| 82dee2a3bd17 | tag+a0=3 | gcnii | gcnii | 8 | 6 |
| 72207d8a67ba | tag+a0=3 | nhdp | nhdp-published | 2 | 7 |
| 42b1beb2ce6a | tag+a0=3 | appnp | appnp+gate | 8 | 7 |
| 8f8ecb4896c1 | tag+a0=3 | gcn | gcn+gate | 2 | 7 |
| 0fc46abceaa9 | tag+a0=3 | gcnii | gcnii+cosine | 16 | 7 |
| 68f098654844 | tag+a0=3 | appnp | appnp | 8 | 7 |
| a03455515422 | tag+a0=3 | mlp | mlp | 2 | 7 |
| f69935cc5ec2 | tag+a0=3 | nhdp | nhdp | 2 | 8 |
| ec5d018def32 | tag+a0=3 | sgc | sgc+gate | 4 | 8 |
| 4e2b98f1e0b3 | tag+a0=3 | appnp | appnp+cosine | 8 | 8 |
| d2bfe3e6e2cb | tag+a0=3 | gcn | gcn+cosine | 2 | 8 |
| 717a413c9066 | tag+a0=3 | gat | gat | 2 | 8 |
| acfc6781a2f4 | tag+a0=3 | nhdp | nhdp-published | 2 | 9 |
| b2a58d59c9e7 | tag+a0=3 | gcnii | gcnii+gate | 16 | 9 |
| 99e72cf48219 | tag+a0=3 | gcn | gcn+gate | 2 | 9 |
| 62f1de6307a6 | tag+a0=3 | sgc | sgc+cosine | 4 | 9 |
| 86c7fff871c0 | tag+a0=3 | gcn | gcn | 2 | 9 |
| e5733e564311 | tag+a0=3 | mlp | mlp | 2 | 9 |
| 1422fb74a9a9 | tag+a0=10 | appnp | appnp+gate | 8 | 0 |
| 9d83866f6bae | tag+a0=10 | sgc | sgc+gate | 4 | 0 |
| a7a7eb597671 | tag+a0=10 | gcnii | gcnii+cosine | 16 | 0 |
| ba77dded80f6 | tag+a0=10 | sgc | sgc | 2 | 0 |
| b55948614f93 | tag+a0=10 | gat | gat | 2 | 0 |
| fe71a2e29160 | tag+a0=10 | nhdp | nhdp | 2 | 1 |
| fb5b2b9033cc | tag+a0=10 | gcnii | gcnii+gate | 16 | 1 |
| caefdf583628 | tag+a0=10 | appnp | appnp+cosine | 8 | 1 |
| 5c1d2ff34c9b | tag+a0=10 | gcnii | gcnii | 8 | 1 |
| eab8e667ff8e | tag+a0=10 | gcn | gcn | 2 | 1 |
| c561c5369f5a | tag+a0=10 | nhdp | nhdp-published | 2 | 2 |
| 5aaa928583ae | tag+a0=10 | appnp | appnp+gate | 8 | 2 |
| e387e15ea775 | tag+a0=10 | gcn | gcn+gate | 2 | 2 |
| 99d96305c13f | tag+a0=10 | appnp | appnp | 8 | 2 |
| 92014b971766 | tag+a0=10 | sgc | sgc | 2 | 2 |
| d997f1f76c0e | tag+a0=10 | mlp | mlp | 2 | 2 |
| 36a03ca5e5ff | tag+a0=10 | nhdp | nhdp | 2 | 3 |
| 981708901dd1 | tag+a0=10 | sgc | sgc+gate | 4 | 3 |
| fd26b8e55483 | tag+a0=10 | gcn | gcn+cosine | 2 | 3 |
| 56a3944d81a6 | tag+a0=10 | gcnii | gcnii | 8 | 3 |
| 665d35d6a737 | tag+a0=10 | gat | gat | 2 | 3 |
| be975320342c | tag+a0=10 | nhdp | nhdp-published | 2 | 4 |
| a18ca30da8e6 | tag+a0=10 | gcnii | gcnii+gate | 16 | 4 |
| 6f9905f15989 | tag+a0=10 | sgc | sgc+cosine | 4 | 4 |
| 55e2427573c9 | tag+a0=10 | appnp | appnp | 8 | 4 |
| e7c1600b5341 | tag+a0=10 | gcn | gcn | 2 | 4 |
| 3e8cf31a7665 | tag+a0=10 | mlp | mlp | 2 | 4 |
| 205f7878495d | tag+a0=10 | appnp | appnp+gate | 8 | 5 |
| 66e82141f615 | tag+a0=10 | gcnii | gcnii+cosine | 16 | 5 |
| ec58bf134d26 | tag+a0=10 | gcn | gcn+cosine | 2 | 5 |
| 1a93aa765430 | tag+a0=10 | sgc | sgc | 2 | 5 |
| 9ac0e545d392 | tag+a0=10 | gat | gat | 2 | 5 |
| 8e17649f5f27 | tag+a0=10 | nhdp | nhdp | 2 | 6 |
| eb47d315b189 | tag+a0=10 | appnp | appnp+cosine | 8 | 6 |
| f5a8d043e1a7 | tag+a0=10 | sgc | sgc+cosine | 4 | 6 |
| 9624744c6a75 | tag+a0=10 | gcnii | gcnii | 8 | 6 |
| a15766c97d5b | tag+a0=10 | gcn | gcn | 2 | 6 |
| bc69e0f65fb7 | tag+a0=10 | nhdp | nhdp-published | 2 | 7 |
| 9f9bf43a23a4 | tag+a0=10 | gcn | gcn+gate | 2 | 7 |
| 0279c3bb352e | tag+a0=10 | gcnii | gcnii+cosine | 16 | 7 |
| 12bdbdb63357 | tag+a0=10 | appnp | appnp | 8 | 7 |
| fe325a558988 | tag+a0=10 | sgc | sgc | 2 | 7 |
| f558f7144ba1 | tag+a0=10 | mlp | mlp | 2 | 7 |
| 57c3587de535 | tag+a0=10 | sgc | sgc+gate | 4 | 8 |
| 3c7c95895783 | tag+a0=10 | appnp | appnp+cosine | 8 | 8 |
| 28792b80e4ed | tag+a0=10 | gcn | gcn+cosine | 2 | 8 |
| f6864fc77570 | tag+a0=10 | gcnii | gcnii | 8 | 8 |
| dc1567442d63 | tag+a0=10 | gat | gat | 2 | 8 |
| d911079cc45e | tag+a0=10 | gcnii | gcnii+gate | 16 | 9 |
| e0614ac8de50 | tag+a0=10 | gcn | gcn+gate | 2 | 9 |
| 8fc06c67491f | tag+a0=10 | sgc | sgc+cosine | 4 | 9 |
| 3c411011be21 | tag+a0=10 | appnp | appnp | 8 | 9 |
| 704eedd874ec | tag+a0=10 | gcn | gcn | 2 | 9 |
