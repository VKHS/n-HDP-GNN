# tag_mixing

Sweep `configs/tag_mixing.toml`: 480 runs expected, 192 completed, 0 failed, 288 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 68acb45d589a218180030d51492e29e40e43f8c8

## test (accuracy in %)

**test**

| tag | tag+a0=1 | tag+a0=3 | tag+a0=10 |
|---|---|---|---|
| appnp | 79.79 ± 1.52 (n=4) | 69.10 ± 2.09 (n=4) | 61.40 ± 4.38 (n=4) |
| appnp+cosine | 78.78 ± 2.11 (n=5) | 69.83 ± 4.67 (n=3) | 60.54 ± 3.41 (n=4) |
| appnp+gate | 81.02 ± 21.09 (n=2) | 70.98 ± 0.86 (n=5) | 63.02 ± 1.94 (n=5) |
| gat | 70.94 ± 1.97 (n=5) | 57.11 ± 4.00 (n=4) | 46.65 ± 2.44 (n=3) |
| gcn | 72.49 ± 1.83 (n=5) | 59.96 ± 1.21 (n=5) | 46.48 ± 18.05 (n=2) |
| gcn+cosine | 77.18 ± 2.27 (n=4) | 66.04 ± 0.65 (n=3) | 56.43 ± 0.85 (n=5) |
| gcn+gate | 77.65 ± 1.80 (n=4) | 69.21 ± 2.19 (n=4) | 57.80 ± 2.34 (n=4) |
| gcnii | 76.53 ± 1.42 (n=4) | 65.09 ± 2.27 (n=5) | 55.60 ± 3.34 (n=3) |
| gcnii+cosine | 75.65 ± 2.48 (n=5) | 68.05 ± 8.84 (n=2) | 62.86 ± 1.06 (n=5) |
| gcnii+gate | 78.02 ± 0.44 (n=2) | 68.54 ± 2.53 (n=5) | 60.97 ± 1.82 (n=5) |
| mlp | 57.31 ± 1.24 (n=4) | 56.24 ± 1.48 (n=4) | 55.80 ± 2.38 (n=4) |
| nhdp | 72.64 ± 1.99 (n=3) | 62.56 ± 3.30 (n=4) | 53.52 ± 3.88 (n=5) |
| nhdp-published | 71.86 ± 1.99 (n=4) | 64.58 ± 2.70 (n=4) | 56.53 ± 3.90 (n=4) |
| sgc | 64.74 ± 2.89 (n=5) | 49.72 ± 1.84 (n=5) | 39.40 ± 2.92 (n=2) |
| sgc+cosine | 70.64 ± 2.12 (n=5) | 54.82 ± 1.43 (n=2) | 44.31 ± 1.30 (n=5) |
| sgc+gate | 73.99 ± 5.12 (n=3) | 60.62 ± 1.90 (n=5) | 49.17 ± 2.37 (n=4) |

## test_macro_f1 (macro-F1 in %)

**test_macro_f1**

| tag | tag+a0=1 | tag+a0=3 | tag+a0=10 |
|---|---|---|---|
| appnp | 78.80 ± 1.45 (n=4) | 68.42 ± 2.05 (n=4) | 60.83 ± 4.19 (n=4) |
| appnp+cosine | 78.38 ± 2.23 (n=5) | 69.16 ± 5.31 (n=3) | 59.71 ± 3.20 (n=4) |
| appnp+gate | 79.99 ± 21.40 (n=2) | 70.27 ± 0.48 (n=5) | 62.38 ± 2.21 (n=5) |
| gat | 70.41 ± 2.23 (n=5) | 55.80 ± 3.34 (n=4) | 44.44 ± 2.19 (n=3) |
| gcn | 72.19 ± 1.64 (n=5) | 59.16 ± 1.47 (n=5) | 45.92 ± 20.36 (n=2) |
| gcn+cosine | 76.01 ± 2.27 (n=4) | 64.77 ± 0.64 (n=3) | 55.68 ± 0.31 (n=5) |
| gcn+gate | 76.87 ± 1.93 (n=4) | 68.59 ± 1.73 (n=4) | 56.67 ± 2.26 (n=4) |
| gcnii | 75.60 ± 1.78 (n=4) | 64.35 ± 2.57 (n=5) | 54.96 ± 2.54 (n=3) |
| gcnii+cosine | 74.91 ± 2.35 (n=5) | 67.08 ± 7.20 (n=2) | 61.77 ± 0.74 (n=5) |
| gcnii+gate | 76.82 ± 3.55 (n=2) | 67.59 ± 2.45 (n=5) | 60.27 ± 2.24 (n=5) |
| mlp | 56.32 ± 0.76 (n=4) | 55.10 ± 2.09 (n=4) | 54.79 ± 2.25 (n=4) |
| nhdp | 71.93 ± 2.65 (n=3) | 61.79 ± 2.59 (n=4) | 52.30 ± 3.18 (n=5) |
| nhdp-published | 71.35 ± 2.07 (n=4) | 63.84 ± 2.20 (n=4) | 56.20 ± 3.95 (n=4) |
| sgc | 63.91 ± 2.65 (n=5) | 49.20 ± 1.60 (n=5) | 37.94 ± 8.70 (n=2) |
| sgc+cosine | 69.82 ± 1.42 (n=5) | 53.73 ± 8.77 (n=2) | 43.84 ± 1.29 (n=5) |
| sgc+gate | 72.73 ± 5.68 (n=3) | 59.77 ± 1.58 (n=5) | 47.96 ± 2.18 (n=4) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 7930909581c2 | tag+a0=1 | appnp | appnp+gate | 8 | 0 |
| 90d352f23191 | tag+a0=1 | gcnii | gcnii+gate | 16 | 0 |
| 43a2a7703b78 | tag+a0=1 | sgc | sgc+gate | 4 | 0 |
| feacebeb3464 | tag+a0=1 | gcn | gcn+gate | 2 | 0 |
| 671a4e4c102a | tag+a0=1 | gcnii | gcnii+cosine | 16 | 0 |
| da9d937587a0 | tag+a0=1 | gcn | gcn+cosine | 2 | 0 |
| 748cb5fdac78 | tag+a0=1 | appnp | appnp | 8 | 0 |
| 57ab44ec2626 | tag+a0=1 | gcnii | gcnii | 8 | 0 |
| 5582e4f1d475 | tag+a0=1 | sgc | sgc | 2 | 0 |
| 5f1bb146ba48 | tag+a0=1 | nhdp | nhdp | 2 | 1 |
| 41d11d151d31 | tag+a0=1 | appnp | appnp+gate | 8 | 1 |
| 2365723e4a89 | tag+a0=1 | gcnii | gcnii+gate | 16 | 1 |
| e01a23af9ee9 | tag+a0=1 | sgc | sgc+gate | 4 | 1 |
| d77f46a2e146 | tag+a0=1 | appnp | appnp+cosine | 8 | 1 |
| 123cb7ed8141 | tag+a0=1 | sgc | sgc+cosine | 4 | 1 |
| 9a1eba7f8769 | tag+a0=1 | gcn | gcn+cosine | 2 | 1 |
| db0ada0f8f8e | tag+a0=1 | appnp | appnp | 8 | 1 |
| 50ca13a7c375 | tag+a0=1 | gcnii | gcnii | 8 | 1 |
| b1f71442ae05 | tag+a0=1 | nhdp | nhdp-published | 2 | 2 |
| 1fa7a57c6942 | tag+a0=1 | nhdp | nhdp | 2 | 2 |
| ef519ab9e6ef | tag+a0=1 | appnp | appnp+gate | 8 | 2 |
| c6cae4f76a4a | tag+a0=1 | gcnii | gcnii+gate | 16 | 2 |
| 4b2e2c9d3a0f | tag+a0=1 | gcn | gcn+gate | 2 | 2 |
| 37b255f31671 | tag+a0=1 | gcnii | gcnii+cosine | 16 | 2 |
| c365882491ee | tag+a0=1 | sgc | sgc+cosine | 4 | 2 |
| 5c06a92fc02e | tag+a0=1 | gcn | gcn+cosine | 2 | 2 |
| 92b48f1b844c | tag+a0=1 | appnp | appnp | 8 | 2 |
| 95b0abddb527 | tag+a0=1 | mlp | mlp | 2 | 2 |
| 51157ef9b9ea | tag+a0=1 | nhdp | nhdp-published | 2 | 3 |
| f4e8254ea1e8 | tag+a0=1 | nhdp | nhdp | 2 | 3 |
| dcbe9e373e7a | tag+a0=1 | appnp | appnp+gate | 8 | 3 |
| 4a16e06165fb | tag+a0=1 | sgc | sgc+gate | 4 | 3 |
| ad51197449b1 | tag+a0=1 | appnp | appnp+cosine | 8 | 3 |
| eaa15ad0edad | tag+a0=1 | gcnii | gcnii+cosine | 16 | 3 |
| 096372d33055 | tag+a0=1 | sgc | sgc+cosine | 4 | 3 |
| 2ce732f7b351 | tag+a0=1 | gcn | gcn+cosine | 2 | 3 |
| 8827547f2a2f | tag+a0=1 | gat | gat | 2 | 3 |
| 141cb2437b44 | tag+a0=1 | mlp | mlp | 2 | 3 |
| 50e68f863151 | tag+a0=1 | nhdp | nhdp-published | 2 | 4 |
| 6f583502ab67 | tag+a0=1 | nhdp | nhdp | 2 | 4 |
| 1393baced004 | tag+a0=1 | gcnii | gcnii+gate | 16 | 4 |
| de7866b58dfd | tag+a0=1 | gcn | gcn+gate | 2 | 4 |
| 3981a772cbde | tag+a0=1 | appnp | appnp+cosine | 8 | 4 |
| 34b838a821c7 | tag+a0=1 | gcnii | gcnii+cosine | 16 | 4 |
| 587e5767a310 | tag+a0=1 | sgc | sgc+cosine | 4 | 4 |
| f7eb4c1c2286 | tag+a0=1 | gcn | gcn | 2 | 4 |
| 398919d4d569 | tag+a0=1 | gat | gat | 2 | 4 |
| 397b109185a4 | tag+a0=1 | mlp | mlp | 2 | 4 |
| cba221813ef9 | tag+a0=1 | nhdp | nhdp-published | 2 | 5 |
| a6052d1c3d28 | tag+a0=1 | appnp | appnp+gate | 8 | 5 |
| fde9e3b28dfa | tag+a0=1 | sgc | sgc+gate | 4 | 5 |
| b480bc934e5f | tag+a0=1 | gcn | gcn+gate | 2 | 5 |
| 29b0f55dc5e7 | tag+a0=1 | appnp | appnp+cosine | 8 | 5 |
| 5fa06f424167 | tag+a0=1 | gcnii | gcnii+cosine | 16 | 5 |
| c6e5250d2332 | tag+a0=1 | sgc | sgc | 2 | 5 |
| 6e3afb3738b3 | tag+a0=1 | gcn | gcn | 2 | 5 |
| 7b79d1a7d43d | tag+a0=1 | gat | gat | 2 | 5 |
| 35fe69e2876f | tag+a0=1 | mlp | mlp | 2 | 5 |
| e293f15d3669 | tag+a0=1 | nhdp | nhdp | 2 | 6 |
| b4f216869134 | tag+a0=1 | gcnii | gcnii+gate | 16 | 6 |
| b0772f057b64 | tag+a0=1 | sgc | sgc+gate | 4 | 6 |
| c0f643204c53 | tag+a0=1 | gcn | gcn+gate | 2 | 6 |
| b611dc5df5f0 | tag+a0=1 | appnp | appnp+cosine | 8 | 6 |
| 1f492d2e7202 | tag+a0=1 | gcnii | gcnii | 8 | 6 |
| d2efec47b029 | tag+a0=1 | sgc | sgc | 2 | 6 |
| 068292a48571 | tag+a0=1 | gcn | gcn | 2 | 6 |
| 1bfd5366ccab | tag+a0=1 | gat | gat | 2 | 6 |
| cbe8d9b04507 | tag+a0=1 | nhdp | nhdp-published | 2 | 7 |
| 64611e9b1461 | tag+a0=1 | appnp | appnp+gate | 8 | 7 |
| bf51c2e447fd | tag+a0=1 | gcnii | gcnii+gate | 16 | 7 |
| 1b7c25985c60 | tag+a0=1 | sgc | sgc+gate | 4 | 7 |
| bc04d0f725bc | tag+a0=1 | gcn | gcn+gate | 2 | 7 |
| 699e20b2a8c6 | tag+a0=1 | appnp | appnp | 8 | 7 |
| 4a78c064f1b7 | tag+a0=1 | gcnii | gcnii | 8 | 7 |
| b27fc53b0d72 | tag+a0=1 | sgc | sgc | 2 | 7 |
| 7ab9dc3115cf | tag+a0=1 | gcn | gcn | 2 | 7 |
| e7995dd64cca | tag+a0=1 | mlp | mlp | 2 | 7 |
| 7cef7a828286 | tag+a0=1 | nhdp | nhdp | 2 | 8 |
| 6e454122319a | tag+a0=1 | appnp | appnp+gate | 8 | 8 |
| b6c943a487a3 | tag+a0=1 | gcnii | gcnii+gate | 16 | 8 |
| a554cea466b3 | tag+a0=1 | sgc | sgc+gate | 4 | 8 |
| 8afe72505e87 | tag+a0=1 | gcn | gcn+cosine | 2 | 8 |
| b01ade2217c2 | tag+a0=1 | appnp | appnp | 8 | 8 |
| cd347eac885e | tag+a0=1 | gcnii | gcnii | 8 | 8 |
| ad039f5d8f49 | tag+a0=1 | sgc | sgc | 2 | 8 |
| 44a3fcbe70c7 | tag+a0=1 | gat | gat | 2 | 8 |
| eac385c90691 | tag+a0=1 | nhdp | nhdp-published | 2 | 9 |
| c5921d017bae | tag+a0=1 | nhdp | nhdp | 2 | 9 |
| 527ea6c10e56 | tag+a0=1 | appnp | appnp+gate | 8 | 9 |
| 2867251f0cf7 | tag+a0=1 | gcnii | gcnii+gate | 16 | 9 |
| 1a186a33ecc7 | tag+a0=1 | sgc | sgc+cosine | 4 | 9 |
| 0bc5ba9d2eca | tag+a0=1 | gcn | gcn+cosine | 2 | 9 |
| 67115b179436 | tag+a0=1 | appnp | appnp | 8 | 9 |
| f33c342137de | tag+a0=1 | gcnii | gcnii | 8 | 9 |
| 0d44a04e9261 | tag+a0=1 | gcn | gcn | 2 | 9 |
| 5ae164b78619 | tag+a0=1 | mlp | mlp | 2 | 9 |
| 41f79d8cbf64 | tag+a0=3 | nhdp | nhdp-published | 2 | 0 |
| 1eb9d43681f3 | tag+a0=3 | nhdp | nhdp | 2 | 0 |
| cf58770a383b | tag+a0=3 | appnp | appnp+gate | 8 | 0 |
| 61b72eb53f0a | tag+a0=3 | gcnii | gcnii+cosine | 16 | 0 |
| e32748126fd6 | tag+a0=3 | sgc | sgc+cosine | 4 | 0 |
| 31291b753fa8 | tag+a0=3 | gcn | gcn+cosine | 2 | 0 |
| 3bf9d364c8e3 | tag+a0=3 | appnp | appnp | 8 | 0 |
| c4bb66421872 | tag+a0=3 | sgc | sgc | 2 | 0 |
| 0294bfb30e80 | tag+a0=3 | gat | gat | 2 | 0 |
| c4279f27bee7 | tag+a0=3 | mlp | mlp | 2 | 0 |
| fc694f1919fc | tag+a0=3 | nhdp | nhdp-published | 2 | 1 |
| 080f19de1fbc | tag+a0=3 | nhdp | nhdp | 2 | 1 |
| b7edc5c96716 | tag+a0=3 | appnp | appnp+cosine | 8 | 1 |
| 7cdb9ecb886a | tag+a0=3 | gcnii | gcnii+cosine | 16 | 1 |
| 2702b59062c3 | tag+a0=3 | sgc | sgc+cosine | 4 | 1 |
| 30c98b9a85c7 | tag+a0=3 | gcn | gcn+cosine | 2 | 1 |
| 52db1228c3c9 | tag+a0=3 | gcnii | gcnii | 8 | 1 |
| 7e9ee775be1d | tag+a0=3 | gcn | gcn | 2 | 1 |
| 87536f37ef27 | tag+a0=3 | gat | gat | 2 | 1 |
| 039c32b10297 | tag+a0=3 | mlp | mlp | 2 | 1 |
| 8cbdb795b2e9 | tag+a0=3 | nhdp | nhdp-published | 2 | 2 |
| 4231756d75ba | tag+a0=3 | gcn | gcn+gate | 2 | 2 |
| e324b9594ee5 | tag+a0=3 | appnp | appnp+cosine | 8 | 2 |
| 8cf6a82c4820 | tag+a0=3 | gcnii | gcnii+cosine | 16 | 2 |
| 52f2e74dbfac | tag+a0=3 | sgc | sgc+cosine | 4 | 2 |
| aad57804cb6b | tag+a0=3 | appnp | appnp | 8 | 2 |
| 5fc5de152e0c | tag+a0=3 | sgc | sgc | 2 | 2 |
| 9d68c1a725cf | tag+a0=3 | gcn | gcn | 2 | 2 |
| 919b7f2b7af4 | tag+a0=3 | gat | gat | 2 | 2 |
| 9eaa5619daf9 | tag+a0=3 | mlp | mlp | 2 | 2 |
| 1f3dc56ed8d4 | tag+a0=3 | sgc | sgc+gate | 4 | 3 |
| bb1dc4e4f90f | tag+a0=3 | gcn | gcn+gate | 2 | 3 |
| aaf718ef03d2 | tag+a0=3 | appnp | appnp+cosine | 8 | 3 |
| 1d9d12a8287e | tag+a0=3 | gcnii | gcnii+cosine | 16 | 3 |
| 127ce340aaf1 | tag+a0=3 | gcn | gcn+cosine | 2 | 3 |
| 7ed321bb2fc3 | tag+a0=3 | gcnii | gcnii | 8 | 3 |
| a45c26fb7fb6 | tag+a0=3 | sgc | sgc | 2 | 3 |
| b8728f88e120 | tag+a0=3 | gcn | gcn | 2 | 3 |
| 8fac4f9756d3 | tag+a0=3 | gat | gat | 2 | 3 |
| 5c188d06a9b7 | tag+a0=3 | gcnii | gcnii+gate | 16 | 4 |
| b20f1a900304 | tag+a0=3 | sgc | sgc+gate | 4 | 4 |
| 015f0f50ae60 | tag+a0=3 | gcn | gcn+gate | 2 | 4 |
| 3fec020e4121 | tag+a0=3 | appnp | appnp+cosine | 8 | 4 |
| 0ea09a9cefc8 | tag+a0=3 | sgc | sgc+cosine | 4 | 4 |
| 0be4ba8b44eb | tag+a0=3 | appnp | appnp | 8 | 4 |
| 528b8b113f43 | tag+a0=3 | gcnii | gcnii | 8 | 4 |
| e23358095c39 | tag+a0=3 | sgc | sgc | 2 | 4 |
| b267932eff57 | tag+a0=3 | gcn | gcn | 2 | 4 |
| 4412ec21f4b9 | tag+a0=3 | appnp | appnp+gate | 8 | 5 |
| 4f647b2c9637 | tag+a0=3 | gcnii | gcnii+gate | 16 | 5 |
| fc4ea33d8601 | tag+a0=3 | sgc | sgc+gate | 4 | 5 |
| 2dc0aa682423 | tag+a0=3 | gcn | gcn+gate | 2 | 5 |
| 8c4932da6007 | tag+a0=3 | gcnii | gcnii+cosine | 16 | 5 |
| 4bd8d297d202 | tag+a0=3 | gcn | gcn+cosine | 2 | 5 |
| 94f1683978cb | tag+a0=3 | appnp | appnp | 8 | 5 |
| a86ea6537b78 | tag+a0=3 | gcnii | gcnii | 8 | 5 |
| 4ac0d07a88d8 | tag+a0=3 | sgc | sgc | 2 | 5 |
| 5dca9a666b9b | tag+a0=3 | nhdp | nhdp | 2 | 6 |
| 76b7d0b900c4 | tag+a0=3 | appnp | appnp+gate | 8 | 6 |
| dfcf2cbee836 | tag+a0=3 | gcnii | gcnii+gate | 16 | 6 |
| a1b5fd94e980 | tag+a0=3 | sgc | sgc+gate | 4 | 6 |
| 379d519e5e39 | tag+a0=3 | appnp | appnp+cosine | 8 | 6 |
| 8ec1302907ed | tag+a0=3 | sgc | sgc+cosine | 4 | 6 |
| 598e6820e45b | tag+a0=3 | gcn | gcn+cosine | 2 | 6 |
| bb467b850ee4 | tag+a0=3 | appnp | appnp | 8 | 6 |
| 82dee2a3bd17 | tag+a0=3 | gcnii | gcnii | 8 | 6 |
| 72207d8a67ba | tag+a0=3 | nhdp | nhdp-published | 2 | 7 |
| 2d99faf0355f | tag+a0=3 | nhdp | nhdp | 2 | 7 |
| 42b1beb2ce6a | tag+a0=3 | appnp | appnp+gate | 8 | 7 |
| cea4ec075f57 | tag+a0=3 | gcnii | gcnii+gate | 16 | 7 |
| 8f8ecb4896c1 | tag+a0=3 | gcn | gcn+gate | 2 | 7 |
| 0fc46abceaa9 | tag+a0=3 | gcnii | gcnii+cosine | 16 | 7 |
| 921e0c83ad04 | tag+a0=3 | sgc | sgc+cosine | 4 | 7 |
| 3c8991ce9033 | tag+a0=3 | gcn | gcn+cosine | 2 | 7 |
| 68f098654844 | tag+a0=3 | appnp | appnp | 8 | 7 |
| a03455515422 | tag+a0=3 | mlp | mlp | 2 | 7 |
| d17ae3eeeea1 | tag+a0=3 | nhdp | nhdp-published | 2 | 8 |
| f69935cc5ec2 | tag+a0=3 | nhdp | nhdp | 2 | 8 |
| fb69ff918dd3 | tag+a0=3 | appnp | appnp+gate | 8 | 8 |
| ec5d018def32 | tag+a0=3 | sgc | sgc+gate | 4 | 8 |
| 4e2b98f1e0b3 | tag+a0=3 | appnp | appnp+cosine | 8 | 8 |
| f2b7ee0c025d | tag+a0=3 | gcnii | gcnii+cosine | 16 | 8 |
| ea9e8a2097bf | tag+a0=3 | sgc | sgc+cosine | 4 | 8 |
| d2bfe3e6e2cb | tag+a0=3 | gcn | gcn+cosine | 2 | 8 |
| 717a413c9066 | tag+a0=3 | gat | gat | 2 | 8 |
| 41a86715d464 | tag+a0=3 | mlp | mlp | 2 | 8 |
| acfc6781a2f4 | tag+a0=3 | nhdp | nhdp-published | 2 | 9 |
| a2bb0aa5db2a | tag+a0=3 | nhdp | nhdp | 2 | 9 |
| b2a58d59c9e7 | tag+a0=3 | gcnii | gcnii+gate | 16 | 9 |
| 99e72cf48219 | tag+a0=3 | gcn | gcn+gate | 2 | 9 |
| 62af3f86166a | tag+a0=3 | appnp | appnp+cosine | 8 | 9 |
| 84b2a30fcb1d | tag+a0=3 | gcnii | gcnii+cosine | 16 | 9 |
| 62f1de6307a6 | tag+a0=3 | sgc | sgc+cosine | 4 | 9 |
| 86c7fff871c0 | tag+a0=3 | gcn | gcn | 2 | 9 |
| 4f0cf2256277 | tag+a0=3 | gat | gat | 2 | 9 |
| e5733e564311 | tag+a0=3 | mlp | mlp | 2 | 9 |
| a5bb1f4f878f | tag+a0=10 | nhdp | nhdp-published | 2 | 0 |
| 1422fb74a9a9 | tag+a0=10 | appnp | appnp+gate | 8 | 0 |
| 9d83866f6bae | tag+a0=10 | sgc | sgc+gate | 4 | 0 |
| f415eaec5bce | tag+a0=10 | gcn | gcn+gate | 2 | 0 |
| 6792266a0e66 | tag+a0=10 | appnp | appnp+cosine | 8 | 0 |
| a7a7eb597671 | tag+a0=10 | gcnii | gcnii+cosine | 16 | 0 |
| ba77dded80f6 | tag+a0=10 | sgc | sgc | 2 | 0 |
| fad5dc870698 | tag+a0=10 | gcn | gcn | 2 | 0 |
| b55948614f93 | tag+a0=10 | gat | gat | 2 | 0 |
| a92c38dfae65 | tag+a0=10 | mlp | mlp | 2 | 0 |
| fe71a2e29160 | tag+a0=10 | nhdp | nhdp | 2 | 1 |
| fb5b2b9033cc | tag+a0=10 | gcnii | gcnii+gate | 16 | 1 |
| 8418060093bd | tag+a0=10 | sgc | sgc+gate | 4 | 1 |
| caeceb010094 | tag+a0=10 | gcn | gcn+gate | 2 | 1 |
| caefdf583628 | tag+a0=10 | appnp | appnp+cosine | 8 | 1 |
| 5c1d2ff34c9b | tag+a0=10 | gcnii | gcnii | 8 | 1 |
| 398216bcefc5 | tag+a0=10 | sgc | sgc | 2 | 1 |
| eab8e667ff8e | tag+a0=10 | gcn | gcn | 2 | 1 |
| dd9efec1997c | tag+a0=10 | gat | gat | 2 | 1 |
| c561c5369f5a | tag+a0=10 | nhdp | nhdp-published | 2 | 2 |
| 5aaa928583ae | tag+a0=10 | appnp | appnp+gate | 8 | 2 |
| d222122bc39b | tag+a0=10 | gcnii | gcnii+gate | 16 | 2 |
| 8f0557147140 | tag+a0=10 | sgc | sgc+gate | 4 | 2 |
| e387e15ea775 | tag+a0=10 | gcn | gcn+gate | 2 | 2 |
| 99d96305c13f | tag+a0=10 | appnp | appnp | 8 | 2 |
| 87a434236aba | tag+a0=10 | gcnii | gcnii | 8 | 2 |
| 92014b971766 | tag+a0=10 | sgc | sgc | 2 | 2 |
| 321974e71433 | tag+a0=10 | gcn | gcn | 2 | 2 |
| d997f1f76c0e | tag+a0=10 | mlp | mlp | 2 | 2 |
| 36a03ca5e5ff | tag+a0=10 | nhdp | nhdp | 2 | 3 |
| 9e3db5ba8186 | tag+a0=10 | appnp | appnp+gate | 8 | 3 |
| b54db3354d24 | tag+a0=10 | gcnii | gcnii+gate | 16 | 3 |
| 981708901dd1 | tag+a0=10 | sgc | sgc+gate | 4 | 3 |
| fd26b8e55483 | tag+a0=10 | gcn | gcn+cosine | 2 | 3 |
| acd687cddd31 | tag+a0=10 | appnp | appnp | 8 | 3 |
| 56a3944d81a6 | tag+a0=10 | gcnii | gcnii | 8 | 3 |
| 493fb1b977f3 | tag+a0=10 | sgc | sgc | 2 | 3 |
| 665d35d6a737 | tag+a0=10 | gat | gat | 2 | 3 |
| be975320342c | tag+a0=10 | nhdp | nhdp-published | 2 | 4 |
| 105e275726c1 | tag+a0=10 | nhdp | nhdp | 2 | 4 |
| f8aa8d27c929 | tag+a0=10 | appnp | appnp+gate | 8 | 4 |
| a18ca30da8e6 | tag+a0=10 | gcnii | gcnii+gate | 16 | 4 |
| 6f9905f15989 | tag+a0=10 | sgc | sgc+cosine | 4 | 4 |
| 58463cd8e0ce | tag+a0=10 | gcn | gcn+cosine | 2 | 4 |
| 55e2427573c9 | tag+a0=10 | appnp | appnp | 8 | 4 |
| c8487b5e50eb | tag+a0=10 | gcnii | gcnii | 8 | 4 |
| e7c1600b5341 | tag+a0=10 | gcn | gcn | 2 | 4 |
| 3e8cf31a7665 | tag+a0=10 | mlp | mlp | 2 | 4 |
| 9fea309b1ef8 | tag+a0=10 | nhdp | nhdp-published | 2 | 5 |
| bfddc0eef419 | tag+a0=10 | nhdp | nhdp | 2 | 5 |
| 205f7878495d | tag+a0=10 | appnp | appnp+gate | 8 | 5 |
| 66e82141f615 | tag+a0=10 | gcnii | gcnii+cosine | 16 | 5 |
| b5a07330205d | tag+a0=10 | sgc | sgc+cosine | 4 | 5 |
| ec58bf134d26 | tag+a0=10 | gcn | gcn+cosine | 2 | 5 |
| c8cc54bd95c7 | tag+a0=10 | appnp | appnp | 8 | 5 |
| 1a93aa765430 | tag+a0=10 | sgc | sgc | 2 | 5 |
| 9ac0e545d392 | tag+a0=10 | gat | gat | 2 | 5 |
| 1eb413bb42d8 | tag+a0=10 | mlp | mlp | 2 | 5 |
| e6828a4d4f17 | tag+a0=10 | nhdp | nhdp-published | 2 | 6 |
| 8e17649f5f27 | tag+a0=10 | nhdp | nhdp | 2 | 6 |
| eb47d315b189 | tag+a0=10 | appnp | appnp+cosine | 8 | 6 |
| 4d2979f329f4 | tag+a0=10 | gcnii | gcnii+cosine | 16 | 6 |
| f5a8d043e1a7 | tag+a0=10 | sgc | sgc+cosine | 4 | 6 |
| e8b9eb995987 | tag+a0=10 | gcn | gcn+cosine | 2 | 6 |
| 9624744c6a75 | tag+a0=10 | gcnii | gcnii | 8 | 6 |
| a15766c97d5b | tag+a0=10 | gcn | gcn | 2 | 6 |
| d473dca9f7de | tag+a0=10 | gat | gat | 2 | 6 |
| cdd4eee43323 | tag+a0=10 | mlp | mlp | 2 | 6 |
| bc69e0f65fb7 | tag+a0=10 | nhdp | nhdp-published | 2 | 7 |
| 9f9bf43a23a4 | tag+a0=10 | gcn | gcn+gate | 2 | 7 |
| 57338ed8c84e | tag+a0=10 | appnp | appnp+cosine | 8 | 7 |
| 0279c3bb352e | tag+a0=10 | gcnii | gcnii+cosine | 16 | 7 |
| 96e4ef8fe9d3 | tag+a0=10 | sgc | sgc+cosine | 4 | 7 |
| 12bdbdb63357 | tag+a0=10 | appnp | appnp | 8 | 7 |
| fe325a558988 | tag+a0=10 | sgc | sgc | 2 | 7 |
| 885b17e3ea71 | tag+a0=10 | gcn | gcn | 2 | 7 |
| e019c996c04f | tag+a0=10 | gat | gat | 2 | 7 |
| f558f7144ba1 | tag+a0=10 | mlp | mlp | 2 | 7 |
| 57c3587de535 | tag+a0=10 | sgc | sgc+gate | 4 | 8 |
| 06c016022b84 | tag+a0=10 | gcn | gcn+gate | 2 | 8 |
| 3c7c95895783 | tag+a0=10 | appnp | appnp+cosine | 8 | 8 |
| 9c10db793974 | tag+a0=10 | gcnii | gcnii+cosine | 16 | 8 |
| 28792b80e4ed | tag+a0=10 | gcn | gcn+cosine | 2 | 8 |
| f6864fc77570 | tag+a0=10 | gcnii | gcnii | 8 | 8 |
| 87e1a7654884 | tag+a0=10 | sgc | sgc | 2 | 8 |
| 5dae49ce95b9 | tag+a0=10 | gcn | gcn | 2 | 8 |
| dc1567442d63 | tag+a0=10 | gat | gat | 2 | 8 |
| d911079cc45e | tag+a0=10 | gcnii | gcnii+gate | 16 | 9 |
| 050d45b884b0 | tag+a0=10 | sgc | sgc+gate | 4 | 9 |
| e0614ac8de50 | tag+a0=10 | gcn | gcn+gate | 2 | 9 |
| 42e24d070096 | tag+a0=10 | appnp | appnp+cosine | 8 | 9 |
| 8fc06c67491f | tag+a0=10 | sgc | sgc+cosine | 4 | 9 |
| 3c411011be21 | tag+a0=10 | appnp | appnp | 8 | 9 |
| bec535cc8250 | tag+a0=10 | gcnii | gcnii | 8 | 9 |
| 527eaad343bf | tag+a0=10 | sgc | sgc | 2 | 9 |
| 704eedd874ec | tag+a0=10 | gcn | gcn | 2 | 9 |
