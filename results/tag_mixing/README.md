# tag_mixing

Sweep `configs/tag_mixing.toml`: 480 runs expected, 128 completed, 0 failed, 352 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 68acb45d589a218180030d51492e29e40e43f8c8

## test (accuracy in %)

**test**

| tag | tag+a0=1 | tag+a0=3 | tag+a0=10 |
|---|---|---|---|
| appnp | 79.97 ± 2.70 (n=3) | 68.84 ± 18.97 (n=2) | 62.31 ± 6.30 (n=3) |
| appnp+cosine | 77.65 ± 0.37 (n=3) | 69.99 ± 23.61 (n=2) | 59.88 ± 5.14 (n=3) |
| appnp+gate | 79.36 (n=1) | 71.20 ± 0.87 (n=4) | 62.04 ± 2.61 (n=3) |
| gat | 71.23 ± 2.68 (n=4) | 56.25 ± 5.56 (n=3) | 46.16 (n=1) |
| gcn | 72.83 ± 2.31 (n=4) | 59.75 ± 1.50 (n=3) | 47.90 (n=1) |
| gcn+cosine | 77.83 ± 1.80 (n=3) | 66.10 (n=1) | 56.27 ± 1.06 (n=4) |
| gcn+gate | 76.88 ± 0.51 (n=2) | 69.26 ± 4.17 (n=3) | 57.67 ± 4.41 (n=3) |
| gcnii | 76.11 ± 0.87 (n=3) | 65.86 ± 4.68 (n=3) | 54.82 ± 0.23 (n=2) |
| gcnii+cosine | 75.09 ± 2.37 (n=3) | 67.35 (n=1) | 62.99 ± 1.47 (n=4) |
| gcnii+gate | 78.06 (n=1) | 67.82 ± 2.30 (n=4) | 60.98 ± 3.27 (n=3) |
| mlp | 57.67 ± 0.86 (n=3) | 55.91 ± 1.97 (n=3) | 56.47 ± 15.82 (n=2) |
| nhdp | 72.18 ± 0.55 (n=2) | 62.65 ± 6.30 (n=3) | 52.01 ± 8.21 (n=3) |
| nhdp-published | 72.22 ± 3.13 (n=3) | 65.30 ± 2.75 (n=3) | 58.61 ± 6.26 (n=2) |
| sgc | 65.60 ± 2.39 (n=4) | 49.87 ± 4.39 (n=3) | 39.17 (n=1) |
| sgc+cosine | 70.54 ± 4.11 (n=3) | 54.94 (n=1) | 44.60 ± 1.51 (n=4) |
| sgc+gate | 76.37 (n=1) | 60.36 ± 2.62 (n=4) | 49.06 ± 4.48 (n=3) |

## test_macro_f1 (macro-F1 in %)

**test_macro_f1**

| tag | tag+a0=1 | tag+a0=3 | tag+a0=10 |
|---|---|---|---|
| appnp | 78.90 ± 2.69 (n=3) | 67.99 ± 15.38 (n=2) | 61.57 ± 6.61 (n=3) |
| appnp+cosine | 77.22 ± 1.81 (n=3) | 69.10 ± 27.10 (n=2) | 59.19 ± 5.22 (n=3) |
| appnp+gate | 78.30 (n=1) | 70.36 ± 0.61 (n=4) | 61.19 ± 1.32 (n=3) |
| gat | 70.94 ± 2.46 (n=4) | 55.03 ± 4.39 (n=3) | 45.18 (n=1) |
| gcn | 72.55 ± 1.92 (n=4) | 59.18 ± 2.23 (n=3) | 47.52 (n=1) |
| gcn+cosine | 76.64 ± 2.12 (n=3) | 64.49 (n=1) | 55.73 ± 0.40 (n=4) |
| gcn+gate | 75.89 ± 4.43 (n=2) | 68.51 ± 3.27 (n=3) | 56.47 ± 4.15 (n=3) |
| gcnii | 75.06 ± 0.74 (n=3) | 65.12 ± 5.12 (n=3) | 54.38 ± 3.17 (n=2) |
| gcnii+cosine | 74.56 ± 3.15 (n=3) | 66.51 (n=1) | 61.79 ± 1.09 (n=4) |
| gcnii+gate | 77.10 (n=1) | 66.88 ± 2.13 (n=4) | 60.25 ± 2.92 (n=3) |
| mlp | 56.52 ± 0.84 (n=3) | 54.70 ± 3.16 (n=3) | 55.43 ± 16.44 (n=2) |
| nhdp | 71.43 ± 8.01 (n=2) | 61.79 ± 4.94 (n=3) | 51.37 ± 7.41 (n=3) |
| nhdp-published | 71.75 ± 3.12 (n=3) | 64.49 ± 1.39 (n=3) | 58.14 ± 16.33 (n=2) |
| sgc | 64.50 ± 3.06 (n=4) | 49.44 ± 4.35 (n=3) | 37.26 (n=1) |
| sgc+cosine | 69.98 ± 2.57 (n=3) | 54.42 (n=1) | 44.02 ± 1.76 (n=4) |
| sgc+gate | 75.37 (n=1) | 59.58 ± 2.19 (n=4) | 47.97 ± 4.16 (n=3) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 7930909581c2 | tag+a0=1 | appnp | appnp+gate | 8 | 0 |
| 90d352f23191 | tag+a0=1 | gcnii | gcnii+gate | 16 | 0 |
| 43a2a7703b78 | tag+a0=1 | sgc | sgc+gate | 4 | 0 |
| feacebeb3464 | tag+a0=1 | gcn | gcn+gate | 2 | 0 |
| 671a4e4c102a | tag+a0=1 | gcnii | gcnii+cosine | 16 | 0 |
| eaa95bea4391 | tag+a0=1 | sgc | sgc+cosine | 4 | 0 |
| da9d937587a0 | tag+a0=1 | gcn | gcn+cosine | 2 | 0 |
| 748cb5fdac78 | tag+a0=1 | appnp | appnp | 8 | 0 |
| 57ab44ec2626 | tag+a0=1 | gcnii | gcnii | 8 | 0 |
| 5582e4f1d475 | tag+a0=1 | sgc | sgc | 2 | 0 |
| aabdd923bb42 | tag+a0=1 | gcn | gcn | 2 | 0 |
| 5f1bb146ba48 | tag+a0=1 | nhdp | nhdp | 2 | 1 |
| 41d11d151d31 | tag+a0=1 | appnp | appnp+gate | 8 | 1 |
| 2365723e4a89 | tag+a0=1 | gcnii | gcnii+gate | 16 | 1 |
| e01a23af9ee9 | tag+a0=1 | sgc | sgc+gate | 4 | 1 |
| d77f46a2e146 | tag+a0=1 | appnp | appnp+cosine | 8 | 1 |
| d92c873d3279 | tag+a0=1 | gcnii | gcnii+cosine | 16 | 1 |
| 123cb7ed8141 | tag+a0=1 | sgc | sgc+cosine | 4 | 1 |
| 9a1eba7f8769 | tag+a0=1 | gcn | gcn+cosine | 2 | 1 |
| db0ada0f8f8e | tag+a0=1 | appnp | appnp | 8 | 1 |
| 50ca13a7c375 | tag+a0=1 | gcnii | gcnii | 8 | 1 |
| 2db3d48dab02 | tag+a0=1 | sgc | sgc | 2 | 1 |
| b1f71442ae05 | tag+a0=1 | nhdp | nhdp-published | 2 | 2 |
| 1fa7a57c6942 | tag+a0=1 | nhdp | nhdp | 2 | 2 |
| ef519ab9e6ef | tag+a0=1 | appnp | appnp+gate | 8 | 2 |
| c6cae4f76a4a | tag+a0=1 | gcnii | gcnii+gate | 16 | 2 |
| 4b2e2c9d3a0f | tag+a0=1 | gcn | gcn+gate | 2 | 2 |
| 387ab1ee3dd6 | tag+a0=1 | appnp | appnp+cosine | 8 | 2 |
| 37b255f31671 | tag+a0=1 | gcnii | gcnii+cosine | 16 | 2 |
| c365882491ee | tag+a0=1 | sgc | sgc+cosine | 4 | 2 |
| 5c06a92fc02e | tag+a0=1 | gcn | gcn+cosine | 2 | 2 |
| 92b48f1b844c | tag+a0=1 | appnp | appnp | 8 | 2 |
| 3bba0997fb3f | tag+a0=1 | gcnii | gcnii | 8 | 2 |
| 95b0abddb527 | tag+a0=1 | mlp | mlp | 2 | 2 |
| 51157ef9b9ea | tag+a0=1 | nhdp | nhdp-published | 2 | 3 |
| f4e8254ea1e8 | tag+a0=1 | nhdp | nhdp | 2 | 3 |
| dcbe9e373e7a | tag+a0=1 | appnp | appnp+gate | 8 | 3 |
| 4a16e06165fb | tag+a0=1 | sgc | sgc+gate | 4 | 3 |
| a391277d775e | tag+a0=1 | gcn | gcn+gate | 2 | 3 |
| ad51197449b1 | tag+a0=1 | appnp | appnp+cosine | 8 | 3 |
| eaa15ad0edad | tag+a0=1 | gcnii | gcnii+cosine | 16 | 3 |
| 096372d33055 | tag+a0=1 | sgc | sgc+cosine | 4 | 3 |
| 2ce732f7b351 | tag+a0=1 | gcn | gcn+cosine | 2 | 3 |
| 05f3350c2dd3 | tag+a0=1 | appnp | appnp | 8 | 3 |
| 8827547f2a2f | tag+a0=1 | gat | gat | 2 | 3 |
| 141cb2437b44 | tag+a0=1 | mlp | mlp | 2 | 3 |
| 50e68f863151 | tag+a0=1 | nhdp | nhdp-published | 2 | 4 |
| 6f583502ab67 | tag+a0=1 | nhdp | nhdp | 2 | 4 |
| 1393baced004 | tag+a0=1 | gcnii | gcnii+gate | 16 | 4 |
| 7300b62a3db2 | tag+a0=1 | sgc | sgc+gate | 4 | 4 |
| de7866b58dfd | tag+a0=1 | gcn | gcn+gate | 2 | 4 |
| 3981a772cbde | tag+a0=1 | appnp | appnp+cosine | 8 | 4 |
| 34b838a821c7 | tag+a0=1 | gcnii | gcnii+cosine | 16 | 4 |
| 587e5767a310 | tag+a0=1 | sgc | sgc+cosine | 4 | 4 |
| 1a34a76e6044 | tag+a0=1 | gcn | gcn+cosine | 2 | 4 |
| f7eb4c1c2286 | tag+a0=1 | gcn | gcn | 2 | 4 |
| 398919d4d569 | tag+a0=1 | gat | gat | 2 | 4 |
| 397b109185a4 | tag+a0=1 | mlp | mlp | 2 | 4 |
| cba221813ef9 | tag+a0=1 | nhdp | nhdp-published | 2 | 5 |
| a6052d1c3d28 | tag+a0=1 | appnp | appnp+gate | 8 | 5 |
| fe6430cba5db | tag+a0=1 | gcnii | gcnii+gate | 16 | 5 |
| fde9e3b28dfa | tag+a0=1 | sgc | sgc+gate | 4 | 5 |
| b480bc934e5f | tag+a0=1 | gcn | gcn+gate | 2 | 5 |
| 29b0f55dc5e7 | tag+a0=1 | appnp | appnp+cosine | 8 | 5 |
| 5fa06f424167 | tag+a0=1 | gcnii | gcnii+cosine | 16 | 5 |
| ebcfc40f4f6d | tag+a0=1 | sgc | sgc+cosine | 4 | 5 |
| c6e5250d2332 | tag+a0=1 | sgc | sgc | 2 | 5 |
| 6e3afb3738b3 | tag+a0=1 | gcn | gcn | 2 | 5 |
| 7b79d1a7d43d | tag+a0=1 | gat | gat | 2 | 5 |
| 35fe69e2876f | tag+a0=1 | mlp | mlp | 2 | 5 |
| e293f15d3669 | tag+a0=1 | nhdp | nhdp | 2 | 6 |
| ad6815261478 | tag+a0=1 | appnp | appnp+gate | 8 | 6 |
| b4f216869134 | tag+a0=1 | gcnii | gcnii+gate | 16 | 6 |
| b0772f057b64 | tag+a0=1 | sgc | sgc+gate | 4 | 6 |
| c0f643204c53 | tag+a0=1 | gcn | gcn+gate | 2 | 6 |
| b611dc5df5f0 | tag+a0=1 | appnp | appnp+cosine | 8 | 6 |
| a78638b24697 | tag+a0=1 | gcnii | gcnii+cosine | 16 | 6 |
| 1f492d2e7202 | tag+a0=1 | gcnii | gcnii | 8 | 6 |
| d2efec47b029 | tag+a0=1 | sgc | sgc | 2 | 6 |
| 068292a48571 | tag+a0=1 | gcn | gcn | 2 | 6 |
| 1bfd5366ccab | tag+a0=1 | gat | gat | 2 | 6 |
| cbe8d9b04507 | tag+a0=1 | nhdp | nhdp-published | 2 | 7 |
| aa5444588f70 | tag+a0=1 | nhdp | nhdp | 2 | 7 |
| 64611e9b1461 | tag+a0=1 | appnp | appnp+gate | 8 | 7 |
| bf51c2e447fd | tag+a0=1 | gcnii | gcnii+gate | 16 | 7 |
| 1b7c25985c60 | tag+a0=1 | sgc | sgc+gate | 4 | 7 |
| bc04d0f725bc | tag+a0=1 | gcn | gcn+gate | 2 | 7 |
| 823f0abe2b8a | tag+a0=1 | appnp | appnp+cosine | 8 | 7 |
| 699e20b2a8c6 | tag+a0=1 | appnp | appnp | 8 | 7 |
| 4a78c064f1b7 | tag+a0=1 | gcnii | gcnii | 8 | 7 |
| b27fc53b0d72 | tag+a0=1 | sgc | sgc | 2 | 7 |
| 7ab9dc3115cf | tag+a0=1 | gcn | gcn | 2 | 7 |
| e7995dd64cca | tag+a0=1 | mlp | mlp | 2 | 7 |
| 2d6332e99fd9 | tag+a0=1 | nhdp | nhdp-published | 2 | 8 |
| 7cef7a828286 | tag+a0=1 | nhdp | nhdp | 2 | 8 |
| 6e454122319a | tag+a0=1 | appnp | appnp+gate | 8 | 8 |
| b6c943a487a3 | tag+a0=1 | gcnii | gcnii+gate | 16 | 8 |
| a554cea466b3 | tag+a0=1 | sgc | sgc+gate | 4 | 8 |
| 7ef595e60ba7 | tag+a0=1 | gcn | gcn+gate | 2 | 8 |
| 8afe72505e87 | tag+a0=1 | gcn | gcn+cosine | 2 | 8 |
| b01ade2217c2 | tag+a0=1 | appnp | appnp | 8 | 8 |
| cd347eac885e | tag+a0=1 | gcnii | gcnii | 8 | 8 |
| ad039f5d8f49 | tag+a0=1 | sgc | sgc | 2 | 8 |
| 44a3fcbe70c7 | tag+a0=1 | gat | gat | 2 | 8 |
| 7022eec42502 | tag+a0=1 | mlp | mlp | 2 | 8 |
| eac385c90691 | tag+a0=1 | nhdp | nhdp-published | 2 | 9 |
| c5921d017bae | tag+a0=1 | nhdp | nhdp | 2 | 9 |
| 527ea6c10e56 | tag+a0=1 | appnp | appnp+gate | 8 | 9 |
| 2867251f0cf7 | tag+a0=1 | gcnii | gcnii+gate | 16 | 9 |
| 91e90ad5c1c4 | tag+a0=1 | sgc | sgc+gate | 4 | 9 |
| 1a186a33ecc7 | tag+a0=1 | sgc | sgc+cosine | 4 | 9 |
| 0bc5ba9d2eca | tag+a0=1 | gcn | gcn+cosine | 2 | 9 |
| 67115b179436 | tag+a0=1 | appnp | appnp | 8 | 9 |
| f33c342137de | tag+a0=1 | gcnii | gcnii | 8 | 9 |
| 0d44a04e9261 | tag+a0=1 | gcn | gcn | 2 | 9 |
| d1612c152ba1 | tag+a0=1 | gat | gat | 2 | 9 |
| 5ae164b78619 | tag+a0=1 | mlp | mlp | 2 | 9 |
| 41f79d8cbf64 | tag+a0=3 | nhdp | nhdp-published | 2 | 0 |
| 1eb9d43681f3 | tag+a0=3 | nhdp | nhdp | 2 | 0 |
| cf58770a383b | tag+a0=3 | appnp | appnp+gate | 8 | 0 |
| 3c10634b9035 | tag+a0=3 | gcnii | gcnii+gate | 16 | 0 |
| 61b72eb53f0a | tag+a0=3 | gcnii | gcnii+cosine | 16 | 0 |
| e32748126fd6 | tag+a0=3 | sgc | sgc+cosine | 4 | 0 |
| 31291b753fa8 | tag+a0=3 | gcn | gcn+cosine | 2 | 0 |
| 3bf9d364c8e3 | tag+a0=3 | appnp | appnp | 8 | 0 |
| c4bb66421872 | tag+a0=3 | sgc | sgc | 2 | 0 |
| a729df0166ed | tag+a0=3 | gcn | gcn | 2 | 0 |
| 0294bfb30e80 | tag+a0=3 | gat | gat | 2 | 0 |
| c4279f27bee7 | tag+a0=3 | mlp | mlp | 2 | 0 |
| fc694f1919fc | tag+a0=3 | nhdp | nhdp-published | 2 | 1 |
| 080f19de1fbc | tag+a0=3 | nhdp | nhdp | 2 | 1 |
| 71cd61749d0c | tag+a0=3 | appnp | appnp+gate | 8 | 1 |
| b7edc5c96716 | tag+a0=3 | appnp | appnp+cosine | 8 | 1 |
| 7cdb9ecb886a | tag+a0=3 | gcnii | gcnii+cosine | 16 | 1 |
| 2702b59062c3 | tag+a0=3 | sgc | sgc+cosine | 4 | 1 |
| 30c98b9a85c7 | tag+a0=3 | gcn | gcn+cosine | 2 | 1 |
| 52db1228c3c9 | tag+a0=3 | gcnii | gcnii | 8 | 1 |
| 9d8b7ef76072 | tag+a0=3 | sgc | sgc | 2 | 1 |
| 7e9ee775be1d | tag+a0=3 | gcn | gcn | 2 | 1 |
| 87536f37ef27 | tag+a0=3 | gat | gat | 2 | 1 |
| 039c32b10297 | tag+a0=3 | mlp | mlp | 2 | 1 |
| 8cbdb795b2e9 | tag+a0=3 | nhdp | nhdp-published | 2 | 2 |
| c15870106eac | tag+a0=3 | nhdp | nhdp | 2 | 2 |
| 4231756d75ba | tag+a0=3 | gcn | gcn+gate | 2 | 2 |
| e324b9594ee5 | tag+a0=3 | appnp | appnp+cosine | 8 | 2 |
| 8cf6a82c4820 | tag+a0=3 | gcnii | gcnii+cosine | 16 | 2 |
| 52f2e74dbfac | tag+a0=3 | sgc | sgc+cosine | 4 | 2 |
| aad57804cb6b | tag+a0=3 | appnp | appnp | 8 | 2 |
| efc91aadea85 | tag+a0=3 | gcnii | gcnii | 8 | 2 |
| 5fc5de152e0c | tag+a0=3 | sgc | sgc | 2 | 2 |
| 9d68c1a725cf | tag+a0=3 | gcn | gcn | 2 | 2 |
| 919b7f2b7af4 | tag+a0=3 | gat | gat | 2 | 2 |
| 9eaa5619daf9 | tag+a0=3 | mlp | mlp | 2 | 2 |
| c1652c3e46eb | tag+a0=3 | nhdp | nhdp-published | 2 | 3 |
| 1f3dc56ed8d4 | tag+a0=3 | sgc | sgc+gate | 4 | 3 |
| bb1dc4e4f90f | tag+a0=3 | gcn | gcn+gate | 2 | 3 |
| aaf718ef03d2 | tag+a0=3 | appnp | appnp+cosine | 8 | 3 |
| 1d9d12a8287e | tag+a0=3 | gcnii | gcnii+cosine | 16 | 3 |
| 127ce340aaf1 | tag+a0=3 | gcn | gcn+cosine | 2 | 3 |
| 06a7af50d8d2 | tag+a0=3 | appnp | appnp | 8 | 3 |
| 7ed321bb2fc3 | tag+a0=3 | gcnii | gcnii | 8 | 3 |
| a45c26fb7fb6 | tag+a0=3 | sgc | sgc | 2 | 3 |
| b8728f88e120 | tag+a0=3 | gcn | gcn | 2 | 3 |
| 8fac4f9756d3 | tag+a0=3 | gat | gat | 2 | 3 |
| b7c122d2530c | tag+a0=3 | mlp | mlp | 2 | 3 |
| 5c188d06a9b7 | tag+a0=3 | gcnii | gcnii+gate | 16 | 4 |
| b20f1a900304 | tag+a0=3 | sgc | sgc+gate | 4 | 4 |
| 015f0f50ae60 | tag+a0=3 | gcn | gcn+gate | 2 | 4 |
| 3fec020e4121 | tag+a0=3 | appnp | appnp+cosine | 8 | 4 |
| 0ea09a9cefc8 | tag+a0=3 | sgc | sgc+cosine | 4 | 4 |
| 98ef01049974 | tag+a0=3 | gcn | gcn+cosine | 2 | 4 |
| 0be4ba8b44eb | tag+a0=3 | appnp | appnp | 8 | 4 |
| 528b8b113f43 | tag+a0=3 | gcnii | gcnii | 8 | 4 |
| e23358095c39 | tag+a0=3 | sgc | sgc | 2 | 4 |
| b267932eff57 | tag+a0=3 | gcn | gcn | 2 | 4 |
| 1b6811bd893a | tag+a0=3 | gat | gat | 2 | 4 |
| 4412ec21f4b9 | tag+a0=3 | appnp | appnp+gate | 8 | 5 |
| 4f647b2c9637 | tag+a0=3 | gcnii | gcnii+gate | 16 | 5 |
| fc4ea33d8601 | tag+a0=3 | sgc | sgc+gate | 4 | 5 |
| 2dc0aa682423 | tag+a0=3 | gcn | gcn+gate | 2 | 5 |
| 8c4932da6007 | tag+a0=3 | gcnii | gcnii+cosine | 16 | 5 |
| a42e5fa9d79e | tag+a0=3 | sgc | sgc+cosine | 4 | 5 |
| 4bd8d297d202 | tag+a0=3 | gcn | gcn+cosine | 2 | 5 |
| 94f1683978cb | tag+a0=3 | appnp | appnp | 8 | 5 |
| a86ea6537b78 | tag+a0=3 | gcnii | gcnii | 8 | 5 |
| 4ac0d07a88d8 | tag+a0=3 | sgc | sgc | 2 | 5 |
| e66b5a8bcc57 | tag+a0=3 | gcn | gcn | 2 | 5 |
| 5dca9a666b9b | tag+a0=3 | nhdp | nhdp | 2 | 6 |
| 76b7d0b900c4 | tag+a0=3 | appnp | appnp+gate | 8 | 6 |
| dfcf2cbee836 | tag+a0=3 | gcnii | gcnii+gate | 16 | 6 |
| a1b5fd94e980 | tag+a0=3 | sgc | sgc+gate | 4 | 6 |
| 379d519e5e39 | tag+a0=3 | appnp | appnp+cosine | 8 | 6 |
| 4e2d7f175ac2 | tag+a0=3 | gcnii | gcnii+cosine | 16 | 6 |
| 8ec1302907ed | tag+a0=3 | sgc | sgc+cosine | 4 | 6 |
| 598e6820e45b | tag+a0=3 | gcn | gcn+cosine | 2 | 6 |
| bb467b850ee4 | tag+a0=3 | appnp | appnp | 8 | 6 |
| 82dee2a3bd17 | tag+a0=3 | gcnii | gcnii | 8 | 6 |
| d69f43ee8094 | tag+a0=3 | sgc | sgc | 2 | 6 |
| 72207d8a67ba | tag+a0=3 | nhdp | nhdp-published | 2 | 7 |
| 2d99faf0355f | tag+a0=3 | nhdp | nhdp | 2 | 7 |
| 42b1beb2ce6a | tag+a0=3 | appnp | appnp+gate | 8 | 7 |
| cea4ec075f57 | tag+a0=3 | gcnii | gcnii+gate | 16 | 7 |
| 8f8ecb4896c1 | tag+a0=3 | gcn | gcn+gate | 2 | 7 |
| 81da641368e7 | tag+a0=3 | appnp | appnp+cosine | 8 | 7 |
| 0fc46abceaa9 | tag+a0=3 | gcnii | gcnii+cosine | 16 | 7 |
| 921e0c83ad04 | tag+a0=3 | sgc | sgc+cosine | 4 | 7 |
| 3c8991ce9033 | tag+a0=3 | gcn | gcn+cosine | 2 | 7 |
| 68f098654844 | tag+a0=3 | appnp | appnp | 8 | 7 |
| 3d59284225cd | tag+a0=3 | gcnii | gcnii | 8 | 7 |
| a03455515422 | tag+a0=3 | mlp | mlp | 2 | 7 |
| d17ae3eeeea1 | tag+a0=3 | nhdp | nhdp-published | 2 | 8 |
| f69935cc5ec2 | tag+a0=3 | nhdp | nhdp | 2 | 8 |
| fb69ff918dd3 | tag+a0=3 | appnp | appnp+gate | 8 | 8 |
| ec5d018def32 | tag+a0=3 | sgc | sgc+gate | 4 | 8 |
| 0084d8442f81 | tag+a0=3 | gcn | gcn+gate | 2 | 8 |
| 4e2b98f1e0b3 | tag+a0=3 | appnp | appnp+cosine | 8 | 8 |
| f2b7ee0c025d | tag+a0=3 | gcnii | gcnii+cosine | 16 | 8 |
| ea9e8a2097bf | tag+a0=3 | sgc | sgc+cosine | 4 | 8 |
| d2bfe3e6e2cb | tag+a0=3 | gcn | gcn+cosine | 2 | 8 |
| dc0639f6fde9 | tag+a0=3 | appnp | appnp | 8 | 8 |
| 717a413c9066 | tag+a0=3 | gat | gat | 2 | 8 |
| 41a86715d464 | tag+a0=3 | mlp | mlp | 2 | 8 |
| acfc6781a2f4 | tag+a0=3 | nhdp | nhdp-published | 2 | 9 |
| a2bb0aa5db2a | tag+a0=3 | nhdp | nhdp | 2 | 9 |
| b2a58d59c9e7 | tag+a0=3 | gcnii | gcnii+gate | 16 | 9 |
| 9f0dffa439f7 | tag+a0=3 | sgc | sgc+gate | 4 | 9 |
| 99e72cf48219 | tag+a0=3 | gcn | gcn+gate | 2 | 9 |
| 62af3f86166a | tag+a0=3 | appnp | appnp+cosine | 8 | 9 |
| 84b2a30fcb1d | tag+a0=3 | gcnii | gcnii+cosine | 16 | 9 |
| 62f1de6307a6 | tag+a0=3 | sgc | sgc+cosine | 4 | 9 |
| 8318d53969f7 | tag+a0=3 | gcn | gcn+cosine | 2 | 9 |
| 86c7fff871c0 | tag+a0=3 | gcn | gcn | 2 | 9 |
| 4f0cf2256277 | tag+a0=3 | gat | gat | 2 | 9 |
| e5733e564311 | tag+a0=3 | mlp | mlp | 2 | 9 |
| a5bb1f4f878f | tag+a0=10 | nhdp | nhdp-published | 2 | 0 |
| 1422fb74a9a9 | tag+a0=10 | appnp | appnp+gate | 8 | 0 |
| a1b43c10e4a8 | tag+a0=10 | gcnii | gcnii+gate | 16 | 0 |
| 9d83866f6bae | tag+a0=10 | sgc | sgc+gate | 4 | 0 |
| f415eaec5bce | tag+a0=10 | gcn | gcn+gate | 2 | 0 |
| 6792266a0e66 | tag+a0=10 | appnp | appnp+cosine | 8 | 0 |
| a7a7eb597671 | tag+a0=10 | gcnii | gcnii+cosine | 16 | 0 |
| 989ad9690512 | tag+a0=10 | sgc | sgc+cosine | 4 | 0 |
| ba77dded80f6 | tag+a0=10 | sgc | sgc | 2 | 0 |
| fad5dc870698 | tag+a0=10 | gcn | gcn | 2 | 0 |
| b55948614f93 | tag+a0=10 | gat | gat | 2 | 0 |
| a92c38dfae65 | tag+a0=10 | mlp | mlp | 2 | 0 |
| fe71a2e29160 | tag+a0=10 | nhdp | nhdp | 2 | 1 |
| 09d89dccd1b0 | tag+a0=10 | appnp | appnp+gate | 8 | 1 |
| fb5b2b9033cc | tag+a0=10 | gcnii | gcnii+gate | 16 | 1 |
| 8418060093bd | tag+a0=10 | sgc | sgc+gate | 4 | 1 |
| caeceb010094 | tag+a0=10 | gcn | gcn+gate | 2 | 1 |
| caefdf583628 | tag+a0=10 | appnp | appnp+cosine | 8 | 1 |
| 90fe20c20e4c | tag+a0=10 | gcnii | gcnii+cosine | 16 | 1 |
| 5c1d2ff34c9b | tag+a0=10 | gcnii | gcnii | 8 | 1 |
| 398216bcefc5 | tag+a0=10 | sgc | sgc | 2 | 1 |
| eab8e667ff8e | tag+a0=10 | gcn | gcn | 2 | 1 |
| dd9efec1997c | tag+a0=10 | gat | gat | 2 | 1 |
| c561c5369f5a | tag+a0=10 | nhdp | nhdp-published | 2 | 2 |
| e1b4dadbbec3 | tag+a0=10 | nhdp | nhdp | 2 | 2 |
| 5aaa928583ae | tag+a0=10 | appnp | appnp+gate | 8 | 2 |
| d222122bc39b | tag+a0=10 | gcnii | gcnii+gate | 16 | 2 |
| 8f0557147140 | tag+a0=10 | sgc | sgc+gate | 4 | 2 |
| e387e15ea775 | tag+a0=10 | gcn | gcn+gate | 2 | 2 |
| 51e03c7ea84e | tag+a0=10 | appnp | appnp+cosine | 8 | 2 |
| 99d96305c13f | tag+a0=10 | appnp | appnp | 8 | 2 |
| 87a434236aba | tag+a0=10 | gcnii | gcnii | 8 | 2 |
| 92014b971766 | tag+a0=10 | sgc | sgc | 2 | 2 |
| 321974e71433 | tag+a0=10 | gcn | gcn | 2 | 2 |
| d997f1f76c0e | tag+a0=10 | mlp | mlp | 2 | 2 |
| 340162fcbeba | tag+a0=10 | nhdp | nhdp-published | 2 | 3 |
| 36a03ca5e5ff | tag+a0=10 | nhdp | nhdp | 2 | 3 |
| 9e3db5ba8186 | tag+a0=10 | appnp | appnp+gate | 8 | 3 |
| b54db3354d24 | tag+a0=10 | gcnii | gcnii+gate | 16 | 3 |
| 981708901dd1 | tag+a0=10 | sgc | sgc+gate | 4 | 3 |
| 49338d02dc63 | tag+a0=10 | gcn | gcn+gate | 2 | 3 |
| fd26b8e55483 | tag+a0=10 | gcn | gcn+cosine | 2 | 3 |
| acd687cddd31 | tag+a0=10 | appnp | appnp | 8 | 3 |
| 56a3944d81a6 | tag+a0=10 | gcnii | gcnii | 8 | 3 |
| 493fb1b977f3 | tag+a0=10 | sgc | sgc | 2 | 3 |
| 665d35d6a737 | tag+a0=10 | gat | gat | 2 | 3 |
| 628330d88a45 | tag+a0=10 | mlp | mlp | 2 | 3 |
| be975320342c | tag+a0=10 | nhdp | nhdp-published | 2 | 4 |
| 105e275726c1 | tag+a0=10 | nhdp | nhdp | 2 | 4 |
| f8aa8d27c929 | tag+a0=10 | appnp | appnp+gate | 8 | 4 |
| a18ca30da8e6 | tag+a0=10 | gcnii | gcnii+gate | 16 | 4 |
| f04d9a0d9b37 | tag+a0=10 | sgc | sgc+gate | 4 | 4 |
| 6f9905f15989 | tag+a0=10 | sgc | sgc+cosine | 4 | 4 |
| 58463cd8e0ce | tag+a0=10 | gcn | gcn+cosine | 2 | 4 |
| 55e2427573c9 | tag+a0=10 | appnp | appnp | 8 | 4 |
| c8487b5e50eb | tag+a0=10 | gcnii | gcnii | 8 | 4 |
| e7c1600b5341 | tag+a0=10 | gcn | gcn | 2 | 4 |
| f533d96d3e4a | tag+a0=10 | gat | gat | 2 | 4 |
| 3e8cf31a7665 | tag+a0=10 | mlp | mlp | 2 | 4 |
| 9fea309b1ef8 | tag+a0=10 | nhdp | nhdp-published | 2 | 5 |
| bfddc0eef419 | tag+a0=10 | nhdp | nhdp | 2 | 5 |
| 205f7878495d | tag+a0=10 | appnp | appnp+gate | 8 | 5 |
| 7d15cc4f7fb8 | tag+a0=10 | gcnii | gcnii+gate | 16 | 5 |
| 66e82141f615 | tag+a0=10 | gcnii | gcnii+cosine | 16 | 5 |
| b5a07330205d | tag+a0=10 | sgc | sgc+cosine | 4 | 5 |
| ec58bf134d26 | tag+a0=10 | gcn | gcn+cosine | 2 | 5 |
| c8cc54bd95c7 | tag+a0=10 | appnp | appnp | 8 | 5 |
| 1a93aa765430 | tag+a0=10 | sgc | sgc | 2 | 5 |
| f2adbf5954b3 | tag+a0=10 | gcn | gcn | 2 | 5 |
| 9ac0e545d392 | tag+a0=10 | gat | gat | 2 | 5 |
| 1eb413bb42d8 | tag+a0=10 | mlp | mlp | 2 | 5 |
| e6828a4d4f17 | tag+a0=10 | nhdp | nhdp-published | 2 | 6 |
| 8e17649f5f27 | tag+a0=10 | nhdp | nhdp | 2 | 6 |
| 299549f2485c | tag+a0=10 | appnp | appnp+gate | 8 | 6 |
| eb47d315b189 | tag+a0=10 | appnp | appnp+cosine | 8 | 6 |
| 4d2979f329f4 | tag+a0=10 | gcnii | gcnii+cosine | 16 | 6 |
| f5a8d043e1a7 | tag+a0=10 | sgc | sgc+cosine | 4 | 6 |
| e8b9eb995987 | tag+a0=10 | gcn | gcn+cosine | 2 | 6 |
| 9624744c6a75 | tag+a0=10 | gcnii | gcnii | 8 | 6 |
| 2f07e11bef95 | tag+a0=10 | sgc | sgc | 2 | 6 |
| a15766c97d5b | tag+a0=10 | gcn | gcn | 2 | 6 |
| d473dca9f7de | tag+a0=10 | gat | gat | 2 | 6 |
| cdd4eee43323 | tag+a0=10 | mlp | mlp | 2 | 6 |
| bc69e0f65fb7 | tag+a0=10 | nhdp | nhdp-published | 2 | 7 |
| fc9c2bcde649 | tag+a0=10 | nhdp | nhdp | 2 | 7 |
| 9f9bf43a23a4 | tag+a0=10 | gcn | gcn+gate | 2 | 7 |
| 57338ed8c84e | tag+a0=10 | appnp | appnp+cosine | 8 | 7 |
| 0279c3bb352e | tag+a0=10 | gcnii | gcnii+cosine | 16 | 7 |
| 96e4ef8fe9d3 | tag+a0=10 | sgc | sgc+cosine | 4 | 7 |
| 12bdbdb63357 | tag+a0=10 | appnp | appnp | 8 | 7 |
| 4255fe68187a | tag+a0=10 | gcnii | gcnii | 8 | 7 |
| fe325a558988 | tag+a0=10 | sgc | sgc | 2 | 7 |
| 885b17e3ea71 | tag+a0=10 | gcn | gcn | 2 | 7 |
| e019c996c04f | tag+a0=10 | gat | gat | 2 | 7 |
| f558f7144ba1 | tag+a0=10 | mlp | mlp | 2 | 7 |
| b6e6f34b7648 | tag+a0=10 | nhdp | nhdp-published | 2 | 8 |
| 57c3587de535 | tag+a0=10 | sgc | sgc+gate | 4 | 8 |
| 06c016022b84 | tag+a0=10 | gcn | gcn+gate | 2 | 8 |
| 3c7c95895783 | tag+a0=10 | appnp | appnp+cosine | 8 | 8 |
| 9c10db793974 | tag+a0=10 | gcnii | gcnii+cosine | 16 | 8 |
| 28792b80e4ed | tag+a0=10 | gcn | gcn+cosine | 2 | 8 |
| 9695fc61c4d9 | tag+a0=10 | appnp | appnp | 8 | 8 |
| f6864fc77570 | tag+a0=10 | gcnii | gcnii | 8 | 8 |
| 87e1a7654884 | tag+a0=10 | sgc | sgc | 2 | 8 |
| 5dae49ce95b9 | tag+a0=10 | gcn | gcn | 2 | 8 |
| dc1567442d63 | tag+a0=10 | gat | gat | 2 | 8 |
| 6df7b6bd8210 | tag+a0=10 | mlp | mlp | 2 | 8 |
| d911079cc45e | tag+a0=10 | gcnii | gcnii+gate | 16 | 9 |
| 050d45b884b0 | tag+a0=10 | sgc | sgc+gate | 4 | 9 |
| e0614ac8de50 | tag+a0=10 | gcn | gcn+gate | 2 | 9 |
| 42e24d070096 | tag+a0=10 | appnp | appnp+cosine | 8 | 9 |
| 8fc06c67491f | tag+a0=10 | sgc | sgc+cosine | 4 | 9 |
| 3f5f832f0e9c | tag+a0=10 | gcn | gcn+cosine | 2 | 9 |
| 3c411011be21 | tag+a0=10 | appnp | appnp | 8 | 9 |
| bec535cc8250 | tag+a0=10 | gcnii | gcnii | 8 | 9 |
| 527eaad343bf | tag+a0=10 | sgc | sgc | 2 | 9 |
| 704eedd874ec | tag+a0=10 | gcn | gcn | 2 | 9 |
| e65052b4e6a6 | tag+a0=10 | gat | gat | 2 | 9 |
