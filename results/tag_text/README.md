# tag_text

Sweep `configs/tag_text.toml`: 640 runs expected, 448 completed, 0 failed, 192 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 68acb45d589a218180030d51492e29e40e43f8c8

## test (accuracy in %)

**test**

| tag | tag+words=10 | tag+words=25 | tag+words=100 | tag+words=200 |
|---|---|---|---|---|
| appnp | 55.59 ± 2.12 (n=8) | 75.71 ± 1.48 (n=8) | 89.00 ± 1.33 (n=8) | 90.61 ± 1.20 (n=8) |
| appnp+cosine | 55.51 ± 1.77 (n=8) | 76.65 ± 1.26 (n=8) | 88.64 ± 0.93 (n=8) | 90.70 ± 0.74 (n=8) |
| appnp+gate | 56.74 ± 2.76 (n=8) | 78.84 ± 1.65 (n=8) | 89.69 ± 1.21 (n=8) | 91.19 ± 0.93 (n=8) |
| gat | 60.23 ± 3.43 (n=8) | 75.63 ± 2.07 (n=8) | 81.92 ± 1.64 (n=8) | 82.79 ± 1.42 (n=8) |
| gcn | 60.94 ± 2.41 (n=10) | 76.61 ± 1.54 (n=10) | 83.92 ± 1.19 (n=10) | 84.87 ± 1.05 (n=10) |
| gcn+cosine | 48.14 ± 2.17 (n=10) | 71.96 ± 1.60 (n=10) | 89.21 ± 0.93 (n=10) | 91.62 ± 0.70 (n=10) |
| gcn+gate | 47.36 ± 2.23 (n=10) | 73.67 ± 1.68 (n=10) | 89.87 ± 0.95 (n=10) | 92.15 ± 0.72 (n=10) |
| nhdp | 34.66 ± 2.07 (n=10) | 61.35 ± 2.37 (n=10) | 87.81 ± 0.96 (n=10) | 91.85 ± 0.84 (n=10) |
| nhdp-published | 22.97 ± 0.95 (n=10) | 53.40 ± 1.69 (n=10) | 86.90 ± 0.87 (n=10) | 91.96 ± 0.76 (n=10) |
| sgc | 47.85 ± 2.82 (n=10) | 66.22 ± 2.46 (n=10) | 81.01 ± 1.49 (n=10) | 83.30 ± 1.44 (n=10) |
| sgc+cosine | 42.43 ± 2.11 (n=10) | 65.56 ± 2.02 (n=10) | 86.51 ± 1.19 (n=10) | 89.52 ± 0.95 (n=10) |
| sgc+gate | 40.58 ± 2.05 (n=10) | 67.54 ± 2.04 (n=10) | 87.09 ± 1.17 (n=10) | 90.16 ± 0.92 (n=10) |

## test_macro_f1 (macro-F1 in %)

**test_macro_f1**

| tag | tag+words=10 | tag+words=25 | tag+words=100 | tag+words=200 |
|---|---|---|---|---|
| appnp | 53.81 ± 2.08 (n=8) | 74.64 ± 1.58 (n=8) | 88.45 ± 1.43 (n=8) | 90.20 ± 1.32 (n=8) |
| appnp+cosine | 54.18 ± 1.83 (n=8) | 75.55 ± 1.57 (n=8) | 88.02 ± 1.07 (n=8) | 90.17 ± 0.82 (n=8) |
| appnp+gate | 55.38 ± 2.73 (n=8) | 77.79 ± 1.82 (n=8) | 89.12 ± 1.31 (n=8) | 90.73 ± 0.99 (n=8) |
| gat | 59.00 ± 3.43 (n=8) | 74.48 ± 2.27 (n=8) | 81.04 ± 1.85 (n=8) | 81.86 ± 1.63 (n=8) |
| gcn | 59.60 ± 2.42 (n=10) | 75.45 ± 1.73 (n=10) | 83.07 ± 1.29 (n=10) | 84.05 ± 1.18 (n=10) |
| gcn+cosine | 46.87 ± 2.11 (n=10) | 70.63 ± 1.71 (n=10) | 88.56 ± 1.00 (n=10) | 91.10 ± 0.82 (n=10) |
| gcn+gate | 45.97 ± 2.18 (n=10) | 72.37 ± 1.90 (n=10) | 89.24 ± 1.04 (n=10) | 91.66 ± 0.85 (n=10) |
| nhdp | 33.26 ± 2.00 (n=10) | 60.02 ± 2.50 (n=10) | 87.14 ± 1.11 (n=10) | 91.39 ± 0.97 (n=10) |
| nhdp-published | 21.47 ± 0.91 (n=10) | 51.80 ± 2.29 (n=10) | 86.26 ± 1.03 (n=10) | 91.58 ± 0.92 (n=10) |
| sgc | 46.55 ± 2.57 (n=10) | 64.88 ± 2.59 (n=10) | 80.01 ± 1.60 (n=10) | 82.37 ± 1.51 (n=10) |
| sgc+cosine | 41.15 ± 1.91 (n=10) | 64.00 ± 2.02 (n=10) | 85.66 ± 1.28 (n=10) | 88.82 ± 1.04 (n=10) |
| sgc+gate | 39.18 ± 1.83 (n=10) | 65.89 ± 2.28 (n=10) | 86.27 ± 1.24 (n=10) | 89.54 ± 1.01 (n=10) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| ae81734ea051 | tag+words=10 | gcnii | gcnii+gate | 16 | 0 |
| 2c8d01917932 | tag+words=10 | gcnii | gcnii+cosine | 16 | 0 |
| 31cd18380294 | tag+words=10 | gcnii | gcnii | 8 | 0 |
| 1582284cfc17 | tag+words=10 | mlp | mlp | 2 | 0 |
| d8dee9ec1c42 | tag+words=10 | appnp | appnp+gate | 8 | 1 |
| 9f2ee41020aa | tag+words=10 | gcnii | gcnii+gate | 16 | 1 |
| ecf9dabd3cda | tag+words=10 | gcnii | gcnii+cosine | 16 | 1 |
| 049bea6cd349 | tag+words=10 | gcnii | gcnii | 8 | 1 |
| 441a16ed84bb | tag+words=10 | mlp | mlp | 2 | 1 |
| 9d2d7782b335 | tag+words=10 | gcnii | gcnii+gate | 16 | 2 |
| 6123524b096c | tag+words=10 | appnp | appnp+cosine | 8 | 2 |
| 48e4ba826d6d | tag+words=10 | gcnii | gcnii+cosine | 16 | 2 |
| de4ae8632721 | tag+words=10 | gcnii | gcnii | 8 | 2 |
| e3c26bbb8abb | tag+words=10 | mlp | mlp | 2 | 2 |
| b0ab1603fc11 | tag+words=10 | gcnii | gcnii+gate | 16 | 3 |
| 17c4bba5e546 | tag+words=10 | gcnii | gcnii+cosine | 16 | 3 |
| 2d0c83fe12f3 | tag+words=10 | appnp | appnp | 8 | 3 |
| f7a8bbbb5114 | tag+words=10 | gcnii | gcnii | 8 | 3 |
| faf47c7ca61e | tag+words=10 | mlp | mlp | 2 | 3 |
| 40246b8d0697 | tag+words=10 | gcnii | gcnii+gate | 16 | 4 |
| b4744439d349 | tag+words=10 | gcnii | gcnii+cosine | 16 | 4 |
| e4d8d06cceb8 | tag+words=10 | gcnii | gcnii | 8 | 4 |
| 4e91731668f6 | tag+words=10 | gat | gat | 2 | 4 |
| c86307bb9650 | tag+words=10 | mlp | mlp | 2 | 4 |
| 6a7d9efa5f54 | tag+words=10 | gcnii | gcnii+gate | 16 | 5 |
| c89f2e0a5617 | tag+words=10 | gcnii | gcnii+cosine | 16 | 5 |
| ad8e060a0dbe | tag+words=10 | gcnii | gcnii | 8 | 5 |
| 942bb8d60818 | tag+words=10 | mlp | mlp | 2 | 5 |
| 995ea4c8abcb | tag+words=10 | appnp | appnp+gate | 8 | 6 |
| 57ee11c621d5 | tag+words=10 | gcnii | gcnii+gate | 16 | 6 |
| d7362a0a7ec1 | tag+words=10 | gcnii | gcnii+cosine | 16 | 6 |
| 1ebbceb91693 | tag+words=10 | gcnii | gcnii | 8 | 6 |
| 71c514a067c5 | tag+words=10 | mlp | mlp | 2 | 6 |
| f9efeece8b21 | tag+words=10 | gcnii | gcnii+gate | 16 | 7 |
| 0f76091f3044 | tag+words=10 | appnp | appnp+cosine | 8 | 7 |
| d6ba65ecb01b | tag+words=10 | gcnii | gcnii+cosine | 16 | 7 |
| f008437d367c | tag+words=10 | gcnii | gcnii | 8 | 7 |
| 22dcda128506 | tag+words=10 | mlp | mlp | 2 | 7 |
| 23d6bfac01d2 | tag+words=10 | gcnii | gcnii+gate | 16 | 8 |
| dff434a26e3f | tag+words=10 | gcnii | gcnii+cosine | 16 | 8 |
| 864dd1170094 | tag+words=10 | appnp | appnp | 8 | 8 |
| 7cc4a6123ab2 | tag+words=10 | gcnii | gcnii | 8 | 8 |
| facfff73a5d2 | tag+words=10 | mlp | mlp | 2 | 8 |
| d009ae8a17c5 | tag+words=10 | gcnii | gcnii+gate | 16 | 9 |
| ce9d8c6a542f | tag+words=10 | gcnii | gcnii+cosine | 16 | 9 |
| b26a649f1ab4 | tag+words=10 | gcnii | gcnii | 8 | 9 |
| df80e72c6249 | tag+words=10 | gat | gat | 2 | 9 |
| d0cc653a7bd2 | tag+words=10 | mlp | mlp | 2 | 9 |
| 2072295ae5f2 | tag+words=25 | gcnii | gcnii+gate | 16 | 0 |
| becebb8a358a | tag+words=25 | gcnii | gcnii+cosine | 16 | 0 |
| db8aa991f3de | tag+words=25 | gcnii | gcnii | 8 | 0 |
| 2abc6e3ec2d0 | tag+words=25 | mlp | mlp | 2 | 0 |
| f8efa774a450 | tag+words=25 | appnp | appnp+gate | 8 | 1 |
| 5fa6f4470b57 | tag+words=25 | gcnii | gcnii+gate | 16 | 1 |
| ae7b011a0bf4 | tag+words=25 | gcnii | gcnii+cosine | 16 | 1 |
| cd95e8c9ce04 | tag+words=25 | gcnii | gcnii | 8 | 1 |
| 608c33aa4dd9 | tag+words=25 | mlp | mlp | 2 | 1 |
| b3e3058ce7db | tag+words=25 | gcnii | gcnii+gate | 16 | 2 |
| 1170d30ee2a8 | tag+words=25 | appnp | appnp+cosine | 8 | 2 |
| 0b8ab3c8cd44 | tag+words=25 | gcnii | gcnii+cosine | 16 | 2 |
| 3f9fff99a189 | tag+words=25 | gcnii | gcnii | 8 | 2 |
| 5ca046a2b05d | tag+words=25 | mlp | mlp | 2 | 2 |
| a241a27bb3ba | tag+words=25 | gcnii | gcnii+gate | 16 | 3 |
| 696a7cd8b5a8 | tag+words=25 | gcnii | gcnii+cosine | 16 | 3 |
| 969ba5717843 | tag+words=25 | appnp | appnp | 8 | 3 |
| 6915913b9087 | tag+words=25 | gcnii | gcnii | 8 | 3 |
| a005dd6a7007 | tag+words=25 | mlp | mlp | 2 | 3 |
| 6daf144e2b6d | tag+words=25 | gcnii | gcnii+gate | 16 | 4 |
| 3ca18acf754a | tag+words=25 | gcnii | gcnii+cosine | 16 | 4 |
| d645e34dc101 | tag+words=25 | gcnii | gcnii | 8 | 4 |
| 3dba770d6691 | tag+words=25 | gat | gat | 2 | 4 |
| b0b3d1fe5052 | tag+words=25 | mlp | mlp | 2 | 4 |
| aa251e859250 | tag+words=25 | gcnii | gcnii+gate | 16 | 5 |
| 0de03ba00fdb | tag+words=25 | gcnii | gcnii+cosine | 16 | 5 |
| 533c8116517d | tag+words=25 | gcnii | gcnii | 8 | 5 |
| d3f4c24f6a1f | tag+words=25 | mlp | mlp | 2 | 5 |
| 632390c8d530 | tag+words=25 | appnp | appnp+gate | 8 | 6 |
| a8335557420b | tag+words=25 | gcnii | gcnii+gate | 16 | 6 |
| 0db49d53327e | tag+words=25 | gcnii | gcnii+cosine | 16 | 6 |
| 045bb66f9b66 | tag+words=25 | gcnii | gcnii | 8 | 6 |
| 6274395d65b4 | tag+words=25 | mlp | mlp | 2 | 6 |
| edb08f3ba8b4 | tag+words=25 | gcnii | gcnii+gate | 16 | 7 |
| 67e5f56652eb | tag+words=25 | appnp | appnp+cosine | 8 | 7 |
| 1decdbb50eb6 | tag+words=25 | gcnii | gcnii+cosine | 16 | 7 |
| a3901cd0b843 | tag+words=25 | gcnii | gcnii | 8 | 7 |
| adc67030e375 | tag+words=25 | mlp | mlp | 2 | 7 |
| 6e4f2f46838c | tag+words=25 | gcnii | gcnii+gate | 16 | 8 |
| 0b8ff1a04a3b | tag+words=25 | gcnii | gcnii+cosine | 16 | 8 |
| d2d49ea1dc10 | tag+words=25 | appnp | appnp | 8 | 8 |
| e474b2e44ef3 | tag+words=25 | gcnii | gcnii | 8 | 8 |
| d1a238477193 | tag+words=25 | mlp | mlp | 2 | 8 |
| f1cbab8c7570 | tag+words=25 | gcnii | gcnii+gate | 16 | 9 |
| ecc125033fce | tag+words=25 | gcnii | gcnii+cosine | 16 | 9 |
| 8813b91cbb7f | tag+words=25 | gcnii | gcnii | 8 | 9 |
| 78595704e5bd | tag+words=25 | gat | gat | 2 | 9 |
| 6de6c1d98d5e | tag+words=25 | mlp | mlp | 2 | 9 |
| 134bef6db203 | tag+words=100 | gcnii | gcnii+gate | 16 | 0 |
| 6f9d3d925cc9 | tag+words=100 | gcnii | gcnii+cosine | 16 | 0 |
| 34e2d93cbb58 | tag+words=100 | gcnii | gcnii | 8 | 0 |
| bade6f07f504 | tag+words=100 | mlp | mlp | 2 | 0 |
| 767336c41b4b | tag+words=100 | appnp | appnp+gate | 8 | 1 |
| 6c97c16547ce | tag+words=100 | gcnii | gcnii+gate | 16 | 1 |
| 62fac2196a20 | tag+words=100 | gcnii | gcnii+cosine | 16 | 1 |
| e3940f8a568f | tag+words=100 | gcnii | gcnii | 8 | 1 |
| 29ae041e7d91 | tag+words=100 | mlp | mlp | 2 | 1 |
| 914c62d3d840 | tag+words=100 | gcnii | gcnii+gate | 16 | 2 |
| 4c406c910f86 | tag+words=100 | appnp | appnp+cosine | 8 | 2 |
| 70cf271e7a91 | tag+words=100 | gcnii | gcnii+cosine | 16 | 2 |
| c31e03de8c26 | tag+words=100 | gcnii | gcnii | 8 | 2 |
| 0b5e5fa0a856 | tag+words=100 | mlp | mlp | 2 | 2 |
| cfbd9d0abd7f | tag+words=100 | gcnii | gcnii+gate | 16 | 3 |
| 3b1afe2552b6 | tag+words=100 | gcnii | gcnii+cosine | 16 | 3 |
| 068a307ab1c0 | tag+words=100 | appnp | appnp | 8 | 3 |
| e73efb11baf2 | tag+words=100 | gcnii | gcnii | 8 | 3 |
| cddc8b99b760 | tag+words=100 | mlp | mlp | 2 | 3 |
| 31af254cf92d | tag+words=100 | gcnii | gcnii+gate | 16 | 4 |
| 73172489160d | tag+words=100 | gcnii | gcnii+cosine | 16 | 4 |
| 240a3c48e34b | tag+words=100 | gcnii | gcnii | 8 | 4 |
| 12da91fc63dc | tag+words=100 | gat | gat | 2 | 4 |
| 0caedc4da403 | tag+words=100 | mlp | mlp | 2 | 4 |
| 265c38dfe190 | tag+words=100 | gcnii | gcnii+gate | 16 | 5 |
| 529187cc6ad4 | tag+words=100 | gcnii | gcnii+cosine | 16 | 5 |
| 9b42fb0fb318 | tag+words=100 | gcnii | gcnii | 8 | 5 |
| 6e29aaec45d0 | tag+words=100 | mlp | mlp | 2 | 5 |
| d7e4339d1d14 | tag+words=100 | appnp | appnp+gate | 8 | 6 |
| 3f02402d16b0 | tag+words=100 | gcnii | gcnii+gate | 16 | 6 |
| b564cb6c2a11 | tag+words=100 | gcnii | gcnii+cosine | 16 | 6 |
| d4f4fa8638ae | tag+words=100 | gcnii | gcnii | 8 | 6 |
| 1eab8223143c | tag+words=100 | mlp | mlp | 2 | 6 |
| 17cf83160de9 | tag+words=100 | gcnii | gcnii+gate | 16 | 7 |
| 1f87d22d5fb0 | tag+words=100 | appnp | appnp+cosine | 8 | 7 |
| 68b2146c55a1 | tag+words=100 | gcnii | gcnii+cosine | 16 | 7 |
| 016918b5025c | tag+words=100 | gcnii | gcnii | 8 | 7 |
| c14b41bb63ba | tag+words=100 | mlp | mlp | 2 | 7 |
| cd201ed98041 | tag+words=100 | gcnii | gcnii+gate | 16 | 8 |
| aee50cb65d43 | tag+words=100 | gcnii | gcnii+cosine | 16 | 8 |
| ca3fc4a7fa30 | tag+words=100 | appnp | appnp | 8 | 8 |
| 27ae34138af2 | tag+words=100 | gcnii | gcnii | 8 | 8 |
| 04008484891e | tag+words=100 | mlp | mlp | 2 | 8 |
| 62bd7e98dc76 | tag+words=100 | gcnii | gcnii+gate | 16 | 9 |
| fba475bc53fd | tag+words=100 | gcnii | gcnii+cosine | 16 | 9 |
| a5176bf75d87 | tag+words=100 | gcnii | gcnii | 8 | 9 |
| c6fc3ebdff77 | tag+words=100 | gat | gat | 2 | 9 |
| 514576428c44 | tag+words=100 | mlp | mlp | 2 | 9 |
| 9445afa48f17 | tag+words=200 | gcnii | gcnii+gate | 16 | 0 |
| e8ae4cd2c97d | tag+words=200 | gcnii | gcnii+cosine | 16 | 0 |
| 4a85241d9e56 | tag+words=200 | gcnii | gcnii | 8 | 0 |
| 88a0fe3599e4 | tag+words=200 | mlp | mlp | 2 | 0 |
| 4d64c528f67f | tag+words=200 | appnp | appnp+gate | 8 | 1 |
| 3ce3f674e875 | tag+words=200 | gcnii | gcnii+gate | 16 | 1 |
| 3941d8665566 | tag+words=200 | gcnii | gcnii+cosine | 16 | 1 |
| c07c17858027 | tag+words=200 | gcnii | gcnii | 8 | 1 |
| 0c1056d4b32a | tag+words=200 | mlp | mlp | 2 | 1 |
| 383a3f219ceb | tag+words=200 | gcnii | gcnii+gate | 16 | 2 |
| d788ee2e7963 | tag+words=200 | appnp | appnp+cosine | 8 | 2 |
| 18ec9fab3dea | tag+words=200 | gcnii | gcnii+cosine | 16 | 2 |
| 5d08755a28fa | tag+words=200 | gcnii | gcnii | 8 | 2 |
| 6d9d4abf2b10 | tag+words=200 | mlp | mlp | 2 | 2 |
| 38b7eac92b7b | tag+words=200 | gcnii | gcnii+gate | 16 | 3 |
| a0b5ce734e34 | tag+words=200 | gcnii | gcnii+cosine | 16 | 3 |
| 65106163f9b9 | tag+words=200 | appnp | appnp | 8 | 3 |
| 2411a23d5c4a | tag+words=200 | gcnii | gcnii | 8 | 3 |
| 71f6b0dbcfda | tag+words=200 | mlp | mlp | 2 | 3 |
| 388c6859da34 | tag+words=200 | gcnii | gcnii+gate | 16 | 4 |
| 3f9aff316ad9 | tag+words=200 | gcnii | gcnii+cosine | 16 | 4 |
| 28031c1b625e | tag+words=200 | gcnii | gcnii | 8 | 4 |
| a4748a3eb61a | tag+words=200 | gat | gat | 2 | 4 |
| 6eed988b897f | tag+words=200 | mlp | mlp | 2 | 4 |
| bfbb80eab94e | tag+words=200 | gcnii | gcnii+gate | 16 | 5 |
| 82391c7cc570 | tag+words=200 | gcnii | gcnii+cosine | 16 | 5 |
| 01c649214e35 | tag+words=200 | gcnii | gcnii | 8 | 5 |
| 4e142be2e7d0 | tag+words=200 | mlp | mlp | 2 | 5 |
| d2ef232f9d20 | tag+words=200 | appnp | appnp+gate | 8 | 6 |
| bf7d91e8908a | tag+words=200 | gcnii | gcnii+gate | 16 | 6 |
| 9d15dfc68e15 | tag+words=200 | gcnii | gcnii+cosine | 16 | 6 |
| ec7d61202d69 | tag+words=200 | gcnii | gcnii | 8 | 6 |
| f7e5aba5a58b | tag+words=200 | mlp | mlp | 2 | 6 |
| 977faa6eab02 | tag+words=200 | gcnii | gcnii+gate | 16 | 7 |
| 7eafd1494fa9 | tag+words=200 | appnp | appnp+cosine | 8 | 7 |
| 94f18bb305fa | tag+words=200 | gcnii | gcnii+cosine | 16 | 7 |
| 4941c5f0eb47 | tag+words=200 | gcnii | gcnii | 8 | 7 |
| 902e4cc5eef5 | tag+words=200 | mlp | mlp | 2 | 7 |
| edcd034e3111 | tag+words=200 | gcnii | gcnii+gate | 16 | 8 |
| 60ae0d537418 | tag+words=200 | gcnii | gcnii+cosine | 16 | 8 |
| b575a63c6ad3 | tag+words=200 | appnp | appnp | 8 | 8 |
| ff701f07c8ec | tag+words=200 | gcnii | gcnii | 8 | 8 |
| b133a0e1d908 | tag+words=200 | mlp | mlp | 2 | 8 |
| dcd7c62926b7 | tag+words=200 | gcnii | gcnii+gate | 16 | 9 |
| 996c0e603b69 | tag+words=200 | gcnii | gcnii+cosine | 16 | 9 |
| e5080ee68e07 | tag+words=200 | gcnii | gcnii | 8 | 9 |
| 0ca9eba98ac5 | tag+words=200 | gat | gat | 2 | 9 |
| 31fd2d200f23 | tag+words=200 | mlp | mlp | 2 | 9 |
