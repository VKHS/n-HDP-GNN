# tag_text

Sweep `configs/tag_text.toml`: 640 runs expected, 224 completed, 0 failed, 416 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 68acb45d589a218180030d51492e29e40e43f8c8

## test (accuracy in %)

**test**

| tag | tag+words=10 | tag+words=25 | tag+words=100 | tag+words=200 |
|---|---|---|---|---|
| appnp | 53.96 ± 1.73 (n=4) | 74.44 ± 0.68 (n=4) | 88.10 ± 2.08 (n=4) | 89.70 ± 1.61 (n=4) |
| appnp+cosine | 56.73 ± 2.72 (n=4) | 77.38 ± 2.61 (n=4) | 88.68 ± 2.53 (n=4) | 90.59 ± 2.06 (n=4) |
| appnp+gate | 55.26 ± 4.67 (n=4) | 78.51 ± 3.51 (n=4) | 89.43 ± 2.03 (n=4) | 91.03 ± 1.16 (n=4) |
| gat | 61.76 ± 8.19 (n=4) | 76.67 ± 4.34 (n=4) | 83.05 ± 2.44 (n=4) | 83.90 ± 2.46 (n=4) |
| gcn | 57.73 ± 4.70 (n=2) | 74.89 ± 14.58 (n=2) | 82.79 ± 7.28 (n=2) | 84.11 ± 4.26 (n=2) |
| gcn+cosine | 52.87 ± 13.58 (n=2) | 74.14 ± 7.99 (n=2) | 90.75 ± 2.87 (n=2) | 92.63 ± 1.76 (n=2) |
| gcn+gate | 45.82 ± 17.86 (n=2) | 72.20 ± 0.59 (n=2) | 89.78 ± 12.37 (n=2) | 92.23 ± 3.48 (n=2) |
| nhdp | 33.23 ± 7.78 (n=2) | 60.31 ± 9.84 (n=2) | 87.83 ± 10.80 (n=2) | 91.03 ± 11.75 (n=2) |
| nhdp-published | 23.16 ± 1.20 (n=8) | 53.16 ± 2.00 (n=8) | 86.74 ± 1.10 (n=8) | 91.84 ± 0.95 (n=8) |
| sgc | 46.84 ± 2.87 (n=8) | 65.54 ± 2.88 (n=8) | 80.64 ± 1.82 (n=8) | 82.79 ± 1.60 (n=8) |
| sgc+cosine | 43.02 ± 2.52 (n=8) | 65.77 ± 2.64 (n=8) | 86.58 ± 1.54 (n=8) | 89.48 ± 1.24 (n=8) |
| sgc+gate | 40.77 ± 2.58 (n=8) | 67.97 ± 2.38 (n=8) | 87.51 ± 1.29 (n=8) | 90.45 ± 1.02 (n=8) |

## test_macro_f1 (macro-F1 in %)

**test_macro_f1**

| tag | tag+words=10 | tag+words=25 | tag+words=100 | tag+words=200 |
|---|---|---|---|---|
| appnp | 52.00 ± 0.97 (n=4) | 73.43 ± 1.88 (n=4) | 87.59 ± 2.21 (n=4) | 89.27 ± 1.64 (n=4) |
| appnp+cosine | 55.31 ± 2.91 (n=4) | 76.53 ± 3.01 (n=4) | 88.19 ± 2.88 (n=4) | 90.28 ± 2.25 (n=4) |
| appnp+gate | 54.04 ± 4.94 (n=4) | 77.27 ± 4.23 (n=4) | 88.69 ± 2.42 (n=4) | 90.40 ± 1.64 (n=4) |
| gat | 60.54 ± 7.93 (n=4) | 75.53 ± 4.12 (n=4) | 82.24 ± 2.45 (n=4) | 83.07 ± 2.65 (n=4) |
| gcn | 56.87 ± 12.51 (n=2) | 73.33 ± 20.37 (n=2) | 81.61 ± 11.02 (n=2) | 82.84 ± 7.88 (n=2) |
| gcn+cosine | 51.68 ± 1.60 (n=2) | 72.83 ± 0.48 (n=2) | 90.14 ± 1.74 (n=2) | 92.23 ± 1.70 (n=2) |
| gcn+gate | 44.05 ± 13.31 (n=2) | 70.39 ± 3.58 (n=2) | 89.06 ± 11.66 (n=2) | 91.58 ± 4.80 (n=2) |
| nhdp | 32.28 ± 0.31 (n=2) | 59.77 ± 15.62 (n=2) | 87.64 ± 15.59 (n=2) | 90.89 ± 14.35 (n=2) |
| nhdp-published | 21.61 ± 1.14 (n=8) | 51.37 ± 2.77 (n=8) | 86.12 ± 1.33 (n=8) | 91.45 ± 1.14 (n=8) |
| sgc | 45.60 ± 2.67 (n=8) | 64.14 ± 3.08 (n=8) | 79.62 ± 1.97 (n=8) | 81.81 ± 1.66 (n=8) |
| sgc+cosine | 41.74 ± 2.23 (n=8) | 64.33 ± 2.55 (n=8) | 85.76 ± 1.64 (n=8) | 88.80 ± 1.37 (n=8) |
| sgc+gate | 39.35 ± 2.28 (n=8) | 66.10 ± 2.79 (n=8) | 86.62 ± 1.44 (n=8) | 89.73 ± 1.21 (n=8) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 69812e185ee6 | tag+words=10 | appnp | appnp+gate | 8 | 0 |
| ae81734ea051 | tag+words=10 | gcnii | gcnii+gate | 16 | 0 |
| 268b5d3e4c01 | tag+words=10 | sgc | sgc+gate | 4 | 0 |
| 436726976ff8 | tag+words=10 | gcn | gcn+gate | 2 | 0 |
| 2c8d01917932 | tag+words=10 | gcnii | gcnii+cosine | 16 | 0 |
| 5c82b29d6ad2 | tag+words=10 | gcn | gcn+cosine | 2 | 0 |
| 31cd18380294 | tag+words=10 | gcnii | gcnii | 8 | 0 |
| b41fbc622919 | tag+words=10 | gcn | gcn | 2 | 0 |
| 0f32772e263b | tag+words=10 | gat | gat | 2 | 0 |
| 1582284cfc17 | tag+words=10 | mlp | mlp | 2 | 0 |
| 633c2d4958a5 | tag+words=10 | nhdp | nhdp | 2 | 1 |
| d8dee9ec1c42 | tag+words=10 | appnp | appnp+gate | 8 | 1 |
| 9f2ee41020aa | tag+words=10 | gcnii | gcnii+gate | 16 | 1 |
| 577fbb54877f | tag+words=10 | appnp | appnp+cosine | 8 | 1 |
| ecf9dabd3cda | tag+words=10 | gcnii | gcnii+cosine | 16 | 1 |
| f49712294802 | tag+words=10 | sgc | sgc+cosine | 4 | 1 |
| c18f9eeec7a2 | tag+words=10 | gcn | gcn+cosine | 2 | 1 |
| 049bea6cd349 | tag+words=10 | gcnii | gcnii | 8 | 1 |
| 152f1c7a2881 | tag+words=10 | gcn | gcn | 2 | 1 |
| 441a16ed84bb | tag+words=10 | mlp | mlp | 2 | 1 |
| 139405d0a04e | tag+words=10 | nhdp | nhdp | 2 | 2 |
| 5ae9f7a1f220 | tag+words=10 | appnp | appnp+gate | 8 | 2 |
| 9d2d7782b335 | tag+words=10 | gcnii | gcnii+gate | 16 | 2 |
| fe799a6cfa89 | tag+words=10 | gcn | gcn+gate | 2 | 2 |
| 6123524b096c | tag+words=10 | appnp | appnp+cosine | 8 | 2 |
| 48e4ba826d6d | tag+words=10 | gcnii | gcnii+cosine | 16 | 2 |
| 37b0a545f71e | tag+words=10 | appnp | appnp | 8 | 2 |
| de4ae8632721 | tag+words=10 | gcnii | gcnii | 8 | 2 |
| 51e561737063 | tag+words=10 | sgc | sgc | 2 | 2 |
| 7100530a4583 | tag+words=10 | gcn | gcn | 2 | 2 |
| e3c26bbb8abb | tag+words=10 | mlp | mlp | 2 | 2 |
| 9f54764557a0 | tag+words=10 | nhdp | nhdp | 2 | 3 |
| b0ab1603fc11 | tag+words=10 | gcnii | gcnii+gate | 16 | 3 |
| b8f3b3d90e62 | tag+words=10 | gcn | gcn+gate | 2 | 3 |
| 6e1fb283bd18 | tag+words=10 | appnp | appnp+cosine | 8 | 3 |
| 17c4bba5e546 | tag+words=10 | gcnii | gcnii+cosine | 16 | 3 |
| e44059d9c89c | tag+words=10 | gcn | gcn+cosine | 2 | 3 |
| 2d0c83fe12f3 | tag+words=10 | appnp | appnp | 8 | 3 |
| f7a8bbbb5114 | tag+words=10 | gcnii | gcnii | 8 | 3 |
| 9985d80a26f1 | tag+words=10 | gat | gat | 2 | 3 |
| faf47c7ca61e | tag+words=10 | mlp | mlp | 2 | 3 |
| c0f799e21da5 | tag+words=10 | nhdp | nhdp-published | 2 | 4 |
| b054857044e5 | tag+words=10 | nhdp | nhdp | 2 | 4 |
| 40246b8d0697 | tag+words=10 | gcnii | gcnii+gate | 16 | 4 |
| 581a27f83dd4 | tag+words=10 | gcn | gcn+gate | 2 | 4 |
| b4744439d349 | tag+words=10 | gcnii | gcnii+cosine | 16 | 4 |
| 5ea3602b14c8 | tag+words=10 | gcn | gcn+cosine | 2 | 4 |
| 4d0ac88cb689 | tag+words=10 | appnp | appnp | 8 | 4 |
| e4d8d06cceb8 | tag+words=10 | gcnii | gcnii | 8 | 4 |
| 4c6b717f9334 | tag+words=10 | gcn | gcn | 2 | 4 |
| 4e91731668f6 | tag+words=10 | gat | gat | 2 | 4 |
| c86307bb9650 | tag+words=10 | mlp | mlp | 2 | 4 |
| 38d53b4c1dba | tag+words=10 | appnp | appnp+gate | 8 | 5 |
| 6a7d9efa5f54 | tag+words=10 | gcnii | gcnii+gate | 16 | 5 |
| afa53e341804 | tag+words=10 | sgc | sgc+gate | 4 | 5 |
| f9b3fe012334 | tag+words=10 | gcn | gcn+gate | 2 | 5 |
| c89f2e0a5617 | tag+words=10 | gcnii | gcnii+cosine | 16 | 5 |
| 5dc4a3a40728 | tag+words=10 | gcn | gcn+cosine | 2 | 5 |
| ad8e060a0dbe | tag+words=10 | gcnii | gcnii | 8 | 5 |
| 1b57e4b169bb | tag+words=10 | gcn | gcn | 2 | 5 |
| 26f3a6893703 | tag+words=10 | gat | gat | 2 | 5 |
| 942bb8d60818 | tag+words=10 | mlp | mlp | 2 | 5 |
| f6b6ceb2f83f | tag+words=10 | nhdp | nhdp | 2 | 6 |
| 995ea4c8abcb | tag+words=10 | appnp | appnp+gate | 8 | 6 |
| 57ee11c621d5 | tag+words=10 | gcnii | gcnii+gate | 16 | 6 |
| c6232abb4f57 | tag+words=10 | appnp | appnp+cosine | 8 | 6 |
| d7362a0a7ec1 | tag+words=10 | gcnii | gcnii+cosine | 16 | 6 |
| 3cbea062b89e | tag+words=10 | sgc | sgc+cosine | 4 | 6 |
| f58bfc48bffc | tag+words=10 | gcn | gcn+cosine | 2 | 6 |
| 1ebbceb91693 | tag+words=10 | gcnii | gcnii | 8 | 6 |
| 917ac6c0a830 | tag+words=10 | gcn | gcn | 2 | 6 |
| 71c514a067c5 | tag+words=10 | mlp | mlp | 2 | 6 |
| ed14056c934c | tag+words=10 | nhdp | nhdp | 2 | 7 |
| 15764df15b50 | tag+words=10 | appnp | appnp+gate | 8 | 7 |
| f9efeece8b21 | tag+words=10 | gcnii | gcnii+gate | 16 | 7 |
| 92c83c7b08c3 | tag+words=10 | gcn | gcn+gate | 2 | 7 |
| 0f76091f3044 | tag+words=10 | appnp | appnp+cosine | 8 | 7 |
| d6ba65ecb01b | tag+words=10 | gcnii | gcnii+cosine | 16 | 7 |
| 85295d6239ee | tag+words=10 | appnp | appnp | 8 | 7 |
| f008437d367c | tag+words=10 | gcnii | gcnii | 8 | 7 |
| d9748ba02b9f | tag+words=10 | sgc | sgc | 2 | 7 |
| e4cd43fe2f02 | tag+words=10 | gcn | gcn | 2 | 7 |
| 22dcda128506 | tag+words=10 | mlp | mlp | 2 | 7 |
| 08e46f0c4e45 | tag+words=10 | nhdp | nhdp | 2 | 8 |
| 23d6bfac01d2 | tag+words=10 | gcnii | gcnii+gate | 16 | 8 |
| b1090e4c82e5 | tag+words=10 | gcn | gcn+gate | 2 | 8 |
| b21877103a49 | tag+words=10 | appnp | appnp+cosine | 8 | 8 |
| dff434a26e3f | tag+words=10 | gcnii | gcnii+cosine | 16 | 8 |
| 79e34ff52f53 | tag+words=10 | gcn | gcn+cosine | 2 | 8 |
| 864dd1170094 | tag+words=10 | appnp | appnp | 8 | 8 |
| 7cc4a6123ab2 | tag+words=10 | gcnii | gcnii | 8 | 8 |
| 29eef94b7073 | tag+words=10 | gat | gat | 2 | 8 |
| facfff73a5d2 | tag+words=10 | mlp | mlp | 2 | 8 |
| 1729b48b12e9 | tag+words=10 | nhdp | nhdp-published | 2 | 9 |
| 4f4df753e66d | tag+words=10 | nhdp | nhdp | 2 | 9 |
| d009ae8a17c5 | tag+words=10 | gcnii | gcnii+gate | 16 | 9 |
| a62c77357399 | tag+words=10 | gcn | gcn+gate | 2 | 9 |
| ce9d8c6a542f | tag+words=10 | gcnii | gcnii+cosine | 16 | 9 |
| 77c769612dd6 | tag+words=10 | gcn | gcn+cosine | 2 | 9 |
| 9fe97ea6dc1c | tag+words=10 | appnp | appnp | 8 | 9 |
| b26a649f1ab4 | tag+words=10 | gcnii | gcnii | 8 | 9 |
| 768936f5053e | tag+words=10 | gcn | gcn | 2 | 9 |
| df80e72c6249 | tag+words=10 | gat | gat | 2 | 9 |
| d0cc653a7bd2 | tag+words=10 | mlp | mlp | 2 | 9 |
| 414362d31195 | tag+words=25 | appnp | appnp+gate | 8 | 0 |
| 2072295ae5f2 | tag+words=25 | gcnii | gcnii+gate | 16 | 0 |
| fc34a1387ffc | tag+words=25 | sgc | sgc+gate | 4 | 0 |
| 53a443dcebd1 | tag+words=25 | gcn | gcn+gate | 2 | 0 |
| becebb8a358a | tag+words=25 | gcnii | gcnii+cosine | 16 | 0 |
| 6c28dd79a24e | tag+words=25 | gcn | gcn+cosine | 2 | 0 |
| db8aa991f3de | tag+words=25 | gcnii | gcnii | 8 | 0 |
| 6c05aed4fd45 | tag+words=25 | gcn | gcn | 2 | 0 |
| 3c0130c6cb10 | tag+words=25 | gat | gat | 2 | 0 |
| 2abc6e3ec2d0 | tag+words=25 | mlp | mlp | 2 | 0 |
| 97e43dd2d6f8 | tag+words=25 | nhdp | nhdp | 2 | 1 |
| f8efa774a450 | tag+words=25 | appnp | appnp+gate | 8 | 1 |
| 5fa6f4470b57 | tag+words=25 | gcnii | gcnii+gate | 16 | 1 |
| 9e0e6a03d44a | tag+words=25 | appnp | appnp+cosine | 8 | 1 |
| ae7b011a0bf4 | tag+words=25 | gcnii | gcnii+cosine | 16 | 1 |
| 5b96de96209c | tag+words=25 | sgc | sgc+cosine | 4 | 1 |
| d901acb95890 | tag+words=25 | gcn | gcn+cosine | 2 | 1 |
| cd95e8c9ce04 | tag+words=25 | gcnii | gcnii | 8 | 1 |
| 071cf54f6ba8 | tag+words=25 | gcn | gcn | 2 | 1 |
| 608c33aa4dd9 | tag+words=25 | mlp | mlp | 2 | 1 |
| 0a44e3bec0b8 | tag+words=25 | nhdp | nhdp | 2 | 2 |
| b58c2b5b7dcd | tag+words=25 | appnp | appnp+gate | 8 | 2 |
| b3e3058ce7db | tag+words=25 | gcnii | gcnii+gate | 16 | 2 |
| 2d8a6785d084 | tag+words=25 | gcn | gcn+gate | 2 | 2 |
| 1170d30ee2a8 | tag+words=25 | appnp | appnp+cosine | 8 | 2 |
| 0b8ab3c8cd44 | tag+words=25 | gcnii | gcnii+cosine | 16 | 2 |
| 0424f72e9c94 | tag+words=25 | appnp | appnp | 8 | 2 |
| 3f9fff99a189 | tag+words=25 | gcnii | gcnii | 8 | 2 |
| c0f3239002f0 | tag+words=25 | sgc | sgc | 2 | 2 |
| c12751356821 | tag+words=25 | gcn | gcn | 2 | 2 |
| 5ca046a2b05d | tag+words=25 | mlp | mlp | 2 | 2 |
| f7d2559cff0a | tag+words=25 | nhdp | nhdp | 2 | 3 |
| a241a27bb3ba | tag+words=25 | gcnii | gcnii+gate | 16 | 3 |
| 5a7381b9b60f | tag+words=25 | gcn | gcn+gate | 2 | 3 |
| 8a3baa48eda4 | tag+words=25 | appnp | appnp+cosine | 8 | 3 |
| 696a7cd8b5a8 | tag+words=25 | gcnii | gcnii+cosine | 16 | 3 |
| 2843107866f5 | tag+words=25 | gcn | gcn+cosine | 2 | 3 |
| 969ba5717843 | tag+words=25 | appnp | appnp | 8 | 3 |
| 6915913b9087 | tag+words=25 | gcnii | gcnii | 8 | 3 |
| f6bbd65d6764 | tag+words=25 | gat | gat | 2 | 3 |
| a005dd6a7007 | tag+words=25 | mlp | mlp | 2 | 3 |
| 5919ee3e9666 | tag+words=25 | nhdp | nhdp-published | 2 | 4 |
| cd5cd6a25ba0 | tag+words=25 | nhdp | nhdp | 2 | 4 |
| 6daf144e2b6d | tag+words=25 | gcnii | gcnii+gate | 16 | 4 |
| 983339bfa27e | tag+words=25 | gcn | gcn+gate | 2 | 4 |
| 3ca18acf754a | tag+words=25 | gcnii | gcnii+cosine | 16 | 4 |
| bc3e4c6c40db | tag+words=25 | gcn | gcn+cosine | 2 | 4 |
| ed6a1028e7e0 | tag+words=25 | appnp | appnp | 8 | 4 |
| d645e34dc101 | tag+words=25 | gcnii | gcnii | 8 | 4 |
| 5a6a1a5ef978 | tag+words=25 | gcn | gcn | 2 | 4 |
| 3dba770d6691 | tag+words=25 | gat | gat | 2 | 4 |
| b0b3d1fe5052 | tag+words=25 | mlp | mlp | 2 | 4 |
| 81ae4ce6f1f8 | tag+words=25 | appnp | appnp+gate | 8 | 5 |
| aa251e859250 | tag+words=25 | gcnii | gcnii+gate | 16 | 5 |
| 9fb38e621873 | tag+words=25 | sgc | sgc+gate | 4 | 5 |
| e3cd0cb0d32c | tag+words=25 | gcn | gcn+gate | 2 | 5 |
| 0de03ba00fdb | tag+words=25 | gcnii | gcnii+cosine | 16 | 5 |
| cc3c9fa17e69 | tag+words=25 | gcn | gcn+cosine | 2 | 5 |
| 533c8116517d | tag+words=25 | gcnii | gcnii | 8 | 5 |
| eba77d1b3a93 | tag+words=25 | gcn | gcn | 2 | 5 |
| 9a64c495a99b | tag+words=25 | gat | gat | 2 | 5 |
| d3f4c24f6a1f | tag+words=25 | mlp | mlp | 2 | 5 |
| a8d2cd43b15f | tag+words=25 | nhdp | nhdp | 2 | 6 |
| 632390c8d530 | tag+words=25 | appnp | appnp+gate | 8 | 6 |
| a8335557420b | tag+words=25 | gcnii | gcnii+gate | 16 | 6 |
| 255a0db4b583 | tag+words=25 | appnp | appnp+cosine | 8 | 6 |
| 0db49d53327e | tag+words=25 | gcnii | gcnii+cosine | 16 | 6 |
| f91779ebadc5 | tag+words=25 | sgc | sgc+cosine | 4 | 6 |
| 1f2406457ea4 | tag+words=25 | gcn | gcn+cosine | 2 | 6 |
| 045bb66f9b66 | tag+words=25 | gcnii | gcnii | 8 | 6 |
| a2ebf6294cf7 | tag+words=25 | gcn | gcn | 2 | 6 |
| 6274395d65b4 | tag+words=25 | mlp | mlp | 2 | 6 |
| 00776ee03d7a | tag+words=25 | nhdp | nhdp | 2 | 7 |
| 4bc53b38ab3e | tag+words=25 | appnp | appnp+gate | 8 | 7 |
| edb08f3ba8b4 | tag+words=25 | gcnii | gcnii+gate | 16 | 7 |
| 063a0627908d | tag+words=25 | gcn | gcn+gate | 2 | 7 |
| 67e5f56652eb | tag+words=25 | appnp | appnp+cosine | 8 | 7 |
| 1decdbb50eb6 | tag+words=25 | gcnii | gcnii+cosine | 16 | 7 |
| e88fd9278f1a | tag+words=25 | appnp | appnp | 8 | 7 |
| a3901cd0b843 | tag+words=25 | gcnii | gcnii | 8 | 7 |
| c41d4ff0cb1f | tag+words=25 | sgc | sgc | 2 | 7 |
| 61f5408af2be | tag+words=25 | gcn | gcn | 2 | 7 |
| adc67030e375 | tag+words=25 | mlp | mlp | 2 | 7 |
| b0b4dde7da7b | tag+words=25 | nhdp | nhdp | 2 | 8 |
| 6e4f2f46838c | tag+words=25 | gcnii | gcnii+gate | 16 | 8 |
| caeae287ce5f | tag+words=25 | gcn | gcn+gate | 2 | 8 |
| 286d60993e24 | tag+words=25 | appnp | appnp+cosine | 8 | 8 |
| 0b8ff1a04a3b | tag+words=25 | gcnii | gcnii+cosine | 16 | 8 |
| edc638a7de97 | tag+words=25 | gcn | gcn+cosine | 2 | 8 |
| d2d49ea1dc10 | tag+words=25 | appnp | appnp | 8 | 8 |
| e474b2e44ef3 | tag+words=25 | gcnii | gcnii | 8 | 8 |
| d1e08390be5f | tag+words=25 | gat | gat | 2 | 8 |
| d1a238477193 | tag+words=25 | mlp | mlp | 2 | 8 |
| 20d77bb331e6 | tag+words=25 | nhdp | nhdp-published | 2 | 9 |
| 0ce79ae49bba | tag+words=25 | nhdp | nhdp | 2 | 9 |
| f1cbab8c7570 | tag+words=25 | gcnii | gcnii+gate | 16 | 9 |
| f1a9ce7b9f3e | tag+words=25 | gcn | gcn+gate | 2 | 9 |
| ecc125033fce | tag+words=25 | gcnii | gcnii+cosine | 16 | 9 |
| 2a3ecdc1e609 | tag+words=25 | gcn | gcn+cosine | 2 | 9 |
| 44a0c17b8b2c | tag+words=25 | appnp | appnp | 8 | 9 |
| 8813b91cbb7f | tag+words=25 | gcnii | gcnii | 8 | 9 |
| 777e4b6867bf | tag+words=25 | gcn | gcn | 2 | 9 |
| 78595704e5bd | tag+words=25 | gat | gat | 2 | 9 |
| 6de6c1d98d5e | tag+words=25 | mlp | mlp | 2 | 9 |
| bd42d810f309 | tag+words=100 | appnp | appnp+gate | 8 | 0 |
| 134bef6db203 | tag+words=100 | gcnii | gcnii+gate | 16 | 0 |
| 8a530f17748b | tag+words=100 | sgc | sgc+gate | 4 | 0 |
| 8eb3d17dc1f5 | tag+words=100 | gcn | gcn+gate | 2 | 0 |
| 6f9d3d925cc9 | tag+words=100 | gcnii | gcnii+cosine | 16 | 0 |
| c51e85173bbc | tag+words=100 | gcn | gcn+cosine | 2 | 0 |
| 34e2d93cbb58 | tag+words=100 | gcnii | gcnii | 8 | 0 |
| 1d7b38457925 | tag+words=100 | gcn | gcn | 2 | 0 |
| b3ee14cbdfc6 | tag+words=100 | gat | gat | 2 | 0 |
| bade6f07f504 | tag+words=100 | mlp | mlp | 2 | 0 |
| cb217e5fa619 | tag+words=100 | nhdp | nhdp | 2 | 1 |
| 767336c41b4b | tag+words=100 | appnp | appnp+gate | 8 | 1 |
| 6c97c16547ce | tag+words=100 | gcnii | gcnii+gate | 16 | 1 |
| 9168f33d18d4 | tag+words=100 | appnp | appnp+cosine | 8 | 1 |
| 62fac2196a20 | tag+words=100 | gcnii | gcnii+cosine | 16 | 1 |
| 9ac69fb9fa11 | tag+words=100 | sgc | sgc+cosine | 4 | 1 |
| 4ef8f8f33ae7 | tag+words=100 | gcn | gcn+cosine | 2 | 1 |
| e3940f8a568f | tag+words=100 | gcnii | gcnii | 8 | 1 |
| 8b9c721d143d | tag+words=100 | gcn | gcn | 2 | 1 |
| 29ae041e7d91 | tag+words=100 | mlp | mlp | 2 | 1 |
| 14b805a8da53 | tag+words=100 | nhdp | nhdp | 2 | 2 |
| bc6303d328a6 | tag+words=100 | appnp | appnp+gate | 8 | 2 |
| 914c62d3d840 | tag+words=100 | gcnii | gcnii+gate | 16 | 2 |
| 6a69cd9d82bc | tag+words=100 | gcn | gcn+gate | 2 | 2 |
| 4c406c910f86 | tag+words=100 | appnp | appnp+cosine | 8 | 2 |
| 70cf271e7a91 | tag+words=100 | gcnii | gcnii+cosine | 16 | 2 |
| 3c7c621e936f | tag+words=100 | appnp | appnp | 8 | 2 |
| c31e03de8c26 | tag+words=100 | gcnii | gcnii | 8 | 2 |
| 5f70b88da0e8 | tag+words=100 | sgc | sgc | 2 | 2 |
| 963e1ea0d4dc | tag+words=100 | gcn | gcn | 2 | 2 |
| 0b5e5fa0a856 | tag+words=100 | mlp | mlp | 2 | 2 |
| 21a051773b63 | tag+words=100 | nhdp | nhdp | 2 | 3 |
| cfbd9d0abd7f | tag+words=100 | gcnii | gcnii+gate | 16 | 3 |
| 58aa19c00735 | tag+words=100 | gcn | gcn+gate | 2 | 3 |
| ecfa74f3886c | tag+words=100 | appnp | appnp+cosine | 8 | 3 |
| 3b1afe2552b6 | tag+words=100 | gcnii | gcnii+cosine | 16 | 3 |
| 9253544adcd6 | tag+words=100 | gcn | gcn+cosine | 2 | 3 |
| 068a307ab1c0 | tag+words=100 | appnp | appnp | 8 | 3 |
| e73efb11baf2 | tag+words=100 | gcnii | gcnii | 8 | 3 |
| 6976eddceaf0 | tag+words=100 | gat | gat | 2 | 3 |
| cddc8b99b760 | tag+words=100 | mlp | mlp | 2 | 3 |
| aaaae1f300b1 | tag+words=100 | nhdp | nhdp-published | 2 | 4 |
| 93b070ae3834 | tag+words=100 | nhdp | nhdp | 2 | 4 |
| 31af254cf92d | tag+words=100 | gcnii | gcnii+gate | 16 | 4 |
| 24697b95e4fb | tag+words=100 | gcn | gcn+gate | 2 | 4 |
| 73172489160d | tag+words=100 | gcnii | gcnii+cosine | 16 | 4 |
| 5e8b2db44847 | tag+words=100 | gcn | gcn+cosine | 2 | 4 |
| c728c746fdfa | tag+words=100 | appnp | appnp | 8 | 4 |
| 240a3c48e34b | tag+words=100 | gcnii | gcnii | 8 | 4 |
| 3e8153e9afb1 | tag+words=100 | gcn | gcn | 2 | 4 |
| 12da91fc63dc | tag+words=100 | gat | gat | 2 | 4 |
| 0caedc4da403 | tag+words=100 | mlp | mlp | 2 | 4 |
| b5bc7b981401 | tag+words=100 | appnp | appnp+gate | 8 | 5 |
| 265c38dfe190 | tag+words=100 | gcnii | gcnii+gate | 16 | 5 |
| 3ecacb3c67be | tag+words=100 | sgc | sgc+gate | 4 | 5 |
| 2220214cfe45 | tag+words=100 | gcn | gcn+gate | 2 | 5 |
| 529187cc6ad4 | tag+words=100 | gcnii | gcnii+cosine | 16 | 5 |
| 6b9b633e4297 | tag+words=100 | gcn | gcn+cosine | 2 | 5 |
| 9b42fb0fb318 | tag+words=100 | gcnii | gcnii | 8 | 5 |
| 8b7b8198bc86 | tag+words=100 | gcn | gcn | 2 | 5 |
| 7d1852b14a4d | tag+words=100 | gat | gat | 2 | 5 |
| 6e29aaec45d0 | tag+words=100 | mlp | mlp | 2 | 5 |
| 42269c696757 | tag+words=100 | nhdp | nhdp | 2 | 6 |
| d7e4339d1d14 | tag+words=100 | appnp | appnp+gate | 8 | 6 |
| 3f02402d16b0 | tag+words=100 | gcnii | gcnii+gate | 16 | 6 |
| c4262e11f10e | tag+words=100 | appnp | appnp+cosine | 8 | 6 |
| b564cb6c2a11 | tag+words=100 | gcnii | gcnii+cosine | 16 | 6 |
| a0976a904b9d | tag+words=100 | sgc | sgc+cosine | 4 | 6 |
| d6db1f5e9c54 | tag+words=100 | gcn | gcn+cosine | 2 | 6 |
| d4f4fa8638ae | tag+words=100 | gcnii | gcnii | 8 | 6 |
| 25af64aa3553 | tag+words=100 | gcn | gcn | 2 | 6 |
| 1eab8223143c | tag+words=100 | mlp | mlp | 2 | 6 |
| 94a7473e94c7 | tag+words=100 | nhdp | nhdp | 2 | 7 |
| c7b13a2b7651 | tag+words=100 | appnp | appnp+gate | 8 | 7 |
| 17cf83160de9 | tag+words=100 | gcnii | gcnii+gate | 16 | 7 |
| 222921a97861 | tag+words=100 | gcn | gcn+gate | 2 | 7 |
| 1f87d22d5fb0 | tag+words=100 | appnp | appnp+cosine | 8 | 7 |
| 68b2146c55a1 | tag+words=100 | gcnii | gcnii+cosine | 16 | 7 |
| 57517aa5c986 | tag+words=100 | appnp | appnp | 8 | 7 |
| 016918b5025c | tag+words=100 | gcnii | gcnii | 8 | 7 |
| ec41725c4fe3 | tag+words=100 | sgc | sgc | 2 | 7 |
| 2527fa34b703 | tag+words=100 | gcn | gcn | 2 | 7 |
| c14b41bb63ba | tag+words=100 | mlp | mlp | 2 | 7 |
| 2fe07f2a35a5 | tag+words=100 | nhdp | nhdp | 2 | 8 |
| cd201ed98041 | tag+words=100 | gcnii | gcnii+gate | 16 | 8 |
| ce7a828ed754 | tag+words=100 | gcn | gcn+gate | 2 | 8 |
| 121bf1beaf64 | tag+words=100 | appnp | appnp+cosine | 8 | 8 |
| aee50cb65d43 | tag+words=100 | gcnii | gcnii+cosine | 16 | 8 |
| 509c58d0b443 | tag+words=100 | gcn | gcn+cosine | 2 | 8 |
| ca3fc4a7fa30 | tag+words=100 | appnp | appnp | 8 | 8 |
| 27ae34138af2 | tag+words=100 | gcnii | gcnii | 8 | 8 |
| 826904ecc5a1 | tag+words=100 | gat | gat | 2 | 8 |
| 04008484891e | tag+words=100 | mlp | mlp | 2 | 8 |
| 9890d95d6a04 | tag+words=100 | nhdp | nhdp-published | 2 | 9 |
| e9a1516f67a0 | tag+words=100 | nhdp | nhdp | 2 | 9 |
| 62bd7e98dc76 | tag+words=100 | gcnii | gcnii+gate | 16 | 9 |
| 32fb6c087422 | tag+words=100 | gcn | gcn+gate | 2 | 9 |
| fba475bc53fd | tag+words=100 | gcnii | gcnii+cosine | 16 | 9 |
| c95f60783e83 | tag+words=100 | gcn | gcn+cosine | 2 | 9 |
| 61ea4c0cbc80 | tag+words=100 | appnp | appnp | 8 | 9 |
| a5176bf75d87 | tag+words=100 | gcnii | gcnii | 8 | 9 |
| 808945150d7f | tag+words=100 | gcn | gcn | 2 | 9 |
| c6fc3ebdff77 | tag+words=100 | gat | gat | 2 | 9 |
| 514576428c44 | tag+words=100 | mlp | mlp | 2 | 9 |
| 8e2bb63bb9b6 | tag+words=200 | appnp | appnp+gate | 8 | 0 |
| 9445afa48f17 | tag+words=200 | gcnii | gcnii+gate | 16 | 0 |
| 05b350d87da0 | tag+words=200 | sgc | sgc+gate | 4 | 0 |
| c947ec23110a | tag+words=200 | gcn | gcn+gate | 2 | 0 |
| e8ae4cd2c97d | tag+words=200 | gcnii | gcnii+cosine | 16 | 0 |
| 0ba4edf0d21e | tag+words=200 | gcn | gcn+cosine | 2 | 0 |
| 4a85241d9e56 | tag+words=200 | gcnii | gcnii | 8 | 0 |
| 27a8a983475b | tag+words=200 | gcn | gcn | 2 | 0 |
| a1e90d23e76b | tag+words=200 | gat | gat | 2 | 0 |
| 88a0fe3599e4 | tag+words=200 | mlp | mlp | 2 | 0 |
| 4914f7cd88a6 | tag+words=200 | nhdp | nhdp | 2 | 1 |
| 4d64c528f67f | tag+words=200 | appnp | appnp+gate | 8 | 1 |
| 3ce3f674e875 | tag+words=200 | gcnii | gcnii+gate | 16 | 1 |
| c18bd331544f | tag+words=200 | appnp | appnp+cosine | 8 | 1 |
| 3941d8665566 | tag+words=200 | gcnii | gcnii+cosine | 16 | 1 |
| 5060ca5c6d4a | tag+words=200 | sgc | sgc+cosine | 4 | 1 |
| be6ba6b629ac | tag+words=200 | gcn | gcn+cosine | 2 | 1 |
| c07c17858027 | tag+words=200 | gcnii | gcnii | 8 | 1 |
| c76bfa21dac0 | tag+words=200 | gcn | gcn | 2 | 1 |
| 0c1056d4b32a | tag+words=200 | mlp | mlp | 2 | 1 |
| 20514bb54809 | tag+words=200 | nhdp | nhdp | 2 | 2 |
| 6b46c376369c | tag+words=200 | appnp | appnp+gate | 8 | 2 |
| 383a3f219ceb | tag+words=200 | gcnii | gcnii+gate | 16 | 2 |
| e54f3ad5024e | tag+words=200 | gcn | gcn+gate | 2 | 2 |
| d788ee2e7963 | tag+words=200 | appnp | appnp+cosine | 8 | 2 |
| 18ec9fab3dea | tag+words=200 | gcnii | gcnii+cosine | 16 | 2 |
| d2e4877de1a7 | tag+words=200 | appnp | appnp | 8 | 2 |
| 5d08755a28fa | tag+words=200 | gcnii | gcnii | 8 | 2 |
| e65b4b2fd9e0 | tag+words=200 | sgc | sgc | 2 | 2 |
| f46d45135506 | tag+words=200 | gcn | gcn | 2 | 2 |
| 6d9d4abf2b10 | tag+words=200 | mlp | mlp | 2 | 2 |
| 18561272075f | tag+words=200 | nhdp | nhdp | 2 | 3 |
| 38b7eac92b7b | tag+words=200 | gcnii | gcnii+gate | 16 | 3 |
| 85097254467e | tag+words=200 | gcn | gcn+gate | 2 | 3 |
| 5194c25bc6b9 | tag+words=200 | appnp | appnp+cosine | 8 | 3 |
| a0b5ce734e34 | tag+words=200 | gcnii | gcnii+cosine | 16 | 3 |
| b790d0f8995a | tag+words=200 | gcn | gcn+cosine | 2 | 3 |
| 65106163f9b9 | tag+words=200 | appnp | appnp | 8 | 3 |
| 2411a23d5c4a | tag+words=200 | gcnii | gcnii | 8 | 3 |
| 3e9063c5fafa | tag+words=200 | gat | gat | 2 | 3 |
| 71f6b0dbcfda | tag+words=200 | mlp | mlp | 2 | 3 |
| 5887e96e51b4 | tag+words=200 | nhdp | nhdp-published | 2 | 4 |
| ad54ce28bd11 | tag+words=200 | nhdp | nhdp | 2 | 4 |
| 388c6859da34 | tag+words=200 | gcnii | gcnii+gate | 16 | 4 |
| 58af0e4f1c55 | tag+words=200 | gcn | gcn+gate | 2 | 4 |
| 3f9aff316ad9 | tag+words=200 | gcnii | gcnii+cosine | 16 | 4 |
| 8333283083db | tag+words=200 | gcn | gcn+cosine | 2 | 4 |
| 35843adfa8be | tag+words=200 | appnp | appnp | 8 | 4 |
| 28031c1b625e | tag+words=200 | gcnii | gcnii | 8 | 4 |
| 300da99148af | tag+words=200 | gcn | gcn | 2 | 4 |
| a4748a3eb61a | tag+words=200 | gat | gat | 2 | 4 |
| 6eed988b897f | tag+words=200 | mlp | mlp | 2 | 4 |
| 3ad66f336ec4 | tag+words=200 | appnp | appnp+gate | 8 | 5 |
| bfbb80eab94e | tag+words=200 | gcnii | gcnii+gate | 16 | 5 |
| 350b2737fd05 | tag+words=200 | sgc | sgc+gate | 4 | 5 |
| b2a213dc3ce1 | tag+words=200 | gcn | gcn+gate | 2 | 5 |
| 82391c7cc570 | tag+words=200 | gcnii | gcnii+cosine | 16 | 5 |
| 3f30e4de7cbf | tag+words=200 | gcn | gcn+cosine | 2 | 5 |
| 01c649214e35 | tag+words=200 | gcnii | gcnii | 8 | 5 |
| 17f7622e406e | tag+words=200 | gcn | gcn | 2 | 5 |
| dc1c56310b0c | tag+words=200 | gat | gat | 2 | 5 |
| 4e142be2e7d0 | tag+words=200 | mlp | mlp | 2 | 5 |
| bcf527fdad2a | tag+words=200 | nhdp | nhdp | 2 | 6 |
| d2ef232f9d20 | tag+words=200 | appnp | appnp+gate | 8 | 6 |
| bf7d91e8908a | tag+words=200 | gcnii | gcnii+gate | 16 | 6 |
| 849c04c35fea | tag+words=200 | appnp | appnp+cosine | 8 | 6 |
| 9d15dfc68e15 | tag+words=200 | gcnii | gcnii+cosine | 16 | 6 |
| a8fea9182a5d | tag+words=200 | sgc | sgc+cosine | 4 | 6 |
| b61aca0d03d1 | tag+words=200 | gcn | gcn+cosine | 2 | 6 |
| ec7d61202d69 | tag+words=200 | gcnii | gcnii | 8 | 6 |
| 39dffaa7e1e7 | tag+words=200 | gcn | gcn | 2 | 6 |
| f7e5aba5a58b | tag+words=200 | mlp | mlp | 2 | 6 |
| 4889f776ac26 | tag+words=200 | nhdp | nhdp | 2 | 7 |
| bbd8f5ed5ce9 | tag+words=200 | appnp | appnp+gate | 8 | 7 |
| 977faa6eab02 | tag+words=200 | gcnii | gcnii+gate | 16 | 7 |
| 2a37cd244f51 | tag+words=200 | gcn | gcn+gate | 2 | 7 |
| 7eafd1494fa9 | tag+words=200 | appnp | appnp+cosine | 8 | 7 |
| 94f18bb305fa | tag+words=200 | gcnii | gcnii+cosine | 16 | 7 |
| 19f5264e3d00 | tag+words=200 | appnp | appnp | 8 | 7 |
| 4941c5f0eb47 | tag+words=200 | gcnii | gcnii | 8 | 7 |
| 1b748756fe28 | tag+words=200 | sgc | sgc | 2 | 7 |
| 7389cda0c183 | tag+words=200 | gcn | gcn | 2 | 7 |
| 902e4cc5eef5 | tag+words=200 | mlp | mlp | 2 | 7 |
| a3a1aafc0c10 | tag+words=200 | nhdp | nhdp | 2 | 8 |
| edcd034e3111 | tag+words=200 | gcnii | gcnii+gate | 16 | 8 |
| af09c771ff42 | tag+words=200 | gcn | gcn+gate | 2 | 8 |
| d2c1a1310d6b | tag+words=200 | appnp | appnp+cosine | 8 | 8 |
| 60ae0d537418 | tag+words=200 | gcnii | gcnii+cosine | 16 | 8 |
| bd12ec57ec95 | tag+words=200 | gcn | gcn+cosine | 2 | 8 |
| b575a63c6ad3 | tag+words=200 | appnp | appnp | 8 | 8 |
| ff701f07c8ec | tag+words=200 | gcnii | gcnii | 8 | 8 |
| 804122f83870 | tag+words=200 | gat | gat | 2 | 8 |
| b133a0e1d908 | tag+words=200 | mlp | mlp | 2 | 8 |
| e84bfae83385 | tag+words=200 | nhdp | nhdp-published | 2 | 9 |
| 85e6f64b099d | tag+words=200 | nhdp | nhdp | 2 | 9 |
| dcd7c62926b7 | tag+words=200 | gcnii | gcnii+gate | 16 | 9 |
| 0d85a1ba47a3 | tag+words=200 | gcn | gcn+gate | 2 | 9 |
| 996c0e603b69 | tag+words=200 | gcnii | gcnii+cosine | 16 | 9 |
| a68dfc05c42a | tag+words=200 | gcn | gcn+cosine | 2 | 9 |
| 36e6e6da86dc | tag+words=200 | appnp | appnp | 8 | 9 |
| e5080ee68e07 | tag+words=200 | gcnii | gcnii | 8 | 9 |
| e863c6ef2bf4 | tag+words=200 | gcn | gcn | 2 | 9 |
| 0ca9eba98ac5 | tag+words=200 | gat | gat | 2 | 9 |
| 31fd2d200f23 | tag+words=200 | mlp | mlp | 2 | 9 |
