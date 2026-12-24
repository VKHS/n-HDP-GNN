# tag_communities

Sweep `configs/tag_communities.toml`: 640 runs expected, 512 completed, 0 failed, 128 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 08528dcac7cd2615ffc73e2087b84b7cc06d1adc

## test (accuracy in %)

**test**

| tag | tag+community_size=10 | tag+community_size=30 | tag+community_size=300 | tag+community_size=1000 |
|---|---|---|---|---|
| appnp | 85.21 ± 0.83 (n=8) | 87.91 ± 0.62 (n=8) | 76.41 ± 1.86 (n=8) | 59.32 ± 1.33 (n=8) |
| appnp+cosine | 86.51 ± 0.81 (n=8) | 88.50 ± 0.69 (n=8) | 75.83 ± 2.20 (n=8) | 58.60 ± 0.92 (n=8) |
| appnp+gate | 88.61 ± 0.36 (n=8) | 90.08 ± 0.34 (n=8) | 76.53 ± 1.94 (n=8) | 59.87 ± 1.58 (n=8) |
| gat | 82.38 ± 0.96 (n=8) | 84.43 ± 0.89 (n=8) | 67.28 ± 2.68 (n=8) | 44.46 ± 1.55 (n=8) |
| gcn | 84.08 ± 0.51 (n=10) | 85.83 ± 0.45 (n=10) | 69.70 ± 2.13 (n=10) | 47.06 ± 1.74 (n=10) |
| gcn+cosine | 86.20 ± 0.58 (n=10) | 87.08 ± 0.30 (n=10) | 73.13 ± 1.83 (n=10) | 53.90 ± 1.72 (n=10) |
| gcn+gate | 88.53 ± 0.40 (n=10) | 88.71 ± 0.40 (n=10) | 74.56 ± 1.86 (n=10) | 55.06 ± 1.52 (n=10) |
| gcnii | 83.06 ± 2.65 (n=4) | 85.63 ± 0.53 (n=4) | 73.01 ± 1.18 (n=4) | 56.55 ± 3.56 (n=4) |
| gcnii+cosine | 82.24 ± 2.56 (n=4) | 84.17 ± 1.58 (n=4) | 73.01 ± 4.95 (n=4) | 59.92 ± 1.40 (n=4) |
| gcnii+gate | 84.06 ± 1.47 (n=4) | 86.55 ± 0.92 (n=4) | 73.90 ± 3.60 (n=4) | 60.06 ± 3.96 (n=4) |
| mlp | 55.31 ± 2.57 (n=4) | 55.13 ± 2.73 (n=4) | 55.55 ± 0.39 (n=4) | 56.75 ± 2.30 (n=4) |
| nhdp | 84.11 ± 0.96 (n=10) | 83.76 ± 1.18 (n=10) | 67.83 ± 1.98 (n=10) | 48.32 ± 1.91 (n=10) |
| nhdp-published | 79.91 ± 1.11 (n=10) | 79.68 ± 0.75 (n=10) | 67.30 ± 1.73 (n=10) | 51.20 ± 1.17 (n=10) |
| sgc | 76.64 ± 0.90 (n=10) | 80.41 ± 0.71 (n=10) | 61.69 ± 2.66 (n=10) | 37.30 ± 1.85 (n=10) |
| sgc+cosine | 80.45 ± 0.74 (n=10) | 83.26 ± 0.58 (n=10) | 66.76 ± 2.25 (n=10) | 43.06 ± 1.94 (n=10) |
| sgc+gate | 83.97 ± 0.64 (n=10) | 85.64 ± 0.38 (n=10) | 68.77 ± 2.21 (n=10) | 44.75 ± 1.80 (n=10) |

## test_macro_f1 (macro-F1 in %)

**test_macro_f1**

| tag | tag+community_size=10 | tag+community_size=30 | tag+community_size=300 | tag+community_size=1000 |
|---|---|---|---|---|
| appnp | 84.89 ± 0.84 (n=8) | 87.57 ± 0.69 (n=8) | 74.80 ± 1.88 (n=8) | 57.57 ± 1.37 (n=8) |
| appnp+cosine | 86.19 ± 0.75 (n=8) | 88.14 ± 0.76 (n=8) | 74.15 ± 2.23 (n=8) | 56.95 ± 1.21 (n=8) |
| appnp+gate | 88.41 ± 0.42 (n=8) | 89.77 ± 0.41 (n=8) | 75.06 ± 2.02 (n=8) | 58.03 ± 1.69 (n=8) |
| gat | 82.09 ± 0.87 (n=8) | 84.20 ± 0.96 (n=8) | 65.17 ± 2.81 (n=8) | 41.30 ± 1.70 (n=8) |
| gcn | 83.85 ± 0.51 (n=10) | 85.51 ± 0.50 (n=10) | 67.63 ± 2.23 (n=10) | 44.77 ± 1.68 (n=10) |
| gcn+cosine | 85.89 ± 0.59 (n=10) | 86.72 ± 0.33 (n=10) | 71.35 ± 1.93 (n=10) | 52.18 ± 1.59 (n=10) |
| gcn+gate | 88.19 ± 0.43 (n=10) | 88.32 ± 0.37 (n=10) | 72.68 ± 1.92 (n=10) | 53.07 ± 1.52 (n=10) |
| gcnii | 82.74 ± 3.27 (n=4) | 85.20 ± 0.62 (n=4) | 71.24 ± 1.89 (n=4) | 54.22 ± 4.60 (n=4) |
| gcnii+cosine | 81.84 ± 2.11 (n=4) | 83.79 ± 1.64 (n=4) | 71.63 ± 5.10 (n=4) | 58.53 ± 1.85 (n=4) |
| gcnii+gate | 83.59 ± 2.14 (n=4) | 86.12 ± 0.88 (n=4) | 72.57 ± 3.68 (n=4) | 58.48 ± 3.91 (n=4) |
| mlp | 54.34 ± 2.82 (n=4) | 54.05 ± 2.64 (n=4) | 54.74 ± 0.73 (n=4) | 55.75 ± 2.35 (n=4) |
| nhdp | 83.67 ± 0.92 (n=10) | 83.36 ± 1.08 (n=10) | 66.13 ± 2.14 (n=10) | 46.52 ± 1.81 (n=10) |
| nhdp-published | 79.36 ± 1.18 (n=10) | 79.17 ± 0.79 (n=10) | 65.73 ± 1.76 (n=10) | 49.06 ± 1.24 (n=10) |
| sgc | 76.03 ± 0.97 (n=10) | 79.88 ± 0.71 (n=10) | 59.42 ± 2.69 (n=10) | 35.64 ± 1.79 (n=10) |
| sgc+cosine | 79.92 ± 0.76 (n=10) | 82.73 ± 0.55 (n=10) | 64.60 ± 2.29 (n=10) | 40.99 ± 1.77 (n=10) |
| sgc+gate | 83.35 ± 0.67 (n=10) | 85.16 ± 0.42 (n=10) | 66.62 ± 2.18 (n=10) | 42.52 ± 1.76 (n=10) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 86d323159699 | tag+community_size=10 | gcnii | gcnii+cosine | 16 | 0 |
| 234113c6e01a | tag+community_size=10 | gcnii | gcnii | 8 | 0 |
| a0ee15c994d2 | tag+community_size=10 | appnp | appnp+gate | 8 | 1 |
| f85b610c92f7 | tag+community_size=10 | gcnii | gcnii+gate | 16 | 1 |
| d700a7f42767 | tag+community_size=10 | gcnii | gcnii | 8 | 1 |
| 62c8b271764e | tag+community_size=10 | mlp | mlp | 2 | 1 |
| cc53f1490db3 | tag+community_size=10 | appnp | appnp+cosine | 8 | 2 |
| aac8cd212307 | tag+community_size=10 | gcnii | gcnii+cosine | 16 | 2 |
| 592c76676d4c | tag+community_size=10 | mlp | mlp | 2 | 2 |
| 4756060d771c | tag+community_size=10 | gcnii | gcnii+gate | 16 | 3 |
| d09e0988179e | tag+community_size=10 | appnp | appnp | 8 | 3 |
| 759e95a90e04 | tag+community_size=10 | gcnii | gcnii | 8 | 3 |
| 5a93a25c281a | tag+community_size=10 | gcnii | gcnii+gate | 16 | 4 |
| 93391806bbd7 | tag+community_size=10 | gcnii | gcnii+cosine | 16 | 4 |
| e1e7cd5233e3 | tag+community_size=10 | gat | gat | 2 | 4 |
| 55cccfc682c0 | tag+community_size=10 | mlp | mlp | 2 | 4 |
| 5c5bd8096c97 | tag+community_size=10 | gcnii | gcnii+cosine | 16 | 5 |
| 0438f4ca7c28 | tag+community_size=10 | gcnii | gcnii | 8 | 5 |
| 0eda395f63bf | tag+community_size=10 | appnp | appnp+gate | 8 | 6 |
| 111682418e73 | tag+community_size=10 | gcnii | gcnii+gate | 16 | 6 |
| 7d35a3921b42 | tag+community_size=10 | gcnii | gcnii | 8 | 6 |
| b720b9087761 | tag+community_size=10 | mlp | mlp | 2 | 6 |
| da64e798f018 | tag+community_size=10 | appnp | appnp+cosine | 8 | 7 |
| ec62e81e20cc | tag+community_size=10 | gcnii | gcnii+cosine | 16 | 7 |
| d9812a1a8e1c | tag+community_size=10 | mlp | mlp | 2 | 7 |
| 488a4f868f70 | tag+community_size=10 | gcnii | gcnii+gate | 16 | 8 |
| 5b7ac016259c | tag+community_size=10 | appnp | appnp | 8 | 8 |
| 2675e90d6163 | tag+community_size=10 | gcnii | gcnii | 8 | 8 |
| 4313186be8f4 | tag+community_size=10 | gcnii | gcnii+gate | 16 | 9 |
| b6d87d0f558b | tag+community_size=10 | gcnii | gcnii+cosine | 16 | 9 |
| e8c3819d0f20 | tag+community_size=10 | gat | gat | 2 | 9 |
| 0afb65e58fcf | tag+community_size=10 | mlp | mlp | 2 | 9 |
| bb16da91570f | tag+community_size=30 | gcnii | gcnii+cosine | 16 | 0 |
| 280963b53a67 | tag+community_size=30 | gcnii | gcnii | 8 | 0 |
| ecf9a1ae5eb4 | tag+community_size=30 | appnp | appnp+gate | 8 | 1 |
| 0be2ce75c0ff | tag+community_size=30 | gcnii | gcnii+gate | 16 | 1 |
| f2f5e99c3d2c | tag+community_size=30 | gcnii | gcnii | 8 | 1 |
| 38c493625c18 | tag+community_size=30 | mlp | mlp | 2 | 1 |
| b7a05d522717 | tag+community_size=30 | appnp | appnp+cosine | 8 | 2 |
| 5ee2cc76d226 | tag+community_size=30 | gcnii | gcnii+cosine | 16 | 2 |
| d4572f7ea285 | tag+community_size=30 | mlp | mlp | 2 | 2 |
| 564560a186c0 | tag+community_size=30 | gcnii | gcnii+gate | 16 | 3 |
| 669d849be0ae | tag+community_size=30 | appnp | appnp | 8 | 3 |
| 8aeeb189f934 | tag+community_size=30 | gcnii | gcnii | 8 | 3 |
| 27a5ed75dfb0 | tag+community_size=30 | gcnii | gcnii+gate | 16 | 4 |
| 254efcc953c4 | tag+community_size=30 | gcnii | gcnii+cosine | 16 | 4 |
| ea6512c72784 | tag+community_size=30 | gat | gat | 2 | 4 |
| 3ca3ecdaf160 | tag+community_size=30 | mlp | mlp | 2 | 4 |
| c7ee2d77fb80 | tag+community_size=30 | gcnii | gcnii+cosine | 16 | 5 |
| 70b8ba00e2aa | tag+community_size=30 | gcnii | gcnii | 8 | 5 |
| 51ade44cf1c4 | tag+community_size=30 | appnp | appnp+gate | 8 | 6 |
| 771bf81dbb6f | tag+community_size=30 | gcnii | gcnii+gate | 16 | 6 |
| 162378e61322 | tag+community_size=30 | gcnii | gcnii | 8 | 6 |
| 3dd1068a7112 | tag+community_size=30 | mlp | mlp | 2 | 6 |
| 7d8a91205bb8 | tag+community_size=30 | appnp | appnp+cosine | 8 | 7 |
| 4409021d01ff | tag+community_size=30 | gcnii | gcnii+cosine | 16 | 7 |
| 615929bb33fe | tag+community_size=30 | mlp | mlp | 2 | 7 |
| 1de829ac4104 | tag+community_size=30 | gcnii | gcnii+gate | 16 | 8 |
| dbeb33088f99 | tag+community_size=30 | appnp | appnp | 8 | 8 |
| 499d68de3eb7 | tag+community_size=30 | gcnii | gcnii | 8 | 8 |
| 5a36f7683134 | tag+community_size=30 | gcnii | gcnii+gate | 16 | 9 |
| 5d25eb68d243 | tag+community_size=30 | gcnii | gcnii+cosine | 16 | 9 |
| dc0c8b0e346f | tag+community_size=30 | gat | gat | 2 | 9 |
| 0aa5fd0cf6de | tag+community_size=30 | mlp | mlp | 2 | 9 |
| 0a07bde82010 | tag+community_size=300 | gcnii | gcnii+cosine | 16 | 0 |
| 5e2a4eedf349 | tag+community_size=300 | gcnii | gcnii | 8 | 0 |
| d696bf38abba | tag+community_size=300 | appnp | appnp+gate | 8 | 1 |
| 1536c8f47106 | tag+community_size=300 | gcnii | gcnii+gate | 16 | 1 |
| 06a31fb7ecc4 | tag+community_size=300 | gcnii | gcnii | 8 | 1 |
| 2141e9292ddf | tag+community_size=300 | mlp | mlp | 2 | 1 |
| d226eb654ad6 | tag+community_size=300 | appnp | appnp+cosine | 8 | 2 |
| 5fcb5b7abaf4 | tag+community_size=300 | gcnii | gcnii+cosine | 16 | 2 |
| 3e58905fc4e2 | tag+community_size=300 | mlp | mlp | 2 | 2 |
| a633039d4d37 | tag+community_size=300 | gcnii | gcnii+gate | 16 | 3 |
| 9f97534bb882 | tag+community_size=300 | appnp | appnp | 8 | 3 |
| 2fce64aa5935 | tag+community_size=300 | gcnii | gcnii | 8 | 3 |
| 5fa6d393245f | tag+community_size=300 | gcnii | gcnii+gate | 16 | 4 |
| 177eae7bf3fa | tag+community_size=300 | gcnii | gcnii+cosine | 16 | 4 |
| 8d7e06768fc9 | tag+community_size=300 | gat | gat | 2 | 4 |
| 5b410178785a | tag+community_size=300 | mlp | mlp | 2 | 4 |
| 7288dddd4a4b | tag+community_size=300 | gcnii | gcnii+cosine | 16 | 5 |
| 0e6481217a63 | tag+community_size=300 | gcnii | gcnii | 8 | 5 |
| 8fe3282ad2bd | tag+community_size=300 | appnp | appnp+gate | 8 | 6 |
| f3b4945c3469 | tag+community_size=300 | gcnii | gcnii+gate | 16 | 6 |
| c2ec5603bc86 | tag+community_size=300 | gcnii | gcnii | 8 | 6 |
| f62ff5233282 | tag+community_size=300 | mlp | mlp | 2 | 6 |
| af5ca35a5f92 | tag+community_size=300 | appnp | appnp+cosine | 8 | 7 |
| 16c73de36437 | tag+community_size=300 | gcnii | gcnii+cosine | 16 | 7 |
| fcb79653aa6d | tag+community_size=300 | mlp | mlp | 2 | 7 |
| 3abc6a2d6086 | tag+community_size=300 | gcnii | gcnii+gate | 16 | 8 |
| 32601513d18e | tag+community_size=300 | appnp | appnp | 8 | 8 |
| 21650ed4da18 | tag+community_size=300 | gcnii | gcnii | 8 | 8 |
| d5225b4f2e3d | tag+community_size=300 | gcnii | gcnii+gate | 16 | 9 |
| 9d8394250553 | tag+community_size=300 | gcnii | gcnii+cosine | 16 | 9 |
| cea46bb98a7e | tag+community_size=300 | gat | gat | 2 | 9 |
| 3f57b51b3743 | tag+community_size=300 | mlp | mlp | 2 | 9 |
| ecd8ddc9ac8c | tag+community_size=1000 | gcnii | gcnii+cosine | 16 | 0 |
| 17944fa1a733 | tag+community_size=1000 | gcnii | gcnii | 8 | 0 |
| e0077c650426 | tag+community_size=1000 | appnp | appnp+gate | 8 | 1 |
| f435ba3e6875 | tag+community_size=1000 | gcnii | gcnii+gate | 16 | 1 |
| bde1611bed40 | tag+community_size=1000 | gcnii | gcnii | 8 | 1 |
| 81d360b4eb4f | tag+community_size=1000 | mlp | mlp | 2 | 1 |
| aefe89251ffc | tag+community_size=1000 | appnp | appnp+cosine | 8 | 2 |
| 197ae1825604 | tag+community_size=1000 | gcnii | gcnii+cosine | 16 | 2 |
| 47f20fc2e5a5 | tag+community_size=1000 | mlp | mlp | 2 | 2 |
| 6cbfbc3be444 | tag+community_size=1000 | gcnii | gcnii+gate | 16 | 3 |
| c701db0fe5c4 | tag+community_size=1000 | appnp | appnp | 8 | 3 |
| 78a847dff691 | tag+community_size=1000 | gcnii | gcnii | 8 | 3 |
| 230186c5b454 | tag+community_size=1000 | gcnii | gcnii+gate | 16 | 4 |
| a2d9041fef13 | tag+community_size=1000 | gcnii | gcnii+cosine | 16 | 4 |
| f90f52e762ad | tag+community_size=1000 | gat | gat | 2 | 4 |
| 8a8941f8da12 | tag+community_size=1000 | mlp | mlp | 2 | 4 |
| e54601468a56 | tag+community_size=1000 | gcnii | gcnii+cosine | 16 | 5 |
| c45906260985 | tag+community_size=1000 | gcnii | gcnii | 8 | 5 |
| 6d6b7ed9e951 | tag+community_size=1000 | appnp | appnp+gate | 8 | 6 |
| f02d4ec4e881 | tag+community_size=1000 | gcnii | gcnii+gate | 16 | 6 |
| 32ef4a19a2d4 | tag+community_size=1000 | gcnii | gcnii | 8 | 6 |
| 3c83d30b611b | tag+community_size=1000 | mlp | mlp | 2 | 6 |
| c8a5a6b0c92b | tag+community_size=1000 | appnp | appnp+cosine | 8 | 7 |
| e411ad23ab0d | tag+community_size=1000 | gcnii | gcnii+cosine | 16 | 7 |
| 5cf4c2c7a396 | tag+community_size=1000 | mlp | mlp | 2 | 7 |
| 76ec5cd1ff73 | tag+community_size=1000 | gcnii | gcnii+gate | 16 | 8 |
| ea2fbe9ffc8c | tag+community_size=1000 | appnp | appnp | 8 | 8 |
| 7121b0c2210f | tag+community_size=1000 | gcnii | gcnii | 8 | 8 |
| 0ba7256e9a74 | tag+community_size=1000 | gcnii | gcnii+gate | 16 | 9 |
| 3b8d1acfeec2 | tag+community_size=1000 | gcnii | gcnii+cosine | 16 | 9 |
| b2fec56dd160 | tag+community_size=1000 | gat | gat | 2 | 9 |
| f6433767ee06 | tag+community_size=1000 | mlp | mlp | 2 | 9 |
