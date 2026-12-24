# tag_imbalance

Sweep `configs/tag_imbalance.toml`: 640 runs expected, 192 completed, 0 failed, 448 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 08528dcac7cd2615ffc73e2087b84b7cc06d1adc

## test_macro_f1 (macro-F1 in %)

**test_macro_f1**

| tag | tag+imbalance=1 | tag+imbalance=10 | tag+imbalance=30 | tag+imbalance=100 |
|---|---|---|---|---|
| appnp | 84.91 ± 4.39 (n=2) | 78.81 ± 25.47 (n=2) | 60.61 ± 25.15 (n=2) | 59.72 ± 26.89 (n=2) |
| appnp+cosine | 84.87 ± 14.55 (n=2) | 76.92 ± 15.58 (n=2) | 64.38 ± 25.08 (n=2) | 51.05 ± 46.36 (n=2) |
| appnp+gate | 86.73 ± 16.22 (n=2) | 80.29 ± 11.09 (n=2) | 68.27 ± 36.71 (n=2) | 54.31 ± 0.48 (n=2) |
| gat | 82.78 ± 8.10 (n=2) | 39.88 ± 16.56 (n=2) | 30.68 ± 35.05 (n=2) | 26.76 ± 19.51 (n=2) |
| gcn | 81.65 ± 3.45 (n=4) | 71.70 ± 4.14 (n=4) | 53.65 ± 3.39 (n=4) | 43.53 ± 5.77 (n=4) |
| gcn+cosine | 84.56 ± 2.10 (n=4) | 69.79 ± 6.61 (n=4) | 55.13 ± 4.05 (n=4) | 45.25 ± 3.33 (n=4) |
| gcn+gate | 84.99 ± 1.89 (n=4) | 75.53 ± 3.48 (n=4) | 54.51 ± 1.93 (n=4) | 47.59 ± 5.61 (n=4) |
| nhdp | 80.72 ± 3.10 (n=4) | 69.71 ± 4.28 (n=4) | 57.63 ± 2.31 (n=4) | 46.41 ± 3.87 (n=4) |
| nhdp-published | 76.48 ± 1.86 (n=6) | 69.43 ± 2.13 (n=6) | 59.89 ± 3.54 (n=6) | 47.19 ± 1.70 (n=6) |
| sgc | 77.13 ± 2.54 (n=6) | 63.83 ± 3.37 (n=6) | 51.71 ± 1.76 (n=6) | 42.31 ± 4.07 (n=6) |
| sgc+cosine | 79.05 ± 1.85 (n=6) | 61.22 ± 3.28 (n=6) | 46.68 ± 2.03 (n=6) | 38.14 ± 3.61 (n=6) |
| sgc+gate | 81.30 ± 2.28 (n=6) | 66.04 ± 3.77 (n=6) | 50.23 ± 2.56 (n=6) | 32.30 ± 15.65 (n=6) |

## test (accuracy in %)

**test**

| tag | tag+imbalance=1 | tag+imbalance=10 | tag+imbalance=30 | tag+imbalance=100 |
|---|---|---|---|---|
| appnp | 84.91 ± 4.34 (n=2) | 85.27 ± 16.18 (n=2) | 83.32 ± 10.46 (n=2) | 85.80 ± 3.81 (n=2) |
| appnp+cosine | 84.90 ± 14.95 (n=2) | 84.48 ± 19.33 (n=2) | 84.42 ± 11.36 (n=2) | 84.89 ± 22.10 (n=2) |
| appnp+gate | 86.73 ± 16.20 (n=2) | 85.96 ± 3.31 (n=2) | 85.95 ± 8.87 (n=2) | 87.17 ± 5.12 (n=2) |
| gat | 82.85 ± 8.89 (n=2) | 66.20 ± 18.63 (n=2) | 67.03 ± 21.07 (n=2) | 71.47 ± 5.72 (n=2) |
| gcn | 81.70 ± 3.44 (n=4) | 81.02 ± 2.83 (n=4) | 79.90 ± 1.65 (n=4) | 80.69 ± 2.42 (n=4) |
| gcn+cosine | 84.58 ± 2.10 (n=4) | 80.87 ± 2.60 (n=4) | 80.88 ± 1.75 (n=4) | 83.35 ± 1.66 (n=4) |
| gcn+gate | 85.00 ± 1.89 (n=4) | 84.63 ± 1.46 (n=4) | 82.35 ± 1.02 (n=4) | 84.14 ± 1.79 (n=4) |
| nhdp | 80.64 ± 3.13 (n=4) | 79.86 ± 3.50 (n=4) | 80.99 ± 1.55 (n=4) | 82.86 ± 1.79 (n=4) |
| nhdp-published | 76.42 ± 1.89 (n=6) | 78.66 ± 1.07 (n=6) | 80.83 ± 1.39 (n=6) | 82.04 ± 1.04 (n=6) |
| sgc | 77.20 ± 2.54 (n=6) | 75.82 ± 2.91 (n=6) | 76.04 ± 1.12 (n=6) | 78.03 ± 1.56 (n=6) |
| sgc+cosine | 79.08 ± 1.87 (n=6) | 76.37 ± 2.30 (n=6) | 76.10 ± 1.29 (n=6) | 77.89 ± 1.75 (n=6) |
| sgc+gate | 81.30 ± 2.30 (n=6) | 79.17 ± 1.85 (n=6) | 78.66 ± 1.36 (n=6) | 72.55 ± 13.23 (n=6) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 8c9dbdf0ee4f | tag+imbalance=1 | appnp | appnp+gate | 8 | 0 |
| 41dc290aa141 | tag+imbalance=1 | gcnii | gcnii+gate | 16 | 0 |
| 6f158a0420c6 | tag+imbalance=1 | sgc | sgc+gate | 4 | 0 |
| ec9aa424f080 | tag+imbalance=1 | gcn | gcn+gate | 2 | 0 |
| e7389a050087 | tag+imbalance=1 | appnp | appnp+cosine | 8 | 0 |
| c674b79f0327 | tag+imbalance=1 | gcnii | gcnii+cosine | 16 | 0 |
| 8465f2b772e0 | tag+imbalance=1 | sgc | sgc+cosine | 4 | 0 |
| 8cb17ccb9e7f | tag+imbalance=1 | appnp | appnp | 8 | 0 |
| 87ce381e8999 | tag+imbalance=1 | gcnii | gcnii | 8 | 0 |
| 0727d94c1a44 | tag+imbalance=1 | gcn | gcn | 2 | 0 |
| 49de92da022f | tag+imbalance=1 | mlp | mlp | 2 | 0 |
| 14de8ef5b529 | tag+imbalance=1 | nhdp | nhdp | 2 | 1 |
| c368c9ad604c | tag+imbalance=1 | appnp | appnp+gate | 8 | 1 |
| 5c0bed9a750d | tag+imbalance=1 | gcnii | gcnii+gate | 16 | 1 |
| 7f1617fc3ac4 | tag+imbalance=1 | appnp | appnp+cosine | 8 | 1 |
| 11e5678c13b2 | tag+imbalance=1 | gcnii | gcnii+cosine | 16 | 1 |
| f5a1512caa30 | tag+imbalance=1 | sgc | sgc+cosine | 4 | 1 |
| 73547ad7d9be | tag+imbalance=1 | gcn | gcn+cosine | 2 | 1 |
| 5edac9e3be4f | tag+imbalance=1 | appnp | appnp | 8 | 1 |
| 32d35b994f31 | tag+imbalance=1 | gcnii | gcnii | 8 | 1 |
| 9b07d68a9bc9 | tag+imbalance=1 | sgc | sgc | 2 | 1 |
| a26d9bb75659 | tag+imbalance=1 | gat | gat | 2 | 1 |
| af98d35ede86 | tag+imbalance=1 | mlp | mlp | 2 | 1 |
| 803c70d1626b | tag+imbalance=1 | nhdp | nhdp | 2 | 2 |
| 21dc1e96dbfb | tag+imbalance=1 | gcnii | gcnii+gate | 16 | 2 |
| fe77e82380f1 | tag+imbalance=1 | gcn | gcn+gate | 2 | 2 |
| 8e264f2a3785 | tag+imbalance=1 | appnp | appnp+cosine | 8 | 2 |
| 85395eab20d5 | tag+imbalance=1 | gcnii | gcnii+cosine | 16 | 2 |
| e160fd5567be | tag+imbalance=1 | appnp | appnp | 8 | 2 |
| 10481c8d9c71 | tag+imbalance=1 | gcnii | gcnii | 8 | 2 |
| d75c0174af8a | tag+imbalance=1 | sgc | sgc | 2 | 2 |
| 42633bdb22be | tag+imbalance=1 | gcn | gcn | 2 | 2 |
| 7b3b62184a2b | tag+imbalance=1 | gat | gat | 2 | 2 |
| cbbcd36c5deb | tag+imbalance=1 | mlp | mlp | 2 | 2 |
| 47874c9d9c25 | tag+imbalance=1 | nhdp | nhdp-published | 2 | 3 |
| 296c99bef41f | tag+imbalance=1 | appnp | appnp+gate | 8 | 3 |
| 05c171b59ec9 | tag+imbalance=1 | gcnii | gcnii+gate | 16 | 3 |
| 4fb1216b480a | tag+imbalance=1 | gcn | gcn+gate | 2 | 3 |
| ae3cd4669d1a | tag+imbalance=1 | gcnii | gcnii+cosine | 16 | 3 |
| ba4c0729c581 | tag+imbalance=1 | gcn | gcn+cosine | 2 | 3 |
| 5aa139a927bc | tag+imbalance=1 | appnp | appnp | 8 | 3 |
| 5507d8de86af | tag+imbalance=1 | gcnii | gcnii | 8 | 3 |
| cda12af35f94 | tag+imbalance=1 | gat | gat | 2 | 3 |
| 1e87b487c182 | tag+imbalance=1 | mlp | mlp | 2 | 3 |
| ed79a7949996 | tag+imbalance=1 | nhdp | nhdp-published | 2 | 4 |
| f16bd41a1132 | tag+imbalance=1 | nhdp | nhdp | 2 | 4 |
| 3fd3c8d5d61a | tag+imbalance=1 | appnp | appnp+gate | 8 | 4 |
| a1f8c5c45cd2 | tag+imbalance=1 | gcnii | gcnii+gate | 16 | 4 |
| ea43f287bbc3 | tag+imbalance=1 | sgc | sgc+gate | 4 | 4 |
| 33b97ee260c1 | tag+imbalance=1 | appnp | appnp+cosine | 8 | 4 |
| 19219dbd46b4 | tag+imbalance=1 | gcnii | gcnii+cosine | 16 | 4 |
| 0f1d9e8424d3 | tag+imbalance=1 | gcn | gcn+cosine | 2 | 4 |
| eba2e4c1884d | tag+imbalance=1 | gcnii | gcnii | 8 | 4 |
| ee9a6472f5b0 | tag+imbalance=1 | gcn | gcn | 2 | 4 |
| 95f36f39c2c2 | tag+imbalance=1 | gat | gat | 2 | 4 |
| 6c97b2bbbfa6 | tag+imbalance=1 | mlp | mlp | 2 | 4 |
| e595a1a25437 | tag+imbalance=1 | appnp | appnp+gate | 8 | 5 |
| 4493686cd9f9 | tag+imbalance=1 | gcnii | gcnii+gate | 16 | 5 |
| b5c613af9e31 | tag+imbalance=1 | sgc | sgc+gate | 4 | 5 |
| d8b124727845 | tag+imbalance=1 | gcn | gcn+gate | 2 | 5 |
| 87a762a905f5 | tag+imbalance=1 | appnp | appnp+cosine | 8 | 5 |
| 196b594e5b50 | tag+imbalance=1 | gcnii | gcnii+cosine | 16 | 5 |
| 040670127ac6 | tag+imbalance=1 | sgc | sgc+cosine | 4 | 5 |
| a9925f8e1f16 | tag+imbalance=1 | appnp | appnp | 8 | 5 |
| 87921f4b4c2b | tag+imbalance=1 | gcnii | gcnii | 8 | 5 |
| 678fcdf8e087 | tag+imbalance=1 | gcn | gcn | 2 | 5 |
| a457a3342e18 | tag+imbalance=1 | mlp | mlp | 2 | 5 |
| 63b0e9bf87e2 | tag+imbalance=1 | nhdp | nhdp | 2 | 6 |
| 51a2373d4b83 | tag+imbalance=1 | appnp | appnp+gate | 8 | 6 |
| 37256355aef4 | tag+imbalance=1 | gcnii | gcnii+gate | 16 | 6 |
| cafd573067a3 | tag+imbalance=1 | appnp | appnp+cosine | 8 | 6 |
| a69d0ed7cdd5 | tag+imbalance=1 | gcnii | gcnii+cosine | 16 | 6 |
| 9961226a0410 | tag+imbalance=1 | sgc | sgc+cosine | 4 | 6 |
| c5c53fdd6d2d | tag+imbalance=1 | gcn | gcn+cosine | 2 | 6 |
| e67415c7bbf9 | tag+imbalance=1 | appnp | appnp | 8 | 6 |
| a672c5fe0bec | tag+imbalance=1 | gcnii | gcnii | 8 | 6 |
| 4ea794640404 | tag+imbalance=1 | sgc | sgc | 2 | 6 |
| d4a3bf6f9ae2 | tag+imbalance=1 | gat | gat | 2 | 6 |
| 2c03d3615b28 | tag+imbalance=1 | mlp | mlp | 2 | 6 |
| 3729a42b435b | tag+imbalance=1 | nhdp | nhdp | 2 | 7 |
| fb2241a8e963 | tag+imbalance=1 | gcnii | gcnii+gate | 16 | 7 |
| 247b89a07e07 | tag+imbalance=1 | gcn | gcn+gate | 2 | 7 |
| 4e4dad8f358a | tag+imbalance=1 | appnp | appnp+cosine | 8 | 7 |
| 678befa7113d | tag+imbalance=1 | gcnii | gcnii+cosine | 16 | 7 |
| 8b88b07d0c9f | tag+imbalance=1 | appnp | appnp | 8 | 7 |
| 919f9a25161a | tag+imbalance=1 | gcnii | gcnii | 8 | 7 |
| cccd82acd81e | tag+imbalance=1 | sgc | sgc | 2 | 7 |
| 464602c63b99 | tag+imbalance=1 | gcn | gcn | 2 | 7 |
| 26fec4f5aeaa | tag+imbalance=1 | gat | gat | 2 | 7 |
| 273984fd841d | tag+imbalance=1 | mlp | mlp | 2 | 7 |
| 571d462fe197 | tag+imbalance=1 | nhdp | nhdp-published | 2 | 8 |
| 536bcb4a9161 | tag+imbalance=1 | appnp | appnp+gate | 8 | 8 |
| 81842f6e19c5 | tag+imbalance=1 | gcnii | gcnii+gate | 16 | 8 |
| f80e1e0a43b4 | tag+imbalance=1 | gcn | gcn+gate | 2 | 8 |
| 8358d35476d1 | tag+imbalance=1 | gcnii | gcnii+cosine | 16 | 8 |
| 5702f56e6e90 | tag+imbalance=1 | gcn | gcn+cosine | 2 | 8 |
| 134ff8738c1e | tag+imbalance=1 | appnp | appnp | 8 | 8 |
| 9e6294b987f1 | tag+imbalance=1 | gcnii | gcnii | 8 | 8 |
| 4f70ea7f1b24 | tag+imbalance=1 | gat | gat | 2 | 8 |
| db7c005b4276 | tag+imbalance=1 | mlp | mlp | 2 | 8 |
| ad680ec3a638 | tag+imbalance=1 | nhdp | nhdp-published | 2 | 9 |
| 21380e6cf1b7 | tag+imbalance=1 | nhdp | nhdp | 2 | 9 |
| 3aec82bdae5b | tag+imbalance=1 | appnp | appnp+gate | 8 | 9 |
| a29025408c3a | tag+imbalance=1 | gcnii | gcnii+gate | 16 | 9 |
| 7bb4313dffea | tag+imbalance=1 | sgc | sgc+gate | 4 | 9 |
| e602aab88c15 | tag+imbalance=1 | appnp | appnp+cosine | 8 | 9 |
| 6a480123cf19 | tag+imbalance=1 | gcnii | gcnii+cosine | 16 | 9 |
| cb5b111720fd | tag+imbalance=1 | gcn | gcn+cosine | 2 | 9 |
| c2ba1bfc8b70 | tag+imbalance=1 | gcnii | gcnii | 8 | 9 |
| 9f1d3533e688 | tag+imbalance=1 | gcn | gcn | 2 | 9 |
| ca3c62180365 | tag+imbalance=1 | gat | gat | 2 | 9 |
| 1eebae2a9489 | tag+imbalance=1 | mlp | mlp | 2 | 9 |
| 8b2e2a39fe68 | tag+imbalance=10 | appnp | appnp+gate | 8 | 0 |
| 96074cf554ec | tag+imbalance=10 | gcnii | gcnii+gate | 16 | 0 |
| bcd594c7a82d | tag+imbalance=10 | sgc | sgc+gate | 4 | 0 |
| 59b7d2d2e2e7 | tag+imbalance=10 | gcn | gcn+gate | 2 | 0 |
| 3da039e29577 | tag+imbalance=10 | appnp | appnp+cosine | 8 | 0 |
| c8db47c73c24 | tag+imbalance=10 | gcnii | gcnii+cosine | 16 | 0 |
| ea4054d0dbe9 | tag+imbalance=10 | sgc | sgc+cosine | 4 | 0 |
| 2719ac197bba | tag+imbalance=10 | appnp | appnp | 8 | 0 |
| 92c9d3bc2ca5 | tag+imbalance=10 | gcnii | gcnii | 8 | 0 |
| 0213d6767bfe | tag+imbalance=10 | gcn | gcn | 2 | 0 |
| 7b0cefb764ad | tag+imbalance=10 | mlp | mlp | 2 | 0 |
| de3db79a3ff1 | tag+imbalance=10 | nhdp | nhdp | 2 | 1 |
| e246246c7e0e | tag+imbalance=10 | appnp | appnp+gate | 8 | 1 |
| 5f51b702aa4c | tag+imbalance=10 | gcnii | gcnii+gate | 16 | 1 |
| d8197a3664bf | tag+imbalance=10 | appnp | appnp+cosine | 8 | 1 |
| afd0630118cd | tag+imbalance=10 | gcnii | gcnii+cosine | 16 | 1 |
| d5c94b912769 | tag+imbalance=10 | sgc | sgc+cosine | 4 | 1 |
| 660320448d67 | tag+imbalance=10 | gcn | gcn+cosine | 2 | 1 |
| e1ace29fbc51 | tag+imbalance=10 | appnp | appnp | 8 | 1 |
| 68303129a97d | tag+imbalance=10 | gcnii | gcnii | 8 | 1 |
| d3f3a442c772 | tag+imbalance=10 | sgc | sgc | 2 | 1 |
| 84fce50aef45 | tag+imbalance=10 | gat | gat | 2 | 1 |
| 9099612d17a3 | tag+imbalance=10 | mlp | mlp | 2 | 1 |
| 251d447b1947 | tag+imbalance=10 | nhdp | nhdp | 2 | 2 |
| cd696e873a76 | tag+imbalance=10 | gcnii | gcnii+gate | 16 | 2 |
| c820aee3981b | tag+imbalance=10 | gcn | gcn+gate | 2 | 2 |
| 2e2f95f8fc41 | tag+imbalance=10 | appnp | appnp+cosine | 8 | 2 |
| 1325f56104f5 | tag+imbalance=10 | gcnii | gcnii+cosine | 16 | 2 |
| 26832802e68e | tag+imbalance=10 | appnp | appnp | 8 | 2 |
| 33527098ecc8 | tag+imbalance=10 | gcnii | gcnii | 8 | 2 |
| 9d4df751d0b4 | tag+imbalance=10 | sgc | sgc | 2 | 2 |
| 3476befc9f09 | tag+imbalance=10 | gcn | gcn | 2 | 2 |
| 60ac11f5b8a2 | tag+imbalance=10 | gat | gat | 2 | 2 |
| 4dfcc53053f9 | tag+imbalance=10 | mlp | mlp | 2 | 2 |
| 467f6e2a5e4a | tag+imbalance=10 | nhdp | nhdp-published | 2 | 3 |
| 17afdbfcc2b0 | tag+imbalance=10 | appnp | appnp+gate | 8 | 3 |
| 476f696660af | tag+imbalance=10 | gcnii | gcnii+gate | 16 | 3 |
| 66a48991671e | tag+imbalance=10 | gcn | gcn+gate | 2 | 3 |
| 6debd266fa9b | tag+imbalance=10 | gcnii | gcnii+cosine | 16 | 3 |
| cf7c63e454bc | tag+imbalance=10 | gcn | gcn+cosine | 2 | 3 |
| 4b85c5d7e76e | tag+imbalance=10 | appnp | appnp | 8 | 3 |
| bd36b9435bb2 | tag+imbalance=10 | gcnii | gcnii | 8 | 3 |
| 1a207b140107 | tag+imbalance=10 | gat | gat | 2 | 3 |
| 6a616a4ef692 | tag+imbalance=10 | mlp | mlp | 2 | 3 |
| dc57b6a37f73 | tag+imbalance=10 | nhdp | nhdp-published | 2 | 4 |
| bac02fbd3e50 | tag+imbalance=10 | nhdp | nhdp | 2 | 4 |
| 5c7d1416597b | tag+imbalance=10 | appnp | appnp+gate | 8 | 4 |
| 5a74812c41e5 | tag+imbalance=10 | gcnii | gcnii+gate | 16 | 4 |
| 9bccfbf38327 | tag+imbalance=10 | sgc | sgc+gate | 4 | 4 |
| a3004c3fc7f5 | tag+imbalance=10 | appnp | appnp+cosine | 8 | 4 |
| 144e92e2f98b | tag+imbalance=10 | gcnii | gcnii+cosine | 16 | 4 |
| 9d85c1094159 | tag+imbalance=10 | gcn | gcn+cosine | 2 | 4 |
| 86ff2094c5f1 | tag+imbalance=10 | gcnii | gcnii | 8 | 4 |
| 5a387859fa4b | tag+imbalance=10 | gcn | gcn | 2 | 4 |
| 6a879f3aeca3 | tag+imbalance=10 | gat | gat | 2 | 4 |
| 9fce7676e966 | tag+imbalance=10 | mlp | mlp | 2 | 4 |
| a87bec1bc88f | tag+imbalance=10 | appnp | appnp+gate | 8 | 5 |
| d3802e19e70a | tag+imbalance=10 | gcnii | gcnii+gate | 16 | 5 |
| d8875ad52b95 | tag+imbalance=10 | sgc | sgc+gate | 4 | 5 |
| ba29b289d14b | tag+imbalance=10 | gcn | gcn+gate | 2 | 5 |
| 522206ba6d32 | tag+imbalance=10 | appnp | appnp+cosine | 8 | 5 |
| 537fe9f56ce3 | tag+imbalance=10 | gcnii | gcnii+cosine | 16 | 5 |
| 3238562e6cbb | tag+imbalance=10 | sgc | sgc+cosine | 4 | 5 |
| 95fd1fa929db | tag+imbalance=10 | appnp | appnp | 8 | 5 |
| 2b52fde64f88 | tag+imbalance=10 | gcnii | gcnii | 8 | 5 |
| 8d138f7ab3b2 | tag+imbalance=10 | gcn | gcn | 2 | 5 |
| db588ac47fba | tag+imbalance=10 | mlp | mlp | 2 | 5 |
| 89b242e66287 | tag+imbalance=10 | nhdp | nhdp | 2 | 6 |
| fdda28657c12 | tag+imbalance=10 | appnp | appnp+gate | 8 | 6 |
| d276ee82633b | tag+imbalance=10 | gcnii | gcnii+gate | 16 | 6 |
| 17a67fd552ab | tag+imbalance=10 | appnp | appnp+cosine | 8 | 6 |
| a9c8d37c3b6a | tag+imbalance=10 | gcnii | gcnii+cosine | 16 | 6 |
| 44e78a0abd36 | tag+imbalance=10 | sgc | sgc+cosine | 4 | 6 |
| 01814819a3c6 | tag+imbalance=10 | gcn | gcn+cosine | 2 | 6 |
| 941574b23337 | tag+imbalance=10 | appnp | appnp | 8 | 6 |
| 2e84a2217c2b | tag+imbalance=10 | gcnii | gcnii | 8 | 6 |
| 3cfc2b223642 | tag+imbalance=10 | sgc | sgc | 2 | 6 |
| 9b378603524e | tag+imbalance=10 | gat | gat | 2 | 6 |
| d8d1182c970e | tag+imbalance=10 | mlp | mlp | 2 | 6 |
| 92e285ca3d39 | tag+imbalance=10 | nhdp | nhdp | 2 | 7 |
| ef23e744e497 | tag+imbalance=10 | gcnii | gcnii+gate | 16 | 7 |
| e99244ee4bca | tag+imbalance=10 | gcn | gcn+gate | 2 | 7 |
| 6c016729c721 | tag+imbalance=10 | appnp | appnp+cosine | 8 | 7 |
| fb786a9bdc1f | tag+imbalance=10 | gcnii | gcnii+cosine | 16 | 7 |
| 4374f41e97f8 | tag+imbalance=10 | appnp | appnp | 8 | 7 |
| 41fede660baa | tag+imbalance=10 | gcnii | gcnii | 8 | 7 |
| d0ae4964fc8b | tag+imbalance=10 | sgc | sgc | 2 | 7 |
| eae923caef60 | tag+imbalance=10 | gcn | gcn | 2 | 7 |
| c9ecc565dc5f | tag+imbalance=10 | gat | gat | 2 | 7 |
| d97c1a5a3046 | tag+imbalance=10 | mlp | mlp | 2 | 7 |
| e749395da8d8 | tag+imbalance=10 | nhdp | nhdp-published | 2 | 8 |
| c80c7bbee8f7 | tag+imbalance=10 | appnp | appnp+gate | 8 | 8 |
| c5afe2a4312e | tag+imbalance=10 | gcnii | gcnii+gate | 16 | 8 |
| 12e7426911ea | tag+imbalance=10 | gcn | gcn+gate | 2 | 8 |
| e529080c6a5a | tag+imbalance=10 | gcnii | gcnii+cosine | 16 | 8 |
| ac24288b5e5e | tag+imbalance=10 | gcn | gcn+cosine | 2 | 8 |
| 619dd9359f5a | tag+imbalance=10 | appnp | appnp | 8 | 8 |
| 9eb9b1ac5202 | tag+imbalance=10 | gcnii | gcnii | 8 | 8 |
| 6404b4b55e43 | tag+imbalance=10 | gat | gat | 2 | 8 |
| bf9310f98dc5 | tag+imbalance=10 | mlp | mlp | 2 | 8 |
| 76d3593ab768 | tag+imbalance=10 | nhdp | nhdp-published | 2 | 9 |
| 0daff343b110 | tag+imbalance=10 | nhdp | nhdp | 2 | 9 |
| 4a9dc736098f | tag+imbalance=10 | appnp | appnp+gate | 8 | 9 |
| 87df38be1fbd | tag+imbalance=10 | gcnii | gcnii+gate | 16 | 9 |
| 26ea34f643d0 | tag+imbalance=10 | sgc | sgc+gate | 4 | 9 |
| 386c35ebd2f9 | tag+imbalance=10 | appnp | appnp+cosine | 8 | 9 |
| 926180bba657 | tag+imbalance=10 | gcnii | gcnii+cosine | 16 | 9 |
| 1f21ed5040fc | tag+imbalance=10 | gcn | gcn+cosine | 2 | 9 |
| 76fd132342de | tag+imbalance=10 | gcnii | gcnii | 8 | 9 |
| 7ecb564325dd | tag+imbalance=10 | gcn | gcn | 2 | 9 |
| 8234ed16bb7b | tag+imbalance=10 | gat | gat | 2 | 9 |
| 698ee5d95b51 | tag+imbalance=10 | mlp | mlp | 2 | 9 |
| 7f790dd792c4 | tag+imbalance=30 | appnp | appnp+gate | 8 | 0 |
| d2b9834840b5 | tag+imbalance=30 | gcnii | gcnii+gate | 16 | 0 |
| 7df3d7aaa83a | tag+imbalance=30 | sgc | sgc+gate | 4 | 0 |
| ad886fba5610 | tag+imbalance=30 | gcn | gcn+gate | 2 | 0 |
| 043ee56c1322 | tag+imbalance=30 | appnp | appnp+cosine | 8 | 0 |
| 1638ab3cdab0 | tag+imbalance=30 | gcnii | gcnii+cosine | 16 | 0 |
| 798b3e9dc9de | tag+imbalance=30 | sgc | sgc+cosine | 4 | 0 |
| d994e3eebd75 | tag+imbalance=30 | appnp | appnp | 8 | 0 |
| a98225c7a4f1 | tag+imbalance=30 | gcnii | gcnii | 8 | 0 |
| 931b342ad1bf | tag+imbalance=30 | gcn | gcn | 2 | 0 |
| 0cae348bfd28 | tag+imbalance=30 | mlp | mlp | 2 | 0 |
| ad5a967392e7 | tag+imbalance=30 | nhdp | nhdp | 2 | 1 |
| 0c59affc66b8 | tag+imbalance=30 | appnp | appnp+gate | 8 | 1 |
| 684499ea071c | tag+imbalance=30 | gcnii | gcnii+gate | 16 | 1 |
| fede43c00950 | tag+imbalance=30 | appnp | appnp+cosine | 8 | 1 |
| de31709ebd3f | tag+imbalance=30 | gcnii | gcnii+cosine | 16 | 1 |
| db9fbb0df238 | tag+imbalance=30 | sgc | sgc+cosine | 4 | 1 |
| 0b9f292d7bac | tag+imbalance=30 | gcn | gcn+cosine | 2 | 1 |
| 4b4505cb1a5f | tag+imbalance=30 | appnp | appnp | 8 | 1 |
| c1df772a6ecd | tag+imbalance=30 | gcnii | gcnii | 8 | 1 |
| 38a1ecfcd2b5 | tag+imbalance=30 | sgc | sgc | 2 | 1 |
| 0e6258a05995 | tag+imbalance=30 | gat | gat | 2 | 1 |
| 2ee9a404535c | tag+imbalance=30 | mlp | mlp | 2 | 1 |
| 4cc084fde872 | tag+imbalance=30 | nhdp | nhdp | 2 | 2 |
| 663ce7287138 | tag+imbalance=30 | gcnii | gcnii+gate | 16 | 2 |
| 8ac288b2c0bf | tag+imbalance=30 | gcn | gcn+gate | 2 | 2 |
| 6454cd899354 | tag+imbalance=30 | appnp | appnp+cosine | 8 | 2 |
| 28d431854904 | tag+imbalance=30 | gcnii | gcnii+cosine | 16 | 2 |
| 5cdcf10f9a07 | tag+imbalance=30 | appnp | appnp | 8 | 2 |
| e0a9dac9c4de | tag+imbalance=30 | gcnii | gcnii | 8 | 2 |
| a6d9a5f2b2f8 | tag+imbalance=30 | sgc | sgc | 2 | 2 |
| d5cd8aac1dca | tag+imbalance=30 | gcn | gcn | 2 | 2 |
| 4088b838e2ed | tag+imbalance=30 | gat | gat | 2 | 2 |
| 6e3492270670 | tag+imbalance=30 | mlp | mlp | 2 | 2 |
| 427f667a0ef5 | tag+imbalance=30 | nhdp | nhdp-published | 2 | 3 |
| a78cb90e590e | tag+imbalance=30 | appnp | appnp+gate | 8 | 3 |
| 4f8ac98e146d | tag+imbalance=30 | gcnii | gcnii+gate | 16 | 3 |
| 018ee9018d0d | tag+imbalance=30 | gcn | gcn+gate | 2 | 3 |
| 74e3bcc9a4be | tag+imbalance=30 | gcnii | gcnii+cosine | 16 | 3 |
| a8abcfb72a6d | tag+imbalance=30 | gcn | gcn+cosine | 2 | 3 |
| 89bddfc50bed | tag+imbalance=30 | appnp | appnp | 8 | 3 |
| 840d54f98c87 | tag+imbalance=30 | gcnii | gcnii | 8 | 3 |
| 319e19d7e118 | tag+imbalance=30 | gat | gat | 2 | 3 |
| 16b14293a06b | tag+imbalance=30 | mlp | mlp | 2 | 3 |
| 64c9a9abe162 | tag+imbalance=30 | nhdp | nhdp-published | 2 | 4 |
| f62d04d9e183 | tag+imbalance=30 | nhdp | nhdp | 2 | 4 |
| e01e78b582ef | tag+imbalance=30 | appnp | appnp+gate | 8 | 4 |
| 6b688068b1aa | tag+imbalance=30 | gcnii | gcnii+gate | 16 | 4 |
| 120714c988fd | tag+imbalance=30 | sgc | sgc+gate | 4 | 4 |
| cea1dcd5b0d5 | tag+imbalance=30 | appnp | appnp+cosine | 8 | 4 |
| f7490fde6513 | tag+imbalance=30 | gcnii | gcnii+cosine | 16 | 4 |
| 3da2220839c6 | tag+imbalance=30 | gcn | gcn+cosine | 2 | 4 |
| 0d4c78483644 | tag+imbalance=30 | gcnii | gcnii | 8 | 4 |
| b891f07d34ff | tag+imbalance=30 | gcn | gcn | 2 | 4 |
| dfd5d28873f5 | tag+imbalance=30 | gat | gat | 2 | 4 |
| fc02e9869ffa | tag+imbalance=30 | mlp | mlp | 2 | 4 |
| b3ef35fd03aa | tag+imbalance=30 | appnp | appnp+gate | 8 | 5 |
| af5065a61e0e | tag+imbalance=30 | gcnii | gcnii+gate | 16 | 5 |
| c1a04f6ed662 | tag+imbalance=30 | sgc | sgc+gate | 4 | 5 |
| 4aa833ff9985 | tag+imbalance=30 | gcn | gcn+gate | 2 | 5 |
| bcde43c84c1f | tag+imbalance=30 | appnp | appnp+cosine | 8 | 5 |
| fdb2b464b35b | tag+imbalance=30 | gcnii | gcnii+cosine | 16 | 5 |
| bb9554c7be76 | tag+imbalance=30 | sgc | sgc+cosine | 4 | 5 |
| e5f0e92d281b | tag+imbalance=30 | appnp | appnp | 8 | 5 |
| 90978b4825aa | tag+imbalance=30 | gcnii | gcnii | 8 | 5 |
| 3710d8a4ea69 | tag+imbalance=30 | gcn | gcn | 2 | 5 |
| 384a3fcf5bd5 | tag+imbalance=30 | mlp | mlp | 2 | 5 |
| 262acf125d17 | tag+imbalance=30 | nhdp | nhdp | 2 | 6 |
| 9096049e9fdd | tag+imbalance=30 | appnp | appnp+gate | 8 | 6 |
| 140298008cc8 | tag+imbalance=30 | gcnii | gcnii+gate | 16 | 6 |
| 9824c588a300 | tag+imbalance=30 | appnp | appnp+cosine | 8 | 6 |
| 8f08f72040e4 | tag+imbalance=30 | gcnii | gcnii+cosine | 16 | 6 |
| 977b0755b3d1 | tag+imbalance=30 | sgc | sgc+cosine | 4 | 6 |
| 578745ae3e5e | tag+imbalance=30 | gcn | gcn+cosine | 2 | 6 |
| 2483fa7405df | tag+imbalance=30 | appnp | appnp | 8 | 6 |
| 3c788c00235c | tag+imbalance=30 | gcnii | gcnii | 8 | 6 |
| 0d47c960da7c | tag+imbalance=30 | sgc | sgc | 2 | 6 |
| 46b557996c76 | tag+imbalance=30 | gat | gat | 2 | 6 |
| 19fc51ca6f74 | tag+imbalance=30 | mlp | mlp | 2 | 6 |
| e5988747dab9 | tag+imbalance=30 | nhdp | nhdp | 2 | 7 |
| 0a1ce9f51782 | tag+imbalance=30 | gcnii | gcnii+gate | 16 | 7 |
| 2b086fcb6152 | tag+imbalance=30 | gcn | gcn+gate | 2 | 7 |
| 06b7e7edc11d | tag+imbalance=30 | appnp | appnp+cosine | 8 | 7 |
| dc24a7604942 | tag+imbalance=30 | gcnii | gcnii+cosine | 16 | 7 |
| b5adf34ba878 | tag+imbalance=30 | appnp | appnp | 8 | 7 |
| 559a7ce38baa | tag+imbalance=30 | gcnii | gcnii | 8 | 7 |
| e86ba329c895 | tag+imbalance=30 | sgc | sgc | 2 | 7 |
| 1d1a75509633 | tag+imbalance=30 | gcn | gcn | 2 | 7 |
| 99a4046ae554 | tag+imbalance=30 | gat | gat | 2 | 7 |
| 626f870bb53b | tag+imbalance=30 | mlp | mlp | 2 | 7 |
| 671282d9527a | tag+imbalance=30 | nhdp | nhdp-published | 2 | 8 |
| 042160add5db | tag+imbalance=30 | appnp | appnp+gate | 8 | 8 |
| 2104e6bab72d | tag+imbalance=30 | gcnii | gcnii+gate | 16 | 8 |
| 8d7667fe3d0c | tag+imbalance=30 | gcn | gcn+gate | 2 | 8 |
| dae1f4ce5a25 | tag+imbalance=30 | gcnii | gcnii+cosine | 16 | 8 |
| 006efeea0463 | tag+imbalance=30 | gcn | gcn+cosine | 2 | 8 |
| 88ea850b257c | tag+imbalance=30 | appnp | appnp | 8 | 8 |
| 066e164dbbb4 | tag+imbalance=30 | gcnii | gcnii | 8 | 8 |
| b321a7ddeeec | tag+imbalance=30 | gat | gat | 2 | 8 |
| 9896a6d6efd7 | tag+imbalance=30 | mlp | mlp | 2 | 8 |
| 65f49a70dd56 | tag+imbalance=30 | nhdp | nhdp-published | 2 | 9 |
| b32a227a4449 | tag+imbalance=30 | nhdp | nhdp | 2 | 9 |
| 52fab6225dac | tag+imbalance=30 | appnp | appnp+gate | 8 | 9 |
| c3c9d98c0138 | tag+imbalance=30 | gcnii | gcnii+gate | 16 | 9 |
| 257092fca232 | tag+imbalance=30 | sgc | sgc+gate | 4 | 9 |
| 85d351ba4070 | tag+imbalance=30 | appnp | appnp+cosine | 8 | 9 |
| 09ff21f4bada | tag+imbalance=30 | gcnii | gcnii+cosine | 16 | 9 |
| 77b65d74befb | tag+imbalance=30 | gcn | gcn+cosine | 2 | 9 |
| 70df60fcdd09 | tag+imbalance=30 | gcnii | gcnii | 8 | 9 |
| 9a8332c8f37d | tag+imbalance=30 | gcn | gcn | 2 | 9 |
| 1be5bf684cbc | tag+imbalance=30 | gat | gat | 2 | 9 |
| e78f5dcbc0d1 | tag+imbalance=30 | mlp | mlp | 2 | 9 |
| f2c3b3da83a7 | tag+imbalance=100 | appnp | appnp+gate | 8 | 0 |
| 9f65415c2562 | tag+imbalance=100 | gcnii | gcnii+gate | 16 | 0 |
| fe63ca16e652 | tag+imbalance=100 | sgc | sgc+gate | 4 | 0 |
| c1776de9953e | tag+imbalance=100 | gcn | gcn+gate | 2 | 0 |
| 9c73ad28d7e6 | tag+imbalance=100 | appnp | appnp+cosine | 8 | 0 |
| aeb82698c0ca | tag+imbalance=100 | gcnii | gcnii+cosine | 16 | 0 |
| da70c69e1cdd | tag+imbalance=100 | sgc | sgc+cosine | 4 | 0 |
| 0bcf75d86450 | tag+imbalance=100 | appnp | appnp | 8 | 0 |
| e93c5ea009d4 | tag+imbalance=100 | gcnii | gcnii | 8 | 0 |
| 38fd0f83cc7a | tag+imbalance=100 | gcn | gcn | 2 | 0 |
| 758db55314ad | tag+imbalance=100 | mlp | mlp | 2 | 0 |
| 7bd893338463 | tag+imbalance=100 | nhdp | nhdp | 2 | 1 |
| d41c4cbbe527 | tag+imbalance=100 | appnp | appnp+gate | 8 | 1 |
| 3771c488058e | tag+imbalance=100 | gcnii | gcnii+gate | 16 | 1 |
| 1aa9c93d5eba | tag+imbalance=100 | appnp | appnp+cosine | 8 | 1 |
| ca8a046d0a56 | tag+imbalance=100 | gcnii | gcnii+cosine | 16 | 1 |
| 4f5829964d46 | tag+imbalance=100 | sgc | sgc+cosine | 4 | 1 |
| cf6815018cbc | tag+imbalance=100 | gcn | gcn+cosine | 2 | 1 |
| 8448b45e85fc | tag+imbalance=100 | appnp | appnp | 8 | 1 |
| c9d038efd1a3 | tag+imbalance=100 | gcnii | gcnii | 8 | 1 |
| bf31448211e1 | tag+imbalance=100 | sgc | sgc | 2 | 1 |
| cacfd9cf7dd5 | tag+imbalance=100 | gat | gat | 2 | 1 |
| 2a2c02fe388f | tag+imbalance=100 | mlp | mlp | 2 | 1 |
| 58286eab221f | tag+imbalance=100 | nhdp | nhdp | 2 | 2 |
| 526f3a8c73ce | tag+imbalance=100 | gcnii | gcnii+gate | 16 | 2 |
| 7f5bda1ed32e | tag+imbalance=100 | gcn | gcn+gate | 2 | 2 |
| 52be806a8d29 | tag+imbalance=100 | appnp | appnp+cosine | 8 | 2 |
| 2d6f87acde50 | tag+imbalance=100 | gcnii | gcnii+cosine | 16 | 2 |
| 51fbacf76e56 | tag+imbalance=100 | appnp | appnp | 8 | 2 |
| e7bfcbd48b19 | tag+imbalance=100 | gcnii | gcnii | 8 | 2 |
| f0eab950cb99 | tag+imbalance=100 | sgc | sgc | 2 | 2 |
| de92e1a7399e | tag+imbalance=100 | gcn | gcn | 2 | 2 |
| 8400cb73da98 | tag+imbalance=100 | gat | gat | 2 | 2 |
| bc7944ac26aa | tag+imbalance=100 | mlp | mlp | 2 | 2 |
| 0cef5f9fa6a0 | tag+imbalance=100 | nhdp | nhdp-published | 2 | 3 |
| 0c9a599864dd | tag+imbalance=100 | appnp | appnp+gate | 8 | 3 |
| e9c5a1f5a671 | tag+imbalance=100 | gcnii | gcnii+gate | 16 | 3 |
| af188184f65c | tag+imbalance=100 | gcn | gcn+gate | 2 | 3 |
| 5719acde8375 | tag+imbalance=100 | gcnii | gcnii+cosine | 16 | 3 |
| b65ddffb64b5 | tag+imbalance=100 | gcn | gcn+cosine | 2 | 3 |
| c36628d488e7 | tag+imbalance=100 | appnp | appnp | 8 | 3 |
| 1813f09a7e5f | tag+imbalance=100 | gcnii | gcnii | 8 | 3 |
| bad82399bcf6 | tag+imbalance=100 | gat | gat | 2 | 3 |
| 3a03692f64bd | tag+imbalance=100 | mlp | mlp | 2 | 3 |
| e10386fa90eb | tag+imbalance=100 | nhdp | nhdp-published | 2 | 4 |
| 6eca39869d3e | tag+imbalance=100 | nhdp | nhdp | 2 | 4 |
| 2412babe36b4 | tag+imbalance=100 | appnp | appnp+gate | 8 | 4 |
| a42688f3c113 | tag+imbalance=100 | gcnii | gcnii+gate | 16 | 4 |
| 3dda28e4a2a4 | tag+imbalance=100 | sgc | sgc+gate | 4 | 4 |
| ff2c254ce57d | tag+imbalance=100 | appnp | appnp+cosine | 8 | 4 |
| 44f622381a74 | tag+imbalance=100 | gcnii | gcnii+cosine | 16 | 4 |
| 99afca4f342d | tag+imbalance=100 | gcn | gcn+cosine | 2 | 4 |
| 353ff5caa3ea | tag+imbalance=100 | gcnii | gcnii | 8 | 4 |
| 8f2108f866d5 | tag+imbalance=100 | gcn | gcn | 2 | 4 |
| 3a9d807a6f93 | tag+imbalance=100 | gat | gat | 2 | 4 |
| be6c17b988e4 | tag+imbalance=100 | mlp | mlp | 2 | 4 |
| bdff27a58335 | tag+imbalance=100 | appnp | appnp+gate | 8 | 5 |
| afc85d11215c | tag+imbalance=100 | gcnii | gcnii+gate | 16 | 5 |
| e85f6039c045 | tag+imbalance=100 | sgc | sgc+gate | 4 | 5 |
| c4f0ec9aaec7 | tag+imbalance=100 | gcn | gcn+gate | 2 | 5 |
| bfcafefaeb52 | tag+imbalance=100 | appnp | appnp+cosine | 8 | 5 |
| 2be16c3e0ed9 | tag+imbalance=100 | gcnii | gcnii+cosine | 16 | 5 |
| e438c639e174 | tag+imbalance=100 | sgc | sgc+cosine | 4 | 5 |
| e9d875d9d290 | tag+imbalance=100 | appnp | appnp | 8 | 5 |
| dedd2771084d | tag+imbalance=100 | gcnii | gcnii | 8 | 5 |
| 1c9dfa733d73 | tag+imbalance=100 | gcn | gcn | 2 | 5 |
| 88f265da884e | tag+imbalance=100 | mlp | mlp | 2 | 5 |
| ff30cb8673ec | tag+imbalance=100 | nhdp | nhdp | 2 | 6 |
| 7e8bf6b3e923 | tag+imbalance=100 | appnp | appnp+gate | 8 | 6 |
| df939cbc206b | tag+imbalance=100 | gcnii | gcnii+gate | 16 | 6 |
| 76f244fe3415 | tag+imbalance=100 | appnp | appnp+cosine | 8 | 6 |
| aa853c0e180a | tag+imbalance=100 | gcnii | gcnii+cosine | 16 | 6 |
| db18c7018e17 | tag+imbalance=100 | sgc | sgc+cosine | 4 | 6 |
| ca73206b2386 | tag+imbalance=100 | gcn | gcn+cosine | 2 | 6 |
| 50f16af66ddd | tag+imbalance=100 | appnp | appnp | 8 | 6 |
| ad3238c6bb54 | tag+imbalance=100 | gcnii | gcnii | 8 | 6 |
| fb0fcac50808 | tag+imbalance=100 | sgc | sgc | 2 | 6 |
| 29f75dd4c15a | tag+imbalance=100 | gat | gat | 2 | 6 |
| a768f25bbb9e | tag+imbalance=100 | mlp | mlp | 2 | 6 |
| e7e274f01276 | tag+imbalance=100 | nhdp | nhdp | 2 | 7 |
| 897276480092 | tag+imbalance=100 | gcnii | gcnii+gate | 16 | 7 |
| 36a87f6216cd | tag+imbalance=100 | gcn | gcn+gate | 2 | 7 |
| 045784b6b24d | tag+imbalance=100 | appnp | appnp+cosine | 8 | 7 |
| 4fb4607e0d43 | tag+imbalance=100 | gcnii | gcnii+cosine | 16 | 7 |
| 87ae7000a0e6 | tag+imbalance=100 | appnp | appnp | 8 | 7 |
| 09f8794a3203 | tag+imbalance=100 | gcnii | gcnii | 8 | 7 |
| cbee77506959 | tag+imbalance=100 | sgc | sgc | 2 | 7 |
| 900bcb547991 | tag+imbalance=100 | gcn | gcn | 2 | 7 |
| 6f08d1f1bb5b | tag+imbalance=100 | gat | gat | 2 | 7 |
| 20f6502702fb | tag+imbalance=100 | mlp | mlp | 2 | 7 |
| eb8a45d03ee7 | tag+imbalance=100 | nhdp | nhdp-published | 2 | 8 |
| f4a7ead84671 | tag+imbalance=100 | appnp | appnp+gate | 8 | 8 |
| 7ad5d1fc9b4a | tag+imbalance=100 | gcnii | gcnii+gate | 16 | 8 |
| f3c5c69dd398 | tag+imbalance=100 | gcn | gcn+gate | 2 | 8 |
| c311fd2b8b44 | tag+imbalance=100 | gcnii | gcnii+cosine | 16 | 8 |
| ab3017af91f1 | tag+imbalance=100 | gcn | gcn+cosine | 2 | 8 |
| 6d9611b6c38a | tag+imbalance=100 | appnp | appnp | 8 | 8 |
| 568b003b3b69 | tag+imbalance=100 | gcnii | gcnii | 8 | 8 |
| 87eee779ada6 | tag+imbalance=100 | gat | gat | 2 | 8 |
| e07a4c4c5b0d | tag+imbalance=100 | mlp | mlp | 2 | 8 |
| 1bc9f631297e | tag+imbalance=100 | nhdp | nhdp-published | 2 | 9 |
| cbf1569c6c9f | tag+imbalance=100 | nhdp | nhdp | 2 | 9 |
| e5ef7e796afc | tag+imbalance=100 | appnp | appnp+gate | 8 | 9 |
| 67b9ad272314 | tag+imbalance=100 | gcnii | gcnii+gate | 16 | 9 |
| 5df90dcffba3 | tag+imbalance=100 | sgc | sgc+gate | 4 | 9 |
| 8a3bb74dffb2 | tag+imbalance=100 | appnp | appnp+cosine | 8 | 9 |
| 09760cc0fa71 | tag+imbalance=100 | gcnii | gcnii+cosine | 16 | 9 |
| eec47da01e9a | tag+imbalance=100 | gcn | gcn+cosine | 2 | 9 |
| 5d8ad9457f4c | tag+imbalance=100 | gcnii | gcnii | 8 | 9 |
| 2cbf6695bbce | tag+imbalance=100 | gcn | gcn | 2 | 9 |
| c7c77ac81987 | tag+imbalance=100 | gat | gat | 2 | 9 |
| a7b135275c7f | tag+imbalance=100 | mlp | mlp | 2 | 9 |
