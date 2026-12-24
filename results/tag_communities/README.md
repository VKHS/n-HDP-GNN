# tag_communities

Sweep `configs/tag_communities.toml`: 640 runs expected, 192 completed, 0 failed, 448 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 08528dcac7cd2615ffc73e2087b84b7cc06d1adc

## test (accuracy in %)

**test**

| tag | tag+community_size=10 | tag+community_size=30 | tag+community_size=300 | tag+community_size=1000 |
|---|---|---|---|---|
| appnp | 85.99 ± 1.11 (n=4) | 87.86 ± 1.45 (n=4) | 76.81 ± 3.88 (n=4) | 60.59 ± 1.96 (n=4) |
| appnp+cosine | 86.98 ± 1.76 (n=4) | 88.10 ± 1.39 (n=4) | 75.95 ± 4.81 (n=4) | 58.82 ± 2.14 (n=4) |
| appnp+gate | 88.53 ± 0.53 (n=4) | 89.87 ± 0.45 (n=4) | 76.60 ± 3.88 (n=4) | 58.68 ± 1.00 (n=4) |
| gat | 81.55 ± 1.56 (n=4) | 84.99 ± 0.96 (n=4) | 66.55 ± 6.01 (n=4) | 45.28 ± 3.55 (n=4) |
| gcn | 83.49 ± 2.46 (n=2) | 86.45 ± 10.42 (n=2) | 66.81 ± 26.16 (n=2) | 46.81 ± 15.48 (n=2) |
| gcn+cosine | 86.49 ± 4.63 (n=2) | 87.46 ± 2.06 (n=2) | 74.42 ± 23.87 (n=2) | 57.61 ± 9.78 (n=2) |
| gcn+gate | 89.19 ± 0.83 (n=2) | 87.94 ± 1.75 (n=2) | 75.51 ± 32.17 (n=2) | 55.24 ± 14.52 (n=2) |
| nhdp | 83.95 ± 4.95 (n=2) | 83.93 ± 8.89 (n=2) | 66.38 ± 33.15 (n=2) | 47.62 ± 5.64 (n=2) |
| nhdp-published | 80.55 ± 0.80 (n=6) | 80.06 ± 0.95 (n=6) | 67.95 ± 2.64 (n=6) | 51.41 ± 1.33 (n=6) |
| sgc | 76.40 ± 1.54 (n=6) | 80.02 ± 0.85 (n=6) | 62.52 ± 3.38 (n=6) | 36.96 ± 3.46 (n=6) |
| sgc+cosine | 80.48 ± 1.33 (n=6) | 83.23 ± 1.03 (n=6) | 66.61 ± 3.50 (n=6) | 42.02 ± 1.77 (n=6) |
| sgc+gate | 83.55 ± 0.90 (n=6) | 85.85 ± 0.57 (n=6) | 68.03 ± 3.14 (n=6) | 45.57 ± 2.84 (n=6) |

## test_macro_f1 (macro-F1 in %)

**test_macro_f1**

| tag | tag+community_size=10 | tag+community_size=30 | tag+community_size=300 | tag+community_size=1000 |
|---|---|---|---|---|
| appnp | 85.64 ± 1.13 (n=4) | 87.52 ± 1.51 (n=4) | 75.30 ± 4.06 (n=4) | 58.88 ± 1.40 (n=4) |
| appnp+cosine | 86.61 ± 1.66 (n=4) | 87.81 ± 1.58 (n=4) | 74.32 ± 4.76 (n=4) | 57.31 ± 2.87 (n=4) |
| appnp+gate | 88.29 ± 0.25 (n=4) | 89.52 ± 0.46 (n=4) | 74.95 ± 3.74 (n=4) | 56.92 ± 2.08 (n=4) |
| gat | 81.29 ± 1.29 (n=4) | 84.79 ± 0.95 (n=4) | 64.81 ± 6.68 (n=4) | 41.56 ± 3.48 (n=4) |
| gcn | 83.20 ± 1.68 (n=2) | 86.13 ± 10.79 (n=2) | 65.09 ± 33.20 (n=2) | 43.90 ± 15.56 (n=2) |
| gcn+cosine | 86.42 ± 7.42 (n=2) | 87.06 ± 3.56 (n=2) | 73.01 ± 24.71 (n=2) | 55.27 ± 5.94 (n=2) |
| gcn+gate | 88.66 ± 0.15 (n=2) | 87.69 ± 4.13 (n=2) | 73.31 ± 31.01 (n=2) | 53.81 ± 15.78 (n=2) |
| nhdp | 83.25 ± 7.68 (n=2) | 83.54 ± 6.66 (n=2) | 64.80 ± 38.11 (n=2) | 46.25 ± 11.02 (n=2) |
| nhdp-published | 79.94 ± 0.97 (n=6) | 79.55 ± 0.95 (n=6) | 66.31 ± 2.53 (n=6) | 49.32 ± 1.62 (n=6) |
| sgc | 75.87 ± 1.72 (n=6) | 79.53 ± 0.76 (n=6) | 60.18 ± 3.80 (n=6) | 35.23 ± 3.28 (n=6) |
| sgc+cosine | 79.89 ± 1.28 (n=6) | 82.63 ± 0.92 (n=6) | 64.27 ± 3.27 (n=6) | 40.22 ± 1.87 (n=6) |
| sgc+gate | 82.94 ± 1.05 (n=6) | 85.46 ± 0.61 (n=6) | 66.25 ± 3.39 (n=6) | 43.09 ± 2.86 (n=6) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 98ed7e74b979 | tag+community_size=10 | nhdp | nhdp-published | 2 | 0 |
| 6d807ee0d84e | tag+community_size=10 | gcnii | gcnii+gate | 16 | 0 |
| 56dc8eb18ea0 | tag+community_size=10 | gcn | gcn+gate | 2 | 0 |
| 86d323159699 | tag+community_size=10 | gcnii | gcnii+cosine | 16 | 0 |
| 4319efe46653 | tag+community_size=10 | sgc | sgc+cosine | 4 | 0 |
| 5ebb1ddcd2de | tag+community_size=10 | gcn | gcn+cosine | 2 | 0 |
| bdf9db92ba29 | tag+community_size=10 | appnp | appnp | 8 | 0 |
| 234113c6e01a | tag+community_size=10 | gcnii | gcnii | 8 | 0 |
| 3157bde9f995 | tag+community_size=10 | gcn | gcn | 2 | 0 |
| f3aa0e6d3343 | tag+community_size=10 | gat | gat | 2 | 0 |
| 023d838a4823 | tag+community_size=10 | mlp | mlp | 2 | 0 |
| c90cfc7c9832 | tag+community_size=10 | nhdp | nhdp | 2 | 1 |
| a0ee15c994d2 | tag+community_size=10 | appnp | appnp+gate | 8 | 1 |
| f85b610c92f7 | tag+community_size=10 | gcnii | gcnii+gate | 16 | 1 |
| f752ad3f7fd1 | tag+community_size=10 | sgc | sgc+gate | 4 | 1 |
| 45994205c912 | tag+community_size=10 | gcnii | gcnii+cosine | 16 | 1 |
| 099cff6319c5 | tag+community_size=10 | gcn | gcn+cosine | 2 | 1 |
| d700a7f42767 | tag+community_size=10 | gcnii | gcnii | 8 | 1 |
| db97b17217a7 | tag+community_size=10 | sgc | sgc | 2 | 1 |
| 5f0eb4b3f73b | tag+community_size=10 | gcn | gcn | 2 | 1 |
| 5acfc7a42748 | tag+community_size=10 | gat | gat | 2 | 1 |
| 62c8b271764e | tag+community_size=10 | mlp | mlp | 2 | 1 |
| 973e09aa72cb | tag+community_size=10 | nhdp | nhdp | 2 | 2 |
| d00d33ab664f | tag+community_size=10 | appnp | appnp+gate | 8 | 2 |
| 20defce05c14 | tag+community_size=10 | gcnii | gcnii+gate | 16 | 2 |
| 08cd6631a0ca | tag+community_size=10 | gcn | gcn+gate | 2 | 2 |
| cc53f1490db3 | tag+community_size=10 | appnp | appnp+cosine | 8 | 2 |
| aac8cd212307 | tag+community_size=10 | gcnii | gcnii+cosine | 16 | 2 |
| 7847db2f3d87 | tag+community_size=10 | sgc | sgc+cosine | 4 | 2 |
| 3cd336793289 | tag+community_size=10 | gcnii | gcnii | 8 | 2 |
| e4525792f6ec | tag+community_size=10 | gcn | gcn | 2 | 2 |
| 592c76676d4c | tag+community_size=10 | mlp | mlp | 2 | 2 |
| bfd76cf77c71 | tag+community_size=10 | nhdp | nhdp-published | 2 | 3 |
| b908fa320435 | tag+community_size=10 | nhdp | nhdp | 2 | 3 |
| 24d5ab01c6a0 | tag+community_size=10 | appnp | appnp+gate | 8 | 3 |
| 4756060d771c | tag+community_size=10 | gcnii | gcnii+gate | 16 | 3 |
| e4d824f5c430 | tag+community_size=10 | gcn | gcn+gate | 2 | 3 |
| faa20068c1ab | tag+community_size=10 | appnp | appnp+cosine | 8 | 3 |
| 4091b93d411f | tag+community_size=10 | gcnii | gcnii+cosine | 16 | 3 |
| 532d93928f2d | tag+community_size=10 | gcn | gcn+cosine | 2 | 3 |
| d09e0988179e | tag+community_size=10 | appnp | appnp | 8 | 3 |
| 759e95a90e04 | tag+community_size=10 | gcnii | gcnii | 8 | 3 |
| 8f00ba8016d2 | tag+community_size=10 | sgc | sgc | 2 | 3 |
| 5d5c26846224 | tag+community_size=10 | mlp | mlp | 2 | 3 |
| 253b1ff621d7 | tag+community_size=10 | nhdp | nhdp | 2 | 4 |
| 5a93a25c281a | tag+community_size=10 | gcnii | gcnii+gate | 16 | 4 |
| dd21e87be015 | tag+community_size=10 | sgc | sgc+gate | 4 | 4 |
| dd8fb39b8524 | tag+community_size=10 | gcn | gcn+gate | 2 | 4 |
| f00a6fe64442 | tag+community_size=10 | appnp | appnp+cosine | 8 | 4 |
| 93391806bbd7 | tag+community_size=10 | gcnii | gcnii+cosine | 16 | 4 |
| 26d3bf19ba3c | tag+community_size=10 | gcn | gcn+cosine | 2 | 4 |
| 77fd2bdfe125 | tag+community_size=10 | appnp | appnp | 8 | 4 |
| 09a25bc7b5d2 | tag+community_size=10 | gcnii | gcnii | 8 | 4 |
| 47bca1f13aef | tag+community_size=10 | gcn | gcn | 2 | 4 |
| e1e7cd5233e3 | tag+community_size=10 | gat | gat | 2 | 4 |
| 55cccfc682c0 | tag+community_size=10 | mlp | mlp | 2 | 4 |
| 0be3835d8c35 | tag+community_size=10 | nhdp | nhdp-published | 2 | 5 |
| f3208e6e6b75 | tag+community_size=10 | gcnii | gcnii+gate | 16 | 5 |
| efec4f40b4d6 | tag+community_size=10 | gcn | gcn+gate | 2 | 5 |
| 5c5bd8096c97 | tag+community_size=10 | gcnii | gcnii+cosine | 16 | 5 |
| c935b041ee59 | tag+community_size=10 | sgc | sgc+cosine | 4 | 5 |
| 91bb978f9161 | tag+community_size=10 | gcn | gcn+cosine | 2 | 5 |
| 51119064b36c | tag+community_size=10 | appnp | appnp | 8 | 5 |
| 0438f4ca7c28 | tag+community_size=10 | gcnii | gcnii | 8 | 5 |
| c99876a3d1fd | tag+community_size=10 | gcn | gcn | 2 | 5 |
| 2d48db7c9e9e | tag+community_size=10 | gat | gat | 2 | 5 |
| f678d5d1f4b0 | tag+community_size=10 | mlp | mlp | 2 | 5 |
| bfb1a35f464f | tag+community_size=10 | nhdp | nhdp | 2 | 6 |
| 0eda395f63bf | tag+community_size=10 | appnp | appnp+gate | 8 | 6 |
| 111682418e73 | tag+community_size=10 | gcnii | gcnii+gate | 16 | 6 |
| 63456f4105e8 | tag+community_size=10 | sgc | sgc+gate | 4 | 6 |
| 088c6c652d69 | tag+community_size=10 | gcnii | gcnii+cosine | 16 | 6 |
| 023da663b5a0 | tag+community_size=10 | gcn | gcn+cosine | 2 | 6 |
| 7d35a3921b42 | tag+community_size=10 | gcnii | gcnii | 8 | 6 |
| 10ee4495e0b7 | tag+community_size=10 | sgc | sgc | 2 | 6 |
| e4087b0a2bed | tag+community_size=10 | gcn | gcn | 2 | 6 |
| 9e50c076d51e | tag+community_size=10 | gat | gat | 2 | 6 |
| b720b9087761 | tag+community_size=10 | mlp | mlp | 2 | 6 |
| eec097cc59d6 | tag+community_size=10 | nhdp | nhdp | 2 | 7 |
| 413e718a15da | tag+community_size=10 | appnp | appnp+gate | 8 | 7 |
| 9dc12c18aa8a | tag+community_size=10 | gcnii | gcnii+gate | 16 | 7 |
| caf571405294 | tag+community_size=10 | gcn | gcn+gate | 2 | 7 |
| da64e798f018 | tag+community_size=10 | appnp | appnp+cosine | 8 | 7 |
| ec62e81e20cc | tag+community_size=10 | gcnii | gcnii+cosine | 16 | 7 |
| 20063fffd2fe | tag+community_size=10 | sgc | sgc+cosine | 4 | 7 |
| b8a629f13909 | tag+community_size=10 | gcnii | gcnii | 8 | 7 |
| a1aef99bc713 | tag+community_size=10 | gcn | gcn | 2 | 7 |
| d9812a1a8e1c | tag+community_size=10 | mlp | mlp | 2 | 7 |
| 0687e6b6d210 | tag+community_size=10 | nhdp | nhdp-published | 2 | 8 |
| b8b58653b387 | tag+community_size=10 | nhdp | nhdp | 2 | 8 |
| 169b5e91ff76 | tag+community_size=10 | appnp | appnp+gate | 8 | 8 |
| 488a4f868f70 | tag+community_size=10 | gcnii | gcnii+gate | 16 | 8 |
| fd73a5f764ea | tag+community_size=10 | gcn | gcn+gate | 2 | 8 |
| b5f140a509e9 | tag+community_size=10 | appnp | appnp+cosine | 8 | 8 |
| 7603fab8a99b | tag+community_size=10 | gcnii | gcnii+cosine | 16 | 8 |
| 898a23afb6e5 | tag+community_size=10 | gcn | gcn+cosine | 2 | 8 |
| 5b7ac016259c | tag+community_size=10 | appnp | appnp | 8 | 8 |
| 2675e90d6163 | tag+community_size=10 | gcnii | gcnii | 8 | 8 |
| 5e15623d1436 | tag+community_size=10 | sgc | sgc | 2 | 8 |
| c3f2ec3ba48d | tag+community_size=10 | mlp | mlp | 2 | 8 |
| c4059d12ceb4 | tag+community_size=10 | nhdp | nhdp | 2 | 9 |
| 4313186be8f4 | tag+community_size=10 | gcnii | gcnii+gate | 16 | 9 |
| 05fbef147da6 | tag+community_size=10 | sgc | sgc+gate | 4 | 9 |
| 0962d3166e82 | tag+community_size=10 | gcn | gcn+gate | 2 | 9 |
| 5cc83b46374a | tag+community_size=10 | appnp | appnp+cosine | 8 | 9 |
| b6d87d0f558b | tag+community_size=10 | gcnii | gcnii+cosine | 16 | 9 |
| bf9cb5d00f59 | tag+community_size=10 | gcn | gcn+cosine | 2 | 9 |
| ee48f6d0ff88 | tag+community_size=10 | appnp | appnp | 8 | 9 |
| 48ca90e33d9c | tag+community_size=10 | gcnii | gcnii | 8 | 9 |
| aa87023bc3dc | tag+community_size=10 | gcn | gcn | 2 | 9 |
| e8c3819d0f20 | tag+community_size=10 | gat | gat | 2 | 9 |
| 0afb65e58fcf | tag+community_size=10 | mlp | mlp | 2 | 9 |
| cdc89db3b0f5 | tag+community_size=30 | nhdp | nhdp-published | 2 | 0 |
| ef2d34f532ad | tag+community_size=30 | gcnii | gcnii+gate | 16 | 0 |
| 4bbfe4fd8cda | tag+community_size=30 | gcn | gcn+gate | 2 | 0 |
| bb16da91570f | tag+community_size=30 | gcnii | gcnii+cosine | 16 | 0 |
| 361109d6921b | tag+community_size=30 | sgc | sgc+cosine | 4 | 0 |
| 281a32077078 | tag+community_size=30 | gcn | gcn+cosine | 2 | 0 |
| 4ab94cf268b9 | tag+community_size=30 | appnp | appnp | 8 | 0 |
| 280963b53a67 | tag+community_size=30 | gcnii | gcnii | 8 | 0 |
| a43da52187ea | tag+community_size=30 | gcn | gcn | 2 | 0 |
| 11052184f30f | tag+community_size=30 | gat | gat | 2 | 0 |
| ee382cc180e8 | tag+community_size=30 | mlp | mlp | 2 | 0 |
| 908af5d78876 | tag+community_size=30 | nhdp | nhdp | 2 | 1 |
| ecf9a1ae5eb4 | tag+community_size=30 | appnp | appnp+gate | 8 | 1 |
| 0be2ce75c0ff | tag+community_size=30 | gcnii | gcnii+gate | 16 | 1 |
| f5261f310125 | tag+community_size=30 | sgc | sgc+gate | 4 | 1 |
| 18cb98b32a93 | tag+community_size=30 | gcnii | gcnii+cosine | 16 | 1 |
| bb9772446762 | tag+community_size=30 | gcn | gcn+cosine | 2 | 1 |
| f2f5e99c3d2c | tag+community_size=30 | gcnii | gcnii | 8 | 1 |
| 87ed17bf24a9 | tag+community_size=30 | sgc | sgc | 2 | 1 |
| 5726dbdeecf0 | tag+community_size=30 | gcn | gcn | 2 | 1 |
| f16185453d06 | tag+community_size=30 | gat | gat | 2 | 1 |
| 38c493625c18 | tag+community_size=30 | mlp | mlp | 2 | 1 |
| e4b814f1d0dd | tag+community_size=30 | nhdp | nhdp | 2 | 2 |
| 3064c76c3851 | tag+community_size=30 | appnp | appnp+gate | 8 | 2 |
| 40e7e7fbfbb9 | tag+community_size=30 | gcnii | gcnii+gate | 16 | 2 |
| 37f7d9fb971a | tag+community_size=30 | gcn | gcn+gate | 2 | 2 |
| b7a05d522717 | tag+community_size=30 | appnp | appnp+cosine | 8 | 2 |
| 5ee2cc76d226 | tag+community_size=30 | gcnii | gcnii+cosine | 16 | 2 |
| 4528d9b5e64d | tag+community_size=30 | sgc | sgc+cosine | 4 | 2 |
| 6a91698c0108 | tag+community_size=30 | gcnii | gcnii | 8 | 2 |
| 8515708c215e | tag+community_size=30 | gcn | gcn | 2 | 2 |
| d4572f7ea285 | tag+community_size=30 | mlp | mlp | 2 | 2 |
| 0f2e710e97ce | tag+community_size=30 | nhdp | nhdp-published | 2 | 3 |
| 7fe24f6fbeb9 | tag+community_size=30 | nhdp | nhdp | 2 | 3 |
| 6c11356c143e | tag+community_size=30 | appnp | appnp+gate | 8 | 3 |
| 564560a186c0 | tag+community_size=30 | gcnii | gcnii+gate | 16 | 3 |
| c780121f4622 | tag+community_size=30 | gcn | gcn+gate | 2 | 3 |
| 663d6bf3baaa | tag+community_size=30 | appnp | appnp+cosine | 8 | 3 |
| 755430ed4fb7 | tag+community_size=30 | gcnii | gcnii+cosine | 16 | 3 |
| 3f2f5391427a | tag+community_size=30 | gcn | gcn+cosine | 2 | 3 |
| 669d849be0ae | tag+community_size=30 | appnp | appnp | 8 | 3 |
| 8aeeb189f934 | tag+community_size=30 | gcnii | gcnii | 8 | 3 |
| 86f6923f37d6 | tag+community_size=30 | sgc | sgc | 2 | 3 |
| ccc86398eec5 | tag+community_size=30 | mlp | mlp | 2 | 3 |
| 8ffffa563b37 | tag+community_size=30 | nhdp | nhdp | 2 | 4 |
| 27a5ed75dfb0 | tag+community_size=30 | gcnii | gcnii+gate | 16 | 4 |
| f7772b82eadc | tag+community_size=30 | sgc | sgc+gate | 4 | 4 |
| a265dbbeaaa8 | tag+community_size=30 | gcn | gcn+gate | 2 | 4 |
| 4c5c2ee8953a | tag+community_size=30 | appnp | appnp+cosine | 8 | 4 |
| 254efcc953c4 | tag+community_size=30 | gcnii | gcnii+cosine | 16 | 4 |
| e8c8fd4438a5 | tag+community_size=30 | gcn | gcn+cosine | 2 | 4 |
| 2b317806233b | tag+community_size=30 | appnp | appnp | 8 | 4 |
| cc151eda8bf0 | tag+community_size=30 | gcnii | gcnii | 8 | 4 |
| 76d8362a70af | tag+community_size=30 | gcn | gcn | 2 | 4 |
| ea6512c72784 | tag+community_size=30 | gat | gat | 2 | 4 |
| 3ca3ecdaf160 | tag+community_size=30 | mlp | mlp | 2 | 4 |
| df9b9c31a847 | tag+community_size=30 | nhdp | nhdp-published | 2 | 5 |
| 7eb3f69d82c0 | tag+community_size=30 | gcnii | gcnii+gate | 16 | 5 |
| 21dce48f9005 | tag+community_size=30 | gcn | gcn+gate | 2 | 5 |
| c7ee2d77fb80 | tag+community_size=30 | gcnii | gcnii+cosine | 16 | 5 |
| 806f3fc7ce3b | tag+community_size=30 | sgc | sgc+cosine | 4 | 5 |
| de7497fc0a3c | tag+community_size=30 | gcn | gcn+cosine | 2 | 5 |
| d811cb5117c7 | tag+community_size=30 | appnp | appnp | 8 | 5 |
| 70b8ba00e2aa | tag+community_size=30 | gcnii | gcnii | 8 | 5 |
| b25c96536a79 | tag+community_size=30 | gcn | gcn | 2 | 5 |
| 81b6ed0d9926 | tag+community_size=30 | gat | gat | 2 | 5 |
| 412367f5a8ce | tag+community_size=30 | mlp | mlp | 2 | 5 |
| 968ddf6c7cb0 | tag+community_size=30 | nhdp | nhdp | 2 | 6 |
| 51ade44cf1c4 | tag+community_size=30 | appnp | appnp+gate | 8 | 6 |
| 771bf81dbb6f | tag+community_size=30 | gcnii | gcnii+gate | 16 | 6 |
| e68ab6635e2a | tag+community_size=30 | sgc | sgc+gate | 4 | 6 |
| 835a139b95e7 | tag+community_size=30 | gcnii | gcnii+cosine | 16 | 6 |
| d875875d894b | tag+community_size=30 | gcn | gcn+cosine | 2 | 6 |
| 162378e61322 | tag+community_size=30 | gcnii | gcnii | 8 | 6 |
| aebbc9638f60 | tag+community_size=30 | sgc | sgc | 2 | 6 |
| 62aec7f9683a | tag+community_size=30 | gcn | gcn | 2 | 6 |
| e3f79c91f894 | tag+community_size=30 | gat | gat | 2 | 6 |
| 3dd1068a7112 | tag+community_size=30 | mlp | mlp | 2 | 6 |
| 14c0446e3121 | tag+community_size=30 | nhdp | nhdp | 2 | 7 |
| fde837597a71 | tag+community_size=30 | appnp | appnp+gate | 8 | 7 |
| ca65a43bdce1 | tag+community_size=30 | gcnii | gcnii+gate | 16 | 7 |
| d057efc0a892 | tag+community_size=30 | gcn | gcn+gate | 2 | 7 |
| 7d8a91205bb8 | tag+community_size=30 | appnp | appnp+cosine | 8 | 7 |
| 4409021d01ff | tag+community_size=30 | gcnii | gcnii+cosine | 16 | 7 |
| aadb3529c82a | tag+community_size=30 | sgc | sgc+cosine | 4 | 7 |
| 576524773253 | tag+community_size=30 | gcnii | gcnii | 8 | 7 |
| 9936be2501c5 | tag+community_size=30 | gcn | gcn | 2 | 7 |
| 615929bb33fe | tag+community_size=30 | mlp | mlp | 2 | 7 |
| 146536cb9599 | tag+community_size=30 | nhdp | nhdp-published | 2 | 8 |
| f6dffd373bed | tag+community_size=30 | nhdp | nhdp | 2 | 8 |
| 7f450557974c | tag+community_size=30 | appnp | appnp+gate | 8 | 8 |
| 1de829ac4104 | tag+community_size=30 | gcnii | gcnii+gate | 16 | 8 |
| bd5d7f4e8648 | tag+community_size=30 | gcn | gcn+gate | 2 | 8 |
| 7276fc359254 | tag+community_size=30 | appnp | appnp+cosine | 8 | 8 |
| cee75a340b0f | tag+community_size=30 | gcnii | gcnii+cosine | 16 | 8 |
| 5d15abd28f92 | tag+community_size=30 | gcn | gcn+cosine | 2 | 8 |
| dbeb33088f99 | tag+community_size=30 | appnp | appnp | 8 | 8 |
| 499d68de3eb7 | tag+community_size=30 | gcnii | gcnii | 8 | 8 |
| a5d649d7fca2 | tag+community_size=30 | sgc | sgc | 2 | 8 |
| b37b10a036f4 | tag+community_size=30 | mlp | mlp | 2 | 8 |
| 282eb1c6e041 | tag+community_size=30 | nhdp | nhdp | 2 | 9 |
| 5a36f7683134 | tag+community_size=30 | gcnii | gcnii+gate | 16 | 9 |
| bbdb3d5f6880 | tag+community_size=30 | sgc | sgc+gate | 4 | 9 |
| a5a875d8694f | tag+community_size=30 | gcn | gcn+gate | 2 | 9 |
| 6f980a98f4a6 | tag+community_size=30 | appnp | appnp+cosine | 8 | 9 |
| 5d25eb68d243 | tag+community_size=30 | gcnii | gcnii+cosine | 16 | 9 |
| 6c0395d6081a | tag+community_size=30 | gcn | gcn+cosine | 2 | 9 |
| 37ec8393903a | tag+community_size=30 | appnp | appnp | 8 | 9 |
| bc9ab7bd7e5b | tag+community_size=30 | gcnii | gcnii | 8 | 9 |
| 1e47f8cef1cb | tag+community_size=30 | gcn | gcn | 2 | 9 |
| dc0c8b0e346f | tag+community_size=30 | gat | gat | 2 | 9 |
| 0aa5fd0cf6de | tag+community_size=30 | mlp | mlp | 2 | 9 |
| 347b57695b80 | tag+community_size=300 | nhdp | nhdp-published | 2 | 0 |
| 113b923ace46 | tag+community_size=300 | gcnii | gcnii+gate | 16 | 0 |
| 3369c240c008 | tag+community_size=300 | gcn | gcn+gate | 2 | 0 |
| 0a07bde82010 | tag+community_size=300 | gcnii | gcnii+cosine | 16 | 0 |
| 0b0409775694 | tag+community_size=300 | sgc | sgc+cosine | 4 | 0 |
| c3517f54276f | tag+community_size=300 | gcn | gcn+cosine | 2 | 0 |
| c3f07baf4a8f | tag+community_size=300 | appnp | appnp | 8 | 0 |
| 5e2a4eedf349 | tag+community_size=300 | gcnii | gcnii | 8 | 0 |
| b68be412cd21 | tag+community_size=300 | gcn | gcn | 2 | 0 |
| 010383234abf | tag+community_size=300 | gat | gat | 2 | 0 |
| 8e1da1f96244 | tag+community_size=300 | mlp | mlp | 2 | 0 |
| 11dc95b076a1 | tag+community_size=300 | nhdp | nhdp | 2 | 1 |
| d696bf38abba | tag+community_size=300 | appnp | appnp+gate | 8 | 1 |
| 1536c8f47106 | tag+community_size=300 | gcnii | gcnii+gate | 16 | 1 |
| df84226777cd | tag+community_size=300 | sgc | sgc+gate | 4 | 1 |
| 411da22b6235 | tag+community_size=300 | gcnii | gcnii+cosine | 16 | 1 |
| 73bdf1af5ef0 | tag+community_size=300 | gcn | gcn+cosine | 2 | 1 |
| 06a31fb7ecc4 | tag+community_size=300 | gcnii | gcnii | 8 | 1 |
| 00f428f8e6dc | tag+community_size=300 | sgc | sgc | 2 | 1 |
| 1b84cc249268 | tag+community_size=300 | gcn | gcn | 2 | 1 |
| 6cfbf095a641 | tag+community_size=300 | gat | gat | 2 | 1 |
| 2141e9292ddf | tag+community_size=300 | mlp | mlp | 2 | 1 |
| d82b73bc0d50 | tag+community_size=300 | nhdp | nhdp | 2 | 2 |
| 25e0f3df610e | tag+community_size=300 | appnp | appnp+gate | 8 | 2 |
| f421316b811c | tag+community_size=300 | gcnii | gcnii+gate | 16 | 2 |
| 60d3bd9893a1 | tag+community_size=300 | gcn | gcn+gate | 2 | 2 |
| d226eb654ad6 | tag+community_size=300 | appnp | appnp+cosine | 8 | 2 |
| 5fcb5b7abaf4 | tag+community_size=300 | gcnii | gcnii+cosine | 16 | 2 |
| 71cc1f2f38d7 | tag+community_size=300 | sgc | sgc+cosine | 4 | 2 |
| 90ced89455f9 | tag+community_size=300 | gcnii | gcnii | 8 | 2 |
| c18e20a377d6 | tag+community_size=300 | gcn | gcn | 2 | 2 |
| 3e58905fc4e2 | tag+community_size=300 | mlp | mlp | 2 | 2 |
| 580600f6fbac | tag+community_size=300 | nhdp | nhdp-published | 2 | 3 |
| d2dd4c1fec59 | tag+community_size=300 | nhdp | nhdp | 2 | 3 |
| f8c70722200c | tag+community_size=300 | appnp | appnp+gate | 8 | 3 |
| a633039d4d37 | tag+community_size=300 | gcnii | gcnii+gate | 16 | 3 |
| db27cde996f7 | tag+community_size=300 | gcn | gcn+gate | 2 | 3 |
| 2653eb557cc6 | tag+community_size=300 | appnp | appnp+cosine | 8 | 3 |
| 2f0507683179 | tag+community_size=300 | gcnii | gcnii+cosine | 16 | 3 |
| 582f31cbeb36 | tag+community_size=300 | gcn | gcn+cosine | 2 | 3 |
| 9f97534bb882 | tag+community_size=300 | appnp | appnp | 8 | 3 |
| 2fce64aa5935 | tag+community_size=300 | gcnii | gcnii | 8 | 3 |
| e9e38d0d06ed | tag+community_size=300 | sgc | sgc | 2 | 3 |
| ebbc23c5244e | tag+community_size=300 | mlp | mlp | 2 | 3 |
| 9961da5e4cc9 | tag+community_size=300 | nhdp | nhdp | 2 | 4 |
| 5fa6d393245f | tag+community_size=300 | gcnii | gcnii+gate | 16 | 4 |
| 47cbb3645d84 | tag+community_size=300 | sgc | sgc+gate | 4 | 4 |
| aa08e86f8ce4 | tag+community_size=300 | gcn | gcn+gate | 2 | 4 |
| 5825181f5baa | tag+community_size=300 | appnp | appnp+cosine | 8 | 4 |
| 177eae7bf3fa | tag+community_size=300 | gcnii | gcnii+cosine | 16 | 4 |
| b9fbcc3cd2f1 | tag+community_size=300 | gcn | gcn+cosine | 2 | 4 |
| b5b69d6fd3b7 | tag+community_size=300 | appnp | appnp | 8 | 4 |
| 9e0e8f00b417 | tag+community_size=300 | gcnii | gcnii | 8 | 4 |
| f4eb751b5f77 | tag+community_size=300 | gcn | gcn | 2 | 4 |
| 8d7e06768fc9 | tag+community_size=300 | gat | gat | 2 | 4 |
| 5b410178785a | tag+community_size=300 | mlp | mlp | 2 | 4 |
| 16aff58ea611 | tag+community_size=300 | nhdp | nhdp-published | 2 | 5 |
| a908434e17b6 | tag+community_size=300 | gcnii | gcnii+gate | 16 | 5 |
| 5cd0b2d456ef | tag+community_size=300 | gcn | gcn+gate | 2 | 5 |
| 7288dddd4a4b | tag+community_size=300 | gcnii | gcnii+cosine | 16 | 5 |
| 75b8bc1363a5 | tag+community_size=300 | sgc | sgc+cosine | 4 | 5 |
| 73da100e8df0 | tag+community_size=300 | gcn | gcn+cosine | 2 | 5 |
| ffd7eccf0629 | tag+community_size=300 | appnp | appnp | 8 | 5 |
| 0e6481217a63 | tag+community_size=300 | gcnii | gcnii | 8 | 5 |
| 81ff8285cb41 | tag+community_size=300 | gcn | gcn | 2 | 5 |
| f99a83a69ecb | tag+community_size=300 | gat | gat | 2 | 5 |
| e53b9b2b36cc | tag+community_size=300 | mlp | mlp | 2 | 5 |
| cfaeaa7b1c29 | tag+community_size=300 | nhdp | nhdp | 2 | 6 |
| 8fe3282ad2bd | tag+community_size=300 | appnp | appnp+gate | 8 | 6 |
| f3b4945c3469 | tag+community_size=300 | gcnii | gcnii+gate | 16 | 6 |
| aad8fb5586ae | tag+community_size=300 | sgc | sgc+gate | 4 | 6 |
| 6857e22ddb8a | tag+community_size=300 | gcnii | gcnii+cosine | 16 | 6 |
| 654f9ba83c81 | tag+community_size=300 | gcn | gcn+cosine | 2 | 6 |
| c2ec5603bc86 | tag+community_size=300 | gcnii | gcnii | 8 | 6 |
| e45b03924e97 | tag+community_size=300 | sgc | sgc | 2 | 6 |
| a4c66c0fca18 | tag+community_size=300 | gcn | gcn | 2 | 6 |
| 7ed2f02c3138 | tag+community_size=300 | gat | gat | 2 | 6 |
| f62ff5233282 | tag+community_size=300 | mlp | mlp | 2 | 6 |
| 93863cd436bb | tag+community_size=300 | nhdp | nhdp | 2 | 7 |
| 2fa18b29cd19 | tag+community_size=300 | appnp | appnp+gate | 8 | 7 |
| e00c52a18864 | tag+community_size=300 | gcnii | gcnii+gate | 16 | 7 |
| 124e93dda77c | tag+community_size=300 | gcn | gcn+gate | 2 | 7 |
| af5ca35a5f92 | tag+community_size=300 | appnp | appnp+cosine | 8 | 7 |
| 16c73de36437 | tag+community_size=300 | gcnii | gcnii+cosine | 16 | 7 |
| f3add9c3f7ba | tag+community_size=300 | sgc | sgc+cosine | 4 | 7 |
| dbbc8d735c85 | tag+community_size=300 | gcnii | gcnii | 8 | 7 |
| 2263aae5367c | tag+community_size=300 | gcn | gcn | 2 | 7 |
| fcb79653aa6d | tag+community_size=300 | mlp | mlp | 2 | 7 |
| 68d2512953ea | tag+community_size=300 | nhdp | nhdp-published | 2 | 8 |
| a101ff65d657 | tag+community_size=300 | nhdp | nhdp | 2 | 8 |
| 6ba854dc6fed | tag+community_size=300 | appnp | appnp+gate | 8 | 8 |
| 3abc6a2d6086 | tag+community_size=300 | gcnii | gcnii+gate | 16 | 8 |
| 82959232e495 | tag+community_size=300 | gcn | gcn+gate | 2 | 8 |
| 6033145ec42d | tag+community_size=300 | appnp | appnp+cosine | 8 | 8 |
| dcd52c7c29f6 | tag+community_size=300 | gcnii | gcnii+cosine | 16 | 8 |
| a46c176a2c10 | tag+community_size=300 | gcn | gcn+cosine | 2 | 8 |
| 32601513d18e | tag+community_size=300 | appnp | appnp | 8 | 8 |
| 21650ed4da18 | tag+community_size=300 | gcnii | gcnii | 8 | 8 |
| beb844e4a092 | tag+community_size=300 | sgc | sgc | 2 | 8 |
| b6d19af37909 | tag+community_size=300 | mlp | mlp | 2 | 8 |
| 2606858d6bbd | tag+community_size=300 | nhdp | nhdp | 2 | 9 |
| d5225b4f2e3d | tag+community_size=300 | gcnii | gcnii+gate | 16 | 9 |
| 8dde2965bca6 | tag+community_size=300 | sgc | sgc+gate | 4 | 9 |
| 61e0f7f04b22 | tag+community_size=300 | gcn | gcn+gate | 2 | 9 |
| 4209be1a8dd9 | tag+community_size=300 | appnp | appnp+cosine | 8 | 9 |
| 9d8394250553 | tag+community_size=300 | gcnii | gcnii+cosine | 16 | 9 |
| 35b1d572a746 | tag+community_size=300 | gcn | gcn+cosine | 2 | 9 |
| 86c1ea79512c | tag+community_size=300 | appnp | appnp | 8 | 9 |
| 43f86d3f4d0f | tag+community_size=300 | gcnii | gcnii | 8 | 9 |
| e716d87b370d | tag+community_size=300 | gcn | gcn | 2 | 9 |
| cea46bb98a7e | tag+community_size=300 | gat | gat | 2 | 9 |
| 3f57b51b3743 | tag+community_size=300 | mlp | mlp | 2 | 9 |
| f5beed6607e6 | tag+community_size=1000 | nhdp | nhdp-published | 2 | 0 |
| d30d6e7ced2b | tag+community_size=1000 | gcnii | gcnii+gate | 16 | 0 |
| 4a5be2ee8fb8 | tag+community_size=1000 | gcn | gcn+gate | 2 | 0 |
| ecd8ddc9ac8c | tag+community_size=1000 | gcnii | gcnii+cosine | 16 | 0 |
| 10ad37947054 | tag+community_size=1000 | sgc | sgc+cosine | 4 | 0 |
| 473e8d426adf | tag+community_size=1000 | gcn | gcn+cosine | 2 | 0 |
| 20738a94865f | tag+community_size=1000 | appnp | appnp | 8 | 0 |
| 17944fa1a733 | tag+community_size=1000 | gcnii | gcnii | 8 | 0 |
| 7e4e5c4055b8 | tag+community_size=1000 | gcn | gcn | 2 | 0 |
| 33b9b383af61 | tag+community_size=1000 | gat | gat | 2 | 0 |
| c2a52bbb5379 | tag+community_size=1000 | mlp | mlp | 2 | 0 |
| 71e363250bc5 | tag+community_size=1000 | nhdp | nhdp | 2 | 1 |
| e0077c650426 | tag+community_size=1000 | appnp | appnp+gate | 8 | 1 |
| f435ba3e6875 | tag+community_size=1000 | gcnii | gcnii+gate | 16 | 1 |
| a02c66c7fee5 | tag+community_size=1000 | sgc | sgc+gate | 4 | 1 |
| e0ab259c5064 | tag+community_size=1000 | gcnii | gcnii+cosine | 16 | 1 |
| c2d767813df0 | tag+community_size=1000 | gcn | gcn+cosine | 2 | 1 |
| bde1611bed40 | tag+community_size=1000 | gcnii | gcnii | 8 | 1 |
| 96ff19d38534 | tag+community_size=1000 | sgc | sgc | 2 | 1 |
| 8d662bbe4857 | tag+community_size=1000 | gcn | gcn | 2 | 1 |
| 3977f0839977 | tag+community_size=1000 | gat | gat | 2 | 1 |
| 81d360b4eb4f | tag+community_size=1000 | mlp | mlp | 2 | 1 |
| d194820f9080 | tag+community_size=1000 | nhdp | nhdp | 2 | 2 |
| 927d741b8f8d | tag+community_size=1000 | appnp | appnp+gate | 8 | 2 |
| 52787b90e6d1 | tag+community_size=1000 | gcnii | gcnii+gate | 16 | 2 |
| 0af9f9023e0a | tag+community_size=1000 | gcn | gcn+gate | 2 | 2 |
| aefe89251ffc | tag+community_size=1000 | appnp | appnp+cosine | 8 | 2 |
| 197ae1825604 | tag+community_size=1000 | gcnii | gcnii+cosine | 16 | 2 |
| 4a2f15317f95 | tag+community_size=1000 | sgc | sgc+cosine | 4 | 2 |
| 8cda21e5aa81 | tag+community_size=1000 | gcnii | gcnii | 8 | 2 |
| eac20d8ff42d | tag+community_size=1000 | gcn | gcn | 2 | 2 |
| 47f20fc2e5a5 | tag+community_size=1000 | mlp | mlp | 2 | 2 |
| df724f953b91 | tag+community_size=1000 | nhdp | nhdp-published | 2 | 3 |
| 830b5e2dda2d | tag+community_size=1000 | nhdp | nhdp | 2 | 3 |
| 88a8ee03d693 | tag+community_size=1000 | appnp | appnp+gate | 8 | 3 |
| 6cbfbc3be444 | tag+community_size=1000 | gcnii | gcnii+gate | 16 | 3 |
| ab95960a8fa4 | tag+community_size=1000 | gcn | gcn+gate | 2 | 3 |
| 30eeced5e0eb | tag+community_size=1000 | appnp | appnp+cosine | 8 | 3 |
| 73f3d9fd5f97 | tag+community_size=1000 | gcnii | gcnii+cosine | 16 | 3 |
| 34816737c6c8 | tag+community_size=1000 | gcn | gcn+cosine | 2 | 3 |
| c701db0fe5c4 | tag+community_size=1000 | appnp | appnp | 8 | 3 |
| 78a847dff691 | tag+community_size=1000 | gcnii | gcnii | 8 | 3 |
| e63ff4665db3 | tag+community_size=1000 | sgc | sgc | 2 | 3 |
| b8bced15c2e1 | tag+community_size=1000 | mlp | mlp | 2 | 3 |
| 06c6aa7ea504 | tag+community_size=1000 | nhdp | nhdp | 2 | 4 |
| 230186c5b454 | tag+community_size=1000 | gcnii | gcnii+gate | 16 | 4 |
| dad6803f3fb4 | tag+community_size=1000 | sgc | sgc+gate | 4 | 4 |
| 6cf84f76c6ae | tag+community_size=1000 | gcn | gcn+gate | 2 | 4 |
| 72619b16fd69 | tag+community_size=1000 | appnp | appnp+cosine | 8 | 4 |
| a2d9041fef13 | tag+community_size=1000 | gcnii | gcnii+cosine | 16 | 4 |
| 201b67d5acfe | tag+community_size=1000 | gcn | gcn+cosine | 2 | 4 |
| 02efa381ac8d | tag+community_size=1000 | appnp | appnp | 8 | 4 |
| 4a57b0237068 | tag+community_size=1000 | gcnii | gcnii | 8 | 4 |
| 1dd3fa5a22ce | tag+community_size=1000 | gcn | gcn | 2 | 4 |
| f90f52e762ad | tag+community_size=1000 | gat | gat | 2 | 4 |
| 8a8941f8da12 | tag+community_size=1000 | mlp | mlp | 2 | 4 |
| 260f2558d351 | tag+community_size=1000 | nhdp | nhdp-published | 2 | 5 |
| 86165a82ae77 | tag+community_size=1000 | gcnii | gcnii+gate | 16 | 5 |
| 017d69e36dac | tag+community_size=1000 | gcn | gcn+gate | 2 | 5 |
| e54601468a56 | tag+community_size=1000 | gcnii | gcnii+cosine | 16 | 5 |
| ba2fe5e0a9fa | tag+community_size=1000 | sgc | sgc+cosine | 4 | 5 |
| d11b66df6674 | tag+community_size=1000 | gcn | gcn+cosine | 2 | 5 |
| 4ce70f99f35e | tag+community_size=1000 | appnp | appnp | 8 | 5 |
| c45906260985 | tag+community_size=1000 | gcnii | gcnii | 8 | 5 |
| fd4adc7d1fb3 | tag+community_size=1000 | gcn | gcn | 2 | 5 |
| aa0b88ce3678 | tag+community_size=1000 | gat | gat | 2 | 5 |
| 1f117dcde32a | tag+community_size=1000 | mlp | mlp | 2 | 5 |
| 2dd2e7d4f355 | tag+community_size=1000 | nhdp | nhdp | 2 | 6 |
| 6d6b7ed9e951 | tag+community_size=1000 | appnp | appnp+gate | 8 | 6 |
| f02d4ec4e881 | tag+community_size=1000 | gcnii | gcnii+gate | 16 | 6 |
| 4b2542c2c589 | tag+community_size=1000 | sgc | sgc+gate | 4 | 6 |
| 64bd2346c3dc | tag+community_size=1000 | gcnii | gcnii+cosine | 16 | 6 |
| 1e1b00cbe7ab | tag+community_size=1000 | gcn | gcn+cosine | 2 | 6 |
| 32ef4a19a2d4 | tag+community_size=1000 | gcnii | gcnii | 8 | 6 |
| bad17c87cefa | tag+community_size=1000 | sgc | sgc | 2 | 6 |
| 871697f8215b | tag+community_size=1000 | gcn | gcn | 2 | 6 |
| 8fc0cf210673 | tag+community_size=1000 | gat | gat | 2 | 6 |
| 3c83d30b611b | tag+community_size=1000 | mlp | mlp | 2 | 6 |
| ab95da8e2384 | tag+community_size=1000 | nhdp | nhdp | 2 | 7 |
| faafba84c33f | tag+community_size=1000 | appnp | appnp+gate | 8 | 7 |
| df3dcebe1ab3 | tag+community_size=1000 | gcnii | gcnii+gate | 16 | 7 |
| 587a5bb2838c | tag+community_size=1000 | gcn | gcn+gate | 2 | 7 |
| c8a5a6b0c92b | tag+community_size=1000 | appnp | appnp+cosine | 8 | 7 |
| e411ad23ab0d | tag+community_size=1000 | gcnii | gcnii+cosine | 16 | 7 |
| af057936c608 | tag+community_size=1000 | sgc | sgc+cosine | 4 | 7 |
| 86cdd7f5e3da | tag+community_size=1000 | gcnii | gcnii | 8 | 7 |
| 8ecc930f2a94 | tag+community_size=1000 | gcn | gcn | 2 | 7 |
| 5cf4c2c7a396 | tag+community_size=1000 | mlp | mlp | 2 | 7 |
| f862a4bee78f | tag+community_size=1000 | nhdp | nhdp-published | 2 | 8 |
| cd63ffd3c30d | tag+community_size=1000 | nhdp | nhdp | 2 | 8 |
| 760a4a7ff965 | tag+community_size=1000 | appnp | appnp+gate | 8 | 8 |
| 76ec5cd1ff73 | tag+community_size=1000 | gcnii | gcnii+gate | 16 | 8 |
| 99373c942717 | tag+community_size=1000 | gcn | gcn+gate | 2 | 8 |
| 44f4a7ca27c2 | tag+community_size=1000 | appnp | appnp+cosine | 8 | 8 |
| bbd85200bfcf | tag+community_size=1000 | gcnii | gcnii+cosine | 16 | 8 |
| 90da111e5a4b | tag+community_size=1000 | gcn | gcn+cosine | 2 | 8 |
| ea2fbe9ffc8c | tag+community_size=1000 | appnp | appnp | 8 | 8 |
| 7121b0c2210f | tag+community_size=1000 | gcnii | gcnii | 8 | 8 |
| b5f1ca838956 | tag+community_size=1000 | sgc | sgc | 2 | 8 |
| 18626df4f07c | tag+community_size=1000 | mlp | mlp | 2 | 8 |
| b234a6523714 | tag+community_size=1000 | nhdp | nhdp | 2 | 9 |
| 0ba7256e9a74 | tag+community_size=1000 | gcnii | gcnii+gate | 16 | 9 |
| d5a3e5d5e242 | tag+community_size=1000 | sgc | sgc+gate | 4 | 9 |
| 5a9052437538 | tag+community_size=1000 | gcn | gcn+gate | 2 | 9 |
| 7c754d0e0e56 | tag+community_size=1000 | appnp | appnp+cosine | 8 | 9 |
| 3b8d1acfeec2 | tag+community_size=1000 | gcnii | gcnii+cosine | 16 | 9 |
| babc478b0123 | tag+community_size=1000 | gcn | gcn+cosine | 2 | 9 |
| 5443a5a87f46 | tag+community_size=1000 | appnp | appnp | 8 | 9 |
| b69c322bd3bc | tag+community_size=1000 | gcnii | gcnii | 8 | 9 |
| dc4335fd2320 | tag+community_size=1000 | gcn | gcn | 2 | 9 |
| b2fec56dd160 | tag+community_size=1000 | gat | gat | 2 | 9 |
| f6433767ee06 | tag+community_size=1000 | mlp | mlp | 2 | 9 |
