# tag_topics

Sweep `configs/tag_topics.toml`: 640 runs expected, 192 completed, 0 failed, 448 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 08528dcac7cd2615ffc73e2087b84b7cc06d1adc

## test (accuracy in %)

**test**

| tag | tag+topics_per_class=1 | tag+topics_per_class=2 | tag+topics_per_class=8 | tag+topics_per_class=16 |
|---|---|---|---|---|
| appnp | 90.90 ± 0.64 (n=2) | 88.73 ± 5.68 (n=2) | 79.81 ± 5.24 (n=2) | 68.43 ± 7.67 (n=2) |
| appnp+cosine | 90.55 ± 2.86 (n=2) | 90.17 ± 8.88 (n=2) | 80.25 ± 9.94 (n=2) | 68.59 ± 20.75 (n=2) |
| appnp+gate | 91.49 ± 1.75 (n=2) | 90.05 ± 11.75 (n=2) | 81.10 ± 11.09 (n=2) | 68.18 ± 26.38 (n=2) |
| gat | 87.20 ± 3.85 (n=2) | 83.34 ± 1.35 (n=2) | 73.13 ± 21.52 (n=2) | 59.83 ± 24.98 (n=2) |
| gcn | 87.69 ± 1.34 (n=4) | 85.27 ± 0.86 (n=4) | 74.29 ± 3.09 (n=4) | 61.86 ± 2.76 (n=4) |
| gcn+cosine | 90.22 ± 0.26 (n=4) | 88.16 ± 2.24 (n=4) | 76.69 ± 2.69 (n=4) | 64.21 ± 3.62 (n=4) |
| gcn+gate | 90.92 ± 0.35 (n=4) | 89.01 ± 1.16 (n=4) | 78.54 ± 1.04 (n=4) | 66.38 ± 3.86 (n=4) |
| nhdp | 88.04 ± 2.35 (n=4) | 86.03 ± 2.61 (n=4) | 69.63 ± 3.77 (n=4) | 56.06 ± 3.52 (n=4) |
| nhdp-published | 85.12 ± 1.30 (n=6) | 81.67 ± 1.43 (n=6) | 67.89 ± 3.94 (n=6) | 56.17 ± 1.56 (n=6) |
| sgc | 84.66 ± 0.89 (n=6) | 82.33 ± 1.38 (n=6) | 64.17 ± 2.32 (n=6) | 48.18 ± 2.63 (n=6) |
| sgc+cosine | 86.88 ± 0.97 (n=6) | 84.78 ± 1.43 (n=6) | 68.60 ± 1.83 (n=6) | 52.59 ± 2.63 (n=6) |
| sgc+gate | 88.61 ± 0.65 (n=6) | 86.37 ± 0.87 (n=6) | 71.23 ± 1.48 (n=6) | 55.90 ± 2.34 (n=6) |

## test_macro_f1 (macro-F1 in %)

**test_macro_f1**

| tag | tag+topics_per_class=1 | tag+topics_per_class=2 | tag+topics_per_class=8 | tag+topics_per_class=16 |
|---|---|---|---|---|
| appnp | 90.59 ± 1.84 (n=2) | 88.25 ± 5.72 (n=2) | 78.41 ± 8.47 (n=2) | 66.08 ± 7.82 (n=2) |
| appnp+cosine | 90.21 ± 2.56 (n=2) | 89.77 ± 11.73 (n=2) | 79.04 ± 17.54 (n=2) | 67.10 ± 19.26 (n=2) |
| appnp+gate | 91.48 ± 1.51 (n=2) | 89.26 ± 12.51 (n=2) | 79.63 ± 13.72 (n=2) | 65.96 ± 26.66 (n=2) |
| gat | 86.92 ± 2.08 (n=2) | 82.50 ± 2.01 (n=2) | 71.56 ± 28.27 (n=2) | 56.58 ± 28.89 (n=2) |
| gcn | 87.32 ± 1.56 (n=4) | 84.71 ± 0.90 (n=4) | 72.61 ± 2.97 (n=4) | 58.95 ± 1.99 (n=4) |
| gcn+cosine | 89.95 ± 0.26 (n=4) | 87.46 ± 2.77 (n=4) | 75.31 ± 2.99 (n=4) | 62.40 ± 3.24 (n=4) |
| gcn+gate | 90.68 ± 0.47 (n=4) | 88.46 ± 1.22 (n=4) | 76.95 ± 1.23 (n=4) | 63.83 ± 3.84 (n=4) |
| nhdp | 87.76 ± 2.21 (n=4) | 85.47 ± 3.01 (n=4) | 68.33 ± 3.74 (n=4) | 53.50 ± 5.19 (n=4) |
| nhdp-published | 84.76 ± 1.35 (n=6) | 80.92 ± 1.41 (n=6) | 66.79 ± 3.79 (n=6) | 53.91 ± 1.66 (n=6) |
| sgc | 84.19 ± 0.96 (n=6) | 81.64 ± 1.50 (n=6) | 62.21 ± 1.95 (n=6) | 46.00 ± 2.27 (n=6) |
| sgc+cosine | 86.53 ± 0.98 (n=6) | 83.93 ± 1.57 (n=6) | 66.88 ± 2.04 (n=6) | 50.42 ± 2.31 (n=6) |
| sgc+gate | 88.22 ± 0.72 (n=6) | 85.57 ± 0.86 (n=6) | 69.41 ± 1.34 (n=6) | 53.08 ± 1.99 (n=6) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| e9a06aec3a12 | tag+topics_per_class=1 | appnp | appnp+gate | 8 | 0 |
| 6de7aa043a95 | tag+topics_per_class=1 | gcnii | gcnii+gate | 16 | 0 |
| d4d0176acec7 | tag+topics_per_class=1 | sgc | sgc+gate | 4 | 0 |
| 7921187ae040 | tag+topics_per_class=1 | gcn | gcn+gate | 2 | 0 |
| 48cf08f8c35c | tag+topics_per_class=1 | gcnii | gcnii+cosine | 16 | 0 |
| e8a757898e20 | tag+topics_per_class=1 | appnp | appnp | 8 | 0 |
| 9854edba1f9b | tag+topics_per_class=1 | gcnii | gcnii | 8 | 0 |
| d60d365e8206 | tag+topics_per_class=1 | gcn | gcn | 2 | 0 |
| dbc63ac191d4 | tag+topics_per_class=1 | gat | gat | 2 | 0 |
| f94b76b13f37 | tag+topics_per_class=1 | mlp | mlp | 2 | 0 |
| 1c607c7a0ffe | tag+topics_per_class=1 | nhdp | nhdp-published | 2 | 1 |
| ee1640495ae0 | tag+topics_per_class=1 | nhdp | nhdp | 2 | 1 |
| be8a73a3e485 | tag+topics_per_class=1 | appnp | appnp+gate | 8 | 1 |
| d202b39cdbdf | tag+topics_per_class=1 | gcnii | gcnii+gate | 16 | 1 |
| 812143f68447 | tag+topics_per_class=1 | appnp | appnp+cosine | 8 | 1 |
| fac92b8e90dc | tag+topics_per_class=1 | gcnii | gcnii+cosine | 16 | 1 |
| a02abba51a1e | tag+topics_per_class=1 | sgc | sgc+cosine | 4 | 1 |
| dd0cc97a91db | tag+topics_per_class=1 | gcn | gcn+cosine | 2 | 1 |
| c876e54fe91c | tag+topics_per_class=1 | gcnii | gcnii | 8 | 1 |
| e66e9573271d | tag+topics_per_class=1 | gat | gat | 2 | 1 |
| 510bb24da522 | tag+topics_per_class=1 | mlp | mlp | 2 | 1 |
| b0a4ee56171c | tag+topics_per_class=1 | nhdp | nhdp | 2 | 2 |
| 1a741e0a3dbc | tag+topics_per_class=1 | appnp | appnp+gate | 8 | 2 |
| 3fb059ea2800 | tag+topics_per_class=1 | gcnii | gcnii+gate | 16 | 2 |
| b87af27b3881 | tag+topics_per_class=1 | sgc | sgc+gate | 4 | 2 |
| e3b49829c4e1 | tag+topics_per_class=1 | gcn | gcn+gate | 2 | 2 |
| a1f53181ecf1 | tag+topics_per_class=1 | appnp | appnp+cosine | 8 | 2 |
| dca8fe132afa | tag+topics_per_class=1 | gcnii | gcnii+cosine | 16 | 2 |
| 62cdc597c9e4 | tag+topics_per_class=1 | appnp | appnp | 8 | 2 |
| e17a6caf167b | tag+topics_per_class=1 | gcnii | gcnii | 8 | 2 |
| d9c679cde457 | tag+topics_per_class=1 | sgc | sgc | 2 | 2 |
| e9647ac13595 | tag+topics_per_class=1 | gcn | gcn | 2 | 2 |
| 10c7c0bcb28e | tag+topics_per_class=1 | mlp | mlp | 2 | 2 |
| 00daa4c48f56 | tag+topics_per_class=1 | appnp | appnp+gate | 8 | 3 |
| 9468dd25c6a2 | tag+topics_per_class=1 | gcnii | gcnii+gate | 16 | 3 |
| bbc90cd2ed4a | tag+topics_per_class=1 | gcn | gcn+gate | 2 | 3 |
| 08ca9023cde5 | tag+topics_per_class=1 | appnp | appnp+cosine | 8 | 3 |
| 28e3af7839be | tag+topics_per_class=1 | gcnii | gcnii+cosine | 16 | 3 |
| 06e774e8cf37 | tag+topics_per_class=1 | sgc | sgc+cosine | 4 | 3 |
| 19e4ae507d6c | tag+topics_per_class=1 | gcn | gcn+cosine | 2 | 3 |
| b8f365ec3f1d | tag+topics_per_class=1 | appnp | appnp | 8 | 3 |
| ec4325a28bcc | tag+topics_per_class=1 | gcnii | gcnii | 8 | 3 |
| 4895b4735640 | tag+topics_per_class=1 | gat | gat | 2 | 3 |
| 100a3cce31f5 | tag+topics_per_class=1 | mlp | mlp | 2 | 3 |
| 55e626f17a22 | tag+topics_per_class=1 | nhdp | nhdp-published | 2 | 4 |
| 208f39b5fcdf | tag+topics_per_class=1 | nhdp | nhdp | 2 | 4 |
| d89ab5512bda | tag+topics_per_class=1 | gcnii | gcnii+gate | 16 | 4 |
| 0870f4b75b51 | tag+topics_per_class=1 | appnp | appnp+cosine | 8 | 4 |
| 7edeff941c0a | tag+topics_per_class=1 | gcnii | gcnii+cosine | 16 | 4 |
| feef8329869b | tag+topics_per_class=1 | gcn | gcn+cosine | 2 | 4 |
| ef51dd1a9e4a | tag+topics_per_class=1 | appnp | appnp | 8 | 4 |
| 628a528fb53c | tag+topics_per_class=1 | gcnii | gcnii | 8 | 4 |
| 4ffce63a6a72 | tag+topics_per_class=1 | sgc | sgc | 2 | 4 |
| 9d82024fd686 | tag+topics_per_class=1 | gcn | gcn | 2 | 4 |
| 9ccfbc2ca355 | tag+topics_per_class=1 | gat | gat | 2 | 4 |
| aa846f1ea6c3 | tag+topics_per_class=1 | mlp | mlp | 2 | 4 |
| c23b9ee100b6 | tag+topics_per_class=1 | appnp | appnp+gate | 8 | 5 |
| 03f422e1ca28 | tag+topics_per_class=1 | gcnii | gcnii+gate | 16 | 5 |
| 82603602c417 | tag+topics_per_class=1 | sgc | sgc+gate | 4 | 5 |
| 14c17817c3fa | tag+topics_per_class=1 | gcn | gcn+gate | 2 | 5 |
| fd080907da5e | tag+topics_per_class=1 | gcnii | gcnii+cosine | 16 | 5 |
| c846ca3b106d | tag+topics_per_class=1 | appnp | appnp | 8 | 5 |
| 04d0589131e4 | tag+topics_per_class=1 | gcnii | gcnii | 8 | 5 |
| be257c035e07 | tag+topics_per_class=1 | gcn | gcn | 2 | 5 |
| babbfaf4afb0 | tag+topics_per_class=1 | gat | gat | 2 | 5 |
| b9f19aa5abc9 | tag+topics_per_class=1 | mlp | mlp | 2 | 5 |
| 805b6747727b | tag+topics_per_class=1 | nhdp | nhdp-published | 2 | 6 |
| 937286c0dffb | tag+topics_per_class=1 | nhdp | nhdp | 2 | 6 |
| 099f8b81a927 | tag+topics_per_class=1 | appnp | appnp+gate | 8 | 6 |
| f96ef8191064 | tag+topics_per_class=1 | gcnii | gcnii+gate | 16 | 6 |
| fbe96ba3fa26 | tag+topics_per_class=1 | appnp | appnp+cosine | 8 | 6 |
| 3ca32a40c02b | tag+topics_per_class=1 | gcnii | gcnii+cosine | 16 | 6 |
| 7d0c71cfb810 | tag+topics_per_class=1 | sgc | sgc+cosine | 4 | 6 |
| dc9e24446db5 | tag+topics_per_class=1 | gcn | gcn+cosine | 2 | 6 |
| 3e125fb357ca | tag+topics_per_class=1 | gcnii | gcnii | 8 | 6 |
| 6218556e7402 | tag+topics_per_class=1 | gat | gat | 2 | 6 |
| ef5c63a8bcea | tag+topics_per_class=1 | mlp | mlp | 2 | 6 |
| ba8a4690fee4 | tag+topics_per_class=1 | nhdp | nhdp | 2 | 7 |
| 7e715644d457 | tag+topics_per_class=1 | appnp | appnp+gate | 8 | 7 |
| d31be2d5f606 | tag+topics_per_class=1 | gcnii | gcnii+gate | 16 | 7 |
| 0d29fbee4488 | tag+topics_per_class=1 | sgc | sgc+gate | 4 | 7 |
| 6d82343fdd13 | tag+topics_per_class=1 | gcn | gcn+gate | 2 | 7 |
| 394a27661fe5 | tag+topics_per_class=1 | appnp | appnp+cosine | 8 | 7 |
| 0cda53cfac73 | tag+topics_per_class=1 | gcnii | gcnii+cosine | 16 | 7 |
| c3daa496321f | tag+topics_per_class=1 | appnp | appnp | 8 | 7 |
| c41905fadc82 | tag+topics_per_class=1 | gcnii | gcnii | 8 | 7 |
| e2d95a008f9c | tag+topics_per_class=1 | sgc | sgc | 2 | 7 |
| f676b874d4f6 | tag+topics_per_class=1 | gcn | gcn | 2 | 7 |
| 9193749f327f | tag+topics_per_class=1 | mlp | mlp | 2 | 7 |
| fe10034bf395 | tag+topics_per_class=1 | appnp | appnp+gate | 8 | 8 |
| ef6718b886e2 | tag+topics_per_class=1 | gcnii | gcnii+gate | 16 | 8 |
| b6db052ea7a7 | tag+topics_per_class=1 | gcn | gcn+gate | 2 | 8 |
| cea3a9a935bc | tag+topics_per_class=1 | appnp | appnp+cosine | 8 | 8 |
| b009b4de5bd5 | tag+topics_per_class=1 | gcnii | gcnii+cosine | 16 | 8 |
| daeb6fa5006d | tag+topics_per_class=1 | sgc | sgc+cosine | 4 | 8 |
| 88cc650fad06 | tag+topics_per_class=1 | gcn | gcn+cosine | 2 | 8 |
| b46ae29600df | tag+topics_per_class=1 | appnp | appnp | 8 | 8 |
| a1aa06348214 | tag+topics_per_class=1 | gcnii | gcnii | 8 | 8 |
| b60de82e58af | tag+topics_per_class=1 | gat | gat | 2 | 8 |
| 34698a429209 | tag+topics_per_class=1 | mlp | mlp | 2 | 8 |
| 90e320ee1278 | tag+topics_per_class=1 | nhdp | nhdp-published | 2 | 9 |
| 2e61e3f1e509 | tag+topics_per_class=1 | nhdp | nhdp | 2 | 9 |
| 4738b345304a | tag+topics_per_class=1 | gcnii | gcnii+gate | 16 | 9 |
| 65d1f546259b | tag+topics_per_class=1 | appnp | appnp+cosine | 8 | 9 |
| 136697e2c840 | tag+topics_per_class=1 | gcnii | gcnii+cosine | 16 | 9 |
| eb227a77f2a8 | tag+topics_per_class=1 | gcn | gcn+cosine | 2 | 9 |
| 6ce3a0e5cb5a | tag+topics_per_class=1 | appnp | appnp | 8 | 9 |
| 7d13232fb5ef | tag+topics_per_class=1 | gcnii | gcnii | 8 | 9 |
| bfb88bc37a9c | tag+topics_per_class=1 | sgc | sgc | 2 | 9 |
| dc5b2497b267 | tag+topics_per_class=1 | gcn | gcn | 2 | 9 |
| 03076e3d3c92 | tag+topics_per_class=1 | gat | gat | 2 | 9 |
| 3593995c0384 | tag+topics_per_class=1 | mlp | mlp | 2 | 9 |
| 378360c97233 | tag+topics_per_class=2 | appnp | appnp+gate | 8 | 0 |
| 02ff5315c2a5 | tag+topics_per_class=2 | gcnii | gcnii+gate | 16 | 0 |
| 94397ff9421b | tag+topics_per_class=2 | sgc | sgc+gate | 4 | 0 |
| 6c6bfd7bd821 | tag+topics_per_class=2 | gcn | gcn+gate | 2 | 0 |
| 8507ac8decd1 | tag+topics_per_class=2 | gcnii | gcnii+cosine | 16 | 0 |
| 577a0d0c88a4 | tag+topics_per_class=2 | appnp | appnp | 8 | 0 |
| fda5dc742dc8 | tag+topics_per_class=2 | gcnii | gcnii | 8 | 0 |
| 3aa19a9a4148 | tag+topics_per_class=2 | gcn | gcn | 2 | 0 |
| 1473d6f3f6ea | tag+topics_per_class=2 | gat | gat | 2 | 0 |
| 2abeb264f121 | tag+topics_per_class=2 | mlp | mlp | 2 | 0 |
| eff80c142aa2 | tag+topics_per_class=2 | nhdp | nhdp-published | 2 | 1 |
| 35c876d5b8a0 | tag+topics_per_class=2 | nhdp | nhdp | 2 | 1 |
| d1c82891e579 | tag+topics_per_class=2 | appnp | appnp+gate | 8 | 1 |
| f8fb2c14a3ff | tag+topics_per_class=2 | gcnii | gcnii+gate | 16 | 1 |
| c295035910fc | tag+topics_per_class=2 | appnp | appnp+cosine | 8 | 1 |
| 3180db4420ff | tag+topics_per_class=2 | gcnii | gcnii+cosine | 16 | 1 |
| a2a307ddc4bd | tag+topics_per_class=2 | sgc | sgc+cosine | 4 | 1 |
| f57a31814a5f | tag+topics_per_class=2 | gcn | gcn+cosine | 2 | 1 |
| 5fe0a8b47534 | tag+topics_per_class=2 | gcnii | gcnii | 8 | 1 |
| d026cd1905b2 | tag+topics_per_class=2 | gat | gat | 2 | 1 |
| 4ca2e37c7933 | tag+topics_per_class=2 | mlp | mlp | 2 | 1 |
| ce33dd4dbb30 | tag+topics_per_class=2 | nhdp | nhdp | 2 | 2 |
| cffe35a21a48 | tag+topics_per_class=2 | appnp | appnp+gate | 8 | 2 |
| 35c04fab9f13 | tag+topics_per_class=2 | gcnii | gcnii+gate | 16 | 2 |
| 151816caf9c2 | tag+topics_per_class=2 | sgc | sgc+gate | 4 | 2 |
| 8c9effbcef1b | tag+topics_per_class=2 | gcn | gcn+gate | 2 | 2 |
| c44d5338f9a9 | tag+topics_per_class=2 | appnp | appnp+cosine | 8 | 2 |
| f9228d239369 | tag+topics_per_class=2 | gcnii | gcnii+cosine | 16 | 2 |
| e08f933831a9 | tag+topics_per_class=2 | appnp | appnp | 8 | 2 |
| 01c1604b0576 | tag+topics_per_class=2 | gcnii | gcnii | 8 | 2 |
| 9de632bebdfb | tag+topics_per_class=2 | sgc | sgc | 2 | 2 |
| 5068f906a886 | tag+topics_per_class=2 | gcn | gcn | 2 | 2 |
| dd97e05b42f2 | tag+topics_per_class=2 | mlp | mlp | 2 | 2 |
| 2c791eea6feb | tag+topics_per_class=2 | appnp | appnp+gate | 8 | 3 |
| e64829631356 | tag+topics_per_class=2 | gcnii | gcnii+gate | 16 | 3 |
| 96a895a2f31b | tag+topics_per_class=2 | gcn | gcn+gate | 2 | 3 |
| b2aa8edca2f3 | tag+topics_per_class=2 | appnp | appnp+cosine | 8 | 3 |
| b260d9dec350 | tag+topics_per_class=2 | gcnii | gcnii+cosine | 16 | 3 |
| 229ef9c68cd6 | tag+topics_per_class=2 | sgc | sgc+cosine | 4 | 3 |
| 8863995c633d | tag+topics_per_class=2 | gcn | gcn+cosine | 2 | 3 |
| 606317703e8c | tag+topics_per_class=2 | appnp | appnp | 8 | 3 |
| 2e0e40293f45 | tag+topics_per_class=2 | gcnii | gcnii | 8 | 3 |
| 746134859c2a | tag+topics_per_class=2 | gat | gat | 2 | 3 |
| 03c841807d57 | tag+topics_per_class=2 | mlp | mlp | 2 | 3 |
| 8d2a48b56fb4 | tag+topics_per_class=2 | nhdp | nhdp-published | 2 | 4 |
| 1d4f373de4a5 | tag+topics_per_class=2 | nhdp | nhdp | 2 | 4 |
| a8e9a8c9b563 | tag+topics_per_class=2 | gcnii | gcnii+gate | 16 | 4 |
| 2bfa62096e4b | tag+topics_per_class=2 | appnp | appnp+cosine | 8 | 4 |
| 10be76bd17bf | tag+topics_per_class=2 | gcnii | gcnii+cosine | 16 | 4 |
| 9300c5fca6c8 | tag+topics_per_class=2 | gcn | gcn+cosine | 2 | 4 |
| fde4e554e17c | tag+topics_per_class=2 | appnp | appnp | 8 | 4 |
| 45e2fa46661a | tag+topics_per_class=2 | gcnii | gcnii | 8 | 4 |
| 6a53587ac515 | tag+topics_per_class=2 | sgc | sgc | 2 | 4 |
| 1396bde8a11a | tag+topics_per_class=2 | gcn | gcn | 2 | 4 |
| cf0e05e8273c | tag+topics_per_class=2 | gat | gat | 2 | 4 |
| fee4b7bb4e17 | tag+topics_per_class=2 | mlp | mlp | 2 | 4 |
| 539b94c38d99 | tag+topics_per_class=2 | appnp | appnp+gate | 8 | 5 |
| fd35583e8022 | tag+topics_per_class=2 | gcnii | gcnii+gate | 16 | 5 |
| b99d14c07686 | tag+topics_per_class=2 | sgc | sgc+gate | 4 | 5 |
| 0b902982c689 | tag+topics_per_class=2 | gcn | gcn+gate | 2 | 5 |
| 22554434b8ef | tag+topics_per_class=2 | gcnii | gcnii+cosine | 16 | 5 |
| 387cd158b4f4 | tag+topics_per_class=2 | appnp | appnp | 8 | 5 |
| 70dfed41b0af | tag+topics_per_class=2 | gcnii | gcnii | 8 | 5 |
| 755a67bb96c7 | tag+topics_per_class=2 | gcn | gcn | 2 | 5 |
| 510e215018e2 | tag+topics_per_class=2 | gat | gat | 2 | 5 |
| 5046389bf412 | tag+topics_per_class=2 | mlp | mlp | 2 | 5 |
| cd908f5bd53e | tag+topics_per_class=2 | nhdp | nhdp-published | 2 | 6 |
| 8fe4f123dfdd | tag+topics_per_class=2 | nhdp | nhdp | 2 | 6 |
| a3f8df2feee0 | tag+topics_per_class=2 | appnp | appnp+gate | 8 | 6 |
| f5b0a58b1895 | tag+topics_per_class=2 | gcnii | gcnii+gate | 16 | 6 |
| 07a02b43de5e | tag+topics_per_class=2 | appnp | appnp+cosine | 8 | 6 |
| 9c9f30410a88 | tag+topics_per_class=2 | gcnii | gcnii+cosine | 16 | 6 |
| c13c77934ca2 | tag+topics_per_class=2 | sgc | sgc+cosine | 4 | 6 |
| 50e648264850 | tag+topics_per_class=2 | gcn | gcn+cosine | 2 | 6 |
| a69e21269868 | tag+topics_per_class=2 | gcnii | gcnii | 8 | 6 |
| 654c8f7e6b99 | tag+topics_per_class=2 | gat | gat | 2 | 6 |
| e4b9105ff132 | tag+topics_per_class=2 | mlp | mlp | 2 | 6 |
| 2fd5d0868385 | tag+topics_per_class=2 | nhdp | nhdp | 2 | 7 |
| 55147b3e1e7e | tag+topics_per_class=2 | appnp | appnp+gate | 8 | 7 |
| 6a9b62f08d6e | tag+topics_per_class=2 | gcnii | gcnii+gate | 16 | 7 |
| 42d67bdd16fe | tag+topics_per_class=2 | sgc | sgc+gate | 4 | 7 |
| c994dfc3dc8e | tag+topics_per_class=2 | gcn | gcn+gate | 2 | 7 |
| ab510e18a431 | tag+topics_per_class=2 | appnp | appnp+cosine | 8 | 7 |
| e3da014c62d7 | tag+topics_per_class=2 | gcnii | gcnii+cosine | 16 | 7 |
| 0c7c4b75ac31 | tag+topics_per_class=2 | appnp | appnp | 8 | 7 |
| e5fff1cf2e10 | tag+topics_per_class=2 | gcnii | gcnii | 8 | 7 |
| 5c944381fe0c | tag+topics_per_class=2 | sgc | sgc | 2 | 7 |
| 39bc235d9180 | tag+topics_per_class=2 | gcn | gcn | 2 | 7 |
| aaf2e208c543 | tag+topics_per_class=2 | mlp | mlp | 2 | 7 |
| 2b968cf06bad | tag+topics_per_class=2 | appnp | appnp+gate | 8 | 8 |
| c0719147308c | tag+topics_per_class=2 | gcnii | gcnii+gate | 16 | 8 |
| 158776d28cc6 | tag+topics_per_class=2 | gcn | gcn+gate | 2 | 8 |
| e92824087cda | tag+topics_per_class=2 | appnp | appnp+cosine | 8 | 8 |
| be81379566c8 | tag+topics_per_class=2 | gcnii | gcnii+cosine | 16 | 8 |
| 1a9aacb344de | tag+topics_per_class=2 | sgc | sgc+cosine | 4 | 8 |
| eba6fe073e7c | tag+topics_per_class=2 | gcn | gcn+cosine | 2 | 8 |
| 6c00563cb369 | tag+topics_per_class=2 | appnp | appnp | 8 | 8 |
| ad55588ac7bc | tag+topics_per_class=2 | gcnii | gcnii | 8 | 8 |
| 439362e15eda | tag+topics_per_class=2 | gat | gat | 2 | 8 |
| 217cc1612bfd | tag+topics_per_class=2 | mlp | mlp | 2 | 8 |
| c19d7413dd21 | tag+topics_per_class=2 | nhdp | nhdp-published | 2 | 9 |
| 4fbfb868d4f1 | tag+topics_per_class=2 | nhdp | nhdp | 2 | 9 |
| 273c44f931c1 | tag+topics_per_class=2 | gcnii | gcnii+gate | 16 | 9 |
| 06db0e5af14f | tag+topics_per_class=2 | appnp | appnp+cosine | 8 | 9 |
| f3b7332e05ca | tag+topics_per_class=2 | gcnii | gcnii+cosine | 16 | 9 |
| 2848a2707e2e | tag+topics_per_class=2 | gcn | gcn+cosine | 2 | 9 |
| 44b94eaad09c | tag+topics_per_class=2 | appnp | appnp | 8 | 9 |
| ca5fef63f2bf | tag+topics_per_class=2 | gcnii | gcnii | 8 | 9 |
| 4a88e5f78a42 | tag+topics_per_class=2 | sgc | sgc | 2 | 9 |
| 8021133db7d0 | tag+topics_per_class=2 | gcn | gcn | 2 | 9 |
| 0c969500093b | tag+topics_per_class=2 | gat | gat | 2 | 9 |
| efa0abc7f33e | tag+topics_per_class=2 | mlp | mlp | 2 | 9 |
| ff9b20e503a6 | tag+topics_per_class=8 | appnp | appnp+gate | 8 | 0 |
| 848df0f4d324 | tag+topics_per_class=8 | gcnii | gcnii+gate | 16 | 0 |
| a6b305b181ec | tag+topics_per_class=8 | sgc | sgc+gate | 4 | 0 |
| 9db0026f4e0f | tag+topics_per_class=8 | gcn | gcn+gate | 2 | 0 |
| ee18210a3b8c | tag+topics_per_class=8 | gcnii | gcnii+cosine | 16 | 0 |
| dc7666c07534 | tag+topics_per_class=8 | appnp | appnp | 8 | 0 |
| 18a0bc5fcbc5 | tag+topics_per_class=8 | gcnii | gcnii | 8 | 0 |
| 0638fa598447 | tag+topics_per_class=8 | gcn | gcn | 2 | 0 |
| 48084f352acc | tag+topics_per_class=8 | gat | gat | 2 | 0 |
| 7c92b223bfe8 | tag+topics_per_class=8 | mlp | mlp | 2 | 0 |
| e4893e0724c6 | tag+topics_per_class=8 | nhdp | nhdp-published | 2 | 1 |
| c29ebcff0541 | tag+topics_per_class=8 | nhdp | nhdp | 2 | 1 |
| 6ce6355ab0c2 | tag+topics_per_class=8 | appnp | appnp+gate | 8 | 1 |
| 7d21c048ac9a | tag+topics_per_class=8 | gcnii | gcnii+gate | 16 | 1 |
| 6d718dd9b2f5 | tag+topics_per_class=8 | appnp | appnp+cosine | 8 | 1 |
| df042ccc74de | tag+topics_per_class=8 | gcnii | gcnii+cosine | 16 | 1 |
| fc52a3999b6d | tag+topics_per_class=8 | sgc | sgc+cosine | 4 | 1 |
| 187af9999c88 | tag+topics_per_class=8 | gcn | gcn+cosine | 2 | 1 |
| c59d30fa5268 | tag+topics_per_class=8 | gcnii | gcnii | 8 | 1 |
| 827ffb3f8bbf | tag+topics_per_class=8 | gat | gat | 2 | 1 |
| eb3be97d1118 | tag+topics_per_class=8 | mlp | mlp | 2 | 1 |
| e563d865557a | tag+topics_per_class=8 | nhdp | nhdp | 2 | 2 |
| 3398ae4af94f | tag+topics_per_class=8 | appnp | appnp+gate | 8 | 2 |
| 2aa7592ee26e | tag+topics_per_class=8 | gcnii | gcnii+gate | 16 | 2 |
| a128c3f5b7bf | tag+topics_per_class=8 | sgc | sgc+gate | 4 | 2 |
| 11bdd4021a16 | tag+topics_per_class=8 | gcn | gcn+gate | 2 | 2 |
| ee17f815b02b | tag+topics_per_class=8 | appnp | appnp+cosine | 8 | 2 |
| 86cfe6d0e1d2 | tag+topics_per_class=8 | gcnii | gcnii+cosine | 16 | 2 |
| 871d55aec667 | tag+topics_per_class=8 | appnp | appnp | 8 | 2 |
| 34606baa8dea | tag+topics_per_class=8 | gcnii | gcnii | 8 | 2 |
| 1c0159f700d4 | tag+topics_per_class=8 | sgc | sgc | 2 | 2 |
| d6ae69d59f70 | tag+topics_per_class=8 | gcn | gcn | 2 | 2 |
| c824f11e3104 | tag+topics_per_class=8 | mlp | mlp | 2 | 2 |
| 95aa1bdb53c4 | tag+topics_per_class=8 | appnp | appnp+gate | 8 | 3 |
| cd0c435627c5 | tag+topics_per_class=8 | gcnii | gcnii+gate | 16 | 3 |
| 623bdc9222c7 | tag+topics_per_class=8 | gcn | gcn+gate | 2 | 3 |
| aa68f3bbe7d5 | tag+topics_per_class=8 | appnp | appnp+cosine | 8 | 3 |
| 0e82ed81bbde | tag+topics_per_class=8 | gcnii | gcnii+cosine | 16 | 3 |
| 9ecf5ca7d70d | tag+topics_per_class=8 | sgc | sgc+cosine | 4 | 3 |
| e1395ea4e957 | tag+topics_per_class=8 | gcn | gcn+cosine | 2 | 3 |
| 155a159949c4 | tag+topics_per_class=8 | appnp | appnp | 8 | 3 |
| 1b1dd1a25a92 | tag+topics_per_class=8 | gcnii | gcnii | 8 | 3 |
| 7c9c01bba81d | tag+topics_per_class=8 | gat | gat | 2 | 3 |
| c0612e2805a8 | tag+topics_per_class=8 | mlp | mlp | 2 | 3 |
| 109deefd824c | tag+topics_per_class=8 | nhdp | nhdp-published | 2 | 4 |
| e08307b1bc39 | tag+topics_per_class=8 | nhdp | nhdp | 2 | 4 |
| 885c3530942a | tag+topics_per_class=8 | gcnii | gcnii+gate | 16 | 4 |
| ea29b0e80d96 | tag+topics_per_class=8 | appnp | appnp+cosine | 8 | 4 |
| aab03bcbcce2 | tag+topics_per_class=8 | gcnii | gcnii+cosine | 16 | 4 |
| f225cf572b76 | tag+topics_per_class=8 | gcn | gcn+cosine | 2 | 4 |
| 0abc8f777cc0 | tag+topics_per_class=8 | appnp | appnp | 8 | 4 |
| f4e839e8a58b | tag+topics_per_class=8 | gcnii | gcnii | 8 | 4 |
| b4821f49fccc | tag+topics_per_class=8 | sgc | sgc | 2 | 4 |
| 94ac3992f91e | tag+topics_per_class=8 | gcn | gcn | 2 | 4 |
| 4467ff7d3387 | tag+topics_per_class=8 | gat | gat | 2 | 4 |
| e3c5d3e19b61 | tag+topics_per_class=8 | mlp | mlp | 2 | 4 |
| ffd5dce9e84b | tag+topics_per_class=8 | appnp | appnp+gate | 8 | 5 |
| f0ec96580218 | tag+topics_per_class=8 | gcnii | gcnii+gate | 16 | 5 |
| faee07b0c7a7 | tag+topics_per_class=8 | sgc | sgc+gate | 4 | 5 |
| db03b762fad5 | tag+topics_per_class=8 | gcn | gcn+gate | 2 | 5 |
| 30ad8f531e4c | tag+topics_per_class=8 | gcnii | gcnii+cosine | 16 | 5 |
| f32aced434a8 | tag+topics_per_class=8 | appnp | appnp | 8 | 5 |
| 7e4a6e046a5a | tag+topics_per_class=8 | gcnii | gcnii | 8 | 5 |
| 211d7b2b8da0 | tag+topics_per_class=8 | gcn | gcn | 2 | 5 |
| ba65f764b48c | tag+topics_per_class=8 | gat | gat | 2 | 5 |
| e4a7012c5e62 | tag+topics_per_class=8 | mlp | mlp | 2 | 5 |
| bdda86f613a0 | tag+topics_per_class=8 | nhdp | nhdp-published | 2 | 6 |
| ed31bef4b1e3 | tag+topics_per_class=8 | nhdp | nhdp | 2 | 6 |
| c0c3a29fc0ad | tag+topics_per_class=8 | appnp | appnp+gate | 8 | 6 |
| 821009ae14ce | tag+topics_per_class=8 | gcnii | gcnii+gate | 16 | 6 |
| 7cf8470ce945 | tag+topics_per_class=8 | appnp | appnp+cosine | 8 | 6 |
| 6740a5b752be | tag+topics_per_class=8 | gcnii | gcnii+cosine | 16 | 6 |
| 8c8517d9fe78 | tag+topics_per_class=8 | sgc | sgc+cosine | 4 | 6 |
| 95ff19b629f6 | tag+topics_per_class=8 | gcn | gcn+cosine | 2 | 6 |
| 209d4cbbecad | tag+topics_per_class=8 | gcnii | gcnii | 8 | 6 |
| e98b2ce8cf29 | tag+topics_per_class=8 | gat | gat | 2 | 6 |
| 7777162f3aec | tag+topics_per_class=8 | mlp | mlp | 2 | 6 |
| e2ab27fa8152 | tag+topics_per_class=8 | nhdp | nhdp | 2 | 7 |
| f673a18cb707 | tag+topics_per_class=8 | appnp | appnp+gate | 8 | 7 |
| b3313312b9f2 | tag+topics_per_class=8 | gcnii | gcnii+gate | 16 | 7 |
| 1e65db206adb | tag+topics_per_class=8 | sgc | sgc+gate | 4 | 7 |
| 63aaf8330e9c | tag+topics_per_class=8 | gcn | gcn+gate | 2 | 7 |
| fd6bdc791331 | tag+topics_per_class=8 | appnp | appnp+cosine | 8 | 7 |
| 652bb4a21870 | tag+topics_per_class=8 | gcnii | gcnii+cosine | 16 | 7 |
| bf157235b0b6 | tag+topics_per_class=8 | appnp | appnp | 8 | 7 |
| 9c5edf857645 | tag+topics_per_class=8 | gcnii | gcnii | 8 | 7 |
| aaf2801992f1 | tag+topics_per_class=8 | sgc | sgc | 2 | 7 |
| 11ec4bb1a9a3 | tag+topics_per_class=8 | gcn | gcn | 2 | 7 |
| 4fddf136724d | tag+topics_per_class=8 | mlp | mlp | 2 | 7 |
| bb391a46406d | tag+topics_per_class=8 | appnp | appnp+gate | 8 | 8 |
| 6b36e217094f | tag+topics_per_class=8 | gcnii | gcnii+gate | 16 | 8 |
| 8a0c8f2c7f54 | tag+topics_per_class=8 | gcn | gcn+gate | 2 | 8 |
| 94168ed3e6bd | tag+topics_per_class=8 | appnp | appnp+cosine | 8 | 8 |
| f3b9756274e4 | tag+topics_per_class=8 | gcnii | gcnii+cosine | 16 | 8 |
| c0d428873952 | tag+topics_per_class=8 | sgc | sgc+cosine | 4 | 8 |
| 1b0a2578d721 | tag+topics_per_class=8 | gcn | gcn+cosine | 2 | 8 |
| 1e74eaabd09e | tag+topics_per_class=8 | appnp | appnp | 8 | 8 |
| faccad0d1f44 | tag+topics_per_class=8 | gcnii | gcnii | 8 | 8 |
| 1b422579bea6 | tag+topics_per_class=8 | gat | gat | 2 | 8 |
| 05bb96a50045 | tag+topics_per_class=8 | mlp | mlp | 2 | 8 |
| 3b99b9752d2a | tag+topics_per_class=8 | nhdp | nhdp-published | 2 | 9 |
| 7633ca9e8fe6 | tag+topics_per_class=8 | nhdp | nhdp | 2 | 9 |
| 856ebdbcdcfa | tag+topics_per_class=8 | gcnii | gcnii+gate | 16 | 9 |
| 942801d1e31e | tag+topics_per_class=8 | appnp | appnp+cosine | 8 | 9 |
| 166c89454295 | tag+topics_per_class=8 | gcnii | gcnii+cosine | 16 | 9 |
| fb583b188eca | tag+topics_per_class=8 | gcn | gcn+cosine | 2 | 9 |
| 85ed09011053 | tag+topics_per_class=8 | appnp | appnp | 8 | 9 |
| 4e3f30fe4687 | tag+topics_per_class=8 | gcnii | gcnii | 8 | 9 |
| f945f3b3b50b | tag+topics_per_class=8 | sgc | sgc | 2 | 9 |
| 110c2d42f8b3 | tag+topics_per_class=8 | gcn | gcn | 2 | 9 |
| 431f8b1f6188 | tag+topics_per_class=8 | gat | gat | 2 | 9 |
| f226cf854524 | tag+topics_per_class=8 | mlp | mlp | 2 | 9 |
| 5579c233efce | tag+topics_per_class=16 | appnp | appnp+gate | 8 | 0 |
| 0f12135cf4e4 | tag+topics_per_class=16 | gcnii | gcnii+gate | 16 | 0 |
| c0f0dee9985f | tag+topics_per_class=16 | sgc | sgc+gate | 4 | 0 |
| a83d8cfc80b3 | tag+topics_per_class=16 | gcn | gcn+gate | 2 | 0 |
| 9bc8389534d8 | tag+topics_per_class=16 | gcnii | gcnii+cosine | 16 | 0 |
| 66d54ec2c54f | tag+topics_per_class=16 | appnp | appnp | 8 | 0 |
| ec802b1911b5 | tag+topics_per_class=16 | gcnii | gcnii | 8 | 0 |
| a31dd8d57e4f | tag+topics_per_class=16 | gcn | gcn | 2 | 0 |
| 2d7834b6bace | tag+topics_per_class=16 | gat | gat | 2 | 0 |
| f479f93c6379 | tag+topics_per_class=16 | mlp | mlp | 2 | 0 |
| 893c02938b35 | tag+topics_per_class=16 | nhdp | nhdp-published | 2 | 1 |
| c7fba660cbe0 | tag+topics_per_class=16 | nhdp | nhdp | 2 | 1 |
| 335936ecc9a8 | tag+topics_per_class=16 | appnp | appnp+gate | 8 | 1 |
| b2e7921ac38c | tag+topics_per_class=16 | gcnii | gcnii+gate | 16 | 1 |
| 6755f05fb033 | tag+topics_per_class=16 | appnp | appnp+cosine | 8 | 1 |
| b77e9ddbe87c | tag+topics_per_class=16 | gcnii | gcnii+cosine | 16 | 1 |
| dc6858ce481f | tag+topics_per_class=16 | sgc | sgc+cosine | 4 | 1 |
| 949199c3260f | tag+topics_per_class=16 | gcn | gcn+cosine | 2 | 1 |
| 222d17c8997b | tag+topics_per_class=16 | gcnii | gcnii | 8 | 1 |
| 824d13301f50 | tag+topics_per_class=16 | gat | gat | 2 | 1 |
| 5cdad12f9fa4 | tag+topics_per_class=16 | mlp | mlp | 2 | 1 |
| 609786af396b | tag+topics_per_class=16 | nhdp | nhdp | 2 | 2 |
| 3ab90fa5a0bf | tag+topics_per_class=16 | appnp | appnp+gate | 8 | 2 |
| 52410c8ecef9 | tag+topics_per_class=16 | gcnii | gcnii+gate | 16 | 2 |
| 51781af1029f | tag+topics_per_class=16 | sgc | sgc+gate | 4 | 2 |
| ddae73940771 | tag+topics_per_class=16 | gcn | gcn+gate | 2 | 2 |
| c0de7f589441 | tag+topics_per_class=16 | appnp | appnp+cosine | 8 | 2 |
| 0f34ab18bbc9 | tag+topics_per_class=16 | gcnii | gcnii+cosine | 16 | 2 |
| 10ccb3a76b7a | tag+topics_per_class=16 | appnp | appnp | 8 | 2 |
| ec0f02608cfb | tag+topics_per_class=16 | gcnii | gcnii | 8 | 2 |
| cf3085ff4241 | tag+topics_per_class=16 | sgc | sgc | 2 | 2 |
| 5abe69c0e36b | tag+topics_per_class=16 | gcn | gcn | 2 | 2 |
| ea2d1f1c8def | tag+topics_per_class=16 | mlp | mlp | 2 | 2 |
| de44d789a74a | tag+topics_per_class=16 | appnp | appnp+gate | 8 | 3 |
| f8b96457cda5 | tag+topics_per_class=16 | gcnii | gcnii+gate | 16 | 3 |
| effee7acc431 | tag+topics_per_class=16 | gcn | gcn+gate | 2 | 3 |
| 7c675efcd795 | tag+topics_per_class=16 | appnp | appnp+cosine | 8 | 3 |
| 98ef6246a568 | tag+topics_per_class=16 | gcnii | gcnii+cosine | 16 | 3 |
| 68a11a8ff6c9 | tag+topics_per_class=16 | sgc | sgc+cosine | 4 | 3 |
| aaefcf355177 | tag+topics_per_class=16 | gcn | gcn+cosine | 2 | 3 |
| 8305d69744ba | tag+topics_per_class=16 | appnp | appnp | 8 | 3 |
| c8a791e066bb | tag+topics_per_class=16 | gcnii | gcnii | 8 | 3 |
| 9ea549f9736c | tag+topics_per_class=16 | gat | gat | 2 | 3 |
| 8c7bb3405628 | tag+topics_per_class=16 | mlp | mlp | 2 | 3 |
| a2794f30defe | tag+topics_per_class=16 | nhdp | nhdp-published | 2 | 4 |
| 03a7738616e7 | tag+topics_per_class=16 | nhdp | nhdp | 2 | 4 |
| 4e3a21a350a0 | tag+topics_per_class=16 | gcnii | gcnii+gate | 16 | 4 |
| 2be07fe31383 | tag+topics_per_class=16 | appnp | appnp+cosine | 8 | 4 |
| a0e4a9cf389d | tag+topics_per_class=16 | gcnii | gcnii+cosine | 16 | 4 |
| cbbc0e44dd90 | tag+topics_per_class=16 | gcn | gcn+cosine | 2 | 4 |
| 808d6c55764e | tag+topics_per_class=16 | appnp | appnp | 8 | 4 |
| 0386362c4381 | tag+topics_per_class=16 | gcnii | gcnii | 8 | 4 |
| f0a260f7e51b | tag+topics_per_class=16 | sgc | sgc | 2 | 4 |
| 1af21b807e31 | tag+topics_per_class=16 | gcn | gcn | 2 | 4 |
| 5e13ba8b31c6 | tag+topics_per_class=16 | gat | gat | 2 | 4 |
| 37fecf7f0422 | tag+topics_per_class=16 | mlp | mlp | 2 | 4 |
| f8f7410e2701 | tag+topics_per_class=16 | appnp | appnp+gate | 8 | 5 |
| 6ae5f8ab44a0 | tag+topics_per_class=16 | gcnii | gcnii+gate | 16 | 5 |
| 77755f88beaf | tag+topics_per_class=16 | sgc | sgc+gate | 4 | 5 |
| 3db29c25b841 | tag+topics_per_class=16 | gcn | gcn+gate | 2 | 5 |
| 9216b8cf5a19 | tag+topics_per_class=16 | gcnii | gcnii+cosine | 16 | 5 |
| c69b34d657b4 | tag+topics_per_class=16 | appnp | appnp | 8 | 5 |
| 537e93217d54 | tag+topics_per_class=16 | gcnii | gcnii | 8 | 5 |
| 9fe10aef170e | tag+topics_per_class=16 | gcn | gcn | 2 | 5 |
| cab02761dafd | tag+topics_per_class=16 | gat | gat | 2 | 5 |
| ddc03dc4434a | tag+topics_per_class=16 | mlp | mlp | 2 | 5 |
| ab889b491250 | tag+topics_per_class=16 | nhdp | nhdp-published | 2 | 6 |
| e3f0c98f5f72 | tag+topics_per_class=16 | nhdp | nhdp | 2 | 6 |
| ab718bacda51 | tag+topics_per_class=16 | appnp | appnp+gate | 8 | 6 |
| e7833b2e3620 | tag+topics_per_class=16 | gcnii | gcnii+gate | 16 | 6 |
| 69cd536e251a | tag+topics_per_class=16 | appnp | appnp+cosine | 8 | 6 |
| fca8df1a6043 | tag+topics_per_class=16 | gcnii | gcnii+cosine | 16 | 6 |
| 8a207485f43b | tag+topics_per_class=16 | sgc | sgc+cosine | 4 | 6 |
| 7f40ab407111 | tag+topics_per_class=16 | gcn | gcn+cosine | 2 | 6 |
| 17234830259a | tag+topics_per_class=16 | gcnii | gcnii | 8 | 6 |
| 523cef37e718 | tag+topics_per_class=16 | gat | gat | 2 | 6 |
| b7f0a9b335a1 | tag+topics_per_class=16 | mlp | mlp | 2 | 6 |
| 02b05dde3282 | tag+topics_per_class=16 | nhdp | nhdp | 2 | 7 |
| cd402e0a712f | tag+topics_per_class=16 | appnp | appnp+gate | 8 | 7 |
| cc5376a6514a | tag+topics_per_class=16 | gcnii | gcnii+gate | 16 | 7 |
| 5183fd6c6075 | tag+topics_per_class=16 | sgc | sgc+gate | 4 | 7 |
| d888e91b6fa2 | tag+topics_per_class=16 | gcn | gcn+gate | 2 | 7 |
| 39d8ec421f71 | tag+topics_per_class=16 | appnp | appnp+cosine | 8 | 7 |
| 180a570579f5 | tag+topics_per_class=16 | gcnii | gcnii+cosine | 16 | 7 |
| d05480f25fd8 | tag+topics_per_class=16 | appnp | appnp | 8 | 7 |
| 003078667f9a | tag+topics_per_class=16 | gcnii | gcnii | 8 | 7 |
| 84ef76a97e94 | tag+topics_per_class=16 | sgc | sgc | 2 | 7 |
| 639c93dc710e | tag+topics_per_class=16 | gcn | gcn | 2 | 7 |
| 4374536f0c46 | tag+topics_per_class=16 | mlp | mlp | 2 | 7 |
| 4c343498d6e7 | tag+topics_per_class=16 | appnp | appnp+gate | 8 | 8 |
| 542cdf2864d7 | tag+topics_per_class=16 | gcnii | gcnii+gate | 16 | 8 |
| d04b9add33c4 | tag+topics_per_class=16 | gcn | gcn+gate | 2 | 8 |
| 87f8933af680 | tag+topics_per_class=16 | appnp | appnp+cosine | 8 | 8 |
| a9db9c7355ba | tag+topics_per_class=16 | gcnii | gcnii+cosine | 16 | 8 |
| de922851bbc4 | tag+topics_per_class=16 | sgc | sgc+cosine | 4 | 8 |
| d912b5c9db97 | tag+topics_per_class=16 | gcn | gcn+cosine | 2 | 8 |
| 9003366e32b2 | tag+topics_per_class=16 | appnp | appnp | 8 | 8 |
| b6d456ebd104 | tag+topics_per_class=16 | gcnii | gcnii | 8 | 8 |
| dd06af87c1e1 | tag+topics_per_class=16 | gat | gat | 2 | 8 |
| cf04c984b55f | tag+topics_per_class=16 | mlp | mlp | 2 | 8 |
| 809ee67cdad9 | tag+topics_per_class=16 | nhdp | nhdp-published | 2 | 9 |
| 315efb73240c | tag+topics_per_class=16 | nhdp | nhdp | 2 | 9 |
| e38a5f8d5a5c | tag+topics_per_class=16 | gcnii | gcnii+gate | 16 | 9 |
| 5d560d589307 | tag+topics_per_class=16 | appnp | appnp+cosine | 8 | 9 |
| 64058a4e117a | tag+topics_per_class=16 | gcnii | gcnii+cosine | 16 | 9 |
| 203c446091c2 | tag+topics_per_class=16 | gcn | gcn+cosine | 2 | 9 |
| 401bbfa45d2f | tag+topics_per_class=16 | appnp | appnp | 8 | 9 |
| 09c20f1a4580 | tag+topics_per_class=16 | gcnii | gcnii | 8 | 9 |
| bf839a30e5fc | tag+topics_per_class=16 | sgc | sgc | 2 | 9 |
| 148b21e8986a | tag+topics_per_class=16 | gcn | gcn | 2 | 9 |
| 8303f7864eea | tag+topics_per_class=16 | gat | gat | 2 | 9 |
| 718bea9ff2e9 | tag+topics_per_class=16 | mlp | mlp | 2 | 9 |
