# tag_real

Sweep `configs/tag_real.toml`: 720 runs expected, 627 completed, 0 failed, 93 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 74cc7b0404bfee46976a9299d7e9f8ee44577f97

## test (accuracy in %)

**citeseer** -- test

| tag | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 69.55 ± 0.83 (n=4) | 70.12 ± 1.09 (n=5) | 70.34 ± 0.34 (n=5) |
| appnp+gate 0.9 | 66.80 ± 1.48 (n=5) | 69.36 ± 1.00 (n=5) | 69.58 ± 0.93 (n=5) |
| appnp+gate 1 | 63.10 ± 2.53 (n=5) | 65.30 ± 1.48 (n=5) | 65.30 ± 1.76 (n=5) |
| gcn | 69.06 ± 1.27 (n=5) | 55.06 ± 4.13 (n=5) | 37.05 ± 2.02 (n=4) |
| gcn+gate 0.9 | 67.50 ± 1.73 (n=5) | 48.38 ± 6.67 (n=5) | 30.60 ± 1.79 (n=3) |
| gcn+gate 1 | 62.92 ± 2.39 (n=5) | 33.05 ± 2.91 (n=4) | 17.23 ± 1.83 (n=3) |
| gcnii | 63.34 ± 2.60 (n=5) | 62.87 ± 6.71 (n=3) | 68.25 ± 2.69 (n=4) |
| gcnii+gate 0.9 | 60.68 ± 3.11 (n=5) | 65.50 ± 25.41 (n=2) | 68.76 ± 1.14 (n=5) |
| gcnii+gate 1 | 57.27 ± 3.14 (n=4) | 58.60 ± 10.43 (n=3) | 64.36 ± 1.19 (n=5) |
| sgc | 67.23 ± 3.39 (n=3) | 68.82 ± 1.15 (n=4) | 68.80 ± 1.37 (n=5) |
| sgc+gate 0.9 | 65.45 ± 8.26 (n=2) | 68.02 ± 0.87 (n=5) | 69.26 ± 1.28 (n=5) |
| sgc+gate 1 | 58.83 ± 2.31 (n=3) | 61.30 ± 0.18 (n=5) | 62.36 ± 0.39 (n=5) |

**cora** -- test

| tag | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 81.76 ± 0.62 (n=5) | 82.04 ± 1.28 (n=5) | 82.33 ± 1.25 (n=3) |
| appnp+gate 0.9 | 74.96 ± 0.82 (n=5) | 78.45 ± 0.72 (n=4) | 79.50 ± 0.43 (n=3) |
| appnp+gate 1 | 67.24 ± 1.91 (n=5) | 68.20 ± 5.45 (n=3) | 68.10 ± 2.78 (n=4) |
| gcn | 81.66 ± 0.84 (n=5) | 71.80 ± 17.79 (n=2) | 27.50 ± 6.97 (n=5) |
| gcn+gate 0.9 | 75.35 ± 2.08 (n=4) | 64.27 ± 10.95 (n=3) | 36.34 ± 6.70 (n=5) |
| gcn+gate 1 | 67.30 ± 2.86 (n=3) | 35.10 ± 6.08 (n=4) | 25.08 ± 11.23 (n=5) |
| gcnii | 78.47 ± 0.63 (n=3) | 77.62 ± 1.55 (n=5) | 79.06 ± 1.32 (n=5) |
| gcnii+gate 0.9 | 72.00 ± 3.72 (n=4) | 75.04 ± 2.47 (n=5) | 78.54 ± 1.57 (n=5) |
| gcnii+gate 1 | 63.44 ± 3.57 (n=5) | 61.92 ± 4.51 (n=5) | 65.48 ± 3.46 (n=5) |
| sgc | 77.84 ± 1.13 (n=5) | 78.06 ± 0.87 (n=5) | 70.80 ± 1.42 (n=5) |
| sgc+gate 0.9 | 70.22 ± 1.82 (n=5) | 77.00 ± 1.61 (n=5) | 78.14 ± 0.64 (n=5) |
| sgc+gate 1 | 59.58 ± 3.06 (n=5) | 61.28 ± 1.55 (n=5) | 62.60 ± 3.44 (n=4) |

**photo** -- test

| tag | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 90.24 ± 2.30 (n=5) | 89.46 ± 2.03 (n=5) | 89.49 ± 5.28 (n=3) |
| appnp+gate 0.9 | 88.50 ± 1.31 (n=5) | 89.50 ± 1.24 (n=5) | 89.83 ± 6.23 (n=2) |
| appnp+gate 1 | 85.48 ± 1.79 (n=5) | 86.04 ± 2.37 (n=4) | 86.37 ± 3.42 (n=3) |
| gcn | 89.55 ± 2.65 (n=5) | 71.88 ± 19.41 (n=3) | 27.24 ± 5.53 (n=4) |
| gcn+gate 0.9 | 88.36 ± 1.64 (n=4) | 79.44 ± 16.77 (n=3) | 37.32 ± 29.84 (n=5) |
| gcn+gate 1 | 84.80 ± 0.83 (n=3) | 66.97 ± 16.76 (n=4) | 20.05 ± 6.23 (n=5) |
| gcnii | 89.47 ± 12.47 (n=2) | 81.18 ± 5.49 (n=5) | 68.11 ± 8.62 (n=5) |
| gcnii+gate 0.9 | 84.89 ± 8.68 (n=3) | 84.11 ± 2.35 (n=5) | 75.81 ± 7.84 (n=5) |
| gcnii+gate 1 | 81.08 ± 5.10 (n=4) | 78.48 ± 2.26 (n=5) | 64.25 ± 12.74 (n=5) |
| sgc | 67.65 ± 7.61 (n=5) | 50.95 ± 7.56 (n=5) | 40.04 ± 8.70 (n=5) |
| sgc+gate 0.9 | 75.30 ± 3.37 (n=5) | 59.57 ± 9.32 (n=5) | 45.90 ± 5.17 (n=5) |
| sgc+gate 1 | 71.98 ± 5.75 (n=5) | 69.94 ± 6.47 (n=5) | 70.00 ± 7.67 (n=4) |

**pubmed** -- test

| tag | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 76.95 ± 0.59 (n=4) | 77.93 ± 0.76 (n=3) | 78.08 ± 0.30 (n=5) |
| appnp+gate 0.9 | 73.60 ± 2.40 (n=3) | 76.15 ± 1.84 (n=4) | 77.00 ± 0.29 (n=5) |
| appnp+gate 1 | 72.15 ± 14.61 (n=2) | 72.90 ± 1.81 (n=5) | 72.72 ± 2.02 (n=5) |
| gcn | 77.10 ± 0.25 (n=3) | 74.74 ± 1.82 (n=5) | 51.42 ± 11.61 (n=5) |
| gcn+gate 0.9 | 74.48 ± 0.40 (n=4) | 72.24 ± 7.86 (n=5) | 57.30 ± 4.77 (n=5) |
| gcn+gate 1 | 71.54 ± 0.94 (n=5) | 65.28 ± 10.18 (n=5) | 50.26 ± 11.34 (n=5) |
| gcnii | 77.02 ± 0.31 (n=5) | 77.72 ± 1.37 (n=5) | 78.80 ± 0.63 (n=5) |
| gcnii+gate 0.9 | 74.58 ± 0.16 (n=5) | 78.08 ± 1.02 (n=5) | 78.55 ± 1.46 (n=4) |
| gcnii+gate 1 | 72.44 ± 0.89 (n=5) | 73.84 ± 2.28 (n=5) | 72.73 ± 2.08 (n=3) |
| sgc | 75.02 ± 1.13 (n=5) | 70.76 ± 2.37 (n=5) | 67.85 ± 9.53 (n=2) |
| sgc+gate 0.9 | 72.72 ± 1.54 (n=5) | 72.95 ± 3.55 (n=4) | 71.20 ± 2.58 (n=3) |
| sgc+gate 1 | 70.46 ± 1.59 (n=5) | 69.70 ± 0.86 (n=3) | 71.12 ± 5.05 (n=4) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 8b1c8382eb12 | cora | gcn | gcn+gate 1 | 2 | 1 |
| 0d6f03e08c56 | cora | gcnii | gcnii | 2 | 1 |
| 4143748ccd73 | cora | gcnii | gcnii+gate 0.9 | 2 | 1 |
| 91c311fda949 | cora | gcn | gcn+gate 0.9 | 2 | 3 |
| 23ff1620aa18 | cora | gcn | gcn+gate 1 | 2 | 3 |
| 6f975b75e7ab | cora | gcnii | gcnii | 2 | 3 |
| ad703ed8c2dc | cora | gcn | gcn | 10 | 0 |
| c6175890e013 | cora | gcn | gcn+gate 0.9 | 10 | 0 |
| d60f688e4d58 | cora | gcn | gcn+gate 1 | 10 | 0 |
| c422a4e9d130 | cora | appnp | appnp+gate 1 | 10 | 2 |
| ece3e074d746 | cora | gcn | gcn | 10 | 2 |
| e40e77173c32 | cora | gcn | gcn+gate 0.9 | 10 | 2 |
| 99f9fe723c0e | cora | appnp | appnp+gate 0.9 | 10 | 4 |
| e9e1183571dd | cora | appnp | appnp+gate 1 | 10 | 4 |
| 215e2cb77c7a | cora | gcn | gcn | 10 | 4 |
| df9c97a853e2 | cora | appnp | appnp | 30 | 1 |
| ee133e16d00b | cora | appnp | appnp+gate 0.9 | 30 | 1 |
| fd83f70b29c0 | cora | appnp | appnp+gate 1 | 30 | 1 |
| c0e7d81430eb | cora | sgc | sgc+gate 1 | 30 | 3 |
| 579c3c8901c9 | cora | appnp | appnp | 30 | 3 |
| d4b3cd3b39c7 | cora | appnp | appnp+gate 0.9 | 30 | 3 |
| 0a6cb48331a8 | citeseer | sgc | sgc+gate 0.9 | 2 | 0 |
| 6544711eb7e6 | citeseer | sgc | sgc+gate 1 | 2 | 0 |
| 1e1d4e2a2c15 | citeseer | appnp | appnp | 2 | 0 |
| 610b47e519df | citeseer | sgc | sgc | 2 | 2 |
| c735805aa046 | citeseer | sgc | sgc+gate 0.9 | 2 | 2 |
| 8d82d3b46f6f | citeseer | sgc | sgc+gate 1 | 2 | 2 |
| 79f6f1beb184 | citeseer | gcnii | gcnii+gate 1 | 2 | 3 |
| b9a1aaf32879 | citeseer | sgc | sgc | 2 | 4 |
| 9e69f66e307d | citeseer | sgc | sgc+gate 0.9 | 2 | 4 |
| b90fdc6feb90 | citeseer | gcnii | gcnii+gate 0.9 | 10 | 0 |
| 6f3e29a704b3 | citeseer | gcnii | gcnii+gate 1 | 10 | 0 |
| be67ac117071 | citeseer | sgc | sgc | 10 | 1 |
| c1398fbea2a3 | citeseer | gcnii | gcnii | 10 | 2 |
| 2280dc8b09b1 | citeseer | gcnii | gcnii+gate 0.9 | 10 | 2 |
| 4fdcad54918c | citeseer | gcnii | gcnii+gate 1 | 10 | 2 |
| a352409dbf71 | citeseer | gcn | gcn+gate 1 | 10 | 4 |
| d3600f916794 | citeseer | gcnii | gcnii | 10 | 4 |
| 16f8708582d9 | citeseer | gcnii | gcnii+gate 0.9 | 10 | 4 |
| e7ab20cc521c | citeseer | gcn | gcn+gate 0.9 | 30 | 1 |
| 57f3e731c345 | citeseer | gcn | gcn+gate 1 | 30 | 1 |
| e109a3c8de41 | citeseer | gcnii | gcnii | 30 | 1 |
| ceecd308e75e | citeseer | gcn | gcn | 30 | 3 |
| 3141d4679e9d | citeseer | gcn | gcn+gate 0.9 | 30 | 3 |
| e9892981b2ba | citeseer | gcn | gcn+gate 1 | 30 | 3 |
| 418d11e811cd | pubmed | appnp | appnp+gate 1 | 2 | 0 |
| b579d627a870 | pubmed | gcn | gcn | 2 | 0 |
| 44f8fdf20466 | pubmed | gcn | gcn+gate 0.9 | 2 | 0 |
| 0e91c2f3b529 | pubmed | appnp | appnp+gate 0.9 | 2 | 2 |
| 59f7273330e8 | pubmed | appnp | appnp+gate 1 | 2 | 2 |
| 22ac7c0b5c2b | pubmed | gcn | gcn | 2 | 2 |
| e57fa7d99cb3 | pubmed | appnp | appnp | 2 | 4 |
| 99847f9a2b77 | pubmed | appnp | appnp+gate 0.9 | 2 | 4 |
| 2de1468e1561 | pubmed | appnp | appnp+gate 1 | 2 | 4 |
| 57b9feed3d5c | pubmed | sgc | sgc+gate 1 | 10 | 1 |
| 73ce91094750 | pubmed | appnp | appnp | 10 | 1 |
| c531e1dc087c | pubmed | appnp | appnp+gate 0.9 | 10 | 1 |
| 8c55cec98184 | pubmed | sgc | sgc+gate 0.9 | 10 | 3 |
| 563c6ca8497b | pubmed | sgc | sgc+gate 1 | 10 | 3 |
| b41252ff852f | pubmed | appnp | appnp | 10 | 3 |
| e18cbba44409 | pubmed | sgc | sgc | 30 | 0 |
| e3595b45afb2 | pubmed | sgc | sgc+gate 0.9 | 30 | 0 |
| b5c46199d039 | pubmed | sgc | sgc+gate 1 | 30 | 0 |
| cfd5decfed9b | pubmed | gcnii | gcnii+gate 1 | 30 | 1 |
| 5537c97f8985 | pubmed | sgc | sgc | 30 | 2 |
| f1651588cc97 | pubmed | sgc | sgc+gate 0.9 | 30 | 2 |
| ab61c06c7504 | pubmed | gcnii | gcnii+gate 0.9 | 30 | 3 |
| cacb22482c31 | pubmed | gcnii | gcnii+gate 1 | 30 | 3 |
| d70ce0c72c0a | pubmed | sgc | sgc | 30 | 4 |
| cb0ce8ed00f7 | photo | gcnii | gcnii | 2 | 0 |
| e5c463b0dc4f | photo | gcnii | gcnii+gate 0.9 | 2 | 0 |
| 2154488897b7 | photo | gcnii | gcnii+gate 1 | 2 | 0 |
| e79b2924ca8a | photo | gcn | gcn+gate 1 | 2 | 2 |
| 797d24d4d7e2 | photo | gcnii | gcnii | 2 | 2 |
| 0f7837188378 | photo | gcnii | gcnii+gate 0.9 | 2 | 2 |
| 67f83f6b0411 | photo | gcn | gcn+gate 0.9 | 2 | 4 |
| 86095f946e76 | photo | gcn | gcn+gate 1 | 2 | 4 |
| 2cb542a7460e | photo | gcnii | gcnii | 2 | 4 |
| c846fa707284 | photo | gcn | gcn | 10 | 1 |
| ec2e73c9baf3 | photo | gcn | gcn+gate 0.9 | 10 | 1 |
| 1470b16bef10 | photo | gcn | gcn+gate 1 | 10 | 1 |
| 0570ad1d1dcf | photo | appnp | appnp+gate 1 | 10 | 3 |
| 381245291626 | photo | gcn | gcn | 10 | 3 |
| cf363ef4d6df | photo | gcn | gcn+gate 0.9 | 10 | 3 |
| da75ee016333 | photo | appnp | appnp+gate 0.9 | 30 | 0 |
| 57b3253b9bb3 | photo | appnp | appnp+gate 1 | 30 | 0 |
| a10a6b86029d | photo | gcn | gcn | 30 | 0 |
| 3a0051b84e10 | photo | appnp | appnp | 30 | 2 |
| 832ebec57b35 | photo | appnp | appnp+gate 0.9 | 30 | 2 |
| 961adccab0ea | photo | appnp | appnp+gate 1 | 30 | 2 |
| 522a82f1535d | photo | sgc | sgc+gate 1 | 30 | 4 |
| 887c5bc9acf2 | photo | appnp | appnp | 30 | 4 |
| 99632e0bc6d6 | photo | appnp | appnp+gate 0.9 | 30 | 4 |
