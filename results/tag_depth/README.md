# tag_depth

Sweep `configs/tag_depth.toml`: 1050 runs expected, 1008 completed, 0 failed, 42 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 68acb45d589a218180030d51492e29e40e43f8c8

## test (accuracy in %)

**test**

| tag | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|
| appnp | 83.38 ± 1.24 (n=9) | 84.56 ± 1.01 (n=10) | 84.82 ± 1.06 (n=9) | 84.36 ± 1.10 (n=10) | 84.26 ± 1.11 (n=10) |
| appnp+cosine | 82.29 ± 1.13 (n=10) | 84.77 ± 1.07 (n=10) | 85.65 ± 1.14 (n=9) | 85.70 ± 1.00 (n=10) | 85.51 ± 1.14 (n=9) |
| appnp+gate | 83.60 ± 1.24 (n=9) | 85.74 ± 0.98 (n=10) | 86.42 ± 0.99 (n=10) | 86.40 ± 0.87 (n=9) | 86.62 ± 0.93 (n=10) |
| appnp+gate b=1 | 78.38 ± 0.91 (n=10) | 81.00 ± 1.03 (n=9) | 82.70 ± 0.78 (n=10) | 83.55 ± 0.92 (n=10) | 83.57 ± 0.88 (n=9) |
| dropedge | 81.86 ± 1.28 (n=10) | 74.23 ± 2.73 (n=9) | 13.89 ± 1.65 (n=10) | 13.86 ± 1.07 (n=10) | 13.59 ± 0.95 (n=9) |
| gat | 80.64 ± 1.48 (n=10) | 63.96 ± 7.09 (n=9) | 12.70 ± 1.44 (n=10) | 14.84 ± 1.47 (n=9) | 13.78 ± 2.65 (n=10) |
| gcn | 81.76 ± 1.24 (n=10) | 75.21 ± 2.37 (n=9) | 24.63 ± 6.48 (n=10) | 12.45 ± 1.65 (n=9) | 12.79 ± 1.54 (n=10) |
| gcn+cosine | 83.55 ± 1.40 (n=9) | 78.88 ± 1.97 (n=10) | 13.44 ± 2.16 (n=9) | 13.97 ± 1.16 (n=10) | 14.62 ± 1.13 (n=10) |
| gcn+gate | 84.95 ± 1.04 (n=10) | 80.87 ± 1.71 (n=9) | 16.12 ± 2.84 (n=10) | 13.16 ± 1.57 (n=9) | 14.28 ± 1.21 (n=10) |
| gcn+gate b=1 | 79.99 ± 0.78 (n=10) | 77.76 ± 1.58 (n=10) | 13.85 ± 2.09 (n=9) | 13.57 ± 1.70 (n=10) | 13.69 ± 2.32 (n=9) |
| gcnii | 78.37 ± 1.73 (n=9) | 79.65 ± 0.92 (n=10) | 82.24 ± 0.98 (n=9) | 83.07 ± 1.06 (n=10) | 83.58 ± 1.05 (n=10) |
| gcnii+cosine | 77.21 ± 1.31 (n=10) | 79.99 ± 1.15 (n=10) | 81.90 ± 1.15 (n=9) | 81.58 ± 0.94 (n=10) | 80.31 ± 0.97 (n=9) |
| gcnii+gate | 78.50 ± 1.22 (n=10) | 80.88 ± 1.10 (n=9) | 82.59 ± 0.96 (n=10) | 82.69 ± 1.05 (n=9) | 81.60 ± 0.96 (n=10) |
| gcnii+gate b=1 | 73.46 ± 0.92 (n=10) | 76.46 ± 1.04 (n=10) | 78.17 ± 0.66 (n=9) | 79.46 ± 0.65 (n=10) | 78.45 ± 1.02 (n=9) |
| nhdp | 78.52 ± 1.13 (n=9) | 80.16 ± 1.35 (n=10) | 80.27 ± 1.53 (n=10) | 79.72 ± 1.49 (n=9) | 79.64 ± 1.69 (n=10) |
| nhdp-published | 76.63 ± 1.04 (n=9) | 78.42 ± 1.18 (n=10) | 79.58 ± 0.99 (n=10) | 79.25 ± 1.39 (n=9) | 78.28 ± 1.72 (n=10) |
| pairnorm | 79.63 ± 1.63 (n=10) | 69.49 ± 4.10 (n=9) | 15.49 ± 3.69 (n=10) | 14.07 ± 1.35 (n=10) | 12.86 ± 2.45 (n=9) |
| sgc | 75.66 ± 1.87 (n=10) | 75.00 ± 2.03 (n=9) | 70.00 ± 1.83 (n=10) | 53.43 ± 2.62 (n=9) | 30.82 ± 3.19 (n=10) |
| sgc+cosine | 73.82 ± 1.56 (n=10) | 79.12 ± 1.72 (n=10) | 78.63 ± 1.90 (n=9) | 73.46 ± 1.83 (n=10) | 52.13 ± 2.72 (n=9) |
| sgc+gate | 76.23 ± 1.24 (n=10) | 80.49 ± 1.33 (n=9) | 81.10 ± 1.47 (n=10) | 78.18 ± 2.00 (n=9) | 68.64 ± 2.60 (n=10) |
| sgc+gate b=1 | 72.40 ± 1.10 (n=10) | 77.07 ± 1.27 (n=10) | 79.67 ± 1.15 (n=9) | 81.41 ± 1.26 (n=10) | 82.11 ± 1.30 (n=9) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 7d1e2400f13b | tag | gcn | gcn+cosine | 2 | 3 |
| d465e082b418 | tag | appnp | appnp | 2 | 3 |
| 87e6b0c25f9e | tag | gcnii | gcnii | 2 | 3 |
| 96e08d9919a1 | tag | nhdp | nhdp-published | 2 | 7 |
| 439bd14c7c52 | tag | nhdp | nhdp | 2 | 7 |
| 36c249a65d5a | tag | appnp | appnp+gate | 2 | 7 |
| a84d141ea667 | tag | sgc | sgc | 4 | 0 |
| c3a9f371e330 | tag | gcn | gcn | 4 | 0 |
| dbc47227f71e | tag | gat | gat | 4 | 0 |
| 55c68fdb6d2c | tag | gcnii | gcnii+gate | 4 | 4 |
| 040cf0882d9c | tag | sgc | sgc+gate | 4 | 4 |
| 864a807ac8cc | tag | gcn | gcn+gate | 4 | 4 |
| cb483d914656 | tag | dropedge | dropedge | 4 | 7 |
| f1bc5d7f5a34 | tag | pairnorm | pairnorm | 4 | 7 |
| 8ea8c3bf8e97 | tag | appnp | appnp+gate b=1 | 4 | 7 |
| e09ddf95ede7 | tag | appnp | appnp+cosine | 8 | 1 |
| c0b844920b9a | tag | gcnii | gcnii+cosine | 8 | 1 |
| 471e2f38f695 | tag | sgc | sgc+cosine | 8 | 1 |
| 1aeef0ebfc59 | tag | gcnii | gcnii+gate b=1 | 8 | 4 |
| 0f8b1fdbc561 | tag | sgc | sgc+gate b=1 | 8 | 4 |
| 8ad1219522f2 | tag | gcn | gcn+gate b=1 | 8 | 4 |
| df983110e298 | tag | gcn | gcn+cosine | 8 | 8 |
| 7d4a0054e311 | tag | appnp | appnp | 8 | 8 |
| fa1ee5c48189 | tag | gcnii | gcnii | 8 | 8 |
| 1e8db776f610 | tag | nhdp | nhdp-published | 16 | 2 |
| 2c8f7c0e46ce | tag | nhdp | nhdp | 16 | 2 |
| 897c3ff412d1 | tag | appnp | appnp+gate | 16 | 2 |
| ce28d3c86bb9 | tag | sgc | sgc | 16 | 5 |
| 7883a9096a36 | tag | gcn | gcn | 16 | 5 |
| a31704e2f65b | tag | gat | gat | 16 | 5 |
| cebf9e804bf2 | tag | gcnii | gcnii+gate | 16 | 9 |
| 38cf7fe71abb | tag | sgc | sgc+gate | 16 | 9 |
| d98c73457b58 | tag | gcn | gcn+gate | 16 | 9 |
| 87452034dbdf | tag | dropedge | dropedge | 32 | 2 |
| ec8b6b1fddf7 | tag | pairnorm | pairnorm | 32 | 2 |
| 52b44b6bd748 | tag | appnp | appnp+gate b=1 | 32 | 2 |
| b9f8d3efd934 | tag | appnp | appnp+cosine | 32 | 6 |
| 11a91cb29b5a | tag | gcnii | gcnii+cosine | 32 | 6 |
| 6b8465075b02 | tag | sgc | sgc+cosine | 32 | 6 |
| 010dba16d453 | tag | gcnii | gcnii+gate b=1 | 32 | 9 |
| 9fe0bc52a42e | tag | sgc | sgc+gate b=1 | 32 | 9 |
| 80a10c96e25a | tag | gcn | gcn+gate b=1 | 32 | 9 |
