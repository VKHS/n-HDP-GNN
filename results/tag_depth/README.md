# tag_depth

Sweep `configs/tag_depth.toml`: 1050 runs expected, 966 completed, 0 failed, 84 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 68acb45d589a218180030d51492e29e40e43f8c8

## test (accuracy in %)

**test**

| tag | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|
| appnp | 83.38 ± 1.24 (n=9) | 84.64 ± 1.14 (n=9) | 84.82 ± 1.06 (n=9) | 84.54 ± 1.16 (n=9) | 84.26 ± 1.11 (n=10) |
| appnp+cosine | 82.33 ± 1.29 (n=9) | 84.77 ± 1.07 (n=10) | 85.80 ± 1.25 (n=8) | 85.70 ± 1.00 (n=10) | 85.51 ± 1.14 (n=9) |
| appnp+gate | 83.60 ± 1.24 (n=9) | 85.61 ± 1.07 (n=9) | 86.42 ± 0.99 (n=10) | 86.44 ± 1.01 (n=8) | 86.62 ± 0.93 (n=10) |
| appnp+gate b=1 | 78.38 ± 0.91 (n=10) | 81.00 ± 1.03 (n=9) | 82.53 ± 0.77 (n=9) | 83.55 ± 0.92 (n=10) | 83.54 ± 1.02 (n=8) |
| dropedge | 81.86 ± 1.28 (n=10) | 74.23 ± 2.73 (n=9) | 13.87 ± 1.87 (n=9) | 13.86 ± 1.07 (n=10) | 13.47 ± 1.06 (n=8) |
| gat | 80.64 ± 1.48 (n=10) | 62.78 ± 7.61 (n=8) | 12.70 ± 1.44 (n=10) | 14.84 ± 1.47 (n=9) | 13.89 ± 3.01 (n=9) |
| gcn | 81.76 ± 1.24 (n=10) | 74.99 ± 2.70 (n=8) | 24.63 ± 6.48 (n=10) | 12.45 ± 1.65 (n=9) | 12.69 ± 1.74 (n=9) |
| gcn+cosine | 83.55 ± 1.40 (n=9) | 78.94 ± 2.24 (n=9) | 13.44 ± 2.16 (n=9) | 13.71 ± 1.14 (n=9) | 14.62 ± 1.13 (n=10) |
| gcn+gate | 84.95 ± 1.04 (n=10) | 80.87 ± 1.71 (n=9) | 16.66 ± 2.92 (n=9) | 13.16 ± 1.57 (n=9) | 14.19 ± 1.35 (n=9) |
| gcn+gate b=1 | 79.88 ± 0.84 (n=9) | 77.76 ± 1.58 (n=10) | 13.85 ± 2.09 (n=9) | 13.48 ± 1.93 (n=9) | 13.69 ± 2.32 (n=9) |
| gcnii | 78.37 ± 1.73 (n=9) | 79.48 ± 0.95 (n=9) | 82.24 ± 0.98 (n=9) | 83.28 ± 1.09 (n=9) | 83.58 ± 1.05 (n=10) |
| gcnii+cosine | 77.32 ± 1.46 (n=9) | 79.99 ± 1.15 (n=10) | 82.12 ± 1.20 (n=8) | 81.58 ± 0.94 (n=10) | 80.31 ± 0.97 (n=9) |
| gcnii+gate | 78.50 ± 1.22 (n=10) | 80.88 ± 1.10 (n=9) | 82.70 ± 1.05 (n=9) | 82.69 ± 1.05 (n=9) | 81.49 ± 1.06 (n=9) |
| gcnii+gate b=1 | 73.41 ± 1.04 (n=9) | 76.46 ± 1.04 (n=10) | 78.17 ± 0.66 (n=9) | 79.47 ± 0.74 (n=9) | 78.45 ± 1.02 (n=9) |
| nhdp | 78.52 ± 1.13 (n=9) | 79.83 ± 1.29 (n=9) | 80.27 ± 1.53 (n=10) | 79.72 ± 1.73 (n=8) | 79.64 ± 1.69 (n=10) |
| nhdp-published | 76.63 ± 1.04 (n=9) | 78.21 ± 1.23 (n=9) | 79.58 ± 0.99 (n=10) | 79.03 ± 1.50 (n=8) | 78.28 ± 1.72 (n=10) |
| pairnorm | 79.63 ± 1.63 (n=10) | 69.49 ± 4.10 (n=9) | 15.18 ± 4.13 (n=9) | 14.07 ± 1.35 (n=10) | 12.72 ± 2.82 (n=8) |
| sgc | 75.66 ± 1.87 (n=10) | 74.97 ± 2.36 (n=8) | 70.00 ± 1.83 (n=10) | 53.43 ± 2.62 (n=9) | 30.58 ± 3.58 (n=9) |
| sgc+cosine | 73.91 ± 1.77 (n=9) | 79.12 ± 1.72 (n=10) | 78.82 ± 2.15 (n=8) | 73.46 ± 1.83 (n=10) | 52.13 ± 2.72 (n=9) |
| sgc+gate | 76.23 ± 1.24 (n=10) | 80.49 ± 1.33 (n=9) | 81.22 ± 1.64 (n=9) | 78.18 ± 2.00 (n=9) | 68.44 ± 2.92 (n=9) |
| sgc+gate b=1 | 72.32 ± 1.23 (n=9) | 77.07 ± 1.27 (n=10) | 79.67 ± 1.15 (n=9) | 81.42 ± 1.43 (n=9) | 82.11 ± 1.30 (n=9) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 802d3bd6c07f | tag | appnp | appnp+cosine | 2 | 3 |
| 0f4a424285cb | tag | gcnii | gcnii+cosine | 2 | 3 |
| ae83576dc16f | tag | sgc | sgc+cosine | 2 | 3 |
| 7d1e2400f13b | tag | gcn | gcn+cosine | 2 | 3 |
| d465e082b418 | tag | appnp | appnp | 2 | 3 |
| 87e6b0c25f9e | tag | gcnii | gcnii | 2 | 3 |
| 887ccf136bbc | tag | gcnii | gcnii+gate b=1 | 2 | 6 |
| 958eb7cf2ee6 | tag | sgc | sgc+gate b=1 | 2 | 6 |
| fed1545c67a3 | tag | gcn | gcn+gate b=1 | 2 | 6 |
| 96e08d9919a1 | tag | nhdp | nhdp-published | 2 | 7 |
| 439bd14c7c52 | tag | nhdp | nhdp | 2 | 7 |
| 36c249a65d5a | tag | appnp | appnp+gate | 2 | 7 |
| ba5d07ec301c | tag | gcn | gcn+cosine | 4 | 0 |
| 2f5f6aa79c1e | tag | appnp | appnp | 4 | 0 |
| c9c99a2c5e39 | tag | gcnii | gcnii | 4 | 0 |
| a84d141ea667 | tag | sgc | sgc | 4 | 0 |
| c3a9f371e330 | tag | gcn | gcn | 4 | 0 |
| dbc47227f71e | tag | gat | gat | 4 | 0 |
| ebccc18511cf | tag | nhdp | nhdp-published | 4 | 4 |
| 23af5deb960f | tag | nhdp | nhdp | 4 | 4 |
| 8dee4554d3ae | tag | appnp | appnp+gate | 4 | 4 |
| 55c68fdb6d2c | tag | gcnii | gcnii+gate | 4 | 4 |
| 040cf0882d9c | tag | sgc | sgc+gate | 4 | 4 |
| 864a807ac8cc | tag | gcn | gcn+gate | 4 | 4 |
| a6dea3b7f181 | tag | sgc | sgc | 4 | 7 |
| 0791dafdc7be | tag | gcn | gcn | 4 | 7 |
| ed53b5fd1a38 | tag | gat | gat | 4 | 7 |
| cb483d914656 | tag | dropedge | dropedge | 4 | 7 |
| f1bc5d7f5a34 | tag | pairnorm | pairnorm | 4 | 7 |
| 8ea8c3bf8e97 | tag | appnp | appnp+gate b=1 | 4 | 7 |
| 680d3fec6c7f | tag | gcnii | gcnii+gate | 8 | 1 |
| 51c9564a9b3c | tag | sgc | sgc+gate | 8 | 1 |
| ca2a7bf82140 | tag | gcn | gcn+gate | 8 | 1 |
| e09ddf95ede7 | tag | appnp | appnp+cosine | 8 | 1 |
| c0b844920b9a | tag | gcnii | gcnii+cosine | 8 | 1 |
| 471e2f38f695 | tag | sgc | sgc+cosine | 8 | 1 |
| 33197fc8fb95 | tag | dropedge | dropedge | 8 | 4 |
| cb9a458f397f | tag | pairnorm | pairnorm | 8 | 4 |
| 11264b6e01e3 | tag | appnp | appnp+gate b=1 | 8 | 4 |
| 1aeef0ebfc59 | tag | gcnii | gcnii+gate b=1 | 8 | 4 |
| 0f8b1fdbc561 | tag | sgc | sgc+gate b=1 | 8 | 4 |
| 8ad1219522f2 | tag | gcn | gcn+gate b=1 | 8 | 4 |
| 22e3fc201e5f | tag | appnp | appnp+cosine | 8 | 8 |
| da8dd8d1e292 | tag | gcnii | gcnii+cosine | 8 | 8 |
| b953335d8380 | tag | sgc | sgc+cosine | 8 | 8 |
| df983110e298 | tag | gcn | gcn+cosine | 8 | 8 |
| 7d4a0054e311 | tag | appnp | appnp | 8 | 8 |
| fa1ee5c48189 | tag | gcnii | gcnii | 8 | 8 |
| 26e8fce594c7 | tag | gcnii | gcnii+gate b=1 | 16 | 1 |
| 1b340f461675 | tag | sgc | sgc+gate b=1 | 16 | 1 |
| 81a713a810fa | tag | gcn | gcn+gate b=1 | 16 | 1 |
| 1e8db776f610 | tag | nhdp | nhdp-published | 16 | 2 |
| 2c8f7c0e46ce | tag | nhdp | nhdp | 16 | 2 |
| 897c3ff412d1 | tag | appnp | appnp+gate | 16 | 2 |
| 3fd1dee47d45 | tag | gcn | gcn+cosine | 16 | 5 |
| ed740e51aac7 | tag | appnp | appnp | 16 | 5 |
| 78a6ceb67a2b | tag | gcnii | gcnii | 16 | 5 |
| ce28d3c86bb9 | tag | sgc | sgc | 16 | 5 |
| 7883a9096a36 | tag | gcn | gcn | 16 | 5 |
| a31704e2f65b | tag | gat | gat | 16 | 5 |
| 7818060a2ba8 | tag | nhdp | nhdp-published | 16 | 9 |
| 4b770312d1e4 | tag | nhdp | nhdp | 16 | 9 |
| f47af717d17d | tag | appnp | appnp+gate | 16 | 9 |
| cebf9e804bf2 | tag | gcnii | gcnii+gate | 16 | 9 |
| 38cf7fe71abb | tag | sgc | sgc+gate | 16 | 9 |
| d98c73457b58 | tag | gcn | gcn+gate | 16 | 9 |
| e6128510103e | tag | sgc | sgc | 32 | 2 |
| c2f550de7785 | tag | gcn | gcn | 32 | 2 |
| 4160fd528802 | tag | gat | gat | 32 | 2 |
| 87452034dbdf | tag | dropedge | dropedge | 32 | 2 |
| ec8b6b1fddf7 | tag | pairnorm | pairnorm | 32 | 2 |
| 52b44b6bd748 | tag | appnp | appnp+gate b=1 | 32 | 2 |
| 0f6e09d749b1 | tag | gcnii | gcnii+gate | 32 | 6 |
| db9d91b381d5 | tag | sgc | sgc+gate | 32 | 6 |
| d85271585ec8 | tag | gcn | gcn+gate | 32 | 6 |
| b9f8d3efd934 | tag | appnp | appnp+cosine | 32 | 6 |
| 11a91cb29b5a | tag | gcnii | gcnii+cosine | 32 | 6 |
| 6b8465075b02 | tag | sgc | sgc+cosine | 32 | 6 |
| 6093c8f19eb7 | tag | dropedge | dropedge | 32 | 9 |
| 16f3372a5270 | tag | pairnorm | pairnorm | 32 | 9 |
| 2859c1e9e401 | tag | appnp | appnp+gate b=1 | 32 | 9 |
| 010dba16d453 | tag | gcnii | gcnii+gate b=1 | 32 | 9 |
| 9fe0bc52a42e | tag | sgc | sgc+gate b=1 | 32 | 9 |
| 80a10c96e25a | tag | gcn | gcn+gate b=1 | 32 | 9 |
