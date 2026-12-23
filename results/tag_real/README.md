# tag_real

Sweep `configs/tag_real.toml`: 720 runs expected, 689 completed, 0 failed, 31 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 74cc7b0404bfee46976a9299d7e9f8ee44577f97

## test (accuracy in %)

**citeseer** -- test

| tag | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 69.55 ± 0.83 (n=4) | 70.12 ± 1.09 (n=5) | 70.34 ± 0.34 (n=5) |
| appnp+gate 0.9 | 66.80 ± 1.48 (n=5) | 69.36 ± 1.00 (n=5) | 69.58 ± 0.93 (n=5) |
| appnp+gate 1 | 63.10 ± 2.53 (n=5) | 65.30 ± 1.48 (n=5) | 65.30 ± 1.76 (n=5) |
| gcn | 69.06 ± 1.27 (n=5) | 55.06 ± 4.13 (n=5) | 36.72 ± 1.65 (n=5) |
| gcn+gate 0.9 | 67.50 ± 1.73 (n=5) | 48.38 ± 6.67 (n=5) | 30.54 ± 0.71 (n=5) |
| gcn+gate 1 | 62.92 ± 2.39 (n=5) | 33.92 ± 3.12 (n=5) | 17.22 ± 0.96 (n=4) |
| gcnii | 63.34 ± 2.60 (n=5) | 63.40 ± 2.58 (n=5) | 68.25 ± 2.69 (n=4) |
| gcnii+gate 0.9 | 60.68 ± 3.11 (n=5) | 65.55 ± 3.41 (n=4) | 68.76 ± 1.14 (n=5) |
| gcnii+gate 1 | 57.80 ± 2.58 (n=5) | 58.95 ± 5.57 (n=4) | 64.36 ± 1.19 (n=5) |
| sgc | 67.44 ± 1.50 (n=5) | 68.82 ± 1.15 (n=4) | 68.80 ± 1.37 (n=5) |
| sgc+gate 0.9 | 65.10 ± 1.06 (n=4) | 68.02 ± 0.87 (n=5) | 69.26 ± 1.28 (n=5) |
| sgc+gate 1 | 58.95 ± 1.26 (n=4) | 61.30 ± 0.18 (n=5) | 62.36 ± 0.39 (n=5) |

**cora** -- test

| tag | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 81.76 ± 0.62 (n=5) | 82.04 ± 1.28 (n=5) | 82.34 ± 0.59 (n=5) |
| appnp+gate 0.9 | 74.96 ± 0.82 (n=5) | 78.82 ± 1.14 (n=5) | 79.35 ± 0.53 (n=4) |
| appnp+gate 1 | 67.24 ± 1.91 (n=5) | 68.02 ± 2.09 (n=5) | 68.10 ± 2.78 (n=4) |
| gcn | 81.66 ± 0.84 (n=5) | 69.67 ± 6.03 (n=4) | 27.50 ± 6.97 (n=5) |
| gcn+gate 0.9 | 75.18 ± 1.48 (n=5) | 65.00 ± 6.18 (n=4) | 36.34 ± 6.70 (n=5) |
| gcn+gate 1 | 66.92 ± 1.20 (n=5) | 35.10 ± 6.08 (n=4) | 25.08 ± 11.23 (n=5) |
| gcnii | 78.70 ± 0.81 (n=4) | 77.62 ± 1.55 (n=5) | 79.06 ± 1.32 (n=5) |
| gcnii+gate 0.9 | 72.00 ± 3.72 (n=4) | 75.04 ± 2.47 (n=5) | 78.54 ± 1.57 (n=5) |
| gcnii+gate 1 | 63.44 ± 3.57 (n=5) | 61.92 ± 4.51 (n=5) | 65.48 ± 3.46 (n=5) |
| sgc | 77.84 ± 1.13 (n=5) | 78.06 ± 0.87 (n=5) | 70.80 ± 1.42 (n=5) |
| sgc+gate 0.9 | 70.22 ± 1.82 (n=5) | 77.00 ± 1.61 (n=5) | 78.14 ± 0.64 (n=5) |
| sgc+gate 1 | 59.58 ± 3.06 (n=5) | 61.28 ± 1.55 (n=5) | 62.58 ± 2.33 (n=5) |

**photo** -- test

| tag | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 90.24 ± 2.30 (n=5) | 89.46 ± 2.03 (n=5) | 89.55 ± 1.92 (n=5) |
| appnp+gate 0.9 | 88.50 ± 1.31 (n=5) | 89.50 ± 1.24 (n=5) | 89.24 ± 1.26 (n=4) |
| appnp+gate 1 | 85.48 ± 1.79 (n=5) | 85.98 ± 1.61 (n=5) | 86.28 ± 1.82 (n=4) |
| gcn | 89.55 ± 2.65 (n=5) | 74.65 ± 8.47 (n=5) | 27.24 ± 5.53 (n=4) |
| gcn+gate 0.9 | 88.62 ± 1.32 (n=5) | 78.99 ± 8.89 (n=4) | 37.32 ± 29.84 (n=5) |
| gcn+gate 1 | 85.13 ± 0.93 (n=5) | 66.97 ± 16.76 (n=4) | 20.05 ± 6.23 (n=5) |
| gcnii | 88.46 ± 3.16 (n=4) | 81.18 ± 5.49 (n=5) | 68.11 ± 8.62 (n=5) |
| gcnii+gate 0.9 | 85.12 ± 4.60 (n=4) | 84.11 ± 2.35 (n=5) | 75.81 ± 7.84 (n=5) |
| gcnii+gate 1 | 81.08 ± 5.10 (n=4) | 78.48 ± 2.26 (n=5) | 64.25 ± 12.74 (n=5) |
| sgc | 67.65 ± 7.61 (n=5) | 50.95 ± 7.56 (n=5) | 40.04 ± 8.70 (n=5) |
| sgc+gate 0.9 | 75.30 ± 3.37 (n=5) | 59.57 ± 9.32 (n=5) | 45.90 ± 5.17 (n=5) |
| sgc+gate 1 | 71.98 ± 5.75 (n=5) | 69.94 ± 6.47 (n=5) | 69.38 ± 5.46 (n=5) |

**pubmed** -- test

| tag | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 76.90 ± 0.42 (n=5) | 77.98 ± 0.42 (n=4) | 78.08 ± 0.30 (n=5) |
| appnp+gate 0.9 | 73.84 ± 1.04 (n=5) | 76.15 ± 1.84 (n=4) | 77.00 ± 0.29 (n=5) |
| appnp+gate 1 | 72.50 ± 1.63 (n=4) | 72.90 ± 1.81 (n=5) | 72.72 ± 2.02 (n=5) |
| gcn | 77.05 ± 0.21 (n=4) | 74.74 ± 1.82 (n=5) | 51.42 ± 11.61 (n=5) |
| gcn+gate 0.9 | 74.48 ± 0.40 (n=4) | 72.24 ± 7.86 (n=5) | 57.30 ± 4.77 (n=5) |
| gcn+gate 1 | 71.54 ± 0.94 (n=5) | 65.28 ± 10.18 (n=5) | 50.26 ± 11.34 (n=5) |
| gcnii | 77.02 ± 0.31 (n=5) | 77.72 ± 1.37 (n=5) | 78.80 ± 0.63 (n=5) |
| gcnii+gate 0.9 | 74.58 ± 0.16 (n=5) | 78.08 ± 1.02 (n=5) | 78.68 ± 1.05 (n=5) |
| gcnii+gate 1 | 72.44 ± 0.89 (n=5) | 73.84 ± 2.28 (n=5) | 72.46 ± 2.73 (n=5) |
| sgc | 75.02 ± 1.13 (n=5) | 70.76 ± 2.37 (n=5) | 67.62 ± 1.09 (n=4) |
| sgc+gate 0.9 | 72.72 ± 1.54 (n=5) | 72.54 ± 2.65 (n=5) | 71.12 ± 1.37 (n=4) |
| sgc+gate 1 | 70.46 ± 1.59 (n=5) | 70.02 ± 2.96 (n=5) | 71.12 ± 5.05 (n=4) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 4143748ccd73 | cora | gcnii | gcnii+gate 0.9 | 2 | 1 |
| 6f975b75e7ab | cora | gcnii | gcnii | 2 | 3 |
| d60f688e4d58 | cora | gcn | gcn+gate 1 | 10 | 0 |
| e40e77173c32 | cora | gcn | gcn+gate 0.9 | 10 | 2 |
| 215e2cb77c7a | cora | gcn | gcn | 10 | 4 |
| fd83f70b29c0 | cora | appnp | appnp+gate 1 | 30 | 1 |
| d4b3cd3b39c7 | cora | appnp | appnp+gate 0.9 | 30 | 3 |
| 1e1d4e2a2c15 | citeseer | appnp | appnp | 2 | 0 |
| 8d82d3b46f6f | citeseer | sgc | sgc+gate 1 | 2 | 2 |
| 9e69f66e307d | citeseer | sgc | sgc+gate 0.9 | 2 | 4 |
| be67ac117071 | citeseer | sgc | sgc | 10 | 1 |
| 4fdcad54918c | citeseer | gcnii | gcnii+gate 1 | 10 | 2 |
| 16f8708582d9 | citeseer | gcnii | gcnii+gate 0.9 | 10 | 4 |
| e109a3c8de41 | citeseer | gcnii | gcnii | 30 | 1 |
| e9892981b2ba | citeseer | gcn | gcn+gate 1 | 30 | 3 |
| 44f8fdf20466 | pubmed | gcn | gcn+gate 0.9 | 2 | 0 |
| 22ac7c0b5c2b | pubmed | gcn | gcn | 2 | 2 |
| 2de1468e1561 | pubmed | appnp | appnp+gate 1 | 2 | 4 |
| c531e1dc087c | pubmed | appnp | appnp+gate 0.9 | 10 | 1 |
| b41252ff852f | pubmed | appnp | appnp | 10 | 3 |
| b5c46199d039 | pubmed | sgc | sgc+gate 1 | 30 | 0 |
| f1651588cc97 | pubmed | sgc | sgc+gate 0.9 | 30 | 2 |
| d70ce0c72c0a | pubmed | sgc | sgc | 30 | 4 |
| 2154488897b7 | photo | gcnii | gcnii+gate 1 | 2 | 0 |
| 0f7837188378 | photo | gcnii | gcnii+gate 0.9 | 2 | 2 |
| 2cb542a7460e | photo | gcnii | gcnii | 2 | 4 |
| 1470b16bef10 | photo | gcn | gcn+gate 1 | 10 | 1 |
| cf363ef4d6df | photo | gcn | gcn+gate 0.9 | 10 | 3 |
| a10a6b86029d | photo | gcn | gcn | 30 | 0 |
| 961adccab0ea | photo | appnp | appnp+gate 1 | 30 | 2 |
| 99632e0bc6d6 | photo | appnp | appnp+gate 0.9 | 30 | 4 |
