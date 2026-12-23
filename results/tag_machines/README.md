# tag_machines

Sweep `configs/tag_machines.toml`: 180 runs expected, 156 completed, 0 failed, 24 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: c4bcf353559642c3745a092f3bb9ccd325887982

## test (accuracy in %)

**community** -- test

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| appnp drop | 85.22 ± 1.94 (n=5) | 84.95 ± 1.58 (n=5) | 85.14 ± 1.54 (n=5) | 85.28 ± 1.99 (n=5) |
| appnp+gate drop | 86.49 ± 1.75 (n=5) | 86.44 ± 1.60 (n=5) | 86.35 ± 1.99 (n=5) | 86.25 ± 1.78 (n=5) |
| gcn drop | 82.45 ± 2.41 (n=5) | 82.51 ± 2.33 (n=5) | 82.71 ± 2.21 (n=5) | 82.60 ± 2.18 (n=5) |
| gcn halo | 82.49 ± 4.52 (n=3) | 82.50 ± 4.78 (n=3) | 82.59 ± 4.58 (n=3) | 82.49 ± 4.61 (n=3) |
| gcn+gate drop | 85.21 ± 1.74 (n=5) | 85.08 ± 1.55 (n=5) | 85.16 ± 1.63 (n=5) | 85.20 ± 1.80 (n=5) |
| gcnii drop | 83.59 ± 3.87 (n=3) | 83.51 ± 3.11 (n=3) | 83.86 ± 4.04 (n=3) | 83.17 ± 2.14 (n=3) |
| gcnii halo | 82.84 ± 1.93 (n=5) | 82.28 ± 1.48 (n=5) | 82.20 ± 2.55 (n=5) | 82.40 ± 2.13 (n=5) |
| gcnii+gate drop | 83.72 ± 3.70 (n=3) | 83.80 ± 4.14 (n=3) | 84.09 ± 3.93 (n=3) | 84.17 ± 3.48 (n=3) |
| nhdp-published drop | 76.01 ± 2.11 (n=5) | 75.82 ± 1.66 (n=5) | 75.99 ± 1.75 (n=5) | 76.48 ± 1.98 (n=5) |

## systems.bytes_per_step_sent_per_rank (KiB that a rank sends per training step: the gradient all-reduce (ring estimate) plus, for the halo arms, the halo exchange)

**community** -- systems.bytes_per_step_sent_per_rank

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| appnp drop | 127.79 ± 0.00 (n=5) | 191.68 ± 0.00 (n=5) | 223.63 ± 0.00 (n=5) | 237.32 ± 0.00 (n=5) |
| appnp+gate drop | 127.79 ± 0.00 (n=5) | 191.68 ± 0.00 (n=5) | 223.63 ± 0.00 (n=5) | 237.32 ± 0.00 (n=5) |
| gcn drop | 127.79 ± 0.00 (n=5) | 191.68 ± 0.00 (n=5) | 223.63 ± 0.00 (n=5) | 237.32 ± 0.00 (n=5) |
| gcn halo | 1418.79 ± 26.96 (n=3) | 1263.98 ± 11.15 (n=3) | 884.80 ± 10.11 (n=3) | 647.47 ± 4.90 (n=3) |
| gcn+gate drop | 127.79 ± 0.00 (n=5) | 191.68 ± 0.00 (n=5) | 223.63 ± 0.00 (n=5) | 237.32 ± 0.00 (n=5) |
| gcnii drop | 255.79 ± 0.00 (n=3) | 383.68 ± 0.00 (n=3) | 447.63 ± 0.00 (n=3) | 475.04 ± 0.00 (n=3) |
| gcnii halo | 9248.69 ± 101.10 (n=5) | 7858.28 ± 112.99 (n=5) | 5050.48 ± 56.22 (n=5) | 3336.89 ± 31.43 (n=5) |
| gcnii+gate drop | 383.79 ± 0.00 (n=3) | 575.68 ± 0.00 (n=3) | 671.63 ± 0.00 (n=3) | 712.75 ± 0.00 (n=3) |
| nhdp-published drop | 228.79 ± 0.00 (n=5) | 343.18 ± 0.00 (n=5) | 400.38 ± 0.00 (n=5) | 424.89 ± 0.00 (n=5) |

## systems.rho (share of the edges that the partition cuts)

**community** -- systems.rho

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| appnp drop | 0.06 ± 0.00 (n=5) | 0.08 ± 0.00 (n=5) | 0.10 ± 0.00 (n=5) | 0.10 ± 0.00 (n=5) |
| appnp+gate drop | 0.06 ± 0.00 (n=5) | 0.08 ± 0.00 (n=5) | 0.10 ± 0.00 (n=5) | 0.10 ± 0.00 (n=5) |
| gcn drop | 0.06 ± 0.00 (n=5) | 0.08 ± 0.00 (n=5) | 0.10 ± 0.00 (n=5) | 0.10 ± 0.00 (n=5) |
| gcn halo | 0.06 ± 0.00 (n=3) | 0.08 ± 0.00 (n=3) | 0.10 ± 0.00 (n=3) | 0.10 ± 0.00 (n=3) |
| gcn+gate drop | 0.06 ± 0.00 (n=5) | 0.08 ± 0.00 (n=5) | 0.10 ± 0.00 (n=5) | 0.10 ± 0.00 (n=5) |
| gcnii drop | 0.06 ± 0.00 (n=3) | 0.08 ± 0.00 (n=3) | 0.10 ± 0.00 (n=3) | 0.10 ± 0.00 (n=3) |
| gcnii halo | 0.06 ± 0.00 (n=5) | 0.08 ± 0.00 (n=5) | 0.10 ± 0.00 (n=5) | 0.10 ± 0.00 (n=5) |
| gcnii+gate drop | 0.06 ± 0.00 (n=3) | 0.08 ± 0.00 (n=3) | 0.10 ± 0.00 (n=3) | 0.10 ± 0.00 (n=3) |
| nhdp-published drop | 0.06 ± 0.00 (n=5) | 0.08 ± 0.00 (n=5) | 0.10 ± 0.00 (n=5) | 0.10 ± 0.00 (n=5) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 530d6ff48543 | tag | gcnii | gcnii+gate drop | 16 | 0 |
| 30f10a487942 | tag | gcnii | gcnii drop | 8 | 1 |
| 5254f9dd66b4 | tag | gcn | gcn halo | 2 | 1 |
| 730e5fa3cfca | tag | gcnii | gcnii+gate drop | 16 | 3 |
| 6cb837f5efdd | tag | gcnii | gcnii drop | 8 | 3 |
| e029c764a0e4 | tag | gcn | gcn halo | 2 | 4 |
| bcd717fc75a3 | tag | gcnii | gcnii+gate drop | 16 | 0 |
| 08eaedc28957 | tag | gcnii | gcnii drop | 8 | 1 |
| 6c00f1bb433f | tag | gcn | gcn halo | 2 | 1 |
| c39192a51b15 | tag | gcnii | gcnii+gate drop | 16 | 3 |
| 16e4c1527f05 | tag | gcnii | gcnii drop | 8 | 3 |
| 584355f7728c | tag | gcn | gcn halo | 2 | 4 |
| 4e0dd96fd458 | tag | gcnii | gcnii+gate drop | 16 | 0 |
| 54e535bfeb4e | tag | gcnii | gcnii drop | 8 | 1 |
| cf796d645ca2 | tag | gcn | gcn halo | 2 | 1 |
| e7c830b74db0 | tag | gcnii | gcnii+gate drop | 16 | 3 |
| 5c29518cd5e3 | tag | gcnii | gcnii drop | 8 | 3 |
| a90226f27362 | tag | gcn | gcn halo | 2 | 4 |
| 4a11a2b404f7 | tag | gcnii | gcnii+gate drop | 16 | 0 |
| 0c42a9172382 | tag | gcnii | gcnii drop | 8 | 1 |
| 2939b89cdf12 | tag | gcn | gcn halo | 2 | 1 |
| d68daa14994d | tag | gcnii | gcnii+gate drop | 16 | 3 |
| 4fd16085ff20 | tag | gcnii | gcnii drop | 8 | 3 |
| 84d7ec136170 | tag | gcn | gcn halo | 2 | 4 |
