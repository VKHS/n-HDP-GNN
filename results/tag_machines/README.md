# tag_machines

Sweep `configs/tag_machines.toml`: 180 runs expected, 180 completed, 0 failed, 0 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: c4bcf353559642c3745a092f3bb9ccd325887982

## test (accuracy in %)

**community** -- test

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| appnp drop | 85.22 ± 1.94 (n=5) | 84.95 ± 1.58 (n=5) | 85.14 ± 1.54 (n=5) | 85.28 ± 1.99 (n=5) |
| appnp+gate drop | 86.49 ± 1.75 (n=5) | 86.44 ± 1.60 (n=5) | 86.35 ± 1.99 (n=5) | 86.25 ± 1.78 (n=5) |
| gcn drop | 82.45 ± 2.41 (n=5) | 82.51 ± 2.33 (n=5) | 82.71 ± 2.21 (n=5) | 82.60 ± 2.18 (n=5) |
| gcn halo | 82.42 ± 2.07 (n=5) | 82.49 ± 2.39 (n=5) | 82.49 ± 2.26 (n=5) | 82.32 ± 2.25 (n=5) |
| gcn+gate drop | 85.21 ± 1.74 (n=5) | 85.08 ± 1.55 (n=5) | 85.16 ± 1.63 (n=5) | 85.20 ± 1.80 (n=5) |
| gcnii drop | 82.80 ± 1.93 (n=5) | 82.37 ± 2.28 (n=5) | 82.76 ± 2.35 (n=5) | 82.52 ± 1.37 (n=5) |
| gcnii halo | 82.84 ± 1.93 (n=5) | 82.28 ± 1.48 (n=5) | 82.20 ± 2.55 (n=5) | 82.40 ± 2.13 (n=5) |
| gcnii+gate drop | 83.71 ± 1.39 (n=5) | 83.55 ± 1.65 (n=5) | 83.60 ± 1.79 (n=5) | 83.82 ± 1.57 (n=5) |
| nhdp-published drop | 76.01 ± 2.11 (n=5) | 75.82 ± 1.66 (n=5) | 75.99 ± 1.75 (n=5) | 76.48 ± 1.98 (n=5) |

## systems.bytes_per_step_sent_per_rank (KiB that a rank sends per training step: the gradient all-reduce (ring estimate) plus, for the halo arms, the halo exchange)

**community** -- systems.bytes_per_step_sent_per_rank

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| appnp drop | 127.79 ± 0.00 (n=5) | 191.68 ± 0.00 (n=5) | 223.63 ± 0.00 (n=5) | 237.32 ± 0.00 (n=5) |
| appnp+gate drop | 127.79 ± 0.00 (n=5) | 191.68 ± 0.00 (n=5) | 223.63 ± 0.00 (n=5) | 237.32 ± 0.00 (n=5) |
| gcn drop | 127.79 ± 0.00 (n=5) | 191.68 ± 0.00 (n=5) | 223.63 ± 0.00 (n=5) | 237.32 ± 0.00 (n=5) |
| gcn halo | 1412.49 ± 14.44 (n=5) | 1259.48 ± 16.14 (n=5) | 881.18 ± 8.03 (n=5) | 646.16 ± 4.49 (n=5) |
| gcn+gate drop | 127.79 ± 0.00 (n=5) | 191.68 ± 0.00 (n=5) | 223.63 ± 0.00 (n=5) | 237.32 ± 0.00 (n=5) |
| gcnii drop | 255.79 ± 0.00 (n=5) | 383.68 ± 0.00 (n=5) | 447.63 ± 0.00 (n=5) | 475.04 ± 0.00 (n=5) |
| gcnii halo | 9248.69 ± 101.10 (n=5) | 7858.28 ± 112.99 (n=5) | 5050.48 ± 56.22 (n=5) | 3336.89 ± 31.43 (n=5) |
| gcnii+gate drop | 383.79 ± 0.00 (n=5) | 575.68 ± 0.00 (n=5) | 671.63 ± 0.00 (n=5) | 712.75 ± 0.00 (n=5) |
| nhdp-published drop | 228.79 ± 0.00 (n=5) | 343.18 ± 0.00 (n=5) | 400.38 ± 0.00 (n=5) | 424.89 ± 0.00 (n=5) |

## systems.rho (share of the edges that the partition cuts)

**community** -- systems.rho

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| appnp drop | 0.06 ± 0.00 (n=5) | 0.08 ± 0.00 (n=5) | 0.10 ± 0.00 (n=5) | 0.10 ± 0.00 (n=5) |
| appnp+gate drop | 0.06 ± 0.00 (n=5) | 0.08 ± 0.00 (n=5) | 0.10 ± 0.00 (n=5) | 0.10 ± 0.00 (n=5) |
| gcn drop | 0.06 ± 0.00 (n=5) | 0.08 ± 0.00 (n=5) | 0.10 ± 0.00 (n=5) | 0.10 ± 0.00 (n=5) |
| gcn halo | 0.06 ± 0.00 (n=5) | 0.08 ± 0.00 (n=5) | 0.10 ± 0.00 (n=5) | 0.10 ± 0.00 (n=5) |
| gcn+gate drop | 0.06 ± 0.00 (n=5) | 0.08 ± 0.00 (n=5) | 0.10 ± 0.00 (n=5) | 0.10 ± 0.00 (n=5) |
| gcnii drop | 0.06 ± 0.00 (n=5) | 0.08 ± 0.00 (n=5) | 0.10 ± 0.00 (n=5) | 0.10 ± 0.00 (n=5) |
| gcnii halo | 0.06 ± 0.00 (n=5) | 0.08 ± 0.00 (n=5) | 0.10 ± 0.00 (n=5) | 0.10 ± 0.00 (n=5) |
| gcnii+gate drop | 0.06 ± 0.00 (n=5) | 0.08 ± 0.00 (n=5) | 0.10 ± 0.00 (n=5) | 0.10 ± 0.00 (n=5) |
| nhdp-published drop | 0.06 ± 0.00 (n=5) | 0.08 ± 0.00 (n=5) | 0.10 ± 0.00 (n=5) | 0.10 ± 0.00 (n=5) |

