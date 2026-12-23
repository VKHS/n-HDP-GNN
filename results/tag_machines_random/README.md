# tag_machines_random

Sweep `configs/tag_machines_random.toml`: 45 runs expected, 34 completed, 0 failed, 11 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: c4bcf353559642c3745a092f3bb9ccd325887982

## test (accuracy in %)

**random** -- test

| tag | 14 |
|---|---|
| appnp drop | 58.17 ± 3.48 (n=4) |
| appnp+gate drop | 59.30 ± 4.68 (n=3) |
| gcn drop | 58.17 ± 2.54 (n=4) |
| gcn halo | 82.89 ± 2.62 (n=4) |
| gcn+gate drop | 59.16 ± 1.65 (n=4) |
| gcnii drop | 54.49 ± 5.76 (n=3) |
| gcnii halo | 81.89 ± 3.00 (n=4) |
| gcnii+gate drop | 56.60 ± 3.05 (n=4) |
| nhdp-published drop | 53.41 ± 2.19 (n=4) |

## systems.bytes_per_step_sent_per_rank (KiB that a rank sends per training step: the gradient all-reduce (ring estimate) plus, for the halo arms, the halo exchange)

**random** -- systems.bytes_per_step_sent_per_rank

| tag | 14 |
|---|---|
| appnp drop | 237.32 ± 0.00 (n=4) |
| appnp+gate drop | 237.32 ± 0.00 (n=3) |
| gcn drop | 237.32 ± 0.00 (n=4) |
| gcn halo | 3246.05 ± 20.97 (n=4) |
| gcn+gate drop | 237.32 ± 0.00 (n=4) |
| gcnii drop | 475.04 ± 0.00 (n=3) |
| gcnii halo | 21560.97 ± 76.48 (n=4) |
| gcnii+gate drop | 712.75 ± 0.00 (n=4) |
| nhdp-published drop | 424.89 ± 0.00 (n=4) |

## systems.rho (share of the edges that the partition cuts)

**random** -- systems.rho

| tag | 14 |
|---|---|
| appnp drop | 0.93 ± 0.00 (n=4) |
| appnp+gate drop | 0.93 ± 0.00 (n=3) |
| gcn drop | 0.93 ± 0.00 (n=4) |
| gcn halo | 0.93 ± 0.00 (n=4) |
| gcn+gate drop | 0.93 ± 0.00 (n=4) |
| gcnii drop | 0.93 ± 0.00 (n=3) |
| gcnii halo | 0.93 ± 0.00 (n=4) |
| gcnii+gate drop | 0.93 ± 0.00 (n=4) |
| nhdp-published drop | 0.93 ± 0.00 (n=4) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 2d62267a7fa9 | tag | appnp | appnp+gate drop | 8 | 0 |
| 6fb366d58c34 | tag | gcnii | gcnii drop | 8 | 0 |
| 4bb392ff6f75 | tag | nhdp | nhdp-published drop | 2 | 1 |
| 917af453deec | tag | appnp | appnp drop | 8 | 1 |
| 5413ba1caf90 | tag | gcn | gcn halo | 2 | 1 |
| 350b2a20cf67 | tag | gcn | gcn+gate drop | 2 | 2 |
| d048cae2030f | tag | gcnii | gcnii halo | 8 | 2 |
| 5bc845df7b50 | tag | gcnii | gcnii+gate drop | 16 | 3 |
| 6e3e1a759256 | tag | gcn | gcn drop | 2 | 3 |
| 11d63576d170 | tag | appnp | appnp+gate drop | 8 | 4 |
| d7bd3a8d7d05 | tag | gcnii | gcnii drop | 8 | 4 |
