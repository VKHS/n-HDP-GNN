# tag_machines_random

Sweep `configs/tag_machines_random.toml`: 45 runs expected, 22 completed, 0 failed, 23 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: c4bcf353559642c3745a092f3bb9ccd325887982

## test (accuracy in %)

**random** -- test

| tag | 14 |
|---|---|
| appnp drop | 59.31 ± 26.76 (n=2) |
| appnp+gate drop | 59.15 ± 23.69 (n=2) |
| gcn drop | 57.37 ± 0.30 (n=3) |
| gcn halo | 82.86 ± 23.38 (n=2) |
| gcn+gate drop | 59.42 ± 2.72 (n=3) |
| gcnii drop | 55.10 ± 26.22 (n=2) |
| gcnii halo | 82.40 ± 4.83 (n=3) |
| gcnii+gate drop | 55.73 ± 2.52 (n=3) |
| nhdp-published drop | 54.45 ± 4.54 (n=2) |

## systems.bytes_per_step_sent_per_rank (KiB that a rank sends per training step: the gradient all-reduce (ring estimate) plus, for the halo arms, the halo exchange)

**random** -- systems.bytes_per_step_sent_per_rank

| tag | 14 |
|---|---|
| appnp drop | 237.32 ± 0.00 (n=2) |
| appnp+gate drop | 237.32 ± 0.00 (n=2) |
| gcn drop | 237.32 ± 0.00 (n=3) |
| gcn halo | 3239.55 ± 154.97 (n=2) |
| gcn+gate drop | 237.32 ± 0.00 (n=3) |
| gcnii drop | 475.04 ± 0.00 (n=2) |
| gcnii halo | 21579.70 ± 91.63 (n=3) |
| gcnii+gate drop | 712.75 ± 0.00 (n=3) |
| nhdp-published drop | 424.89 ± 0.00 (n=2) |

## systems.rho (share of the edges that the partition cuts)

**random** -- systems.rho

| tag | 14 |
|---|---|
| appnp drop | 0.93 ± 0.01 (n=2) |
| appnp+gate drop | 0.93 ± 0.01 (n=2) |
| gcn drop | 0.93 ± 0.00 (n=3) |
| gcn halo | 0.93 ± 0.01 (n=2) |
| gcn+gate drop | 0.93 ± 0.00 (n=3) |
| gcnii drop | 0.93 ± 0.01 (n=2) |
| gcnii halo | 0.93 ± 0.00 (n=3) |
| gcnii+gate drop | 0.93 ± 0.00 (n=3) |
| nhdp-published drop | 0.93 ± 0.01 (n=2) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 5c4f6d5d6b2d | tag | nhdp | nhdp-published drop | 2 | 0 |
| 2d62267a7fa9 | tag | appnp | appnp+gate drop | 8 | 0 |
| a8f2d17272c6 | tag | appnp | appnp drop | 8 | 0 |
| 6fb366d58c34 | tag | gcnii | gcnii drop | 8 | 0 |
| e76365df55b8 | tag | gcn | gcn halo | 2 | 0 |
| 4bb392ff6f75 | tag | nhdp | nhdp-published drop | 2 | 1 |
| 8b13a66a56c2 | tag | gcn | gcn+gate drop | 2 | 1 |
| 917af453deec | tag | appnp | appnp drop | 8 | 1 |
| c207911b6561 | tag | gcnii | gcnii halo | 8 | 1 |
| 5413ba1caf90 | tag | gcn | gcn halo | 2 | 1 |
| 2784a6916d3f | tag | gcnii | gcnii+gate drop | 16 | 2 |
| 350b2a20cf67 | tag | gcn | gcn+gate drop | 2 | 2 |
| 86f387bb3a4c | tag | gcn | gcn drop | 2 | 2 |
| d048cae2030f | tag | gcnii | gcnii halo | 8 | 2 |
| 65ae968434ce | tag | appnp | appnp+gate drop | 8 | 3 |
| 5bc845df7b50 | tag | gcnii | gcnii+gate drop | 16 | 3 |
| f0b952853411 | tag | gcnii | gcnii drop | 8 | 3 |
| 6e3e1a759256 | tag | gcn | gcn drop | 2 | 3 |
| ea4dd03bda56 | tag | nhdp | nhdp-published drop | 2 | 4 |
| 11d63576d170 | tag | appnp | appnp+gate drop | 8 | 4 |
| bc59b85aec75 | tag | appnp | appnp drop | 8 | 4 |
| d7bd3a8d7d05 | tag | gcnii | gcnii drop | 8 | 4 |
| 8b0d57d4b3b8 | tag | gcn | gcn halo | 2 | 4 |
