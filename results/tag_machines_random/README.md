# tag_machines_random

Sweep `configs/tag_machines_random.toml`: 45 runs expected, 11 completed, 0 failed, 34 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: c4bcf353559642c3745a092f3bb9ccd325887982

## test (accuracy in %)

**random** -- test

| tag | 14 |
|---|---|
| appnp drop | 57.20 (n=1) |
| appnp+gate drop | 61.02 (n=1) |
| gcn drop | 57.51 (n=1) |
| gcn halo | 81.02 (n=1) |
| gcn+gate drop | 58.79 ± 1.47 (n=2) |
| gcnii drop | 57.16 (n=1) |
| gcnii halo | 83.52 ± 1.51 (n=2) |
| gcnii+gate drop | 56.11 (n=1) |
| nhdp-published drop | 54.80 (n=1) |

## systems.bytes_per_step_sent_per_rank (KiB that a rank sends per training step: the gradient all-reduce (ring estimate) plus, for the halo arms, the halo exchange)

**random** -- systems.bytes_per_step_sent_per_rank

| tag | 14 |
|---|---|
| appnp drop | 237.32 (n=1) |
| appnp+gate drop | 237.32 (n=1) |
| gcn drop | 237.32 (n=1) |
| gcn halo | 3251.75 (n=1) |
| gcn+gate drop | 237.32 ± 0.00 (n=2) |
| gcnii drop | 475.04 (n=1) |
| gcnii halo | 21581.54 ± 466.95 (n=2) |
| gcnii+gate drop | 712.75 (n=1) |
| nhdp-published drop | 424.89 (n=1) |

## systems.rho (share of the edges that the partition cuts)

**random** -- systems.rho

| tag | 14 |
|---|---|
| appnp drop | 0.93 (n=1) |
| appnp+gate drop | 0.93 (n=1) |
| gcn drop | 0.93 (n=1) |
| gcn halo | 0.93 (n=1) |
| gcn+gate drop | 0.93 ± 0.00 (n=2) |
| gcnii drop | 0.93 (n=1) |
| gcnii halo | 0.93 ± 0.00 (n=2) |
| gcnii+gate drop | 0.93 (n=1) |
| nhdp-published drop | 0.93 (n=1) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 5c4f6d5d6b2d | tag | nhdp | nhdp-published drop | 2 | 0 |
| 2d62267a7fa9 | tag | appnp | appnp+gate drop | 8 | 0 |
| 75f3754bbe31 | tag | gcnii | gcnii+gate drop | 16 | 0 |
| a8f2d17272c6 | tag | appnp | appnp drop | 8 | 0 |
| 6fb366d58c34 | tag | gcnii | gcnii drop | 8 | 0 |
| 489e47284feb | tag | gcn | gcn drop | 2 | 0 |
| e76365df55b8 | tag | gcn | gcn halo | 2 | 0 |
| 4bb392ff6f75 | tag | nhdp | nhdp-published drop | 2 | 1 |
| a1a4f548e190 | tag | appnp | appnp+gate drop | 8 | 1 |
| 8b13a66a56c2 | tag | gcn | gcn+gate drop | 2 | 1 |
| 917af453deec | tag | appnp | appnp drop | 8 | 1 |
| 33ef5e12beb4 | tag | gcnii | gcnii drop | 8 | 1 |
| c207911b6561 | tag | gcnii | gcnii halo | 8 | 1 |
| 5413ba1caf90 | tag | gcn | gcn halo | 2 | 1 |
| 43f58ca76001 | tag | nhdp | nhdp-published drop | 2 | 2 |
| 2784a6916d3f | tag | gcnii | gcnii+gate drop | 16 | 2 |
| 350b2a20cf67 | tag | gcn | gcn+gate drop | 2 | 2 |
| 7e1f3349073b | tag | appnp | appnp drop | 8 | 2 |
| 86f387bb3a4c | tag | gcn | gcn drop | 2 | 2 |
| d048cae2030f | tag | gcnii | gcnii halo | 8 | 2 |
| eae0f635915e | tag | gcn | gcn halo | 2 | 2 |
| 65ae968434ce | tag | appnp | appnp+gate drop | 8 | 3 |
| 5bc845df7b50 | tag | gcnii | gcnii+gate drop | 16 | 3 |
| 463c52ee7d42 | tag | gcn | gcn+gate drop | 2 | 3 |
| f0b952853411 | tag | gcnii | gcnii drop | 8 | 3 |
| 6e3e1a759256 | tag | gcn | gcn drop | 2 | 3 |
| eceb3a39110c | tag | gcnii | gcnii halo | 8 | 3 |
| ea4dd03bda56 | tag | nhdp | nhdp-published drop | 2 | 4 |
| 11d63576d170 | tag | appnp | appnp+gate drop | 8 | 4 |
| f7469457e009 | tag | gcnii | gcnii+gate drop | 16 | 4 |
| bc59b85aec75 | tag | appnp | appnp drop | 8 | 4 |
| d7bd3a8d7d05 | tag | gcnii | gcnii drop | 8 | 4 |
| 48b1c0a5a426 | tag | gcn | gcn drop | 2 | 4 |
| 8b0d57d4b3b8 | tag | gcn | gcn halo | 2 | 4 |
