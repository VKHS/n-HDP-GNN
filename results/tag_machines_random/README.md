# tag_machines_random

Sweep `configs/tag_machines_random.toml`: 45 runs expected, 45 completed, 0 failed, 0 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: c4bcf353559642c3745a092f3bb9ccd325887982

## test (accuracy in %)

**random** -- test

| tag | 14 |
|---|---|
| appnp drop | 57.86 ± 2.51 (n=5) |
| appnp+gate drop | 58.62 ± 2.02 (n=5) |
| gcn drop | 58.36 ± 1.79 (n=5) |
| gcn halo | 82.49 ± 2.09 (n=5) |
| gcn+gate drop | 59.71 ± 1.91 (n=5) |
| gcnii drop | 54.33 ± 2.19 (n=5) |
| gcnii halo | 82.50 ± 2.64 (n=5) |
| gcnii+gate drop | 56.90 ± 2.23 (n=5) |
| nhdp-published drop | 52.96 ± 1.94 (n=5) |

## systems.bytes_per_step_sent_per_rank (KiB that a rank sends per training step: the gradient all-reduce (ring estimate) plus, for the halo arms, the halo exchange)

**random** -- systems.bytes_per_step_sent_per_rank

| tag | 14 |
|---|---|
| appnp drop | 237.32 ± 0.00 (n=5) |
| appnp+gate drop | 237.32 ± 0.00 (n=5) |
| gcn drop | 237.32 ± 0.00 (n=5) |
| gcn halo | 3245.15 ± 14.39 (n=5) |
| gcn+gate drop | 237.32 ± 0.00 (n=5) |
| gcnii drop | 475.04 ± 0.00 (n=5) |
| gcnii halo | 21529.84 ± 100.72 (n=5) |
| gcnii+gate drop | 712.75 ± 0.00 (n=5) |
| nhdp-published drop | 424.89 ± 0.00 (n=5) |

## systems.rho (share of the edges that the partition cuts)

**random** -- systems.rho

| tag | 14 |
|---|---|
| appnp drop | 0.93 ± 0.00 (n=5) |
| appnp+gate drop | 0.93 ± 0.00 (n=5) |
| gcn drop | 0.93 ± 0.00 (n=5) |
| gcn halo | 0.93 ± 0.00 (n=5) |
| gcn+gate drop | 0.93 ± 0.00 (n=5) |
| gcnii drop | 0.93 ± 0.00 (n=5) |
| gcnii halo | 0.93 ± 0.00 (n=5) |
| gcnii+gate drop | 0.93 ± 0.00 (n=5) |
| nhdp-published drop | 0.93 ± 0.00 (n=5) |

