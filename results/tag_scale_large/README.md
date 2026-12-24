# tag_scale_large

Sweep `configs/tag_scale_large.toml`: 48 runs expected, 23 completed, 4 failed (4 memory), 21 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Failed runs are counted per cell by reason: *memory*: the run needed more memory than the budget while running alone.

Code commit(s) of the runs: 08528dcac7cd2615ffc73e2087b84b7cc06d1adc

## test (accuracy in %)

**test**

| tag | tag+nodes=200000 | tag+nodes=500000 |
|---|---|---|
| appnp | 88.58 ± 0.81 (n=3) |  |
| appnp+gate | 90.14 ± 0.44 (n=3) |  |
| gcn | 86.44 ± 0.72 (n=3) |  |
| mlp | 56.28 ± 2.05 (n=3) |  |
| nhdp-published | 80.09 ± 0.86 (n=3) | failed: 1 memory |
| nhdp-published 8 parts | 78.84 ± 5.14 (n=2) | failed: 1 memory |
| sgc | 81.81 ± 0.67 (n=3) | failed: 1 memory |
| sgc+gate | 86.21 ± 0.38 (n=3) | failed: 1 memory |

## timings.epoch_s_mean (seconds per training epoch (one thread))

**timings.epoch_s_mean**

| tag | tag+nodes=200000 | tag+nodes=500000 |
|---|---|---|
| appnp | 3.20 ± 1.16 (n=3) |  |
| appnp+gate | 3.31 ± 2.06 (n=3) |  |
| gcn | 2.53 ± 0.75 (n=3) |  |
| mlp | 1.89 ± 0.04 (n=3) |  |
| nhdp-published | 15.37 ± 3.98 (n=3) | failed: 1 memory |
| nhdp-published 8 parts | 9.77 ± 1.32 (n=2) | failed: 1 memory |
| sgc | 0.17 ± 0.02 (n=3) | failed: 1 memory |
| sgc+gate | 0.13 ± 0.06 (n=3) | failed: 1 memory |

## peak_rss_mb (peak resident memory of the run's process in MB)

**peak_rss_mb**

| tag | tag+nodes=200000 | tag+nodes=500000 |
|---|---|---|
| appnp | 2391.95 ± 91.22 (n=3) |  |
| appnp+gate | 2561.30 ± 9.29 (n=3) |  |
| gcn | 2719.91 ± 14.70 (n=3) |  |
| mlp | 2196.65 ± 13.88 (n=3) |  |
| nhdp-published | 12717.10 ± 236.63 (n=3) | failed: 1 memory |
| nhdp-published 8 parts | 3053.99 ± 95.72 (n=2) | failed: 1 memory |
| sgc | 7559.27 ± 1.16 (n=3) | failed: 1 memory |
| sgc+gate | 7702.97 ± 1.17 (n=3) | failed: 1 memory |

## Failed runs

| key | dataset | model | tag | depth | seed | reason | detail |
|---|---|---|---|---|---|---|---|
| fbe8e54ca422 | tag+nodes=500000 | nhdp | nhdp-published | 2 | 0 | memory | exceeded the 13 GB memory budget while running alone (13542 MB) |
| c6a21775fecb | tag+nodes=500000 | nhdp | nhdp-published 8 parts | 2 | 0 | memory | exceeded the 13 GB memory budget while running alone (13313 MB) |
| aa1aaa2bad10 | tag+nodes=500000 | sgc | sgc | 2 | 0 | memory | exceeded the 13 GB memory budget while running alone (13800 MB) |
| f8f2c68a2ccb | tag+nodes=500000 | sgc | sgc+gate | 4 | 0 | memory | exceeded the 13 GB memory budget while running alone (13334 MB) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 323574d0d9c0 | tag+nodes=200000 | nhdp | nhdp-published 8 parts | 2 | 2 |
| 9def669c450a | tag+nodes=500000 | appnp | appnp+gate | 8 | 0 |
| a9ce81681472 | tag+nodes=500000 | appnp | appnp | 8 | 0 |
| 101f7f11740f | tag+nodes=500000 | gcn | gcn | 2 | 0 |
| 96c782319d17 | tag+nodes=500000 | mlp | mlp | 2 | 0 |
| 26346d71f941 | tag+nodes=500000 | nhdp | nhdp-published | 2 | 1 |
| ad0b4d313b95 | tag+nodes=500000 | appnp | appnp+gate | 8 | 1 |
| c0bc34556181 | tag+nodes=500000 | sgc | sgc+gate | 4 | 1 |
| a6bae4176557 | tag+nodes=500000 | appnp | appnp | 8 | 1 |
| 7660b539dbc6 | tag+nodes=500000 | sgc | sgc | 2 | 1 |
| a942a294b0fa | tag+nodes=500000 | gcn | gcn | 2 | 1 |
| 8ed7e3aecd21 | tag+nodes=500000 | mlp | mlp | 2 | 1 |
| e56d32ed71b8 | tag+nodes=500000 | nhdp | nhdp-published 8 parts | 2 | 1 |
| ff7416d408e9 | tag+nodes=500000 | nhdp | nhdp-published | 2 | 2 |
| adbdb01d7e3d | tag+nodes=500000 | appnp | appnp+gate | 8 | 2 |
| 363c8b84c274 | tag+nodes=500000 | sgc | sgc+gate | 4 | 2 |
| 346b372f7825 | tag+nodes=500000 | appnp | appnp | 8 | 2 |
| 4fada30284f1 | tag+nodes=500000 | sgc | sgc | 2 | 2 |
| 9ce96d8a919f | tag+nodes=500000 | gcn | gcn | 2 | 2 |
| 9135096b25e3 | tag+nodes=500000 | mlp | mlp | 2 | 2 |
| 222d9cf7e8ae | tag+nodes=500000 | nhdp | nhdp-published 8 parts | 2 | 2 |
