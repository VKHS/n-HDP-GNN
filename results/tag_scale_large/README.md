# tag_scale_large

Sweep `configs/tag_scale_large.toml`: 48 runs expected, 33 completed, 12 failed (12 memory), 3 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Failed runs are counted per cell by reason: *memory*: the run needed more memory than the budget while running alone.

Code commit(s) of the runs: 08528dcac7cd2615ffc73e2087b84b7cc06d1adc

## test (accuracy in %)

**test**

| tag | tag+nodes=200000 | tag+nodes=500000 |
|---|---|---|
| appnp | 88.58 ± 0.81 (n=3) | 88.49 ± 1.09 (n=3) |
| appnp+gate | 90.14 ± 0.44 (n=3) | 89.73 ± 2.21 (n=2) |
| gcn | 86.44 ± 0.72 (n=3) | 86.21 ± 4.97 (n=2) |
| mlp | 56.28 ± 2.05 (n=3) | 55.76 ± 5.44 (n=2) |
| nhdp-published | 80.09 ± 0.86 (n=3) | failed: 3 memory |
| nhdp-published 8 parts | 79.09 ± 1.49 (n=3) | failed: 3 memory |
| sgc | 81.81 ± 0.67 (n=3) | failed: 3 memory |
| sgc+gate | 86.21 ± 0.38 (n=3) | failed: 3 memory |

## timings.epoch_s_mean (seconds per training epoch (one thread))

**timings.epoch_s_mean**

| tag | tag+nodes=200000 | tag+nodes=500000 |
|---|---|---|
| appnp | 3.20 ± 1.16 (n=3) | 11.89 ± 3.38 (n=3) |
| appnp+gate | 3.31 ± 2.06 (n=3) | 8.35 ± 9.34 (n=2) |
| gcn | 2.53 ± 0.75 (n=3) | 6.11 ± 0.63 (n=2) |
| mlp | 1.89 ± 0.04 (n=3) | 4.33 ± 6.95 (n=2) |
| nhdp-published | 15.37 ± 3.98 (n=3) | failed: 3 memory |
| nhdp-published 8 parts | 10.59 ± 3.54 (n=3) | failed: 3 memory |
| sgc | 0.17 ± 0.02 (n=3) | failed: 3 memory |
| sgc+gate | 0.13 ± 0.06 (n=3) | failed: 3 memory |

## peak_rss_mb (peak resident memory of the run's process in MB)

**peak_rss_mb**

| tag | tag+nodes=200000 | tag+nodes=500000 |
|---|---|---|
| appnp | 2391.95 ± 91.22 (n=3) | 5071.01 ± 248.68 (n=3) |
| appnp+gate | 2561.30 ± 9.29 (n=3) | 5718.97 ± 2.90 (n=2) |
| gcn | 2719.91 ± 14.70 (n=3) | 5919.53 ± 8.88 (n=2) |
| mlp | 2196.65 ± 13.88 (n=3) | 4683.61 ± 0.52 (n=2) |
| nhdp-published | 12717.10 ± 236.63 (n=3) | failed: 3 memory |
| nhdp-published 8 parts | 3048.13 ± 31.39 (n=3) | failed: 3 memory |
| sgc | 7559.27 ± 1.16 (n=3) | failed: 3 memory |
| sgc+gate | 7702.97 ± 1.17 (n=3) | failed: 3 memory |

## Failed runs

| key | dataset | model | tag | depth | seed | reason | detail |
|---|---|---|---|---|---|---|---|
| fbe8e54ca422 | tag+nodes=500000 | nhdp | nhdp-published | 2 | 0 | memory | exceeded the 13 GB memory budget while running alone (13542 MB) |
| 26346d71f941 | tag+nodes=500000 | nhdp | nhdp-published | 2 | 1 | memory | exceeded the 13 GB memory budget while running alone (13565 MB) |
| ff7416d408e9 | tag+nodes=500000 | nhdp | nhdp-published | 2 | 2 | memory | exceeded the 13 GB memory budget while running alone (13890 MB) |
| c6a21775fecb | tag+nodes=500000 | nhdp | nhdp-published 8 parts | 2 | 0 | memory | exceeded the 13 GB memory budget while running alone (13313 MB) |
| e56d32ed71b8 | tag+nodes=500000 | nhdp | nhdp-published 8 parts | 2 | 1 | memory | exceeded the 13 GB memory budget while running alone (13314 MB) |
| 222d9cf7e8ae | tag+nodes=500000 | nhdp | nhdp-published 8 parts | 2 | 2 | memory | exceeded the 13 GB memory budget while running alone (13315 MB) |
| aa1aaa2bad10 | tag+nodes=500000 | sgc | sgc | 2 | 0 | memory | exceeded the 13 GB memory budget while running alone (13800 MB) |
| 7660b539dbc6 | tag+nodes=500000 | sgc | sgc | 2 | 1 | memory | exceeded the 13 GB memory budget while running alone (13650 MB) |
| 4fada30284f1 | tag+nodes=500000 | sgc | sgc | 2 | 2 | memory | exceeded the 13 GB memory budget while running alone (13590 MB) |
| f8f2c68a2ccb | tag+nodes=500000 | sgc | sgc+gate | 4 | 0 | memory | exceeded the 13 GB memory budget while running alone (13334 MB) |
| c0bc34556181 | tag+nodes=500000 | sgc | sgc+gate | 4 | 1 | memory | exceeded the 13 GB memory budget while running alone (13736 MB) |
| 363c8b84c274 | tag+nodes=500000 | sgc | sgc+gate | 4 | 2 | memory | exceeded the 13 GB memory budget while running alone (13741 MB) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| adbdb01d7e3d | tag+nodes=500000 | appnp | appnp+gate | 8 | 2 |
| 9ce96d8a919f | tag+nodes=500000 | gcn | gcn | 2 | 2 |
| 9135096b25e3 | tag+nodes=500000 | mlp | mlp | 2 | 2 |
