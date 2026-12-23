# tag_scale_large

Sweep `configs/tag_scale_large.toml`: 48 runs expected, 2 completed, 0 failed, 46 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 08528dcac7cd2615ffc73e2087b84b7cc06d1adc

## test (accuracy in %)

**test**

| tag | tag+nodes=200000 |
|---|---|
| sgc | 82.12 (n=1) |
| sgc+gate | 86.24 (n=1) |

## timings.epoch_s_mean (seconds per training epoch (one thread))

**timings.epoch_s_mean**

| tag | tag+nodes=200000 |
|---|---|
| sgc | 0.18 (n=1) |
| sgc+gate | 0.11 (n=1) |

## peak_rss_mb (peak resident memory of the run's process in MB)

**peak_rss_mb**

| tag | tag+nodes=200000 |
|---|---|
| sgc | 7558.74 (n=1) |
| sgc+gate | 7703.48 (n=1) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| c597d560251b | tag+nodes=200000 | nhdp | nhdp-published | 2 | 0 |
| 46c93e6a319b | tag+nodes=200000 | appnp | appnp+gate | 8 | 0 |
| 351ff190c27f | tag+nodes=200000 | sgc | sgc+gate | 4 | 0 |
| ab41803e3a84 | tag+nodes=200000 | appnp | appnp | 8 | 0 |
| f024a1aa852f | tag+nodes=200000 | gcn | gcn | 2 | 0 |
| 84b31bd5031f | tag+nodes=200000 | mlp | mlp | 2 | 0 |
| 186a5f095ee0 | tag+nodes=200000 | nhdp | nhdp-published 8 parts | 2 | 0 |
| 177c8ee7aa96 | tag+nodes=200000 | nhdp | nhdp-published | 2 | 1 |
| 7c75c8837750 | tag+nodes=200000 | appnp | appnp+gate | 8 | 1 |
| 82df89314999 | tag+nodes=200000 | appnp | appnp | 8 | 1 |
| 570e0478b323 | tag+nodes=200000 | sgc | sgc | 2 | 1 |
| b15ab77525ad | tag+nodes=200000 | gcn | gcn | 2 | 1 |
| 87a87d5504b8 | tag+nodes=200000 | mlp | mlp | 2 | 1 |
| e9df7532fe74 | tag+nodes=200000 | nhdp | nhdp-published 8 parts | 2 | 1 |
| c5a41413614e | tag+nodes=200000 | nhdp | nhdp-published | 2 | 2 |
| ebb2831edb01 | tag+nodes=200000 | appnp | appnp+gate | 8 | 2 |
| 9db15d94b753 | tag+nodes=200000 | sgc | sgc+gate | 4 | 2 |
| f1e7ac509a0d | tag+nodes=200000 | appnp | appnp | 8 | 2 |
| b3ba3e9dc248 | tag+nodes=200000 | sgc | sgc | 2 | 2 |
| 37037e4cbea1 | tag+nodes=200000 | gcn | gcn | 2 | 2 |
| dcbacbb1f01a | tag+nodes=200000 | mlp | mlp | 2 | 2 |
| 323574d0d9c0 | tag+nodes=200000 | nhdp | nhdp-published 8 parts | 2 | 2 |
| fbe8e54ca422 | tag+nodes=500000 | nhdp | nhdp-published | 2 | 0 |
| 9def669c450a | tag+nodes=500000 | appnp | appnp+gate | 8 | 0 |
| f8f2c68a2ccb | tag+nodes=500000 | sgc | sgc+gate | 4 | 0 |
| a9ce81681472 | tag+nodes=500000 | appnp | appnp | 8 | 0 |
| aa1aaa2bad10 | tag+nodes=500000 | sgc | sgc | 2 | 0 |
| 101f7f11740f | tag+nodes=500000 | gcn | gcn | 2 | 0 |
| 96c782319d17 | tag+nodes=500000 | mlp | mlp | 2 | 0 |
| c6a21775fecb | tag+nodes=500000 | nhdp | nhdp-published 8 parts | 2 | 0 |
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
