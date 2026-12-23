# tag_calibration

Sweep `configs/tag_calibration.toml`: 18 runs expected, 9 completed, 0 failed, 9 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: c7a4e0a78fc653ae705f0b8ec15ecd647fa6e1ae

## test (accuracy in %)

**test**

| model | tag | tag+on_topic=0.24 | tag+on_topic=0.27 |
|---|---|---|---|
| gcn | 82.52 (n=1) | 80.60 (n=1) | 82.50 (n=1) |
| mlp | 57.06 ± 8.51 (n=2) | 46.72 ± 19.77 (n=2) | 49.88 ± 14.85 (n=2) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| e9e14ef15145 | tag+on_topic=0.24 | mlp |  | 2 | 991 |
| b5830c2a180a | tag+on_topic=0.24 | gcn |  | 2 | 990 |
| 638a0d50e045 | tag+on_topic=0.24 | gcn |  | 2 | 992 |
| 6725cd526639 | tag+on_topic=0.27 | mlp |  | 2 | 991 |
| 98ee36c2860a | tag+on_topic=0.27 | gcn |  | 2 | 990 |
| 35870f883569 | tag+on_topic=0.27 | gcn |  | 2 | 992 |
| 94ed4d925b65 | tag | mlp |  | 2 | 991 |
| 8ad8c8866af6 | tag | gcn |  | 2 | 990 |
| 2676568f10e4 | tag | gcn |  | 2 | 992 |
