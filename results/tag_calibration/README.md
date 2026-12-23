# tag_calibration

Sweep `configs/tag_calibration.toml`: 18 runs expected, 18 completed, 0 failed, 0 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: c7a4e0a78fc653ae705f0b8ec15ecd647fa6e1ae

## test (accuracy in %)

**test**

| model | tag | tag+on_topic=0.24 | tag+on_topic=0.27 |
|---|---|---|---|
| gcn | 79.25 ± 7.06 (n=3) | 77.14 ± 7.93 (n=3) | 79.13 ± 8.03 (n=3) |
| mlp | 57.11 ± 1.68 (n=3) | 47.15 ± 4.29 (n=3) | 50.22 ± 3.24 (n=3) |

