# tag_auxiliary_large

Sweep `configs/tag_auxiliary_large.toml`: 12 runs expected, 10 completed, 0 failed, 2 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 48de2a4c7d05ac5869cb7ffcab65872f5a249fc1

## test (accuracy in %)

**test**

| tag | tag+nodes=50000 | tag+nodes=100000 | tag+nodes=200000 | tag+nodes=500000 |
|---|---|---|---|---|
| no auxiliary task | 76.24 ± 3.82 (n=3) | 79.58 ± 3.17 (n=3) | 79.72 ± 2.00 (n=3) | 80.15 (n=1) |

## test_macro_f1 (macro-F1 in %)

**test_macro_f1**

| tag | tag+nodes=50000 | tag+nodes=100000 | tag+nodes=200000 | tag+nodes=500000 |
|---|---|---|---|---|
| no auxiliary task | 75.47 ± 3.83 (n=3) | 78.71 ± 2.94 (n=3) | 79.04 ± 1.95 (n=3) | 79.32 (n=1) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 2200b8555839 | tag+nodes=500000 | nhdp | no auxiliary task | 2 | 0 |
| 551ce93f9a6e | tag+nodes=500000 | nhdp | no auxiliary task | 2 | 2 |
