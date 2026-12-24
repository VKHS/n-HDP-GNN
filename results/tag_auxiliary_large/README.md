# tag_auxiliary_large

Sweep `configs/tag_auxiliary_large.toml`: 12 runs expected, 8 completed, 0 failed, 4 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 48de2a4c7d05ac5869cb7ffcab65872f5a249fc1

## test (accuracy in %)

**test**

| tag | tag+nodes=50000 | tag+nodes=100000 | tag+nodes=200000 |
|---|---|---|---|
| no auxiliary task | 76.24 ± 3.82 (n=3) | 79.58 ± 3.17 (n=3) | 79.42 ± 7.94 (n=2) |

## test_macro_f1 (macro-F1 in %)

**test_macro_f1**

| tag | tag+nodes=50000 | tag+nodes=100000 | tag+nodes=200000 |
|---|---|---|---|
| no auxiliary task | 75.47 ± 3.83 (n=3) | 78.71 ± 2.94 (n=3) | 78.70 ± 6.63 (n=2) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 511d15c520fe | tag+nodes=200000 | nhdp | no auxiliary task | 2 | 1 |
| 2200b8555839 | tag+nodes=500000 | nhdp | no auxiliary task | 2 | 0 |
| 8b6c2a5d9f68 | tag+nodes=500000 | nhdp | no auxiliary task | 2 | 1 |
| 551ce93f9a6e | tag+nodes=500000 | nhdp | no auxiliary task | 2 | 2 |
