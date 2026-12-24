# tag_auxiliary

Sweep `configs/tag_auxiliary.toml`: 20 runs expected, 16 completed, 0 failed, 4 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 48de2a4c7d05ac5869cb7ffcab65872f5a249fc1

## test (accuracy in %)

**test**

| tag | tag | tag+noise=0.4 |
|---|---|---|
| no auxiliary task | 75.50 ± 1.36 (n=8) | 64.90 ± 1.45 (n=8) |

## test_macro_f1 (macro-F1 in %)

**test_macro_f1**

| tag | tag | tag+noise=0.4 |
|---|---|---|
| no auxiliary task | 74.46 ± 1.58 (n=8) | 63.75 ± 1.42 (n=8) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 0974010b25fb | tag | nhdp | no auxiliary task | 2 | 2 |
| 46ce2bcb54ad | tag | nhdp | no auxiliary task | 2 | 7 |
| 5b147aeda5a2 | tag+noise=0.4 | nhdp | no auxiliary task | 2 | 2 |
| 10cff54a4ae8 | tag+noise=0.4 | nhdp | no auxiliary task | 2 | 7 |
