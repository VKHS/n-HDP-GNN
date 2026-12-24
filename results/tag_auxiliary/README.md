# tag_auxiliary

Sweep `configs/tag_auxiliary.toml`: 20 runs expected, 12 completed, 0 failed, 8 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 48de2a4c7d05ac5869cb7ffcab65872f5a249fc1

## test (accuracy in %)

**test**

| tag | tag | tag+noise=0.4 |
|---|---|---|
| no auxiliary task | 75.86 ± 1.04 (n=6) | 65.51 ± 1.54 (n=6) |

## test_macro_f1 (macro-F1 in %)

**test_macro_f1**

| tag | tag | tag+noise=0.4 |
|---|---|---|
| no auxiliary task | 74.89 ± 1.32 (n=6) | 64.42 ± 1.44 (n=6) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 0974010b25fb | tag | nhdp | no auxiliary task | 2 | 2 |
| 23b45e6e47b8 | tag | nhdp | no auxiliary task | 2 | 3 |
| 46ce2bcb54ad | tag | nhdp | no auxiliary task | 2 | 7 |
| 2750d5a0528c | tag | nhdp | no auxiliary task | 2 | 8 |
| 5b147aeda5a2 | tag+noise=0.4 | nhdp | no auxiliary task | 2 | 2 |
| 6097253c4c6a | tag+noise=0.4 | nhdp | no auxiliary task | 2 | 3 |
| 10cff54a4ae8 | tag+noise=0.4 | nhdp | no auxiliary task | 2 | 7 |
| c95a84072f63 | tag+noise=0.4 | nhdp | no auxiliary task | 2 | 8 |
