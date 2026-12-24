# tag_auxiliary_large

Sweep `configs/tag_auxiliary_large.toml`: 12 runs expected, 5 completed, 0 failed, 7 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 48de2a4c7d05ac5869cb7ffcab65872f5a249fc1

## test (accuracy in %)

**test**

| tag | tag+nodes=50000 | tag+nodes=100000 | tag+nodes=200000 |
|---|---|---|---|
| no auxiliary task | 76.24 ± 3.82 (n=3) | 78.87 (n=1) | 78.80 (n=1) |

## test_macro_f1 (macro-F1 in %)

**test_macro_f1**

| tag | tag+nodes=50000 | tag+nodes=100000 | tag+nodes=200000 |
|---|---|---|---|
| no auxiliary task | 75.47 ± 3.83 (n=3) | 78.10 (n=1) | 78.18 (n=1) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| cc8a1a14b19e | tag+nodes=100000 | nhdp | no auxiliary task | 2 | 1 |
| ac00883e2a24 | tag+nodes=100000 | nhdp | no auxiliary task | 2 | 2 |
| 511d15c520fe | tag+nodes=200000 | nhdp | no auxiliary task | 2 | 1 |
| cd6f414ce5bc | tag+nodes=200000 | nhdp | no auxiliary task | 2 | 2 |
| 2200b8555839 | tag+nodes=500000 | nhdp | no auxiliary task | 2 | 0 |
| 8b6c2a5d9f68 | tag+nodes=500000 | nhdp | no auxiliary task | 2 | 1 |
| 551ce93f9a6e | tag+nodes=500000 | nhdp | no auxiliary task | 2 | 2 |
