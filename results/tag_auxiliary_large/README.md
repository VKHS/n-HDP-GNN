# tag_auxiliary_large

Sweep `configs/tag_auxiliary_large.toml`: 12 runs expected, 1 completed, 0 failed, 11 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 48de2a4c7d05ac5869cb7ffcab65872f5a249fc1

## test (accuracy in %)

**test**

| tag | tag+nodes=50000 |
|---|---|
| no auxiliary task | 76.36 (n=1) |

## test_macro_f1 (macro-F1 in %)

**test_macro_f1**

| tag | tag+nodes=50000 |
|---|---|
| no auxiliary task | 75.30 (n=1) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 831283b755c9 | tag+nodes=50000 | nhdp | no auxiliary task | 2 | 0 |
| ce54839bd8c5 | tag+nodes=50000 | nhdp | no auxiliary task | 2 | 1 |
| cb591946d9da | tag+nodes=100000 | nhdp | no auxiliary task | 2 | 0 |
| cc8a1a14b19e | tag+nodes=100000 | nhdp | no auxiliary task | 2 | 1 |
| ac00883e2a24 | tag+nodes=100000 | nhdp | no auxiliary task | 2 | 2 |
| 026f332330af | tag+nodes=200000 | nhdp | no auxiliary task | 2 | 0 |
| 511d15c520fe | tag+nodes=200000 | nhdp | no auxiliary task | 2 | 1 |
| cd6f414ce5bc | tag+nodes=200000 | nhdp | no auxiliary task | 2 | 2 |
| 2200b8555839 | tag+nodes=500000 | nhdp | no auxiliary task | 2 | 0 |
| 8b6c2a5d9f68 | tag+nodes=500000 | nhdp | no auxiliary task | 2 | 1 |
| 551ce93f9a6e | tag+nodes=500000 | nhdp | no auxiliary task | 2 | 2 |
