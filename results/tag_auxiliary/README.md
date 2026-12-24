# tag_auxiliary

Sweep `configs/tag_auxiliary.toml`: 20 runs expected, 4 completed, 0 failed, 16 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 48de2a4c7d05ac5869cb7ffcab65872f5a249fc1

## test (accuracy in %)

**test**

| tag | tag | tag+noise=0.4 |
|---|---|---|
| no auxiliary task | 75.26 ± 6.03 (n=2) | 63.88 ± 6.35 (n=2) |

## test_macro_f1 (macro-F1 in %)

**test_macro_f1**

| tag | tag | tag+noise=0.4 |
|---|---|---|
| no auxiliary task | 74.53 ± 11.21 (n=2) | 62.88 ± 4.87 (n=2) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| e355b0456381 | tag | nhdp | no auxiliary task | 2 | 1 |
| 0974010b25fb | tag | nhdp | no auxiliary task | 2 | 2 |
| 23b45e6e47b8 | tag | nhdp | no auxiliary task | 2 | 3 |
| 7e65315db64b | tag | nhdp | no auxiliary task | 2 | 4 |
| 0f91674c1e83 | tag | nhdp | no auxiliary task | 2 | 6 |
| 46ce2bcb54ad | tag | nhdp | no auxiliary task | 2 | 7 |
| 2750d5a0528c | tag | nhdp | no auxiliary task | 2 | 8 |
| fe7bdcd48000 | tag | nhdp | no auxiliary task | 2 | 9 |
| f1472a9ca42d | tag+noise=0.4 | nhdp | no auxiliary task | 2 | 1 |
| 5b147aeda5a2 | tag+noise=0.4 | nhdp | no auxiliary task | 2 | 2 |
| 6097253c4c6a | tag+noise=0.4 | nhdp | no auxiliary task | 2 | 3 |
| 2ce30e8c2d8d | tag+noise=0.4 | nhdp | no auxiliary task | 2 | 4 |
| 1aced53023cc | tag+noise=0.4 | nhdp | no auxiliary task | 2 | 6 |
| 10cff54a4ae8 | tag+noise=0.4 | nhdp | no auxiliary task | 2 | 7 |
| c95a84072f63 | tag+noise=0.4 | nhdp | no auxiliary task | 2 | 8 |
| a9271a238a95 | tag+noise=0.4 | nhdp | no auxiliary task | 2 | 9 |
