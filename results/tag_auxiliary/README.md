# tag_auxiliary

Sweep `configs/tag_auxiliary.toml`: 20 runs expected, 20 completed, 0 failed, 0 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 48de2a4c7d05ac5869cb7ffcab65872f5a249fc1

## test (accuracy in %)

**test**

| tag | tag | tag+noise=0.4 |
|---|---|---|
| no auxiliary task | 75.77 ± 1.15 (n=10) | 65.25 ± 1.23 (n=10) |

## test_macro_f1 (macro-F1 in %)

**test_macro_f1**

| tag | tag | tag+noise=0.4 |
|---|---|---|
| no auxiliary task | 74.71 ± 1.26 (n=10) | 64.09 ± 1.19 (n=10) |

