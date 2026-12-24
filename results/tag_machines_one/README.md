# tag_machines_one

Sweep `configs/tag_machines_one.toml`: 35 runs expected, 32 completed, 0 failed, 3 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 48de2a4c7d05ac5869cb7ffcab65872f5a249fc1

## test (accuracy in %)

**test**

| tag | tag |
|---|---|
| appnp drop | 85.25 ± 1.85 (n=5) |
| appnp+gate drop | 86.86 ± 1.79 (n=5) |
| gcn drop | 82.41 ± 2.17 (n=5) |
| gcn+gate drop | 85.31 ± 1.58 (n=5) |
| gcnii drop | 82.29 ± 1.92 (n=4) |
| gcnii+gate drop | 83.96 ± 1.17 (n=4) |
| nhdp-published drop | 76.09 ± 1.42 (n=4) |

## test_macro_f1 (macro-F1 in %)


## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 7fb55e0eefd6 | tag | gcnii | gcnii+gate drop | 16 | 1 |
| fff405e94cd5 | tag | nhdp | nhdp-published drop | 2 | 3 |
| 6d807e119092 | tag | gcnii | gcnii drop | 8 | 4 |
