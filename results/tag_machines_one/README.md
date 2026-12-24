# tag_machines_one

Sweep `configs/tag_machines_one.toml`: 35 runs expected, 27 completed, 0 failed, 8 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 48de2a4c7d05ac5869cb7ffcab65872f5a249fc1

## test (accuracy in %)

**test**

| tag | tag |
|---|---|
| appnp drop | 85.65 ± 2.21 (n=4) |
| appnp+gate drop | 86.86 ± 1.79 (n=5) |
| gcn drop | 82.41 ± 2.17 (n=5) |
| gcn+gate drop | 85.31 ± 1.58 (n=5) |
| gcnii drop | 82.49 ± 3.46 (n=3) |
| gcnii+gate drop | 84.49 ± 0.61 (n=2) |
| nhdp-published drop | 75.78 ± 1.98 (n=3) |

## test_macro_f1 (macro-F1 in %)


## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| eb2f0bca9a38 | tag | gcnii | gcnii+gate drop | 16 | 0 |
| 7fb55e0eefd6 | tag | gcnii | gcnii+gate drop | 16 | 1 |
| 8c01de61709e | tag | appnp | appnp drop | 8 | 1 |
| 845c7bfe8531 | tag | nhdp | nhdp-published drop | 2 | 2 |
| fff405e94cd5 | tag | nhdp | nhdp-published drop | 2 | 3 |
| 999ffed6a748 | tag | gcnii | gcnii+gate drop | 16 | 3 |
| ba0340b2f7fa | tag | gcnii | gcnii drop | 8 | 3 |
| 6d807e119092 | tag | gcnii | gcnii drop | 8 | 4 |
