# tag_machines_one

Sweep `configs/tag_machines_one.toml`: 35 runs expected, 21 completed, 0 failed, 14 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 48de2a4c7d05ac5869cb7ffcab65872f5a249fc1

## test (accuracy in %)

**test**

| tag | tag |
|---|---|
| appnp drop | 85.94 ± 3.85 (n=3) |
| appnp+gate drop | 86.61 ± 2.43 (n=4) |
| gcn drop | 82.41 ± 2.17 (n=5) |
| gcn+gate drop | 84.91 ± 1.68 (n=4) |
| gcnii drop | 82.66 ± 17.26 (n=2) |
| gcnii+gate drop | 84.54 (n=1) |
| nhdp-published drop | 75.34 ± 3.02 (n=2) |

## test_macro_f1 (macro-F1 in %)


## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| eb2f0bca9a38 | tag | gcnii | gcnii+gate drop | 16 | 0 |
| c8fea3c0e8db | tag | appnp | appnp drop | 8 | 0 |
| c63885848377 | tag | gcnii | gcnii drop | 8 | 0 |
| 7fb55e0eefd6 | tag | gcnii | gcnii+gate drop | 16 | 1 |
| 8c01de61709e | tag | appnp | appnp drop | 8 | 1 |
| 845c7bfe8531 | tag | nhdp | nhdp-published drop | 2 | 2 |
| bf43731655f6 | tag | gcnii | gcnii+gate drop | 16 | 2 |
| e78c923cca3f | tag | gcn | gcn+gate drop | 2 | 2 |
| fff405e94cd5 | tag | nhdp | nhdp-published drop | 2 | 3 |
| 999ffed6a748 | tag | gcnii | gcnii+gate drop | 16 | 3 |
| ba0340b2f7fa | tag | gcnii | gcnii drop | 8 | 3 |
| 73957eeb8e5f | tag | nhdp | nhdp-published drop | 2 | 4 |
| 8b2eea9d807c | tag | appnp | appnp+gate drop | 8 | 4 |
| 6d807e119092 | tag | gcnii | gcnii drop | 8 | 4 |
