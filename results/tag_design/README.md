# tag_design

Sweep `configs/tag_design.toml`: 440 runs expected, 32 completed, 0 failed, 408 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: c7a4e0a78fc653ae705f0b8ec15ecd647fa6e1ae

## test (accuracy in %)

**test**

| tag | tag | tag+noise=0.4 |
|---|---|---|
| atoms-16 | 77.98 (n=1) |  |
| atoms-128 |  | 64.46 (n=1) |
| depth-8 | 76.79 (n=1) |  |
| depth-8-gate-off | 75.17 (n=1) |  |
| full | 76.88 (n=1) | 67.03 (n=1) |
| gate-0.9 | 80.88 (n=1) | 66.23 (n=1) |
| gate-louvain | 71.26 (n=1) | 53.95 (n=1) |
| gate-off | 73.88 (n=1) | 60.73 (n=1) |
| gate-random | 47.84 (n=1) | 45.23 (n=1) |
| gate-top1 |  | 58.54 (n=1) |
| gate-top8 |  | 60.11 (n=1) |
| gcn-operator |  | 45.71 (n=1) |
| layer-norm | 76.36 (n=1) | 65.31 (n=1) |
| no-community-level | 76.02 (n=1) | 63.92 (n=1) |
| no-global-level | 77.74 (n=1) | 65.88 (n=1) |
| no-residual | 76.06 (n=1) | 65.33 (n=1) |
| node-level-only | 75.06 (n=1) |  |
| node-level-only-gate-off | 75.24 (n=1) |  |
| one-head |  | 66.62 (n=1) |
| start-dp | 76.95 (n=1) |  |
| text-smoothed |  | 60.71 (n=1) |
| two-levels | 74.71 (n=1) | 65.56 (n=1) |

**Paired comparison with full** -- test

Row minus full, in points, over the seeds both completed: mean difference [95% t-interval], Cohen's d_z, seeds above / equal / below. Then the p-values: paired t-test, Holm-adjusted over the 0 comparisons of this table, and the raw two-sided Wilcoxon signed-rank test.

| tag | tag | tag+noise=0.4 |
|---|---|---|
| atoms-16 | no pairs |  |
| atoms-128 |  | no pairs |
| depth-8 | no pairs |  |
| depth-8-gate-off | no pairs |  |
| gate-0.9 | no pairs | no pairs |
| gate-louvain | no pairs | no pairs |
| gate-off | -3.00, 0/0/1 | -6.30, 0/0/1 |
| gate-random | no pairs | no pairs |
| gate-top1 |  | no pairs |
| gate-top8 |  | no pairs |
| gcn-operator |  | no pairs |
| layer-norm | no pairs | no pairs |
| no-community-level | no pairs | no pairs |
| no-global-level | no pairs | no pairs |
| no-residual | no pairs | no pairs |
| node-level-only | no pairs |  |
| node-level-only-gate-off | no pairs |  |
| one-head |  | no pairs |
| start-dp | no pairs |  |
| text-smoothed |  | no pairs |
| two-levels | no pairs | no pairs |

| tag | tag | tag+noise=0.4 |
|---|---|---|
| atoms-16 | no pairs |  |
| atoms-128 |  | no pairs |
| depth-8 | no pairs |  |
| depth-8-gate-off | no pairs |  |
| gate-0.9 | no pairs | no pairs |
| gate-louvain | no pairs | no pairs |
| gate-off | - / - | - / - |
| gate-random | no pairs | no pairs |
| gate-top1 |  | no pairs |
| gate-top8 |  | no pairs |
| gcn-operator |  | no pairs |
| layer-norm | no pairs | no pairs |
| no-community-level | no pairs | no pairs |
| no-global-level | no pairs | no pairs |
| no-residual | no pairs | no pairs |
| node-level-only | no pairs |  |
| node-level-only-gate-off | no pairs |  |
| one-head |  | no pairs |
| start-dp | no pairs |  |
| text-smoothed |  | no pairs |
| two-levels | no pairs | no pairs |

‡ Seeds left out of the pair because one of the two runs failed or is missing. *Shift*: the mean over the paired seeds minus the mean over all completed seeds, for the row and for full; a large shift means the comparison rests on unrepresentative seeds.

| group | row | column | pairs | seeds only the row has | seeds only the reference has | failed (row; reference) | shift of the row | shift of the reference |
|---|---|---|---|---|---|---|---|---|
| - | atoms-16 | tag | 0 | 1 | 1 | -; - | +0.00 | +0.00 |
| - | atoms-128 | tag+noise=0.4 | 0 | 1 | 1 | -; - | +0.00 | +0.00 |
| - | depth-8 | tag | 0 | 1 | 1 | -; - | +0.00 | +0.00 |
| - | depth-8-gate-off | tag | 0 | 1 | 1 | -; - | +0.00 | +0.00 |
| - | gate-0.9 | tag | 0 | 1 | 1 | -; - | +0.00 | +0.00 |
| - | gate-0.9 | tag+noise=0.4 | 0 | 1 | 1 | -; - | +0.00 | +0.00 |
| - | gate-louvain | tag | 0 | 1 | 1 | -; - | +0.00 | +0.00 |
| - | gate-louvain | tag+noise=0.4 | 0 | 1 | 1 | -; - | +0.00 | +0.00 |
| - | gate-random | tag | 0 | 1 | 1 | -; - | +0.00 | +0.00 |
| - | gate-random | tag+noise=0.4 | 0 | 1 | 1 | -; - | +0.00 | +0.00 |
| - | gate-top1 | tag+noise=0.4 | 0 | 1 | 1 | -; - | +0.00 | +0.00 |
| - | gate-top8 | tag+noise=0.4 | 0 | 1 | 1 | -; - | +0.00 | +0.00 |
| - | gcn-operator | tag+noise=0.4 | 0 | 1 | 1 | -; - | +0.00 | +0.00 |
| - | layer-norm | tag | 0 | 1 | 1 | -; - | +0.00 | +0.00 |
| - | layer-norm | tag+noise=0.4 | 0 | 1 | 1 | -; - | +0.00 | +0.00 |
| - | no-community-level | tag | 0 | 1 | 1 | -; - | +0.00 | +0.00 |
| - | no-community-level | tag+noise=0.4 | 0 | 1 | 1 | -; - | +0.00 | +0.00 |
| - | no-global-level | tag | 0 | 1 | 1 | -; - | +0.00 | +0.00 |
| - | no-global-level | tag+noise=0.4 | 0 | 1 | 1 | -; - | +0.00 | +0.00 |
| - | no-residual | tag | 0 | 1 | 1 | -; - | +0.00 | +0.00 |
| - | no-residual | tag+noise=0.4 | 0 | 1 | 1 | -; - | +0.00 | +0.00 |
| - | node-level-only | tag | 0 | 1 | 1 | -; - | +0.00 | +0.00 |
| - | node-level-only-gate-off | tag | 0 | 1 | 1 | -; - | +0.00 | +0.00 |
| - | one-head | tag+noise=0.4 | 0 | 1 | 1 | -; - | +0.00 | +0.00 |
| - | start-dp | tag | 0 | 1 | 1 | -; - | +0.00 | +0.00 |
| - | text-smoothed | tag+noise=0.4 | 0 | 1 | 1 | -; - | +0.00 | +0.00 |
| - | two-levels | tag | 0 | 1 | 1 | -; - | +0.00 | +0.00 |
| - | two-levels | tag+noise=0.4 | 0 | 1 | 1 | -; - | +0.00 | +0.00 |

## test_macro_f1 (macro-F1 in %)

**test_macro_f1**

| tag | tag | tag+noise=0.4 |
|---|---|---|
| atoms-16 | 76.73 (n=1) |  |
| atoms-128 |  | 62.61 (n=1) |
| depth-8 | 75.38 (n=1) |  |
| depth-8-gate-off | 73.07 (n=1) |  |
| full | 76.35 (n=1) | 65.92 (n=1) |
| gate-0.9 | 79.91 (n=1) | 64.55 (n=1) |
| gate-louvain | 69.49 (n=1) | 53.67 (n=1) |
| gate-off | 73.76 (n=1) | 58.96 (n=1) |
| gate-random | 46.61 (n=1) | 44.46 (n=1) |
| gate-top1 |  | 57.84 (n=1) |
| gate-top8 |  | 58.62 (n=1) |
| gcn-operator |  | 45.40 (n=1) |
| layer-norm | 75.42 (n=1) | 64.72 (n=1) |
| no-community-level | 74.34 (n=1) | 62.50 (n=1) |
| no-global-level | 75.81 (n=1) | 64.56 (n=1) |
| no-residual | 75.86 (n=1) | 64.97 (n=1) |
| node-level-only | 74.52 (n=1) |  |
| node-level-only-gate-off | 74.93 (n=1) |  |
| one-head |  | 65.12 (n=1) |
| start-dp | 75.67 (n=1) |  |
| text-smoothed |  | 59.01 (n=1) |
| two-levels | 73.40 (n=1) | 64.31 (n=1) |

## planted.gate_auc (chance that an edge inside a class has a larger gate than an edge between classes)

**planted.gate_auc**

| tag | tag | tag+noise=0.4 |
|---|---|---|
| atoms-16 | 0.87 (n=1) |  |
| atoms-128 |  | 0.76 (n=1) |
| depth-8 | 0.82 (n=1) |  |
| depth-8-gate-off | 0.82 (n=1) |  |
| full | 0.85 (n=1) | 0.78 (n=1) |
| gate-0.9 | 0.84 (n=1) | 0.76 (n=1) |
| gate-louvain | 0.59 (n=1) | 0.66 (n=1) |
| gate-off | 0.85 (n=1) | 0.78 (n=1) |
| gate-random | 0.50 (n=1) | 0.50 (n=1) |
| gate-top1 |  | 0.64 (n=1) |
| gate-top8 |  | 0.76 (n=1) |
| gcn-operator |  | 0.78 (n=1) |
| layer-norm | 0.85 (n=1) | 0.77 (n=1) |
| no-community-level | 0.86 (n=1) | 0.77 (n=1) |
| no-global-level | 0.86 (n=1) | 0.77 (n=1) |
| no-residual | 0.85 (n=1) | 0.77 (n=1) |
| node-level-only | 0.86 (n=1) |  |
| node-level-only-gate-off | 0.86 (n=1) |  |
| one-head |  | 0.78 (n=1) |
| start-dp | 0.86 (n=1) |  |
| text-smoothed |  | 0.75 (n=1) |
| two-levels | 0.84 (n=1) | 0.78 (n=1) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 6712810f1e76 | tag | nhdp | gate-louvain | 2 | 0 |
| da399c589be1 | tag | nhdp | gate-random | 2 | 0 |
| 83c7f5e4e920 | tag | nhdp | gate-top1 | 2 | 0 |
| 514678c68a48 | tag | nhdp | gate-top8 | 2 | 0 |
| 91331d19f4f8 | tag | nhdp | gate-0.9 | 2 | 0 |
| cde934409daf | tag | nhdp | two-levels | 2 | 0 |
| 0ab9f9abe388 | tag | nhdp | start-dp | 2 | 0 |
| bc4952610258 | tag | nhdp | atoms-16 | 2 | 0 |
| a934470f66d6 | tag | nhdp | atoms-128 | 2 | 0 |
| b0157bd98732 | tag | nhdp | text-smoothed | 2 | 0 |
| c3f7ddfbe005 | tag | nhdp | no-community-level | 2 | 0 |
| aed1da309f3e | tag | nhdp | no-global-level | 2 | 0 |
| c9da8a4302e3 | tag | nhdp | node-level-only | 2 | 0 |
| 2d96d4cf849a | tag | nhdp | node-level-only-gate-off | 2 | 0 |
| b5dca9496c70 | tag | nhdp | gcn-operator | 2 | 0 |
| c6d66b251887 | tag | nhdp | one-head | 2 | 0 |
| 81eab9b6d4e3 | tag | nhdp | no-residual | 2 | 0 |
| 2e79b452e836 | tag | nhdp | layer-norm | 2 | 0 |
| 3a51510b8f8e | tag | nhdp | depth-8 | 8 | 0 |
| e74754979a3e | tag | nhdp | depth-8-gate-off | 8 | 0 |
| 604e37f35538 | tag | nhdp | full | 2 | 1 |
| 3a1736630055 | tag | nhdp | gate-off | 2 | 1 |
| fd6776493891 | tag | nhdp | gate-louvain | 2 | 1 |
| a787812dc49d | tag | nhdp | gate-random | 2 | 1 |
| 186c22afb630 | tag | nhdp | gate-top1 | 2 | 1 |
| 2cbf889e7f85 | tag | nhdp | gate-top8 | 2 | 1 |
| 13750f2293db | tag | nhdp | start-dp | 2 | 1 |
| fe9b3ed96d76 | tag | nhdp | atoms-16 | 2 | 1 |
| 6cd296122754 | tag | nhdp | atoms-128 | 2 | 1 |
| ee9c399dfd64 | tag | nhdp | text-smoothed | 2 | 1 |
| 87391ccd6880 | tag | nhdp | no-community-level | 2 | 1 |
| 389f4093ee9d | tag | nhdp | no-global-level | 2 | 1 |
| 58f41fb00971 | tag | nhdp | node-level-only | 2 | 1 |
| d15be5dc4cc2 | tag | nhdp | node-level-only-gate-off | 2 | 1 |
| 91da34e111d5 | tag | nhdp | gcn-operator | 2 | 1 |
| 465f7657c9db | tag | nhdp | one-head | 2 | 1 |
| f3a6b5bb0143 | tag | nhdp | no-residual | 2 | 1 |
| 1c4fc0876197 | tag | nhdp | layer-norm | 2 | 1 |
| 07beb28ca8d7 | tag | nhdp | depth-8 | 8 | 1 |
| fe4040cace4b | tag | nhdp | depth-8-gate-off | 8 | 1 |
| 84b989d1fe8b | tag | nhdp | full | 2 | 2 |
| 699fa730301e | tag | nhdp | gate-off | 2 | 2 |
| 84f66ed5fc76 | tag | nhdp | gate-louvain | 2 | 2 |
| c394c4e7fd4d | tag | nhdp | gate-random | 2 | 2 |
| e111f35d04b4 | tag | nhdp | gate-top1 | 2 | 2 |
| b350f147f2f8 | tag | nhdp | gate-top8 | 2 | 2 |
| 9d6a7ec385ea | tag | nhdp | gate-0.9 | 2 | 2 |
| a09ec3683d76 | tag | nhdp | two-levels | 2 | 2 |
| cf3550dc28dd | tag | nhdp | start-dp | 2 | 2 |
| ecb5d9ab159f | tag | nhdp | atoms-16 | 2 | 2 |
| d0ffab1bdf2f | tag | nhdp | atoms-128 | 2 | 2 |
| be2ecc30dda8 | tag | nhdp | text-smoothed | 2 | 2 |
| f094257966bf | tag | nhdp | node-level-only | 2 | 2 |
| cd7f4cd958f5 | tag | nhdp | node-level-only-gate-off | 2 | 2 |
| 0ad0d36ecebe | tag | nhdp | gcn-operator | 2 | 2 |
| 5471f8e8921d | tag | nhdp | one-head | 2 | 2 |
| 0566e2c01285 | tag | nhdp | no-residual | 2 | 2 |
| 656123fac643 | tag | nhdp | layer-norm | 2 | 2 |
| 95b294c3403f | tag | nhdp | depth-8 | 8 | 2 |
| 6afe21fc5034 | tag | nhdp | depth-8-gate-off | 8 | 2 |
| cc4d63e2b98a | tag | nhdp | full | 2 | 3 |
| 171aae47e04f | tag | nhdp | gate-off | 2 | 3 |
| aeabcb107ae5 | tag | nhdp | gate-louvain | 2 | 3 |
| 061385a84409 | tag | nhdp | gate-random | 2 | 3 |
| 0426391faff4 | tag | nhdp | gate-top1 | 2 | 3 |
| a5fae927d081 | tag | nhdp | gate-top8 | 2 | 3 |
| c27d2fd9b02c | tag | nhdp | gate-0.9 | 2 | 3 |
| d83b0a1a5e01 | tag | nhdp | two-levels | 2 | 3 |
| 0795785388ee | tag | nhdp | start-dp | 2 | 3 |
| 022fc7954e69 | tag | nhdp | atoms-16 | 2 | 3 |
| 88b3b369eeeb | tag | nhdp | atoms-128 | 2 | 3 |
| b66390594178 | tag | nhdp | text-smoothed | 2 | 3 |
| 2d9cd542bc9d | tag | nhdp | no-community-level | 2 | 3 |
| 8f8a26fe529e | tag | nhdp | no-global-level | 2 | 3 |
| 4985926d4ce2 | tag | nhdp | node-level-only | 2 | 3 |
| 82d8891ae4d6 | tag | nhdp | node-level-only-gate-off | 2 | 3 |
| 29b9386e2f6c | tag | nhdp | gcn-operator | 2 | 3 |
| a67922d97d7d | tag | nhdp | one-head | 2 | 3 |
| 519962e25863 | tag | nhdp | depth-8 | 8 | 3 |
| eba2cc833781 | tag | nhdp | depth-8-gate-off | 8 | 3 |
| c1ff27ae9cc7 | tag | nhdp | full | 2 | 4 |
| 42e030d632a1 | tag | nhdp | gate-off | 2 | 4 |
| 91328f346e19 | tag | nhdp | gate-louvain | 2 | 4 |
| 40a83079f963 | tag | nhdp | gate-random | 2 | 4 |
| 7711764adb24 | tag | nhdp | gate-top1 | 2 | 4 |
| 6948fec8986e | tag | nhdp | gate-top8 | 2 | 4 |
| 00ea1e2baac2 | tag | nhdp | gate-0.9 | 2 | 4 |
| 5058cf43a7c9 | tag | nhdp | two-levels | 2 | 4 |
| e075fd74f6b3 | tag | nhdp | start-dp | 2 | 4 |
| 935023d65923 | tag | nhdp | atoms-16 | 2 | 4 |
| a095a6ad0ac0 | tag | nhdp | atoms-128 | 2 | 4 |
| d8237e79ce9a | tag | nhdp | text-smoothed | 2 | 4 |
| f6c332eb211a | tag | nhdp | no-community-level | 2 | 4 |
| 0cf50c5bc27c | tag | nhdp | no-global-level | 2 | 4 |
| 751fad9cc98e | tag | nhdp | node-level-only | 2 | 4 |
| fcf967f30aa5 | tag | nhdp | node-level-only-gate-off | 2 | 4 |
| f56300f572c0 | tag | nhdp | gcn-operator | 2 | 4 |
| 81ba0646f29a | tag | nhdp | one-head | 2 | 4 |
| 12bb88b8e741 | tag | nhdp | no-residual | 2 | 4 |
| ceceec6d0aeb | tag | nhdp | layer-norm | 2 | 4 |
| fed3119b9590 | tag | nhdp | depth-8 | 8 | 4 |
| 404282efb7ba | tag | nhdp | depth-8-gate-off | 8 | 4 |
| 5062b4772e8e | tag | nhdp | full | 2 | 5 |
| 524e559db89f | tag | nhdp | gate-off | 2 | 5 |
| 15e94ef09bfc | tag | nhdp | gate-top1 | 2 | 5 |
| a11fab2ff98a | tag | nhdp | gate-top8 | 2 | 5 |
| e1dd7d0f47a4 | tag | nhdp | gate-0.9 | 2 | 5 |
| 37119b0ad70d | tag | nhdp | two-levels | 2 | 5 |
| 33adb030660a | tag | nhdp | start-dp | 2 | 5 |
| fb980eaf4168 | tag | nhdp | atoms-16 | 2 | 5 |
| 328268a0af32 | tag | nhdp | atoms-128 | 2 | 5 |
| 489b9ef2de49 | tag | nhdp | text-smoothed | 2 | 5 |
| 99cd13ece662 | tag | nhdp | no-community-level | 2 | 5 |
| 2c3986f32784 | tag | nhdp | no-global-level | 2 | 5 |
| 132b5d345dc8 | tag | nhdp | node-level-only | 2 | 5 |
| d94f40bb80c3 | tag | nhdp | node-level-only-gate-off | 2 | 5 |
| 98c64bf6ab81 | tag | nhdp | gcn-operator | 2 | 5 |
| 8936957d62e0 | tag | nhdp | one-head | 2 | 5 |
| 118494f4616b | tag | nhdp | no-residual | 2 | 5 |
| 91abf6a4d6c0 | tag | nhdp | layer-norm | 2 | 5 |
| 16a593988549 | tag | nhdp | depth-8 | 8 | 5 |
| ee90e3fcd73e | tag | nhdp | depth-8-gate-off | 8 | 5 |
| 1c4fa055efc6 | tag | nhdp | full | 2 | 6 |
| 08f9a3b7d324 | tag | nhdp | gate-off | 2 | 6 |
| 3758cc7ffd44 | tag | nhdp | gate-louvain | 2 | 6 |
| 12c563639006 | tag | nhdp | gate-random | 2 | 6 |
| 5f1c19fd1202 | tag | nhdp | gate-top1 | 2 | 6 |
| 93ad6c4bc124 | tag | nhdp | gate-top8 | 2 | 6 |
| 82f9776ae4e4 | tag | nhdp | gate-0.9 | 2 | 6 |
| 8e57cdb45f28 | tag | nhdp | two-levels | 2 | 6 |
| 2c89de408f62 | tag | nhdp | atoms-128 | 2 | 6 |
| 42d9d2d15f31 | tag | nhdp | text-smoothed | 2 | 6 |
| 7e0c69d1839c | tag | nhdp | no-community-level | 2 | 6 |
| f3c526fc68eb | tag | nhdp | no-global-level | 2 | 6 |
| b99b297cc686 | tag | nhdp | node-level-only | 2 | 6 |
| d275b31bad89 | tag | nhdp | node-level-only-gate-off | 2 | 6 |
| efb793ba45b9 | tag | nhdp | gcn-operator | 2 | 6 |
| 5f0b1a2ad0bb | tag | nhdp | one-head | 2 | 6 |
| 77e15a2b33a1 | tag | nhdp | no-residual | 2 | 6 |
| e255d6dd9d12 | tag | nhdp | layer-norm | 2 | 6 |
| 5c5743066274 | tag | nhdp | depth-8 | 8 | 6 |
| 5dfaf612ac36 | tag | nhdp | depth-8-gate-off | 8 | 6 |
| 96e08d9919a1 | tag | nhdp | full | 2 | 7 |
| 52757a22dcd1 | tag | nhdp | gate-off | 2 | 7 |
| ec330d4720d0 | tag | nhdp | gate-louvain | 2 | 7 |
| 848cc2625685 | tag | nhdp | gate-random | 2 | 7 |
| 11ba8a866e69 | tag | nhdp | gate-top1 | 2 | 7 |
| 8e626f2b275e | tag | nhdp | gate-top8 | 2 | 7 |
| 9128add854b5 | tag | nhdp | gate-0.9 | 2 | 7 |
| 19ffa2bc4394 | tag | nhdp | two-levels | 2 | 7 |
| f4aeb2e534b8 | tag | nhdp | start-dp | 2 | 7 |
| 4375c274bf38 | tag | nhdp | atoms-16 | 2 | 7 |
| 04dfc48cc646 | tag | nhdp | atoms-128 | 2 | 7 |
| ee6138a1e14a | tag | nhdp | text-smoothed | 2 | 7 |
| b85aaffb8f0b | tag | nhdp | no-community-level | 2 | 7 |
| 67ad7288d91a | tag | nhdp | no-global-level | 2 | 7 |
| 8df3f2e689a4 | tag | nhdp | gcn-operator | 2 | 7 |
| a5314e45bad4 | tag | nhdp | one-head | 2 | 7 |
| 5134a187493e | tag | nhdp | no-residual | 2 | 7 |
| 34df1ab3dc08 | tag | nhdp | layer-norm | 2 | 7 |
| 9d1459cb162d | tag | nhdp | depth-8 | 8 | 7 |
| edf87699a2e3 | tag | nhdp | depth-8-gate-off | 8 | 7 |
| 14c1bd2f1cb1 | tag | nhdp | full | 2 | 8 |
| f54a43a9bbde | tag | nhdp | gate-off | 2 | 8 |
| e0c2c548c708 | tag | nhdp | gate-louvain | 2 | 8 |
| 39d1ae04cf2f | tag | nhdp | gate-random | 2 | 8 |
| 0d802059f4bd | tag | nhdp | gate-top1 | 2 | 8 |
| 82179af179d5 | tag | nhdp | gate-top8 | 2 | 8 |
| 42a5628c3ddb | tag | nhdp | gate-0.9 | 2 | 8 |
| fbf624eeaf84 | tag | nhdp | two-levels | 2 | 8 |
| 723bd7fb8473 | tag | nhdp | start-dp | 2 | 8 |
| 30c05b79ef2e | tag | nhdp | atoms-16 | 2 | 8 |
| 94b462a48767 | tag | nhdp | atoms-128 | 2 | 8 |
| 9285eddbdcac | tag | nhdp | text-smoothed | 2 | 8 |
| f7fc276ed138 | tag | nhdp | no-community-level | 2 | 8 |
| 7944d03e0fff | tag | nhdp | no-global-level | 2 | 8 |
| dcdae52a3845 | tag | nhdp | node-level-only | 2 | 8 |
| 53eec4c98743 | tag | nhdp | node-level-only-gate-off | 2 | 8 |
| 6b8ac818b5ee | tag | nhdp | gcn-operator | 2 | 8 |
| 0876c9d74d36 | tag | nhdp | one-head | 2 | 8 |
| 6e1de61c3748 | tag | nhdp | no-residual | 2 | 8 |
| 1bb6d00a620e | tag | nhdp | layer-norm | 2 | 8 |
| b8faf01f8784 | tag | nhdp | full | 2 | 9 |
| 8272aa2d70bd | tag | nhdp | gate-off | 2 | 9 |
| 9fa0e56f294f | tag | nhdp | gate-louvain | 2 | 9 |
| 1d39ba288463 | tag | nhdp | gate-random | 2 | 9 |
| 211e6de6046d | tag | nhdp | gate-top1 | 2 | 9 |
| 8a9cb37b5ca7 | tag | nhdp | gate-top8 | 2 | 9 |
| ea3e4b77ad3c | tag | nhdp | gate-0.9 | 2 | 9 |
| 9c77dc1b285b | tag | nhdp | two-levels | 2 | 9 |
| 1ef53377cb64 | tag | nhdp | start-dp | 2 | 9 |
| 83226c1f8822 | tag | nhdp | atoms-16 | 2 | 9 |
| 7c2ba79b1406 | tag | nhdp | atoms-128 | 2 | 9 |
| 807095d7e430 | tag | nhdp | text-smoothed | 2 | 9 |
| 745bfa85a28d | tag | nhdp | no-community-level | 2 | 9 |
| 30d8c5bb9d72 | tag | nhdp | no-global-level | 2 | 9 |
| f2c3481c9709 | tag | nhdp | node-level-only | 2 | 9 |
| 8b37a4a10e02 | tag | nhdp | node-level-only-gate-off | 2 | 9 |
| f37e24d1ae0b | tag | nhdp | gcn-operator | 2 | 9 |
| c885f33e41d3 | tag | nhdp | one-head | 2 | 9 |
| d018ac33e978 | tag | nhdp | no-residual | 2 | 9 |
| 9284741a5e69 | tag | nhdp | layer-norm | 2 | 9 |
| 5ac5bee584b2 | tag | nhdp | depth-8 | 8 | 9 |
| b218c8b45a51 | tag | nhdp | depth-8-gate-off | 8 | 9 |
| f0681411ec1d | tag+noise=0.4 | nhdp | full | 2 | 0 |
| 68417ee2116b | tag+noise=0.4 | nhdp | gate-off | 2 | 0 |
| d8c6184e4ff6 | tag+noise=0.4 | nhdp | gate-louvain | 2 | 0 |
| 9012134b4b21 | tag+noise=0.4 | nhdp | gate-random | 2 | 0 |
| 40406cb4c3ec | tag+noise=0.4 | nhdp | gate-0.9 | 2 | 0 |
| 4d96a0e4eb7a | tag+noise=0.4 | nhdp | two-levels | 2 | 0 |
| 2395f5edb24b | tag+noise=0.4 | nhdp | start-dp | 2 | 0 |
| 33e634037723 | tag+noise=0.4 | nhdp | atoms-16 | 2 | 0 |
| 7731e1294669 | tag+noise=0.4 | nhdp | atoms-128 | 2 | 0 |
| f5a38b258470 | tag+noise=0.4 | nhdp | text-smoothed | 2 | 0 |
| c8a63c6d3585 | tag+noise=0.4 | nhdp | no-community-level | 2 | 0 |
| 16b20b5410fd | tag+noise=0.4 | nhdp | no-global-level | 2 | 0 |
| dd579ea8d739 | tag+noise=0.4 | nhdp | node-level-only | 2 | 0 |
| 4a3f5230d3c1 | tag+noise=0.4 | nhdp | node-level-only-gate-off | 2 | 0 |
| d45c62eb6647 | tag+noise=0.4 | nhdp | gcn-operator | 2 | 0 |
| 0ea4d4580e73 | tag+noise=0.4 | nhdp | one-head | 2 | 0 |
| b2c5d7285a93 | tag+noise=0.4 | nhdp | no-residual | 2 | 0 |
| 68dfea27eb74 | tag+noise=0.4 | nhdp | layer-norm | 2 | 0 |
| 35c931cc5ec2 | tag+noise=0.4 | nhdp | depth-8 | 8 | 0 |
| ebc274e4ab01 | tag+noise=0.4 | nhdp | depth-8-gate-off | 8 | 0 |
| 3ca9fded4ba9 | tag+noise=0.4 | nhdp | full | 2 | 1 |
| 7d05fe157e98 | tag+noise=0.4 | nhdp | gate-off | 2 | 1 |
| ed6c45a4e261 | tag+noise=0.4 | nhdp | gate-louvain | 2 | 1 |
| 8d2d52047132 | tag+noise=0.4 | nhdp | gate-random | 2 | 1 |
| 21baaa330c68 | tag+noise=0.4 | nhdp | gate-top1 | 2 | 1 |
| f1fc69c636b8 | tag+noise=0.4 | nhdp | gate-top8 | 2 | 1 |
| d9ff937728de | tag+noise=0.4 | nhdp | gate-0.9 | 2 | 1 |
| 9ed0f2d81bc0 | tag+noise=0.4 | nhdp | two-levels | 2 | 1 |
| 62a47ff12f82 | tag+noise=0.4 | nhdp | start-dp | 2 | 1 |
| 081206e637d7 | tag+noise=0.4 | nhdp | atoms-16 | 2 | 1 |
| 4ade01bd3470 | tag+noise=0.4 | nhdp | no-community-level | 2 | 1 |
| aaf4fdacf30d | tag+noise=0.4 | nhdp | no-global-level | 2 | 1 |
| d0b2e7cfb94f | tag+noise=0.4 | nhdp | node-level-only | 2 | 1 |
| efaa30a36095 | tag+noise=0.4 | nhdp | node-level-only-gate-off | 2 | 1 |
| 16d8b2d0cf49 | tag+noise=0.4 | nhdp | gcn-operator | 2 | 1 |
| 47c9e8547b67 | tag+noise=0.4 | nhdp | one-head | 2 | 1 |
| 47b966f7b6db | tag+noise=0.4 | nhdp | no-residual | 2 | 1 |
| 39b646cf38e3 | tag+noise=0.4 | nhdp | layer-norm | 2 | 1 |
| ac1f0b835ec9 | tag+noise=0.4 | nhdp | depth-8 | 8 | 1 |
| feb0ce19c17e | tag+noise=0.4 | nhdp | depth-8-gate-off | 8 | 1 |
| 82a7f09e0b0f | tag+noise=0.4 | nhdp | full | 2 | 2 |
| e9feedc0081d | tag+noise=0.4 | nhdp | gate-off | 2 | 2 |
| a082fdcbc8de | tag+noise=0.4 | nhdp | gate-louvain | 2 | 2 |
| ca3c901ea6e8 | tag+noise=0.4 | nhdp | gate-random | 2 | 2 |
| da70e8ed981b | tag+noise=0.4 | nhdp | gate-top1 | 2 | 2 |
| efbf75a5eb0a | tag+noise=0.4 | nhdp | gate-top8 | 2 | 2 |
| c20e3432adb3 | tag+noise=0.4 | nhdp | gate-0.9 | 2 | 2 |
| 26b0a6912a19 | tag+noise=0.4 | nhdp | two-levels | 2 | 2 |
| 4d2c22bd51c3 | tag+noise=0.4 | nhdp | start-dp | 2 | 2 |
| d7230969faf3 | tag+noise=0.4 | nhdp | atoms-16 | 2 | 2 |
| 5e022dc15521 | tag+noise=0.4 | nhdp | atoms-128 | 2 | 2 |
| 2316e34ad245 | tag+noise=0.4 | nhdp | text-smoothed | 2 | 2 |
| 7a24d6e74e44 | tag+noise=0.4 | nhdp | no-community-level | 2 | 2 |
| 53883fe482df | tag+noise=0.4 | nhdp | no-global-level | 2 | 2 |
| 685ec2ea7b2f | tag+noise=0.4 | nhdp | node-level-only | 2 | 2 |
| 37359a958aa1 | tag+noise=0.4 | nhdp | node-level-only-gate-off | 2 | 2 |
| c79aee667e5f | tag+noise=0.4 | nhdp | no-residual | 2 | 2 |
| 298a3315936b | tag+noise=0.4 | nhdp | layer-norm | 2 | 2 |
| 35072032c17e | tag+noise=0.4 | nhdp | depth-8 | 8 | 2 |
| 6718b3b0625d | tag+noise=0.4 | nhdp | depth-8-gate-off | 8 | 2 |
| 9432bf1d465c | tag+noise=0.4 | nhdp | full | 2 | 3 |
| 2da9a22c6db0 | tag+noise=0.4 | nhdp | gate-off | 2 | 3 |
| 3009f5506261 | tag+noise=0.4 | nhdp | gate-louvain | 2 | 3 |
| 4d665eb09f50 | tag+noise=0.4 | nhdp | gate-random | 2 | 3 |
| a9721148fffd | tag+noise=0.4 | nhdp | gate-top1 | 2 | 3 |
| 44f195d8a3ee | tag+noise=0.4 | nhdp | gate-top8 | 2 | 3 |
| b9ffbf98554b | tag+noise=0.4 | nhdp | gate-0.9 | 2 | 3 |
| 559bf2beace5 | tag+noise=0.4 | nhdp | two-levels | 2 | 3 |
| 088cc41b2b14 | tag+noise=0.4 | nhdp | start-dp | 2 | 3 |
| 68b6a4958f74 | tag+noise=0.4 | nhdp | atoms-16 | 2 | 3 |
| 1e9b1c786b0e | tag+noise=0.4 | nhdp | atoms-128 | 2 | 3 |
| 4347dd8cee2c | tag+noise=0.4 | nhdp | text-smoothed | 2 | 3 |
| a2287b6b5d51 | tag+noise=0.4 | nhdp | no-community-level | 2 | 3 |
| 428120cba6a1 | tag+noise=0.4 | nhdp | no-global-level | 2 | 3 |
| cdc40b3722b8 | tag+noise=0.4 | nhdp | node-level-only | 2 | 3 |
| 1a2d869e5202 | tag+noise=0.4 | nhdp | node-level-only-gate-off | 2 | 3 |
| 2c5144202557 | tag+noise=0.4 | nhdp | gcn-operator | 2 | 3 |
| 8ae4587ba50a | tag+noise=0.4 | nhdp | one-head | 2 | 3 |
| 9a33ced20085 | tag+noise=0.4 | nhdp | no-residual | 2 | 3 |
| 0af118e0b5ae | tag+noise=0.4 | nhdp | layer-norm | 2 | 3 |
| 462c9a658e19 | tag+noise=0.4 | nhdp | depth-8 | 8 | 3 |
| 5cbf6dfbf28c | tag+noise=0.4 | nhdp | depth-8-gate-off | 8 | 3 |
| 5b2a9ebdcdd4 | tag+noise=0.4 | nhdp | gate-louvain | 2 | 4 |
| 459ace535b7e | tag+noise=0.4 | nhdp | gate-random | 2 | 4 |
| 461a232cfa2f | tag+noise=0.4 | nhdp | gate-top1 | 2 | 4 |
| 8b6d07877f0c | tag+noise=0.4 | nhdp | gate-top8 | 2 | 4 |
| 8708e6a95f05 | tag+noise=0.4 | nhdp | gate-0.9 | 2 | 4 |
| f5bff81e6859 | tag+noise=0.4 | nhdp | two-levels | 2 | 4 |
| 2ff948e742e8 | tag+noise=0.4 | nhdp | start-dp | 2 | 4 |
| 949be68cd028 | tag+noise=0.4 | nhdp | atoms-16 | 2 | 4 |
| b9d5064b8ba6 | tag+noise=0.4 | nhdp | atoms-128 | 2 | 4 |
| 000c8d5bdfb6 | tag+noise=0.4 | nhdp | text-smoothed | 2 | 4 |
| 0ffa01111e7e | tag+noise=0.4 | nhdp | no-community-level | 2 | 4 |
| 5f0fc6ba55fe | tag+noise=0.4 | nhdp | no-global-level | 2 | 4 |
| 0d5bb7f7ea0f | tag+noise=0.4 | nhdp | node-level-only | 2 | 4 |
| cffa6e7cd694 | tag+noise=0.4 | nhdp | node-level-only-gate-off | 2 | 4 |
| d326ada1d90c | tag+noise=0.4 | nhdp | gcn-operator | 2 | 4 |
| 22f9db1de94b | tag+noise=0.4 | nhdp | one-head | 2 | 4 |
| c652abcd4b8b | tag+noise=0.4 | nhdp | no-residual | 2 | 4 |
| 7f9eae638445 | tag+noise=0.4 | nhdp | layer-norm | 2 | 4 |
| 72ef25f9bbe3 | tag+noise=0.4 | nhdp | depth-8 | 8 | 4 |
| 0cd58462e104 | tag+noise=0.4 | nhdp | depth-8-gate-off | 8 | 4 |
| e140e050d569 | tag+noise=0.4 | nhdp | full | 2 | 5 |
| 6c26dcf51f61 | tag+noise=0.4 | nhdp | gate-off | 2 | 5 |
| 6dc25b400fca | tag+noise=0.4 | nhdp | gate-louvain | 2 | 5 |
| 80d71f3b0566 | tag+noise=0.4 | nhdp | gate-random | 2 | 5 |
| fb8a09f2d64c | tag+noise=0.4 | nhdp | gate-top1 | 2 | 5 |
| f5871378c4b0 | tag+noise=0.4 | nhdp | gate-top8 | 2 | 5 |
| 8695bbf3b311 | tag+noise=0.4 | nhdp | start-dp | 2 | 5 |
| b9e4c8377ad5 | tag+noise=0.4 | nhdp | atoms-16 | 2 | 5 |
| 0439d4088b97 | tag+noise=0.4 | nhdp | atoms-128 | 2 | 5 |
| f20e24916607 | tag+noise=0.4 | nhdp | text-smoothed | 2 | 5 |
| 34510f1b23ed | tag+noise=0.4 | nhdp | no-community-level | 2 | 5 |
| 1c2ca408f7ad | tag+noise=0.4 | nhdp | no-global-level | 2 | 5 |
| e73399fdc30a | tag+noise=0.4 | nhdp | node-level-only | 2 | 5 |
| 7f6df9061951 | tag+noise=0.4 | nhdp | node-level-only-gate-off | 2 | 5 |
| 83744552119d | tag+noise=0.4 | nhdp | gcn-operator | 2 | 5 |
| e751b5b8c6b6 | tag+noise=0.4 | nhdp | one-head | 2 | 5 |
| afba6521900c | tag+noise=0.4 | nhdp | no-residual | 2 | 5 |
| e108d52dcd58 | tag+noise=0.4 | nhdp | layer-norm | 2 | 5 |
| f56f121cb48e | tag+noise=0.4 | nhdp | depth-8 | 8 | 5 |
| c3439281de16 | tag+noise=0.4 | nhdp | depth-8-gate-off | 8 | 5 |
| fd2b397fb7c2 | tag+noise=0.4 | nhdp | full | 2 | 6 |
| 7a09580e0e80 | tag+noise=0.4 | nhdp | gate-off | 2 | 6 |
| bb8f4cd9cc45 | tag+noise=0.4 | nhdp | gate-louvain | 2 | 6 |
| a734a7433939 | tag+noise=0.4 | nhdp | gate-random | 2 | 6 |
| c39b6c3a196a | tag+noise=0.4 | nhdp | gate-top1 | 2 | 6 |
| 928124e959fd | tag+noise=0.4 | nhdp | gate-top8 | 2 | 6 |
| e6267e849903 | tag+noise=0.4 | nhdp | gate-0.9 | 2 | 6 |
| ac05592e146b | tag+noise=0.4 | nhdp | two-levels | 2 | 6 |
| 0bb91864d4bc | tag+noise=0.4 | nhdp | start-dp | 2 | 6 |
| b8a664b09777 | tag+noise=0.4 | nhdp | atoms-16 | 2 | 6 |
| 28900e9b2400 | tag+noise=0.4 | nhdp | atoms-128 | 2 | 6 |
| 5e17083777f5 | tag+noise=0.4 | nhdp | text-smoothed | 2 | 6 |
| d08d31a1d1c8 | tag+noise=0.4 | nhdp | node-level-only | 2 | 6 |
| 6d7ce051a0d6 | tag+noise=0.4 | nhdp | node-level-only-gate-off | 2 | 6 |
| fd7807eb589b | tag+noise=0.4 | nhdp | gcn-operator | 2 | 6 |
| bbfcdccc3d7c | tag+noise=0.4 | nhdp | one-head | 2 | 6 |
| c884c5cc7e71 | tag+noise=0.4 | nhdp | no-residual | 2 | 6 |
| 647f276447bb | tag+noise=0.4 | nhdp | layer-norm | 2 | 6 |
| c5e4d26e9fc4 | tag+noise=0.4 | nhdp | depth-8 | 8 | 6 |
| 31586c509534 | tag+noise=0.4 | nhdp | depth-8-gate-off | 8 | 6 |
| e883b916d6f0 | tag+noise=0.4 | nhdp | full | 2 | 7 |
| a10fec212f9c | tag+noise=0.4 | nhdp | gate-off | 2 | 7 |
| d04a64d4bf55 | tag+noise=0.4 | nhdp | gate-louvain | 2 | 7 |
| b114a4e5aff6 | tag+noise=0.4 | nhdp | gate-random | 2 | 7 |
| efa19b1b941c | tag+noise=0.4 | nhdp | gate-top1 | 2 | 7 |
| 6d8bbe6fa8f2 | tag+noise=0.4 | nhdp | gate-top8 | 2 | 7 |
| 94b2c108b460 | tag+noise=0.4 | nhdp | gate-0.9 | 2 | 7 |
| 1f669888ae01 | tag+noise=0.4 | nhdp | two-levels | 2 | 7 |
| d43776134499 | tag+noise=0.4 | nhdp | start-dp | 2 | 7 |
| e0aa23f01380 | tag+noise=0.4 | nhdp | atoms-16 | 2 | 7 |
| ba520025c72a | tag+noise=0.4 | nhdp | atoms-128 | 2 | 7 |
| 18932c4b4c11 | tag+noise=0.4 | nhdp | text-smoothed | 2 | 7 |
| 735b24ae0859 | tag+noise=0.4 | nhdp | no-community-level | 2 | 7 |
| 1647cae8b125 | tag+noise=0.4 | nhdp | no-global-level | 2 | 7 |
| 2a9f65c32716 | tag+noise=0.4 | nhdp | node-level-only | 2 | 7 |
| 80965d538eed | tag+noise=0.4 | nhdp | node-level-only-gate-off | 2 | 7 |
| e082eae54cef | tag+noise=0.4 | nhdp | gcn-operator | 2 | 7 |
| 7cbad811ae0b | tag+noise=0.4 | nhdp | one-head | 2 | 7 |
| 71cc71734f89 | tag+noise=0.4 | nhdp | depth-8 | 8 | 7 |
| 2b4767bcadbe | tag+noise=0.4 | nhdp | depth-8-gate-off | 8 | 7 |
| 80b3fe3adbc7 | tag+noise=0.4 | nhdp | full | 2 | 8 |
| f39455bfc8bf | tag+noise=0.4 | nhdp | gate-off | 2 | 8 |
| 84df6149fb7d | tag+noise=0.4 | nhdp | gate-louvain | 2 | 8 |
| beb8cab6f642 | tag+noise=0.4 | nhdp | gate-random | 2 | 8 |
| 8b9a4c6aa451 | tag+noise=0.4 | nhdp | gate-top1 | 2 | 8 |
| 9bae90a0bcf1 | tag+noise=0.4 | nhdp | gate-top8 | 2 | 8 |
| e742e049a5df | tag+noise=0.4 | nhdp | gate-0.9 | 2 | 8 |
| 0529cfa18051 | tag+noise=0.4 | nhdp | two-levels | 2 | 8 |
| f5b7fcdf0eb1 | tag+noise=0.4 | nhdp | start-dp | 2 | 8 |
| be2e22af0405 | tag+noise=0.4 | nhdp | atoms-16 | 2 | 8 |
| 989e9d681a2b | tag+noise=0.4 | nhdp | atoms-128 | 2 | 8 |
| 740fdb2b8249 | tag+noise=0.4 | nhdp | text-smoothed | 2 | 8 |
| 84aab2193fd1 | tag+noise=0.4 | nhdp | no-community-level | 2 | 8 |
| 42e1256f1ac7 | tag+noise=0.4 | nhdp | no-global-level | 2 | 8 |
| 363178a93cca | tag+noise=0.4 | nhdp | node-level-only | 2 | 8 |
| 0682ce73b256 | tag+noise=0.4 | nhdp | node-level-only-gate-off | 2 | 8 |
| 4276e5b5f949 | tag+noise=0.4 | nhdp | gcn-operator | 2 | 8 |
| b7bc17322c10 | tag+noise=0.4 | nhdp | one-head | 2 | 8 |
| 9c17b80c7a4c | tag+noise=0.4 | nhdp | no-residual | 2 | 8 |
| 5fb962caefdb | tag+noise=0.4 | nhdp | layer-norm | 2 | 8 |
| 24f1f610cc5f | tag+noise=0.4 | nhdp | depth-8 | 8 | 8 |
| 5ea7f873a1c0 | tag+noise=0.4 | nhdp | depth-8-gate-off | 8 | 8 |
| ff1d7fac39cf | tag+noise=0.4 | nhdp | full | 2 | 9 |
| 078c7520d1f0 | tag+noise=0.4 | nhdp | gate-off | 2 | 9 |
| f6c61f09c11d | tag+noise=0.4 | nhdp | gate-top1 | 2 | 9 |
| 531fc5c01e16 | tag+noise=0.4 | nhdp | gate-top8 | 2 | 9 |
| 00d5085714c0 | tag+noise=0.4 | nhdp | gate-0.9 | 2 | 9 |
| 1e833be4af11 | tag+noise=0.4 | nhdp | two-levels | 2 | 9 |
| bc6ea4b6c3fb | tag+noise=0.4 | nhdp | start-dp | 2 | 9 |
| dfc3779a55dd | tag+noise=0.4 | nhdp | atoms-16 | 2 | 9 |
| 38fd87f14ffe | tag+noise=0.4 | nhdp | atoms-128 | 2 | 9 |
| 9b73bdfd7b48 | tag+noise=0.4 | nhdp | text-smoothed | 2 | 9 |
| 741e935d5a1e | tag+noise=0.4 | nhdp | no-community-level | 2 | 9 |
| 34b5b1f63211 | tag+noise=0.4 | nhdp | no-global-level | 2 | 9 |
| 097c5d5e5ae4 | tag+noise=0.4 | nhdp | node-level-only | 2 | 9 |
| 21eb568231fc | tag+noise=0.4 | nhdp | node-level-only-gate-off | 2 | 9 |
| 2b71db5410be | tag+noise=0.4 | nhdp | gcn-operator | 2 | 9 |
| f70723cad013 | tag+noise=0.4 | nhdp | one-head | 2 | 9 |
| a7f91a48ca48 | tag+noise=0.4 | nhdp | no-residual | 2 | 9 |
| aec8029462f2 | tag+noise=0.4 | nhdp | layer-norm | 2 | 9 |
| 5833cac7c11e | tag+noise=0.4 | nhdp | depth-8 | 8 | 9 |
| 433d35640ad6 | tag+noise=0.4 | nhdp | depth-8-gate-off | 8 | 9 |
