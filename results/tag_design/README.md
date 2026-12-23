# tag_design

Sweep `configs/tag_design.toml`: 440 runs expected, 349 completed, 0 failed, 91 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: c7a4e0a78fc653ae705f0b8ec15ecd647fa6e1ae

## test (accuracy in %)

**test**

| tag | tag | tag+noise=0.4 |
|---|---|---|
| atoms-16 | 76.20 ± 1.63 (n=8) | 66.86 ± 1.23 (n=8) |
| atoms-128 | 76.36 ± 1.33 (n=7) | 63.80 ± 1.14 (n=9) |
| depth-8 | 79.14 ± 1.44 (n=8) | 67.54 ± 1.86 (n=7) |
| depth-8-gate-off | 72.77 ± 4.87 (n=8) | 51.09 ± 6.91 (n=8) |
| full | 76.68 ± 1.13 (n=9) | 64.54 ± 1.35 (n=7) |
| gate-0.9 | 80.24 ± 1.37 (n=9) | 67.31 ± 1.16 (n=8) |
| gate-louvain | 72.71 ± 1.58 (n=8) | 56.57 ± 2.72 (n=7) |
| gate-off | 74.91 ± 2.33 (n=8) | 58.33 ± 2.44 (n=7) |
| gate-random | 48.90 ± 0.93 (n=8) | 45.89 ± 1.51 (n=8) |
| gate-top1 | 72.33 ± 1.55 (n=7) | 63.04 ± 1.72 (n=9) |
| gate-top8 | 76.15 ± 0.95 (n=8) | 64.59 ± 1.89 (n=8) |
| gcn-operator | 64.13 ± 3.63 (n=7) | 47.52 ± 4.04 (n=9) |
| layer-norm | 75.97 ± 0.75 (n=8) | 66.00 ± 0.84 (n=8) |
| no-community-level | 74.49 ± 1.09 (n=9) | 64.00 ± 1.34 (n=8) |
| no-global-level | 75.99 ± 1.39 (n=8) | 65.54 ± 0.93 (n=8) |
| no-residual | 76.91 ± 1.41 (n=8) | 65.02 ± 1.09 (n=8) |
| node-level-only | 75.31 ± 1.39 (n=8) | 64.80 ± 0.61 (n=7) |
| node-level-only-gate-off | 74.24 ± 2.14 (n=8) | 57.32 ± 1.61 (n=8) |
| one-head | 76.44 ± 0.85 (n=8) | 64.63 ± 1.35 (n=8) |
| start-dp | 75.49 ± 1.41 (n=8) | 66.07 ± 2.14 (n=7) |
| text-smoothed | 74.19 ± 2.21 (n=8) | 62.86 ± 2.37 (n=8) |
| two-levels | 73.87 ± 0.72 (n=8) | 65.49 ± 1.04 (n=8) |

**Paired comparison with full** -- test

Row minus full, in points, over the seeds both completed: mean difference [95% t-interval], Cohen's d_z, seeds above / equal / below. Then the p-values: paired t-test, Holm-adjusted over the 42 comparisons of this table, and the raw two-sided Wilcoxon signed-rank test. With 8 pairs the smallest possible Wilcoxon p-value is 0.0078.

| tag | tag | tag+noise=0.4 |
|---|---|---|
| atoms-16 | -0.52 [-1.34, +0.30], d -0.59, 2/0/5 ‡ | +2.42 [+1.07, +3.77], d +1.88, 6/0/0 ‡ |
| atoms-128 | -0.58 [-1.82, +0.66], d -0.49, 2/0/4 ‡ | -0.40 [-1.36, +0.57], d -0.43, 2/0/4 ‡ |
| depth-8 | +2.66 [+1.05, +4.28], d +1.38, 7/0/1 ‡ | +2.94 [+0.25, +5.62], d +1.36, 5/0/0 ‡ |
| depth-8-gate-off | -4.31 [-10.61, +2.00], d -0.63, 3/0/4 ‡ | -16.14 [-28.22, -4.07], d -1.66, 0/0/5 ‡ |
| gate-0.9 | +3.99 [+3.16, +4.83], d +4.00, 8/0/0 ‡ | +2.97 [+1.51, +4.43], d +2.13, 6/0/0 ‡ |
| gate-louvain | -3.53 [-4.90, -2.16], d -2.38, 0/0/7 ‡ | -7.58 [-11.60, -3.56], d -2.34, 0/0/5 ‡ |
| gate-off | -1.72 [-3.63, +0.20], d -0.75, 2/0/6 ‡ | -5.81 [-8.24, -3.38], d -2.51, 0/0/6 ‡ |
| gate-random | -27.35 [-29.38, -25.32], d -12.43, 0/0/7 ‡ | -18.19 [-20.76, -15.61], d -7.41, 0/0/6 ‡ |
| gate-top1 | -3.99 [-5.08, -2.90], d -3.84, 0/0/6 ‡ | -0.71 [-2.21, +0.79], d -0.50, 1/0/5 ‡ |
| gate-top8 | -0.15 [-1.23, +0.93], d -0.13, 4/0/3 ‡ | +0.83 [-0.10, +1.77], d +0.93, 5/0/1 ‡ |
| gcn-operator | -13.18 [-17.80, -8.57], d -3.00, 0/0/6 ‡ | -17.34 [-21.39, -13.30], d -4.50, 0/0/6 ‡ |
| layer-norm | -0.91 [-1.61, -0.20], d -1.19, 1/0/6 ‡ | +1.47 [+0.13, +2.80], d +1.36, 5/0/0 ‡ |
| no-community-level | -2.26 [-2.66, -1.86], d -4.68, 0/0/8 ‡ | -0.51 [-1.29, +0.27], d -0.81, 1/0/4 ‡ |
| no-global-level | -0.82 [-1.56, -0.08], d -1.02, 0/0/7 ‡ | +1.21 [+0.05, +2.36], d +1.29, 4/0/1 ‡ |
| no-residual | -0.08 [-1.36, +1.20], d -0.06, 4/0/3 ‡ | +1.05 [-0.19, +2.28], d +1.05, 4/0/1 ‡ |
| node-level-only | -0.94 [-1.60, -0.29], d -1.33, 0/0/7 ‡ | -0.36 [-1.34, +0.63], d -0.58, 1/0/3 ‡ |
| node-level-only-gate-off | -2.34 [-4.55, -0.13], d -0.98, 0/0/7 ‡ | -7.28 [-9.39, -5.17], d -4.28, 0/0/5 ‡ |
| one-head | -0.42 [-1.38, +0.53], d -0.41, 3/0/4 ‡ | -0.09 [-1.86, +1.67], d -0.07, 2/0/3 ‡ |
| start-dp | -0.80 [-1.64, +0.05], d -0.87, 1/0/6 ‡ | +1.19 [-0.66, +3.04], d +0.80, 3/0/2 ‡ |
| text-smoothed | -2.10 [-3.85, -0.36], d -1.12, 1/0/6 ‡ | -1.40 [-5.23, +2.43], d -0.45, 2/0/3 ‡ |
| two-levels | -2.38 [-3.74, -1.01], d -1.61, 0/0/7 ‡ | +1.35 [-0.30, +3.01], d +0.86, 5/0/1 ‡ |

| tag | tag | tag+noise=0.4 |
|---|---|---|
| atoms-16 | 1 / 0.156 ‡ | 0.173 / 0.0312 ‡ |
| atoms-128 | 1 / 0.312 ‡ | 1 / 0.562 ‡ |
| depth-8 | 0.173 / 0.0156 ‡ | 0.843 / 0.0625 ‡ |
| depth-8-gate-off | 1 / 0.297 ‡ | 0.525 / 0.0625 ‡ |
| gate-0.9 | 0.000373 / 0.00781 ‡ | 0.109 / 0.0312 ‡ |
| gate-louvain | 0.0257 / 0.0156 ‡ | 0.178 / 0.0625 ‡ |
| gate-off | 1 / 0.0781 ‡ | 0.055 / 0.0312 ‡ |
| gate-random | 2.21e-06 / 0.0156 ‡ | 0.000373 / 0.0312 ‡ |
| gate-top1 | 0.00843 / 0.0312 ‡ | 1 / 0.219 ‡ |
| gate-top8 | 1 / 0.812 ‡ | 1 / 0.0938 ‡ |
| gcn-operator | 0.0257 / 0.0312 ‡ | 0.00405 / 0.0312 ‡ |
| layer-norm | 0.525 / 0.0312 ‡ | 0.843 / 0.0625 ‡ |
| no-community-level | 0.000135 / 0.00781 ‡ | 1 / 0.188 ‡ |
| no-global-level | 0.809 / 0.0156 ‡ | 0.843 / 0.125 ‡ |
| no-residual | 1 / 0.938 ‡ | 1 / 0.125 ‡ |
| node-level-only | 0.336 / 0.0156 ‡ | 1 / 0.375 ‡ |
| node-level-only-gate-off | 0.843 / 0.0156 ‡ | 0.024 / 0.0625 ‡ |
| one-head | 1 / 0.219 ‡ | 1 / 0.812 ‡ |
| start-dp | 1 / 0.109 ‡ | 1 / 0.312 ‡ |
| text-smoothed | 0.612 / 0.0469 ‡ | 1 / 0.625 ‡ |
| two-levels | 0.167 / 0.0156 ‡ | 1 / 0.0625 ‡ |

‡ Seeds left out of the pair because one of the two runs failed or is missing. *Shift*: the mean over the paired seeds minus the mean over all completed seeds, for the row and for full; a large shift means the comparison rests on unrepresentative seeds.

| group | row | column | pairs | seeds only the row has | seeds only the reference has | failed (row; reference) | shift of the row | shift of the reference |
|---|---|---|---|---|---|---|---|---|
| - | atoms-16 | tag | 7 | 1 | 2 | -; - | -0.05 | +0.00 |
| - | atoms-16 | tag+noise=0.4 | 6 | 2 | 1 | -; - | +0.19 | +0.10 |
| - | atoms-128 | tag | 6 | 1 | 3 | -; - | +0.21 | +0.48 |
| - | atoms-128 | tag+noise=0.4 | 6 | 3 | 1 | -; - | +0.44 | +0.10 |
| - | depth-8 | tag | 8 | 0 | 1 | -; - | +0.00 | -0.20 |
| - | depth-8 | tag+noise=0.4 | 5 | 2 | 2 | -; - | +0.37 | +0.44 |
| - | depth-8-gate-off | tag | 7 | 1 | 2 | -; - | -0.44 | -0.04 |
| - | depth-8-gate-off | tag+noise=0.4 | 5 | 3 | 2 | -; - | -2.26 | +0.44 |
| - | gate-0.9 | tag | 8 | 1 | 1 | -; - | +0.24 | -0.19 |
| - | gate-0.9 | tag+noise=0.4 | 6 | 2 | 1 | -; - | +0.19 | -0.00 |
| - | gate-louvain | tag | 7 | 1 | 2 | -; - | +0.21 | -0.22 |
| - | gate-louvain | tag+noise=0.4 | 5 | 2 | 2 | -; - | +0.35 | -0.04 |
| - | gate-off | tag | 8 | 0 | 1 | -; - | +0.00 | -0.05 |
| - | gate-off | tag+noise=0.4 | 6 | 1 | 1 | -; - | +0.27 | -0.13 |
| - | gate-random | tag | 7 | 1 | 2 | -; - | +0.15 | -0.27 |
| - | gate-random | tag+noise=0.4 | 6 | 2 | 1 | -; - | +0.33 | -0.13 |
| - | gate-top1 | tag | 6 | 1 | 3 | -; - | +0.24 | -0.12 |
| - | gate-top1 | tag+noise=0.4 | 6 | 3 | 1 | -; - | +0.66 | -0.13 |
| - | gate-top8 | tag | 7 | 1 | 2 | -; - | +0.11 | -0.27 |
| - | gate-top8 | tag+noise=0.4 | 6 | 2 | 1 | -; - | +0.65 | -0.13 |
| - | gcn-operator | tag | 6 | 1 | 3 | -; - | -0.03 | +0.61 |
| - | gcn-operator | tag+noise=0.4 | 6 | 3 | 1 | -; - | -0.25 | +0.08 |
| - | layer-norm | tag | 7 | 1 | 2 | -; - | -0.02 | +0.18 |
| - | layer-norm | tag+noise=0.4 | 5 | 3 | 2 | -; - | +0.44 | +0.44 |
| - | no-community-level | tag | 8 | 1 | 1 | -; - | +0.07 | +0.15 |
| - | no-community-level | tag+noise=0.4 | 5 | 3 | 2 | -; - | -0.00 | -0.03 |
| - | no-global-level | tag | 7 | 1 | 2 | -; - | -0.03 | +0.10 |
| - | no-global-level | tag+noise=0.4 | 5 | 3 | 2 | -; - | +0.31 | +0.10 |
| - | no-residual | tag | 7 | 1 | 2 | -; - | +0.06 | +0.38 |
| - | no-residual | tag+noise=0.4 | 5 | 3 | 2 | -; - | +0.03 | -0.53 |
| - | node-level-only | tag | 7 | 1 | 2 | -; - | +0.13 | -0.29 |
| - | node-level-only | tag+noise=0.4 | 4 | 3 | 3 | -; - | +0.08 | +0.71 |
| - | node-level-only-gate-off | tag | 7 | 1 | 2 | -; - | +0.44 | +0.34 |
| - | node-level-only-gate-off | tag+noise=0.4 | 5 | 3 | 2 | -; - | +0.04 | +0.10 |
| - | one-head | tag | 7 | 1 | 2 | -; - | +0.15 | +0.34 |
| - | one-head | tag+noise=0.4 | 5 | 3 | 2 | -; - | -0.11 | +0.07 |
| - | start-dp | tag | 7 | 1 | 2 | -; - | +0.16 | -0.23 |
| - | start-dp | tag+noise=0.4 | 5 | 2 | 2 | -; - | -0.13 | +0.22 |
| - | text-smoothed | tag | 7 | 1 | 2 | -; - | +0.38 | +0.00 |
| - | text-smoothed | tag+noise=0.4 | 5 | 3 | 2 | -; - | +0.40 | +0.12 |
| - | two-levels | tag | 7 | 1 | 2 | -; - | +0.05 | -0.38 |
| - | two-levels | tag+noise=0.4 | 6 | 2 | 1 | -; - | +0.50 | +0.10 |

## test_macro_f1 (macro-F1 in %)

**test_macro_f1**

| tag | tag | tag+noise=0.4 |
|---|---|---|
| atoms-16 | 75.21 ± 1.72 (n=8) | 65.69 ± 1.27 (n=8) |
| atoms-128 | 75.50 ± 1.36 (n=7) | 62.39 ± 1.05 (n=9) |
| depth-8 | 78.17 ± 1.62 (n=8) | 66.44 ± 1.88 (n=7) |
| depth-8-gate-off | 71.67 ± 5.00 (n=8) | 47.40 ± 10.03 (n=8) |
| full | 75.67 ± 1.24 (n=9) | 63.25 ± 1.51 (n=7) |
| gate-0.9 | 79.36 ± 1.56 (n=9) | 66.07 ± 1.27 (n=8) |
| gate-louvain | 71.62 ± 1.95 (n=8) | 55.17 ± 3.22 (n=7) |
| gate-off | 74.13 ± 2.46 (n=8) | 56.80 ± 2.09 (n=7) |
| gate-random | 48.02 ± 0.80 (n=8) | 44.87 ± 1.38 (n=8) |
| gate-top1 | 71.26 ± 1.53 (n=7) | 61.94 ± 1.73 (n=9) |
| gate-top8 | 75.25 ± 1.01 (n=8) | 63.46 ± 2.01 (n=8) |
| gcn-operator | 64.22 ± 3.59 (n=7) | 46.29 ± 4.50 (n=9) |
| layer-norm | 74.75 ± 0.60 (n=8) | 64.61 ± 0.78 (n=8) |
| no-community-level | 73.35 ± 1.19 (n=9) | 62.64 ± 1.54 (n=8) |
| no-global-level | 74.82 ± 1.40 (n=8) | 64.20 ± 1.15 (n=8) |
| no-residual | 76.14 ± 1.36 (n=8) | 63.72 ± 1.00 (n=8) |
| node-level-only | 74.33 ± 1.48 (n=8) | 63.62 ± 0.62 (n=7) |
| node-level-only-gate-off | 73.24 ± 2.27 (n=8) | 56.04 ± 1.71 (n=8) |
| one-head | 75.56 ± 0.77 (n=8) | 63.18 ± 1.78 (n=8) |
| start-dp | 74.58 ± 1.69 (n=8) | 65.02 ± 2.17 (n=7) |
| text-smoothed | 73.18 ± 2.50 (n=8) | 61.71 ± 2.66 (n=8) |
| two-levels | 72.97 ± 0.83 (n=8) | 64.55 ± 0.94 (n=8) |

## planted.gate_auc (chance that an edge inside a class has a larger gate than an edge between classes)

**planted.gate_auc**

| tag | tag | tag+noise=0.4 |
|---|---|---|
| atoms-16 | 0.86 ± 0.01 (n=8) | 0.81 ± 0.01 (n=8) |
| atoms-128 | 0.84 ± 0.01 (n=7) | 0.75 ± 0.01 (n=9) |
| depth-8 | 0.85 ± 0.01 (n=8) | 0.77 ± 0.01 (n=7) |
| depth-8-gate-off | 0.85 ± 0.01 (n=8) | 0.77 ± 0.01 (n=8) |
| full | 0.85 ± 0.01 (n=9) | 0.77 ± 0.01 (n=7) |
| gate-0.9 | 0.85 ± 0.01 (n=9) | 0.76 ± 0.01 (n=8) |
| gate-louvain | 0.59 ± 0.01 (n=8) | 0.66 ± 0.01 (n=7) |
| gate-off | 0.85 ± 0.01 (n=8) | 0.77 ± 0.01 (n=7) |
| gate-random | 0.50 ± 0.00 (n=8) | 0.50 ± 0.00 (n=8) |
| gate-top1 | 0.70 ± 0.01 (n=7) | 0.66 ± 0.01 (n=9) |
| gate-top8 | 0.85 ± 0.01 (n=8) | 0.77 ± 0.01 (n=8) |
| gcn-operator | 0.85 ± 0.01 (n=7) | 0.77 ± 0.01 (n=9) |
| layer-norm | 0.85 ± 0.01 (n=8) | 0.77 ± 0.01 (n=8) |
| no-community-level | 0.85 ± 0.01 (n=9) | 0.77 ± 0.01 (n=8) |
| no-global-level | 0.84 ± 0.01 (n=8) | 0.76 ± 0.01 (n=8) |
| no-residual | 0.85 ± 0.01 (n=8) | 0.77 ± 0.01 (n=8) |
| node-level-only | 0.84 ± 0.01 (n=8) | 0.77 ± 0.01 (n=7) |
| node-level-only-gate-off | 0.85 ± 0.01 (n=8) | 0.76 ± 0.01 (n=8) |
| one-head | 0.85 ± 0.01 (n=8) | 0.77 ± 0.01 (n=8) |
| start-dp | 0.84 ± 0.01 (n=8) | 0.80 ± 0.01 (n=7) |
| text-smoothed | 0.76 ± 0.01 (n=8) | 0.76 ± 0.01 (n=8) |
| two-levels | 0.84 ± 0.01 (n=8) | 0.79 ± 0.01 (n=8) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 81eab9b6d4e3 | tag | nhdp | no-residual | 2 | 0 |
| 3a1736630055 | tag | nhdp | gate-off | 2 | 1 |
| fd6776493891 | tag | nhdp | gate-louvain | 2 | 1 |
| a787812dc49d | tag | nhdp | gate-random | 2 | 1 |
| 186c22afb630 | tag | nhdp | gate-top1 | 2 | 1 |
| 2cbf889e7f85 | tag | nhdp | gate-top8 | 2 | 1 |
| 84f66ed5fc76 | tag | nhdp | gate-louvain | 2 | 2 |
| a09ec3683d76 | tag | nhdp | two-levels | 2 | 2 |
| cf3550dc28dd | tag | nhdp | start-dp | 2 | 2 |
| ecb5d9ab159f | tag | nhdp | atoms-16 | 2 | 2 |
| d0ffab1bdf2f | tag | nhdp | atoms-128 | 2 | 2 |
| be2ecc30dda8 | tag | nhdp | text-smoothed | 2 | 2 |
| 0795785388ee | tag | nhdp | start-dp | 2 | 3 |
| 8f8a26fe529e | tag | nhdp | no-global-level | 2 | 3 |
| 4985926d4ce2 | tag | nhdp | node-level-only | 2 | 3 |
| 82d8891ae4d6 | tag | nhdp | node-level-only-gate-off | 2 | 3 |
| 29b9386e2f6c | tag | nhdp | gcn-operator | 2 | 3 |
| a67922d97d7d | tag | nhdp | one-head | 2 | 3 |
| 751fad9cc98e | tag | nhdp | node-level-only | 2 | 4 |
| ceceec6d0aeb | tag | nhdp | layer-norm | 2 | 4 |
| fed3119b9590 | tag | nhdp | depth-8 | 8 | 4 |
| 404282efb7ba | tag | nhdp | depth-8-gate-off | 8 | 4 |
| 5062b4772e8e | tag | nhdp | full | 2 | 5 |
| 524e559db89f | tag | nhdp | gate-off | 2 | 5 |
| 16a593988549 | tag | nhdp | depth-8 | 8 | 5 |
| 12c563639006 | tag | nhdp | gate-random | 2 | 6 |
| 5f1c19fd1202 | tag | nhdp | gate-top1 | 2 | 6 |
| 93ad6c4bc124 | tag | nhdp | gate-top8 | 2 | 6 |
| 82f9776ae4e4 | tag | nhdp | gate-0.9 | 2 | 6 |
| 8e57cdb45f28 | tag | nhdp | two-levels | 2 | 6 |
| 11ba8a866e69 | tag | nhdp | gate-top1 | 2 | 7 |
| 4375c274bf38 | tag | nhdp | atoms-16 | 2 | 7 |
| 04dfc48cc646 | tag | nhdp | atoms-128 | 2 | 7 |
| ee6138a1e14a | tag | nhdp | text-smoothed | 2 | 7 |
| b85aaffb8f0b | tag | nhdp | no-community-level | 2 | 7 |
| 67ad7288d91a | tag | nhdp | no-global-level | 2 | 7 |
| 94b462a48767 | tag | nhdp | atoms-128 | 2 | 8 |
| 53eec4c98743 | tag | nhdp | node-level-only-gate-off | 2 | 8 |
| 6b8ac818b5ee | tag | nhdp | gcn-operator | 2 | 8 |
| 0876c9d74d36 | tag | nhdp | one-head | 2 | 8 |
| 6e1de61c3748 | tag | nhdp | no-residual | 2 | 8 |
| 1bb6d00a620e | tag | nhdp | layer-norm | 2 | 8 |
| f37e24d1ae0b | tag | nhdp | gcn-operator | 2 | 9 |
| b218c8b45a51 | tag | nhdp | depth-8-gate-off | 8 | 9 |
| f0681411ec1d | tag+noise=0.4 | nhdp | full | 2 | 0 |
| 68417ee2116b | tag+noise=0.4 | nhdp | gate-off | 2 | 0 |
| d8c6184e4ff6 | tag+noise=0.4 | nhdp | gate-louvain | 2 | 0 |
| 9012134b4b21 | tag+noise=0.4 | nhdp | gate-random | 2 | 0 |
| 3ca9fded4ba9 | tag+noise=0.4 | nhdp | full | 2 | 1 |
| f1fc69c636b8 | tag+noise=0.4 | nhdp | gate-top8 | 2 | 1 |
| d9ff937728de | tag+noise=0.4 | nhdp | gate-0.9 | 2 | 1 |
| 9ed0f2d81bc0 | tag+noise=0.4 | nhdp | two-levels | 2 | 1 |
| 62a47ff12f82 | tag+noise=0.4 | nhdp | start-dp | 2 | 1 |
| 081206e637d7 | tag+noise=0.4 | nhdp | atoms-16 | 2 | 1 |
| c20e3432adb3 | tag+noise=0.4 | nhdp | gate-0.9 | 2 | 2 |
| 2316e34ad245 | tag+noise=0.4 | nhdp | text-smoothed | 2 | 2 |
| 7a24d6e74e44 | tag+noise=0.4 | nhdp | no-community-level | 2 | 2 |
| 53883fe482df | tag+noise=0.4 | nhdp | no-global-level | 2 | 2 |
| 685ec2ea7b2f | tag+noise=0.4 | nhdp | node-level-only | 2 | 2 |
| 37359a958aa1 | tag+noise=0.4 | nhdp | node-level-only-gate-off | 2 | 2 |
| a2287b6b5d51 | tag+noise=0.4 | nhdp | no-community-level | 2 | 3 |
| 8ae4587ba50a | tag+noise=0.4 | nhdp | one-head | 2 | 3 |
| 9a33ced20085 | tag+noise=0.4 | nhdp | no-residual | 2 | 3 |
| 0af118e0b5ae | tag+noise=0.4 | nhdp | layer-norm | 2 | 3 |
| 462c9a658e19 | tag+noise=0.4 | nhdp | depth-8 | 8 | 3 |
| 5cbf6dfbf28c | tag+noise=0.4 | nhdp | depth-8-gate-off | 8 | 3 |
| c652abcd4b8b | tag+noise=0.4 | nhdp | no-residual | 2 | 4 |
| 6c26dcf51f61 | tag+noise=0.4 | nhdp | gate-off | 2 | 5 |
| 6dc25b400fca | tag+noise=0.4 | nhdp | gate-louvain | 2 | 5 |
| 80d71f3b0566 | tag+noise=0.4 | nhdp | gate-random | 2 | 5 |
| fb8a09f2d64c | tag+noise=0.4 | nhdp | gate-top1 | 2 | 5 |
| f5871378c4b0 | tag+noise=0.4 | nhdp | gate-top8 | 2 | 5 |
| bb8f4cd9cc45 | tag+noise=0.4 | nhdp | gate-louvain | 2 | 6 |
| ac05592e146b | tag+noise=0.4 | nhdp | two-levels | 2 | 6 |
| 0bb91864d4bc | tag+noise=0.4 | nhdp | start-dp | 2 | 6 |
| b8a664b09777 | tag+noise=0.4 | nhdp | atoms-16 | 2 | 6 |
| 28900e9b2400 | tag+noise=0.4 | nhdp | atoms-128 | 2 | 6 |
| 5e17083777f5 | tag+noise=0.4 | nhdp | text-smoothed | 2 | 6 |
| d43776134499 | tag+noise=0.4 | nhdp | start-dp | 2 | 7 |
| 1647cae8b125 | tag+noise=0.4 | nhdp | no-global-level | 2 | 7 |
| 2a9f65c32716 | tag+noise=0.4 | nhdp | node-level-only | 2 | 7 |
| 80965d538eed | tag+noise=0.4 | nhdp | node-level-only-gate-off | 2 | 7 |
| e082eae54cef | tag+noise=0.4 | nhdp | gcn-operator | 2 | 7 |
| 7cbad811ae0b | tag+noise=0.4 | nhdp | one-head | 2 | 7 |
| 363178a93cca | tag+noise=0.4 | nhdp | node-level-only | 2 | 8 |
| 5fb962caefdb | tag+noise=0.4 | nhdp | layer-norm | 2 | 8 |
| 24f1f610cc5f | tag+noise=0.4 | nhdp | depth-8 | 8 | 8 |
| 5ea7f873a1c0 | tag+noise=0.4 | nhdp | depth-8-gate-off | 8 | 8 |
| ff1d7fac39cf | tag+noise=0.4 | nhdp | full | 2 | 9 |
| 078c7520d1f0 | tag+noise=0.4 | nhdp | gate-off | 2 | 9 |
| 5833cac7c11e | tag+noise=0.4 | nhdp | depth-8 | 8 | 9 |
