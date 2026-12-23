# tag_design

Sweep `configs/tag_design.toml`: 440 runs expected, 318 completed, 0 failed, 122 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: c7a4e0a78fc653ae705f0b8ec15ecd647fa6e1ae

## test (accuracy in %)

**test**

| tag | tag | tag+noise=0.4 |
|---|---|---|
| atoms-16 | 76.20 ± 1.95 (n=7) | 66.79 ± 1.41 (n=6) |
| atoms-128 | 76.36 ± 1.33 (n=7) | 63.80 ± 1.14 (n=9) |
| depth-8 | 79.14 ± 1.44 (n=8) | 67.54 ± 1.86 (n=7) |
| depth-8-gate-off | 73.99 ± 4.95 (n=6) | 50.83 ± 10.14 (n=6) |
| full | 76.68 ± 1.13 (n=9) | 64.54 ± 1.35 (n=7) |
| gate-0.9 | 80.24 ± 1.37 (n=9) | 67.31 ± 1.16 (n=8) |
| gate-louvain | 72.71 ± 1.58 (n=8) | 56.57 ± 2.72 (n=7) |
| gate-off | 74.88 ± 2.78 (n=7) | 58.60 ± 2.92 (n=6) |
| gate-random | 48.78 ± 1.06 (n=7) | 46.09 ± 2.14 (n=6) |
| gate-top1 | 72.33 ± 1.55 (n=7) | 63.04 ± 1.72 (n=9) |
| gate-top8 | 75.79 ± 1.02 (n=6) | 64.51 ± 2.24 (n=7) |
| gcn-operator | 64.13 ± 3.63 (n=7) | 47.52 ± 4.04 (n=9) |
| layer-norm | 76.26 ± 0.88 (n=6) | 65.85 ± 0.90 (n=7) |
| no-community-level | 74.49 ± 1.09 (n=9) | 64.00 ± 1.34 (n=8) |
| no-global-level | 76.41 ± 1.17 (n=7) | 65.38 ± 1.02 (n=7) |
| no-residual | 76.91 ± 1.41 (n=8) | 65.02 ± 1.09 (n=8) |
| node-level-only | 75.31 ± 1.39 (n=8) | 64.80 ± 0.61 (n=7) |
| node-level-only-gate-off | 73.75 ± 2.15 (n=7) | 57.70 ± 2.02 (n=6) |
| one-head | 76.35 ± 1.12 (n=6) | 65.09 ± 0.94 (n=7) |
| start-dp | 75.49 ± 1.41 (n=8) | 66.07 ± 2.14 (n=7) |
| text-smoothed | 74.67 ± 3.00 (n=6) | 62.41 ± 2.53 (n=7) |
| two-levels | 73.82 ± 0.84 (n=7) | 65.28 ± 1.09 (n=7) |

**Paired comparison with full** -- test

Row minus full, in points, over the seeds both completed: mean difference [95% t-interval], Cohen's d_z, seeds above / equal / below. Then the p-values: paired t-test, Holm-adjusted over the 42 comparisons of this table, and the raw two-sided Wilcoxon signed-rank test. With 8 pairs the smallest possible Wilcoxon p-value is 0.0078.

| tag | tag | tag+noise=0.4 |
|---|---|---|
| atoms-16 | -0.46 [-1.46, +0.54], d -0.48, 2/0/4 ‡ | +2.24 [+0.53, +3.94], d +2.09, 4/0/0 ‡ |
| atoms-128 | -0.58 [-1.82, +0.66], d -0.49, 2/0/4 ‡ | -0.40 [-1.36, +0.57], d -0.43, 2/0/4 ‡ |
| depth-8 | +2.66 [+1.05, +4.28], d +1.38, 7/0/1 ‡ | +2.94 [+0.25, +5.62], d +1.36, 5/0/0 ‡ |
| depth-8-gate-off | -2.61 [-8.51, +3.29], d -0.46, 3/0/3 ‡ | -15.83 [-33.65, +1.99], d -1.41, 0/0/4 ‡ |
| gate-0.9 | +3.99 [+3.16, +4.83], d +4.00, 8/0/0 ‡ | +2.97 [+1.51, +4.43], d +2.13, 6/0/0 ‡ |
| gate-louvain | -3.53 [-4.90, -2.16], d -2.38, 0/0/7 ‡ | -7.58 [-11.60, -3.56], d -2.34, 0/0/5 ‡ |
| gate-off | -1.52 [-3.74, +0.70], d -0.63, 2/0/5 ‡ | -5.81 [-8.24, -3.38], d -2.51, 0/0/6 ‡ |
| gate-random | -27.23 [-29.73, -24.73], d -11.42, 0/0/6 ‡ | -18.24 [-21.64, -14.83], d -6.65, 0/0/5 ‡ |
| gate-top1 | -3.99 [-5.08, -2.90], d -3.84, 0/0/6 ‡ | -0.71 [-2.21, +0.79], d -0.50, 1/0/5 ‡ |
| gate-top8 | -0.44 [-2.02, +1.15], d -0.34, 2/0/3 ‡ | +0.77 [-0.45, +1.98], d +0.78, 4/0/1 ‡ |
| gcn-operator | -13.18 [-17.80, -8.57], d -3.00, 0/0/6 ‡ | -17.34 [-21.39, -13.30], d -4.50, 0/0/6 ‡ |
| layer-norm | -0.85 [-1.87, +0.17], d -1.04, 1/0/4 ‡ | +1.82 [+0.48, +3.16], d +2.16, 4/0/0 ‡ |
| no-community-level | -2.26 [-2.66, -1.86], d -4.68, 0/0/8 ‡ | -0.51 [-1.29, +0.27], d -0.81, 1/0/4 ‡ |
| no-global-level | -0.83 [-1.75, +0.09], d -0.94, 0/0/6 ‡ | +1.01 [-0.50, +2.53], d +1.06, 3/0/1 ‡ |
| no-residual | -0.08 [-1.36, +1.20], d -0.06, 4/0/3 ‡ | +1.05 [-0.19, +2.28], d +1.05, 4/0/1 ‡ |
| node-level-only | -0.94 [-1.60, -0.29], d -1.33, 0/0/7 ‡ | -0.36 [-1.34, +0.63], d -0.58, 1/0/3 ‡ |
| node-level-only-gate-off | -2.64 [-5.23, -0.05], d -1.07, 0/0/6 ‡ | -7.29 [-13.26, -1.32], d -3.03, 0/0/3 ‡ |
| one-head | -0.56 [-2.00, +0.88], d -0.48, 2/0/3 ‡ | +0.09 [-2.41, +2.58], d +0.06, 2/0/2 ‡ |
| start-dp | -0.80 [-1.64, +0.05], d -0.87, 1/0/6 ‡ | +1.19 [-0.66, +3.04], d +0.80, 3/0/2 ‡ |
| text-smoothed | -1.85 [-4.60, +0.90], d -0.84, 1/0/4 ‡ | -2.24 [-6.72, +2.24], d -0.80, 1/0/3 ‡ |
| two-levels | -2.57 [-4.16, -0.97], d -1.69, 0/0/6 ‡ | +1.14 [-0.92, +3.20], d +0.69, 4/0/1 ‡ |

| tag | tag | tag+noise=0.4 |
|---|---|---|
| atoms-16 | 1 / 0.312 ‡ | 0.674 / 0.125 ‡ |
| atoms-128 | 1 / 0.312 ‡ | 1 / 0.562 ‡ |
| depth-8 | 0.19 / 0.0156 ‡ | 0.967 / 0.0625 ‡ |
| depth-8-gate-off | 1 / 0.562 ‡ | 1 / 0.125 ‡ |
| gate-0.9 | 0.000378 / 0.00781 ‡ | 0.112 / 0.0312 ‡ |
| gate-louvain | 0.0265 / 0.0156 ‡ | 0.197 / 0.0625 ‡ |
| gate-off | 1 / 0.156 ‡ | 0.0567 / 0.0312 ‡ |
| gate-random | 4.59e-05 / 0.0312 ‡ | 0.00451 / 0.0625 ‡ |
| gate-top1 | 0.00843 / 0.0312 ‡ | 1 / 0.219 ‡ |
| gate-top8 | 1 / 0.625 ‡ | 1 / 0.188 ‡ |
| gcn-operator | 0.0265 / 0.0312 ‡ | 0.00416 / 0.0312 ‡ |
| layer-norm | 1 / 0.125 ‡ | 0.643 / 0.125 ‡ |
| no-community-level | 0.000135 / 0.00781 ‡ | 1 / 0.188 ‡ |
| no-global-level | 1 / 0.0312 ‡ | 1 / 0.25 ‡ |
| no-residual | 1 / 0.938 ‡ | 1 / 0.125 ‡ |
| node-level-only | 0.361 / 0.0156 ‡ | 1 / 0.375 ‡ |
| node-level-only-gate-off | 1 / 0.0312 ‡ | 0.893 / 0.25 ‡ |
| one-head | 1 / 0.312 ‡ | 1 / 1 ‡ |
| start-dp | 1 / 0.109 ‡ | 1 / 0.312 ‡ |
| text-smoothed | 1 / 0.188 ‡ | 1 / 0.25 ‡ |
| two-levels | 0.272 / 0.0312 ‡ | 1 / 0.125 ‡ |

‡ Seeds left out of the pair because one of the two runs failed or is missing. *Shift*: the mean over the paired seeds minus the mean over all completed seeds, for the row and for full; a large shift means the comparison rests on unrepresentative seeds.

| group | row | column | pairs | seeds only the row has | seeds only the reference has | failed (row; reference) | shift of the row | shift of the reference |
|---|---|---|---|---|---|---|---|---|
| - | atoms-16 | tag | 6 | 1 | 3 | -; - | -0.06 | -0.07 |
| - | atoms-16 | tag+noise=0.4 | 4 | 2 | 3 | -; - | +0.26 | +0.27 |
| - | atoms-128 | tag | 6 | 1 | 3 | -; - | +0.21 | +0.48 |
| - | atoms-128 | tag+noise=0.4 | 6 | 3 | 1 | -; - | +0.44 | +0.10 |
| - | depth-8 | tag | 8 | 0 | 1 | -; - | +0.00 | -0.20 |
| - | depth-8 | tag+noise=0.4 | 5 | 2 | 2 | -; - | +0.37 | +0.44 |
| - | depth-8-gate-off | tag | 6 | 0 | 3 | -; - | +0.00 | -0.08 |
| - | depth-8-gate-off | tag+noise=0.4 | 4 | 2 | 3 | -; - | -2.21 | -0.08 |
| - | gate-0.9 | tag | 8 | 1 | 1 | -; - | +0.24 | -0.19 |
| - | gate-0.9 | tag+noise=0.4 | 6 | 2 | 1 | -; - | +0.19 | -0.00 |
| - | gate-louvain | tag | 7 | 1 | 2 | -; - | +0.21 | -0.22 |
| - | gate-louvain | tag+noise=0.4 | 5 | 2 | 2 | -; - | +0.35 | -0.04 |
| - | gate-off | tag | 7 | 0 | 2 | -; - | +0.00 | -0.27 |
| - | gate-off | tag+noise=0.4 | 6 | 0 | 1 | -; - | +0.00 | -0.13 |
| - | gate-random | tag | 6 | 1 | 3 | -; - | +0.16 | -0.51 |
| - | gate-random | tag+noise=0.4 | 5 | 1 | 2 | -; - | +0.17 | -0.04 |
| - | gate-top1 | tag | 6 | 1 | 3 | -; - | +0.24 | -0.12 |
| - | gate-top1 | tag+noise=0.4 | 6 | 3 | 1 | -; - | +0.66 | -0.13 |
| - | gate-top8 | tag | 5 | 1 | 4 | -; - | +0.08 | -0.38 |
| - | gate-top8 | tag+noise=0.4 | 5 | 2 | 2 | -; - | +0.75 | -0.04 |
| - | gcn-operator | tag | 6 | 1 | 3 | -; - | -0.03 | +0.61 |
| - | gcn-operator | tag+noise=0.4 | 6 | 3 | 1 | -; - | -0.25 | +0.08 |
| - | layer-norm | tag | 5 | 1 | 4 | -; - | +0.03 | +0.47 |
| - | layer-norm | tag+noise=0.4 | 4 | 3 | 3 | -; - | +0.43 | -0.08 |
| - | no-community-level | tag | 8 | 1 | 1 | -; - | +0.07 | +0.15 |
| - | no-community-level | tag+noise=0.4 | 5 | 3 | 2 | -; - | -0.00 | -0.03 |
| - | no-global-level | tag | 6 | 1 | 3 | -; - | +0.03 | +0.59 |
| - | no-global-level | tag+noise=0.4 | 4 | 3 | 3 | -; - | +0.26 | +0.09 |
| - | no-residual | tag | 7 | 1 | 2 | -; - | +0.06 | +0.38 |
| - | no-residual | tag+noise=0.4 | 5 | 3 | 2 | -; - | +0.03 | -0.53 |
| - | node-level-only | tag | 7 | 1 | 2 | -; - | +0.13 | -0.29 |
| - | node-level-only | tag+noise=0.4 | 4 | 3 | 3 | -; - | +0.08 | +0.71 |
| - | node-level-only-gate-off | tag | 6 | 1 | 3 | -; - | +0.43 | +0.13 |
| - | node-level-only-gate-off | tag+noise=0.4 | 3 | 3 | 4 | -; - | +0.44 | +0.89 |
| - | one-head | tag | 5 | 1 | 4 | -; - | +0.19 | +0.42 |
| - | one-head | tag+noise=0.4 | 4 | 3 | 3 | -; - | +0.21 | +0.67 |
| - | start-dp | tag | 7 | 1 | 2 | -; - | +0.16 | -0.23 |
| - | start-dp | tag+noise=0.4 | 5 | 2 | 2 | -; - | -0.13 | +0.22 |
| - | text-smoothed | tag | 5 | 1 | 4 | -; - | +0.63 | +0.48 |
| - | text-smoothed | tag+noise=0.4 | 4 | 3 | 3 | -; - | +0.16 | +0.27 |
| - | two-levels | tag | 6 | 1 | 3 | -; - | +0.05 | -0.25 |
| - | two-levels | tag+noise=0.4 | 5 | 2 | 2 | -; - | +0.51 | +0.12 |

## test_macro_f1 (macro-F1 in %)

**test_macro_f1**

| tag | tag | tag+noise=0.4 |
|---|---|---|
| atoms-16 | 75.19 ± 2.05 (n=7) | 65.64 ± 1.68 (n=6) |
| atoms-128 | 75.50 ± 1.36 (n=7) | 62.39 ± 1.05 (n=9) |
| depth-8 | 78.17 ± 1.62 (n=8) | 66.44 ± 1.88 (n=7) |
| depth-8-gate-off | 72.96 ± 5.02 (n=6) | 47.10 ± 14.84 (n=6) |
| full | 75.67 ± 1.24 (n=9) | 63.25 ± 1.51 (n=7) |
| gate-0.9 | 79.36 ± 1.56 (n=9) | 66.07 ± 1.27 (n=8) |
| gate-louvain | 71.62 ± 1.95 (n=8) | 55.17 ± 3.22 (n=7) |
| gate-off | 74.16 ± 2.94 (n=7) | 57.19 ± 2.32 (n=6) |
| gate-random | 47.98 ± 0.95 (n=7) | 45.06 ± 1.94 (n=6) |
| gate-top1 | 71.26 ± 1.53 (n=7) | 61.94 ± 1.73 (n=9) |
| gate-top8 | 74.99 ± 1.37 (n=6) | 63.38 ± 2.39 (n=7) |
| gcn-operator | 64.22 ± 3.59 (n=7) | 46.29 ± 4.50 (n=9) |
| layer-norm | 74.92 ± 0.75 (n=6) | 64.40 ± 0.73 (n=7) |
| no-community-level | 73.35 ± 1.19 (n=9) | 62.64 ± 1.54 (n=8) |
| no-global-level | 75.30 ± 1.00 (n=7) | 64.04 ± 1.29 (n=7) |
| no-residual | 76.14 ± 1.36 (n=8) | 63.72 ± 1.00 (n=8) |
| node-level-only | 74.33 ± 1.48 (n=8) | 63.62 ± 0.62 (n=7) |
| node-level-only-gate-off | 72.72 ± 2.29 (n=7) | 56.49 ± 1.99 (n=6) |
| one-head | 75.44 ± 0.95 (n=6) | 63.85 ± 0.98 (n=7) |
| start-dp | 74.58 ± 1.69 (n=8) | 65.02 ± 2.17 (n=7) |
| text-smoothed | 73.65 ± 3.42 (n=6) | 61.20 ± 2.82 (n=7) |
| two-levels | 72.85 ± 0.93 (n=7) | 64.42 ± 1.07 (n=7) |

## planted.gate_auc (chance that an edge inside a class has a larger gate than an edge between classes)

**planted.gate_auc**

| tag | tag | tag+noise=0.4 |
|---|---|---|
| atoms-16 | 0.86 ± 0.01 (n=7) | 0.81 ± 0.01 (n=6) |
| atoms-128 | 0.84 ± 0.01 (n=7) | 0.75 ± 0.01 (n=9) |
| depth-8 | 0.85 ± 0.01 (n=8) | 0.77 ± 0.01 (n=7) |
| depth-8-gate-off | 0.85 ± 0.01 (n=6) | 0.77 ± 0.01 (n=6) |
| full | 0.85 ± 0.01 (n=9) | 0.77 ± 0.01 (n=7) |
| gate-0.9 | 0.85 ± 0.01 (n=9) | 0.76 ± 0.01 (n=8) |
| gate-louvain | 0.59 ± 0.01 (n=8) | 0.66 ± 0.01 (n=7) |
| gate-off | 0.85 ± 0.01 (n=7) | 0.77 ± 0.01 (n=6) |
| gate-random | 0.50 ± 0.00 (n=7) | 0.50 ± 0.00 (n=6) |
| gate-top1 | 0.70 ± 0.01 (n=7) | 0.66 ± 0.01 (n=9) |
| gate-top8 | 0.85 ± 0.01 (n=6) | 0.77 ± 0.01 (n=7) |
| gcn-operator | 0.85 ± 0.01 (n=7) | 0.77 ± 0.01 (n=9) |
| layer-norm | 0.85 ± 0.01 (n=6) | 0.77 ± 0.01 (n=7) |
| no-community-level | 0.85 ± 0.01 (n=9) | 0.77 ± 0.01 (n=8) |
| no-global-level | 0.85 ± 0.01 (n=7) | 0.76 ± 0.01 (n=7) |
| no-residual | 0.85 ± 0.01 (n=8) | 0.77 ± 0.01 (n=8) |
| node-level-only | 0.84 ± 0.01 (n=8) | 0.77 ± 0.01 (n=7) |
| node-level-only-gate-off | 0.85 ± 0.01 (n=7) | 0.77 ± 0.01 (n=6) |
| one-head | 0.85 ± 0.01 (n=6) | 0.77 ± 0.01 (n=7) |
| start-dp | 0.84 ± 0.01 (n=8) | 0.80 ± 0.01 (n=7) |
| text-smoothed | 0.76 ± 0.01 (n=6) | 0.76 ± 0.01 (n=7) |
| two-levels | 0.84 ± 0.01 (n=7) | 0.78 ± 0.00 (n=7) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 81eab9b6d4e3 | tag | nhdp | no-residual | 2 | 0 |
| 2e79b452e836 | tag | nhdp | layer-norm | 2 | 0 |
| e74754979a3e | tag | nhdp | depth-8-gate-off | 8 | 0 |
| 3a1736630055 | tag | nhdp | gate-off | 2 | 1 |
| fd6776493891 | tag | nhdp | gate-louvain | 2 | 1 |
| a787812dc49d | tag | nhdp | gate-random | 2 | 1 |
| 186c22afb630 | tag | nhdp | gate-top1 | 2 | 1 |
| 2cbf889e7f85 | tag | nhdp | gate-top8 | 2 | 1 |
| 84f66ed5fc76 | tag | nhdp | gate-louvain | 2 | 2 |
| c394c4e7fd4d | tag | nhdp | gate-random | 2 | 2 |
| b350f147f2f8 | tag | nhdp | gate-top8 | 2 | 2 |
| a09ec3683d76 | tag | nhdp | two-levels | 2 | 2 |
| cf3550dc28dd | tag | nhdp | start-dp | 2 | 2 |
| ecb5d9ab159f | tag | nhdp | atoms-16 | 2 | 2 |
| d0ffab1bdf2f | tag | nhdp | atoms-128 | 2 | 2 |
| be2ecc30dda8 | tag | nhdp | text-smoothed | 2 | 2 |
| 0795785388ee | tag | nhdp | start-dp | 2 | 3 |
| 022fc7954e69 | tag | nhdp | atoms-16 | 2 | 3 |
| b66390594178 | tag | nhdp | text-smoothed | 2 | 3 |
| 8f8a26fe529e | tag | nhdp | no-global-level | 2 | 3 |
| 4985926d4ce2 | tag | nhdp | node-level-only | 2 | 3 |
| 82d8891ae4d6 | tag | nhdp | node-level-only-gate-off | 2 | 3 |
| 29b9386e2f6c | tag | nhdp | gcn-operator | 2 | 3 |
| a67922d97d7d | tag | nhdp | one-head | 2 | 3 |
| 751fad9cc98e | tag | nhdp | node-level-only | 2 | 4 |
| fcf967f30aa5 | tag | nhdp | node-level-only-gate-off | 2 | 4 |
| 81ba0646f29a | tag | nhdp | one-head | 2 | 4 |
| ceceec6d0aeb | tag | nhdp | layer-norm | 2 | 4 |
| fed3119b9590 | tag | nhdp | depth-8 | 8 | 4 |
| 404282efb7ba | tag | nhdp | depth-8-gate-off | 8 | 4 |
| 5062b4772e8e | tag | nhdp | full | 2 | 5 |
| 524e559db89f | tag | nhdp | gate-off | 2 | 5 |
| 16a593988549 | tag | nhdp | depth-8 | 8 | 5 |
| ee90e3fcd73e | tag | nhdp | depth-8-gate-off | 8 | 5 |
| 08f9a3b7d324 | tag | nhdp | gate-off | 2 | 6 |
| 12c563639006 | tag | nhdp | gate-random | 2 | 6 |
| 5f1c19fd1202 | tag | nhdp | gate-top1 | 2 | 6 |
| 93ad6c4bc124 | tag | nhdp | gate-top8 | 2 | 6 |
| 82f9776ae4e4 | tag | nhdp | gate-0.9 | 2 | 6 |
| 8e57cdb45f28 | tag | nhdp | two-levels | 2 | 6 |
| 11ba8a866e69 | tag | nhdp | gate-top1 | 2 | 7 |
| 8e626f2b275e | tag | nhdp | gate-top8 | 2 | 7 |
| 19ffa2bc4394 | tag | nhdp | two-levels | 2 | 7 |
| 4375c274bf38 | tag | nhdp | atoms-16 | 2 | 7 |
| 04dfc48cc646 | tag | nhdp | atoms-128 | 2 | 7 |
| ee6138a1e14a | tag | nhdp | text-smoothed | 2 | 7 |
| b85aaffb8f0b | tag | nhdp | no-community-level | 2 | 7 |
| 67ad7288d91a | tag | nhdp | no-global-level | 2 | 7 |
| 94b462a48767 | tag | nhdp | atoms-128 | 2 | 8 |
| 9285eddbdcac | tag | nhdp | text-smoothed | 2 | 8 |
| 7944d03e0fff | tag | nhdp | no-global-level | 2 | 8 |
| 53eec4c98743 | tag | nhdp | node-level-only-gate-off | 2 | 8 |
| 6b8ac818b5ee | tag | nhdp | gcn-operator | 2 | 8 |
| 0876c9d74d36 | tag | nhdp | one-head | 2 | 8 |
| 6e1de61c3748 | tag | nhdp | no-residual | 2 | 8 |
| 1bb6d00a620e | tag | nhdp | layer-norm | 2 | 8 |
| f37e24d1ae0b | tag | nhdp | gcn-operator | 2 | 9 |
| c885f33e41d3 | tag | nhdp | one-head | 2 | 9 |
| 9284741a5e69 | tag | nhdp | layer-norm | 2 | 9 |
| b218c8b45a51 | tag | nhdp | depth-8-gate-off | 8 | 9 |
| f0681411ec1d | tag+noise=0.4 | nhdp | full | 2 | 0 |
| 68417ee2116b | tag+noise=0.4 | nhdp | gate-off | 2 | 0 |
| d8c6184e4ff6 | tag+noise=0.4 | nhdp | gate-louvain | 2 | 0 |
| 9012134b4b21 | tag+noise=0.4 | nhdp | gate-random | 2 | 0 |
| 3ca9fded4ba9 | tag+noise=0.4 | nhdp | full | 2 | 1 |
| 7d05fe157e98 | tag+noise=0.4 | nhdp | gate-off | 2 | 1 |
| 8d2d52047132 | tag+noise=0.4 | nhdp | gate-random | 2 | 1 |
| f1fc69c636b8 | tag+noise=0.4 | nhdp | gate-top8 | 2 | 1 |
| d9ff937728de | tag+noise=0.4 | nhdp | gate-0.9 | 2 | 1 |
| 9ed0f2d81bc0 | tag+noise=0.4 | nhdp | two-levels | 2 | 1 |
| 62a47ff12f82 | tag+noise=0.4 | nhdp | start-dp | 2 | 1 |
| 081206e637d7 | tag+noise=0.4 | nhdp | atoms-16 | 2 | 1 |
| c20e3432adb3 | tag+noise=0.4 | nhdp | gate-0.9 | 2 | 2 |
| 26b0a6912a19 | tag+noise=0.4 | nhdp | two-levels | 2 | 2 |
| d7230969faf3 | tag+noise=0.4 | nhdp | atoms-16 | 2 | 2 |
| 2316e34ad245 | tag+noise=0.4 | nhdp | text-smoothed | 2 | 2 |
| 7a24d6e74e44 | tag+noise=0.4 | nhdp | no-community-level | 2 | 2 |
| 53883fe482df | tag+noise=0.4 | nhdp | no-global-level | 2 | 2 |
| 685ec2ea7b2f | tag+noise=0.4 | nhdp | node-level-only | 2 | 2 |
| 37359a958aa1 | tag+noise=0.4 | nhdp | node-level-only-gate-off | 2 | 2 |
| a2287b6b5d51 | tag+noise=0.4 | nhdp | no-community-level | 2 | 3 |
| 428120cba6a1 | tag+noise=0.4 | nhdp | no-global-level | 2 | 3 |
| 1a2d869e5202 | tag+noise=0.4 | nhdp | node-level-only-gate-off | 2 | 3 |
| 8ae4587ba50a | tag+noise=0.4 | nhdp | one-head | 2 | 3 |
| 9a33ced20085 | tag+noise=0.4 | nhdp | no-residual | 2 | 3 |
| 0af118e0b5ae | tag+noise=0.4 | nhdp | layer-norm | 2 | 3 |
| 462c9a658e19 | tag+noise=0.4 | nhdp | depth-8 | 8 | 3 |
| 5cbf6dfbf28c | tag+noise=0.4 | nhdp | depth-8-gate-off | 8 | 3 |
| c652abcd4b8b | tag+noise=0.4 | nhdp | no-residual | 2 | 4 |
| 7f9eae638445 | tag+noise=0.4 | nhdp | layer-norm | 2 | 4 |
| 0cd58462e104 | tag+noise=0.4 | nhdp | depth-8-gate-off | 8 | 4 |
| 6c26dcf51f61 | tag+noise=0.4 | nhdp | gate-off | 2 | 5 |
| 6dc25b400fca | tag+noise=0.4 | nhdp | gate-louvain | 2 | 5 |
| 80d71f3b0566 | tag+noise=0.4 | nhdp | gate-random | 2 | 5 |
| fb8a09f2d64c | tag+noise=0.4 | nhdp | gate-top1 | 2 | 5 |
| f5871378c4b0 | tag+noise=0.4 | nhdp | gate-top8 | 2 | 5 |
| bb8f4cd9cc45 | tag+noise=0.4 | nhdp | gate-louvain | 2 | 6 |
| a734a7433939 | tag+noise=0.4 | nhdp | gate-random | 2 | 6 |
| 928124e959fd | tag+noise=0.4 | nhdp | gate-top8 | 2 | 6 |
| ac05592e146b | tag+noise=0.4 | nhdp | two-levels | 2 | 6 |
| 0bb91864d4bc | tag+noise=0.4 | nhdp | start-dp | 2 | 6 |
| b8a664b09777 | tag+noise=0.4 | nhdp | atoms-16 | 2 | 6 |
| 28900e9b2400 | tag+noise=0.4 | nhdp | atoms-128 | 2 | 6 |
| 5e17083777f5 | tag+noise=0.4 | nhdp | text-smoothed | 2 | 6 |
| d43776134499 | tag+noise=0.4 | nhdp | start-dp | 2 | 7 |
| e0aa23f01380 | tag+noise=0.4 | nhdp | atoms-16 | 2 | 7 |
| 18932c4b4c11 | tag+noise=0.4 | nhdp | text-smoothed | 2 | 7 |
| 1647cae8b125 | tag+noise=0.4 | nhdp | no-global-level | 2 | 7 |
| 2a9f65c32716 | tag+noise=0.4 | nhdp | node-level-only | 2 | 7 |
| 80965d538eed | tag+noise=0.4 | nhdp | node-level-only-gate-off | 2 | 7 |
| e082eae54cef | tag+noise=0.4 | nhdp | gcn-operator | 2 | 7 |
| 7cbad811ae0b | tag+noise=0.4 | nhdp | one-head | 2 | 7 |
| 363178a93cca | tag+noise=0.4 | nhdp | node-level-only | 2 | 8 |
| 0682ce73b256 | tag+noise=0.4 | nhdp | node-level-only-gate-off | 2 | 8 |
| b7bc17322c10 | tag+noise=0.4 | nhdp | one-head | 2 | 8 |
| 5fb962caefdb | tag+noise=0.4 | nhdp | layer-norm | 2 | 8 |
| 24f1f610cc5f | tag+noise=0.4 | nhdp | depth-8 | 8 | 8 |
| 5ea7f873a1c0 | tag+noise=0.4 | nhdp | depth-8-gate-off | 8 | 8 |
| ff1d7fac39cf | tag+noise=0.4 | nhdp | full | 2 | 9 |
| 078c7520d1f0 | tag+noise=0.4 | nhdp | gate-off | 2 | 9 |
| 5833cac7c11e | tag+noise=0.4 | nhdp | depth-8 | 8 | 9 |
| 433d35640ad6 | tag+noise=0.4 | nhdp | depth-8-gate-off | 8 | 9 |
