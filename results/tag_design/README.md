# tag_design

Sweep `configs/tag_design.toml`: 440 runs expected, 303 completed, 0 failed, 137 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: c7a4e0a78fc653ae705f0b8ec15ecd647fa6e1ae

## test (accuracy in %)

**test**

| tag | tag | tag+noise=0.4 |
|---|---|---|
| atoms-16 | 76.20 ± 1.95 (n=7) | 66.79 ± 1.41 (n=6) |
| atoms-128 | 76.36 ± 1.33 (n=7) | 63.63 ± 1.25 (n=8) |
| depth-8 | 79.16 ± 1.72 (n=7) | 67.54 ± 1.86 (n=7) |
| depth-8-gate-off | 73.99 ± 4.95 (n=6) | 50.83 ± 10.14 (n=6) |
| full | 76.63 ± 1.31 (n=8) | 64.41 ± 1.64 (n=6) |
| gate-0.9 | 80.00 ± 1.45 (n=8) | 67.51 ± 1.26 (n=7) |
| gate-louvain | 72.50 ± 1.78 (n=7) | 56.57 ± 2.72 (n=7) |
| gate-off | 74.88 ± 2.78 (n=7) | 58.60 ± 2.92 (n=6) |
| gate-random | 48.78 ± 1.06 (n=7) | 46.09 ± 2.14 (n=6) |
| gate-top1 | 72.33 ± 1.55 (n=7) | 63.10 ± 2.00 (n=8) |
| gate-top8 | 75.79 ± 1.02 (n=6) | 64.51 ± 2.24 (n=7) |
| gcn-operator | 64.13 ± 3.63 (n=7) | 46.66 ± 4.09 (n=8) |
| layer-norm | 76.26 ± 0.88 (n=6) | 65.85 ± 0.90 (n=7) |
| no-community-level | 74.44 ± 1.26 (n=8) | 63.97 ± 1.60 (n=7) |
| no-global-level | 76.41 ± 1.17 (n=7) | 65.38 ± 1.02 (n=7) |
| no-residual | 76.59 ± 1.43 (n=7) | 65.21 ± 1.19 (n=7) |
| node-level-only | 75.76 ± 1.09 (n=7) | 64.80 ± 0.61 (n=7) |
| node-level-only-gate-off | 73.75 ± 2.15 (n=7) | 57.70 ± 2.02 (n=6) |
| one-head | 76.35 ± 1.12 (n=6) | 65.09 ± 0.94 (n=7) |
| start-dp | 75.51 ± 1.69 (n=7) | 66.07 ± 2.14 (n=7) |
| text-smoothed | 74.67 ± 3.00 (n=6) | 62.41 ± 2.53 (n=7) |
| two-levels | 73.82 ± 0.84 (n=7) | 65.28 ± 1.09 (n=7) |

**Paired comparison with full** -- test

Row minus full, in points, over the seeds both completed: mean difference [95% t-interval], Cohen's d_z, seeds above / equal / below. Then the p-values: paired t-test, Holm-adjusted over the 42 comparisons of this table, and the raw two-sided Wilcoxon signed-rank test. With 7 pairs the smallest possible Wilcoxon p-value is 0.016.

| tag | tag | tag+noise=0.4 |
|---|---|---|
| atoms-16 | -0.43 [-1.75, +0.89], d -0.40, 2/0/3 ‡ | +2.58 [+0.05, +5.11], d +2.53, 3/0/0 ‡ |
| atoms-128 | -0.22 [-1.28, +0.85], d -0.25, 2/0/3 ‡ | -0.49 [-2.05, +1.08], d -0.50, 1/0/3 ‡ |
| depth-8 | +2.58 [+0.24, +4.93], d +1.16, 5/0/1 ‡ | +3.20 [-0.62, +7.03], d +1.33, 4/0/0 ‡ |
| depth-8-gate-off | -1.53 [-8.42, +5.36], d -0.28, 3/0/2 ‡ | -14.81 [-48.31, +18.69], d -1.10, 0/0/3 ‡ |
| gate-0.9 | +3.97 [+2.75, +5.20], d +3.40, 6/0/0 ‡ | +3.73 [+2.35, +5.10], d +4.32, 4/0/0 ‡ |
| gate-louvain | -3.46 [-5.15, -1.77], d -2.15, 0/0/6 ‡ | -7.58 [-11.60, -3.56], d -2.34, 0/0/5 ‡ |
| gate-off | -1.52 [-3.74, +0.70], d -0.63, 2/0/5 ‡ | -5.81 [-8.24, -3.38], d -2.51, 0/0/6 |
| gate-random | -27.23 [-29.73, -24.73], d -11.42, 0/0/6 ‡ | -18.24 [-21.64, -14.83], d -6.65, 0/0/5 ‡ |
| gate-top1 | -3.99 [-5.08, -2.90], d -3.84, 0/0/6 ‡ | -0.71 [-2.21, +0.79], d -0.50, 1/0/5 ‡ |
| gate-top8 | -0.44 [-2.02, +1.15], d -0.34, 2/0/3 ‡ | +0.77 [-0.45, +1.98], d +0.78, 4/0/1 ‡ |
| gcn-operator | -13.54 [-19.53, -7.56], d -2.81, 0/0/5 ‡ | -19.05 [-22.21, -15.90], d -9.61, 0/0/4 ‡ |
| layer-norm | -0.59 [-1.67, +0.48], d -0.88, 1/0/3 ‡ | +2.12 [+0.30, +3.93], d +2.89, 3/0/0 ‡ |
| no-community-level | -2.19 [-2.75, -1.63], d -4.09, 0/0/6 ‡ | -0.49 [-1.71, +0.72], d -1.01, 0/0/3 ‡ |
| no-global-level | -0.92 [-2.10, +0.25], d -0.98, 0/0/5 ‡ | +0.97 [-1.92, +3.85], d +0.83, 2/0/1 ‡ |
| no-residual | +0.06 [-1.68, +1.79], d +0.04, 3/0/2 ‡ | +1.17 [-1.89, +4.22], d +0.95, 2/0/1 ‡ |
| node-level-only | -0.60 [-1.19, -0.01], d -1.26, 0/0/5 ‡ | -0.42 [-2.26, +1.43], d -0.56, 1/0/2 ‡ |
| node-level-only-gate-off | -2.00 [-4.65, +0.65], d -0.94, 0/0/5 ‡ | -6.05 [-19.73, +7.63], d -3.97, 0/0/2 ‡ |
| one-head | -0.43 [-2.50, +1.64], d -0.33, 2/0/2 ‡ | +0.55 [-3.30, +4.40], d +0.35, 2/0/1 ‡ |
| start-dp | -0.95 [-2.26, +0.36], d -0.90, 1/0/4 ‡ | +1.60 [-0.55, +3.75], d +1.18, 3/0/1 ‡ |
| text-smoothed | -1.29 [-4.66, +2.07], d -0.61, 1/0/3 ‡ | -0.92 [-3.78, +1.94], d -0.80, 1/0/2 ‡ |
| two-levels | -2.61 [-4.72, -0.50], d -1.53, 0/0/5 ‡ | +1.36 [-1.55, +4.28], d +0.74, 3/0/1 ‡ |

| tag | tag | tag+noise=0.4 |
|---|---|---|
| atoms-16 | 1 / 0.625 ‡ | 1 / 0.25 ‡ |
| atoms-128 | 1 / 0.625 ‡ | 1 / 0.625 ‡ |
| depth-8 | 1 / 0.0625 ‡ | 1 / 0.125 ‡ |
| depth-8-gate-off | 1 / 1 ‡ | 1 / 0.25 ‡ |
| gate-0.9 | 0.0151 / 0.0312 ‡ | 0.114 / 0.125 ‡ |
| gate-louvain | 0.114 / 0.0312 ‡ | 0.203 / 0.0625 ‡ |
| gate-off | 1 / 0.156 ‡ | 0.06 / 0.0312 |
| gate-random | 4.59e-05 / 0.0312 ‡ | 0.00487 / 0.0625 ‡ |
| gate-top1 | 0.00888 / 0.0312 ‡ | 1 / 0.219 ‡ |
| gate-top8 | 1 / 0.625 ‡ | 1 / 0.188 ‡ |
| gcn-operator | 0.114 / 0.0625 ‡ | 0.0117 / 0.125 ‡ |
| layer-norm | 1 / 0.25 ‡ | 1 / 0.25 ‡ |
| no-community-level | 0.00676 / 0.0312 ‡ | 1 / 0.25 ‡ |
| no-global-level | 1 / 0.0625 ‡ | 1 / 0.5 ‡ |
| no-residual | 1 / 1 ‡ | 1 / 0.5 ‡ |
| node-level-only | 1 / 0.0625 ‡ | 1 / 0.5 ‡ |
| node-level-only-gate-off | 1 / 0.0625 ‡ | 1 / 0.5 ‡ |
| one-head | 1 / 0.625 ‡ | 1 / 0.75 ‡ |
| start-dp | 1 / 0.188 ‡ | 1 / 0.25 ‡ |
| text-smoothed | 1 / 0.375 ‡ | 1 / 0.5 ‡ |
| two-levels | 0.823 / 0.0625 ‡ | 1 / 0.25 ‡ |

‡ Seeds left out of the pair because one of the two runs failed or is missing. *Shift*: the mean over the paired seeds minus the mean over all completed seeds, for the row and for full; a large shift means the comparison rests on unrepresentative seeds.

| group | row | column | pairs | seeds only the row has | seeds only the reference has | failed (row; reference) | shift of the row | shift of the reference |
|---|---|---|---|---|---|---|---|---|
| - | atoms-16 | tag | 5 | 2 | 3 | -; - | -0.12 | -0.12 |
| - | atoms-16 | tag+noise=0.4 | 3 | 3 | 3 | -; - | +0.43 | +0.23 |
| - | atoms-128 | tag | 5 | 2 | 3 | -; - | +0.59 | +0.54 |
| - | atoms-128 | tag+noise=0.4 | 4 | 4 | 2 | -; - | +0.37 | +0.08 |
| - | depth-8 | tag | 6 | 1 | 2 | -; - | -0.02 | -0.06 |
| - | depth-8 | tag+noise=0.4 | 4 | 3 | 2 | -; - | +0.55 | +0.48 |
| - | depth-8-gate-off | tag | 5 | 1 | 3 | -; - | +0.98 | -0.13 |
| - | depth-8-gate-off | tag+noise=0.4 | 3 | 3 | 3 | -; - | -1.47 | -0.23 |
| - | gate-0.9 | tag | 6 | 2 | 2 | -; - | +0.14 | -0.46 |
| - | gate-0.9 | tag+noise=0.4 | 4 | 3 | 2 | -; - | +0.71 | +0.08 |
| - | gate-louvain | tag | 6 | 1 | 2 | -; - | +0.21 | -0.46 |
| - | gate-louvain | tag+noise=0.4 | 5 | 2 | 1 | -; - | +0.35 | +0.09 |
| - | gate-off | tag | 7 | 0 | 1 | -; - | +0.00 | -0.22 |
| - | gate-random | tag | 6 | 1 | 2 | -; - | +0.16 | -0.46 |
| - | gate-random | tag+noise=0.4 | 5 | 1 | 1 | -; - | +0.17 | +0.09 |
| - | gate-top1 | tag | 6 | 1 | 2 | -; - | +0.24 | -0.07 |
| - | gate-top1 | tag+noise=0.4 | 6 | 2 | 0 | -; - | +0.61 | +0.00 |
| - | gate-top8 | tag | 5 | 1 | 3 | -; - | +0.08 | -0.33 |
| - | gate-top8 | tag+noise=0.4 | 5 | 2 | 1 | -; - | +0.75 | +0.09 |
| - | gcn-operator | tag | 5 | 2 | 3 | -; - | -0.34 | +0.70 |
| - | gcn-operator | tag+noise=0.4 | 4 | 4 | 2 | -; - | -1.28 | +0.03 |
| - | layer-norm | tag | 4 | 2 | 4 | -; - | +0.30 | +0.54 |
| - | layer-norm | tag+noise=0.4 | 3 | 4 | 3 | -; - | +0.45 | -0.23 |
| - | no-community-level | tag | 6 | 2 | 2 | -; - | +0.09 | +0.10 |
| - | no-community-level | tag+noise=0.4 | 3 | 4 | 3 | -; - | -0.06 | -0.01 |
| - | no-global-level | tag | 5 | 2 | 3 | -; - | -0.03 | +0.68 |
| - | no-global-level | tag+noise=0.4 | 3 | 4 | 3 | -; - | -0.01 | -0.01 |
| - | no-residual | tag | 5 | 2 | 3 | -; - | +0.27 | +0.18 |
| - | no-residual | tag+noise=0.4 | 3 | 4 | 3 | -; - | +0.13 | -0.23 |
| - | node-level-only | tag | 5 | 2 | 3 | -; - | +0.40 | +0.13 |
| - | node-level-only | tag+noise=0.4 | 3 | 4 | 3 | -; - | +0.00 | +0.81 |
| - | node-level-only-gate-off | tag | 5 | 2 | 3 | -; - | +1.01 | +0.13 |
| - | node-level-only-gate-off | tag+noise=0.4 | 2 | 4 | 4 | -; - | +1.74 | +1.08 |
| - | one-head | tag | 4 | 2 | 4 | -; - | +0.32 | +0.47 |
| - | one-head | tag+noise=0.4 | 3 | 4 | 3 | -; - | +0.64 | +0.77 |
| - | start-dp | tag | 5 | 2 | 3 | -; - | +0.05 | -0.12 |
| - | start-dp | tag+noise=0.4 | 4 | 3 | 2 | -; - | +0.14 | +0.21 |
| - | text-smoothed | tag | 4 | 2 | 4 | -; - | +1.21 | +0.55 |
| - | text-smoothed | tag+noise=0.4 | 3 | 4 | 3 | -; - | +1.32 | +0.23 |
| - | two-levels | tag | 5 | 2 | 3 | -; - | -0.12 | -0.33 |
| - | two-levels | tag+noise=0.4 | 4 | 3 | 2 | -; - | +0.57 | +0.08 |

## test_macro_f1 (macro-F1 in %)

**test_macro_f1**

| tag | tag | tag+noise=0.4 |
|---|---|---|
| atoms-16 | 75.19 ± 2.05 (n=7) | 65.64 ± 1.68 (n=6) |
| atoms-128 | 75.50 ± 1.36 (n=7) | 62.27 ± 1.18 (n=8) |
| depth-8 | 78.23 ± 1.93 (n=7) | 66.44 ± 1.88 (n=7) |
| depth-8-gate-off | 72.96 ± 5.02 (n=6) | 47.10 ± 14.84 (n=6) |
| full | 75.64 ± 1.44 (n=8) | 63.26 ± 1.88 (n=6) |
| gate-0.9 | 79.22 ± 1.77 (n=8) | 66.21 ± 1.46 (n=7) |
| gate-louvain | 71.44 ± 2.28 (n=7) | 55.17 ± 3.22 (n=7) |
| gate-off | 74.16 ± 2.94 (n=7) | 57.19 ± 2.32 (n=6) |
| gate-random | 47.98 ± 0.95 (n=7) | 45.06 ± 1.94 (n=6) |
| gate-top1 | 71.26 ± 1.53 (n=7) | 62.10 ± 1.96 (n=8) |
| gate-top8 | 74.99 ± 1.37 (n=6) | 63.38 ± 2.39 (n=7) |
| gcn-operator | 64.22 ± 3.59 (n=7) | 45.51 ± 4.80 (n=8) |
| layer-norm | 74.92 ± 0.75 (n=6) | 64.40 ± 0.73 (n=7) |
| no-community-level | 73.27 ± 1.37 (n=8) | 62.52 ± 1.80 (n=7) |
| no-global-level | 75.30 ± 1.00 (n=7) | 64.04 ± 1.29 (n=7) |
| no-residual | 75.75 ± 1.17 (n=7) | 63.94 ± 1.01 (n=7) |
| node-level-only | 74.82 ± 1.10 (n=7) | 63.62 ± 0.62 (n=7) |
| node-level-only-gate-off | 72.72 ± 2.29 (n=7) | 56.49 ± 1.99 (n=6) |
| one-head | 75.44 ± 0.95 (n=6) | 63.85 ± 0.98 (n=7) |
| start-dp | 74.49 ± 2.01 (n=7) | 65.02 ± 2.17 (n=7) |
| text-smoothed | 73.65 ± 3.42 (n=6) | 61.20 ± 2.82 (n=7) |
| two-levels | 72.85 ± 0.93 (n=7) | 64.42 ± 1.07 (n=7) |

## planted.gate_auc (chance that an edge inside a class has a larger gate than an edge between classes)

**planted.gate_auc**

| tag | tag | tag+noise=0.4 |
|---|---|---|
| atoms-16 | 0.86 ± 0.01 (n=7) | 0.81 ± 0.01 (n=6) |
| atoms-128 | 0.84 ± 0.01 (n=7) | 0.75 ± 0.01 (n=8) |
| depth-8 | 0.85 ± 0.01 (n=7) | 0.77 ± 0.01 (n=7) |
| depth-8-gate-off | 0.85 ± 0.01 (n=6) | 0.77 ± 0.01 (n=6) |
| full | 0.85 ± 0.01 (n=8) | 0.77 ± 0.01 (n=6) |
| gate-0.9 | 0.84 ± 0.01 (n=8) | 0.76 ± 0.01 (n=7) |
| gate-louvain | 0.60 ± 0.01 (n=7) | 0.66 ± 0.01 (n=7) |
| gate-off | 0.85 ± 0.01 (n=7) | 0.77 ± 0.01 (n=6) |
| gate-random | 0.50 ± 0.00 (n=7) | 0.50 ± 0.00 (n=6) |
| gate-top1 | 0.70 ± 0.01 (n=7) | 0.66 ± 0.01 (n=8) |
| gate-top8 | 0.85 ± 0.01 (n=6) | 0.77 ± 0.01 (n=7) |
| gcn-operator | 0.85 ± 0.01 (n=7) | 0.77 ± 0.01 (n=8) |
| layer-norm | 0.85 ± 0.01 (n=6) | 0.77 ± 0.01 (n=7) |
| no-community-level | 0.84 ± 0.01 (n=8) | 0.76 ± 0.01 (n=7) |
| no-global-level | 0.85 ± 0.01 (n=7) | 0.76 ± 0.01 (n=7) |
| no-residual | 0.85 ± 0.01 (n=7) | 0.77 ± 0.01 (n=7) |
| node-level-only | 0.85 ± 0.01 (n=7) | 0.77 ± 0.01 (n=7) |
| node-level-only-gate-off | 0.85 ± 0.01 (n=7) | 0.77 ± 0.01 (n=6) |
| one-head | 0.85 ± 0.01 (n=6) | 0.77 ± 0.01 (n=7) |
| start-dp | 0.84 ± 0.01 (n=7) | 0.80 ± 0.01 (n=7) |
| text-smoothed | 0.76 ± 0.01 (n=6) | 0.76 ± 0.01 (n=7) |
| two-levels | 0.84 ± 0.01 (n=7) | 0.78 ± 0.00 (n=7) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 81eab9b6d4e3 | tag | nhdp | no-residual | 2 | 0 |
| 2e79b452e836 | tag | nhdp | layer-norm | 2 | 0 |
| e74754979a3e | tag | nhdp | depth-8-gate-off | 8 | 0 |
| 604e37f35538 | tag | nhdp | full | 2 | 1 |
| 3a1736630055 | tag | nhdp | gate-off | 2 | 1 |
| fd6776493891 | tag | nhdp | gate-louvain | 2 | 1 |
| a787812dc49d | tag | nhdp | gate-random | 2 | 1 |
| 186c22afb630 | tag | nhdp | gate-top1 | 2 | 1 |
| 2cbf889e7f85 | tag | nhdp | gate-top8 | 2 | 1 |
| 84f66ed5fc76 | tag | nhdp | gate-louvain | 2 | 2 |
| c394c4e7fd4d | tag | nhdp | gate-random | 2 | 2 |
| b350f147f2f8 | tag | nhdp | gate-top8 | 2 | 2 |
| 9d6a7ec385ea | tag | nhdp | gate-0.9 | 2 | 2 |
| a09ec3683d76 | tag | nhdp | two-levels | 2 | 2 |
| cf3550dc28dd | tag | nhdp | start-dp | 2 | 2 |
| ecb5d9ab159f | tag | nhdp | atoms-16 | 2 | 2 |
| d0ffab1bdf2f | tag | nhdp | atoms-128 | 2 | 2 |
| be2ecc30dda8 | tag | nhdp | text-smoothed | 2 | 2 |
| 0795785388ee | tag | nhdp | start-dp | 2 | 3 |
| 022fc7954e69 | tag | nhdp | atoms-16 | 2 | 3 |
| b66390594178 | tag | nhdp | text-smoothed | 2 | 3 |
| 2d9cd542bc9d | tag | nhdp | no-community-level | 2 | 3 |
| 8f8a26fe529e | tag | nhdp | no-global-level | 2 | 3 |
| 4985926d4ce2 | tag | nhdp | node-level-only | 2 | 3 |
| 82d8891ae4d6 | tag | nhdp | node-level-only-gate-off | 2 | 3 |
| 29b9386e2f6c | tag | nhdp | gcn-operator | 2 | 3 |
| a67922d97d7d | tag | nhdp | one-head | 2 | 3 |
| 751fad9cc98e | tag | nhdp | node-level-only | 2 | 4 |
| fcf967f30aa5 | tag | nhdp | node-level-only-gate-off | 2 | 4 |
| 81ba0646f29a | tag | nhdp | one-head | 2 | 4 |
| 12bb88b8e741 | tag | nhdp | no-residual | 2 | 4 |
| ceceec6d0aeb | tag | nhdp | layer-norm | 2 | 4 |
| fed3119b9590 | tag | nhdp | depth-8 | 8 | 4 |
| 404282efb7ba | tag | nhdp | depth-8-gate-off | 8 | 4 |
| 5062b4772e8e | tag | nhdp | full | 2 | 5 |
| 524e559db89f | tag | nhdp | gate-off | 2 | 5 |
| 16a593988549 | tag | nhdp | depth-8 | 8 | 5 |
| ee90e3fcd73e | tag | nhdp | depth-8-gate-off | 8 | 5 |
| 08f9a3b7d324 | tag | nhdp | gate-off | 2 | 6 |
| 3758cc7ffd44 | tag | nhdp | gate-louvain | 2 | 6 |
| 12c563639006 | tag | nhdp | gate-random | 2 | 6 |
| 5f1c19fd1202 | tag | nhdp | gate-top1 | 2 | 6 |
| 93ad6c4bc124 | tag | nhdp | gate-top8 | 2 | 6 |
| 82f9776ae4e4 | tag | nhdp | gate-0.9 | 2 | 6 |
| 8e57cdb45f28 | tag | nhdp | two-levels | 2 | 6 |
| 11ba8a866e69 | tag | nhdp | gate-top1 | 2 | 7 |
| 8e626f2b275e | tag | nhdp | gate-top8 | 2 | 7 |
| 19ffa2bc4394 | tag | nhdp | two-levels | 2 | 7 |
| f4aeb2e534b8 | tag | nhdp | start-dp | 2 | 7 |
| 4375c274bf38 | tag | nhdp | atoms-16 | 2 | 7 |
| 04dfc48cc646 | tag | nhdp | atoms-128 | 2 | 7 |
| ee6138a1e14a | tag | nhdp | text-smoothed | 2 | 7 |
| b85aaffb8f0b | tag | nhdp | no-community-level | 2 | 7 |
| 67ad7288d91a | tag | nhdp | no-global-level | 2 | 7 |
| 94b462a48767 | tag | nhdp | atoms-128 | 2 | 8 |
| 9285eddbdcac | tag | nhdp | text-smoothed | 2 | 8 |
| 7944d03e0fff | tag | nhdp | no-global-level | 2 | 8 |
| dcdae52a3845 | tag | nhdp | node-level-only | 2 | 8 |
| 53eec4c98743 | tag | nhdp | node-level-only-gate-off | 2 | 8 |
| 6b8ac818b5ee | tag | nhdp | gcn-operator | 2 | 8 |
| 0876c9d74d36 | tag | nhdp | one-head | 2 | 8 |
| 6e1de61c3748 | tag | nhdp | no-residual | 2 | 8 |
| 1bb6d00a620e | tag | nhdp | layer-norm | 2 | 8 |
| f37e24d1ae0b | tag | nhdp | gcn-operator | 2 | 9 |
| c885f33e41d3 | tag | nhdp | one-head | 2 | 9 |
| 9284741a5e69 | tag | nhdp | layer-norm | 2 | 9 |
| 5ac5bee584b2 | tag | nhdp | depth-8 | 8 | 9 |
| b218c8b45a51 | tag | nhdp | depth-8-gate-off | 8 | 9 |
| f0681411ec1d | tag+noise=0.4 | nhdp | full | 2 | 0 |
| 68417ee2116b | tag+noise=0.4 | nhdp | gate-off | 2 | 0 |
| d8c6184e4ff6 | tag+noise=0.4 | nhdp | gate-louvain | 2 | 0 |
| 9012134b4b21 | tag+noise=0.4 | nhdp | gate-random | 2 | 0 |
| 3ca9fded4ba9 | tag+noise=0.4 | nhdp | full | 2 | 1 |
| 7d05fe157e98 | tag+noise=0.4 | nhdp | gate-off | 2 | 1 |
| 8d2d52047132 | tag+noise=0.4 | nhdp | gate-random | 2 | 1 |
| 21baaa330c68 | tag+noise=0.4 | nhdp | gate-top1 | 2 | 1 |
| f1fc69c636b8 | tag+noise=0.4 | nhdp | gate-top8 | 2 | 1 |
| d9ff937728de | tag+noise=0.4 | nhdp | gate-0.9 | 2 | 1 |
| 9ed0f2d81bc0 | tag+noise=0.4 | nhdp | two-levels | 2 | 1 |
| 62a47ff12f82 | tag+noise=0.4 | nhdp | start-dp | 2 | 1 |
| 081206e637d7 | tag+noise=0.4 | nhdp | atoms-16 | 2 | 1 |
| c20e3432adb3 | tag+noise=0.4 | nhdp | gate-0.9 | 2 | 2 |
| 26b0a6912a19 | tag+noise=0.4 | nhdp | two-levels | 2 | 2 |
| d7230969faf3 | tag+noise=0.4 | nhdp | atoms-16 | 2 | 2 |
| 5e022dc15521 | tag+noise=0.4 | nhdp | atoms-128 | 2 | 2 |
| 2316e34ad245 | tag+noise=0.4 | nhdp | text-smoothed | 2 | 2 |
| 7a24d6e74e44 | tag+noise=0.4 | nhdp | no-community-level | 2 | 2 |
| 53883fe482df | tag+noise=0.4 | nhdp | no-global-level | 2 | 2 |
| 685ec2ea7b2f | tag+noise=0.4 | nhdp | node-level-only | 2 | 2 |
| 37359a958aa1 | tag+noise=0.4 | nhdp | node-level-only-gate-off | 2 | 2 |
| a2287b6b5d51 | tag+noise=0.4 | nhdp | no-community-level | 2 | 3 |
| 428120cba6a1 | tag+noise=0.4 | nhdp | no-global-level | 2 | 3 |
| 1a2d869e5202 | tag+noise=0.4 | nhdp | node-level-only-gate-off | 2 | 3 |
| 2c5144202557 | tag+noise=0.4 | nhdp | gcn-operator | 2 | 3 |
| 8ae4587ba50a | tag+noise=0.4 | nhdp | one-head | 2 | 3 |
| 9a33ced20085 | tag+noise=0.4 | nhdp | no-residual | 2 | 3 |
| 0af118e0b5ae | tag+noise=0.4 | nhdp | layer-norm | 2 | 3 |
| 462c9a658e19 | tag+noise=0.4 | nhdp | depth-8 | 8 | 3 |
| 5cbf6dfbf28c | tag+noise=0.4 | nhdp | depth-8-gate-off | 8 | 3 |
| c652abcd4b8b | tag+noise=0.4 | nhdp | no-residual | 2 | 4 |
| 7f9eae638445 | tag+noise=0.4 | nhdp | layer-norm | 2 | 4 |
| 0cd58462e104 | tag+noise=0.4 | nhdp | depth-8-gate-off | 8 | 4 |
| e140e050d569 | tag+noise=0.4 | nhdp | full | 2 | 5 |
| 6c26dcf51f61 | tag+noise=0.4 | nhdp | gate-off | 2 | 5 |
| 6dc25b400fca | tag+noise=0.4 | nhdp | gate-louvain | 2 | 5 |
| 80d71f3b0566 | tag+noise=0.4 | nhdp | gate-random | 2 | 5 |
| fb8a09f2d64c | tag+noise=0.4 | nhdp | gate-top1 | 2 | 5 |
| f5871378c4b0 | tag+noise=0.4 | nhdp | gate-top8 | 2 | 5 |
| bb8f4cd9cc45 | tag+noise=0.4 | nhdp | gate-louvain | 2 | 6 |
| a734a7433939 | tag+noise=0.4 | nhdp | gate-random | 2 | 6 |
| 928124e959fd | tag+noise=0.4 | nhdp | gate-top8 | 2 | 6 |
| e6267e849903 | tag+noise=0.4 | nhdp | gate-0.9 | 2 | 6 |
| ac05592e146b | tag+noise=0.4 | nhdp | two-levels | 2 | 6 |
| 0bb91864d4bc | tag+noise=0.4 | nhdp | start-dp | 2 | 6 |
| b8a664b09777 | tag+noise=0.4 | nhdp | atoms-16 | 2 | 6 |
| 28900e9b2400 | tag+noise=0.4 | nhdp | atoms-128 | 2 | 6 |
| 5e17083777f5 | tag+noise=0.4 | nhdp | text-smoothed | 2 | 6 |
| d43776134499 | tag+noise=0.4 | nhdp | start-dp | 2 | 7 |
| e0aa23f01380 | tag+noise=0.4 | nhdp | atoms-16 | 2 | 7 |
| 18932c4b4c11 | tag+noise=0.4 | nhdp | text-smoothed | 2 | 7 |
| 735b24ae0859 | tag+noise=0.4 | nhdp | no-community-level | 2 | 7 |
| 1647cae8b125 | tag+noise=0.4 | nhdp | no-global-level | 2 | 7 |
| 2a9f65c32716 | tag+noise=0.4 | nhdp | node-level-only | 2 | 7 |
| 80965d538eed | tag+noise=0.4 | nhdp | node-level-only-gate-off | 2 | 7 |
| e082eae54cef | tag+noise=0.4 | nhdp | gcn-operator | 2 | 7 |
| 7cbad811ae0b | tag+noise=0.4 | nhdp | one-head | 2 | 7 |
| 363178a93cca | tag+noise=0.4 | nhdp | node-level-only | 2 | 8 |
| 0682ce73b256 | tag+noise=0.4 | nhdp | node-level-only-gate-off | 2 | 8 |
| b7bc17322c10 | tag+noise=0.4 | nhdp | one-head | 2 | 8 |
| 9c17b80c7a4c | tag+noise=0.4 | nhdp | no-residual | 2 | 8 |
| 5fb962caefdb | tag+noise=0.4 | nhdp | layer-norm | 2 | 8 |
| 24f1f610cc5f | tag+noise=0.4 | nhdp | depth-8 | 8 | 8 |
| 5ea7f873a1c0 | tag+noise=0.4 | nhdp | depth-8-gate-off | 8 | 8 |
| ff1d7fac39cf | tag+noise=0.4 | nhdp | full | 2 | 9 |
| 078c7520d1f0 | tag+noise=0.4 | nhdp | gate-off | 2 | 9 |
| 5833cac7c11e | tag+noise=0.4 | nhdp | depth-8 | 8 | 9 |
| 433d35640ad6 | tag+noise=0.4 | nhdp | depth-8-gate-off | 8 | 9 |
