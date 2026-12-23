# tag_design

Sweep `configs/tag_design.toml`: 440 runs expected, 272 completed, 0 failed, 168 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: c7a4e0a78fc653ae705f0b8ec15ecd647fa6e1ae

## test (accuracy in %)

**test**

| tag | tag | tag+noise=0.4 |
|---|---|---|
| atoms-16 | 76.20 ± 1.95 (n=7) | 66.79 ± 1.41 (n=6) |
| atoms-128 | 76.62 ± 2.01 (n=5) | 63.88 ± 1.66 (n=6) |
| depth-8 | 78.79 ± 2.66 (n=5) | 67.10 ± 2.78 (n=5) |
| depth-8-gate-off | 73.99 ± 4.95 (n=6) | 50.83 ± 10.14 (n=6) |
| full | 76.83 ± 1.23 (n=6) | 64.41 ± 1.64 (n=6) |
| gate-0.9 | 79.89 ± 1.95 (n=6) | 67.51 ± 1.26 (n=7) |
| gate-louvain | 72.50 ± 1.78 (n=7) | 57.28 ± 3.36 (n=5) |
| gate-off | 74.88 ± 2.78 (n=7) | 58.60 ± 2.92 (n=6) |
| gate-random | 48.78 ± 1.06 (n=7) | 46.09 ± 2.14 (n=6) |
| gate-top1 | 71.47 ± 0.94 (n=5) | 63.30 ± 2.79 (n=6) |
| gate-top8 | 75.79 ± 1.02 (n=6) | 64.51 ± 2.24 (n=7) |
| gcn-operator | 62.75 ± 4.76 (n=5) | 47.23 ± 4.61 (n=7) |
| layer-norm | 76.26 ± 0.88 (n=6) | 65.85 ± 0.90 (n=7) |
| no-community-level | 74.90 ± 0.80 (n=7) | 64.17 ± 1.89 (n=6) |
| no-global-level | 76.41 ± 1.17 (n=7) | 65.38 ± 1.02 (n=7) |
| no-residual | 77.00 ± 1.28 (n=6) | 65.04 ± 1.38 (n=6) |
| node-level-only | 75.86 ± 1.31 (n=6) | 64.88 ± 0.87 (n=5) |
| node-level-only-gate-off | 73.75 ± 2.15 (n=7) | 57.70 ± 2.02 (n=6) |
| one-head | 76.35 ± 1.12 (n=6) | 65.09 ± 0.94 (n=7) |
| start-dp | 75.60 ± 2.08 (n=6) | 65.49 ± 2.83 (n=5) |
| text-smoothed | 74.67 ± 3.00 (n=6) | 62.41 ± 2.53 (n=7) |
| two-levels | 73.82 ± 0.84 (n=7) | 65.28 ± 1.09 (n=7) |

**Paired comparison with full** -- test

Row minus full, in points, over the seeds both completed: mean difference [95% t-interval], Cohen's d_z, seeds above / equal / below. Then the p-values: paired t-test, Holm-adjusted over the 42 comparisons of this table, and the raw two-sided Wilcoxon signed-rank test. With 6 pairs the smallest possible Wilcoxon p-value is 0.031.

| tag | tag | tag+noise=0.4 |
|---|---|---|
| atoms-16 | +0.07 [-1.48, +1.61], d +0.11, 2/0/1 ‡ | +2.58 [+0.05, +5.11], d +2.53, 3/0/0 ‡ |
| atoms-128 | -0.38 [-2.48, +1.72], d -0.45, 1/0/2 ‡ | -0.56 [-3.52, +2.40], d -0.47, 1/0/2 ‡ |
| depth-8 | +2.84 [-40.22, +45.90], d +0.59, 1/0/1 ‡ | +3.26 [-32.48, +39.01], d +0.82, 2/0/0 ‡ |
| depth-8-gate-off | +0.22 [-10.94, +11.37], d +0.05, 2/0/1 ‡ | -14.81 [-48.31, +18.69], d -1.10, 0/0/3 ‡ |
| gate-0.9 | +3.52 [+1.77, +5.26], d +5.01, 3/0/0 ‡ | +3.73 [+2.35, +5.10], d +4.32, 4/0/0 ‡ |
| gate-louvain | -3.46 [-5.69, -1.22], d -1.92, 0/0/5 ‡ | -6.35 [-9.44, -3.25], d -3.26, 0/0/4 ‡ |
| gate-off | -2.01 [-4.34, +0.32], d -0.91, 1/0/5 ‡ | -5.81 [-8.24, -3.38], d -2.51, 0/0/6 |
| gate-random | -27.72 [-30.58, -24.86], d -12.03, 0/0/5 ‡ | -18.24 [-21.64, -14.83], d -6.65, 0/0/5 ‡ |
| gate-top1 | -4.60 [-5.41, -3.79], d -14.07, 0/0/3 ‡ | -0.76 [-3.63, +2.12], d -0.42, 1/0/3 ‡ |
| gate-top8 | -0.66 [-2.82, +1.49], d -0.49, 1/0/3 ‡ | +0.77 [-0.45, +1.98], d +0.78, 4/0/1 ‡ |
| gcn-operator | -15.49 [-29.58, -1.39], d -2.73, 0/0/3 ‡ | -18.90 [-24.85, -12.94], d -7.88, 0/0/3 ‡ |
| layer-norm | -0.31 [-1.40, +0.79], d -0.70, 1/0/2 ‡ | +2.12 [+0.30, +3.93], d +2.89, 3/0/0 ‡ |
| no-community-level | -1.94 [-2.67, -1.21], d -4.23, 0/0/4 ‡ | -0.49 [-1.71, +0.72], d -1.01, 0/0/3 ‡ |
| no-global-level | -0.82 [-2.51, +0.87], d -0.78, 0/0/4 ‡ | +0.97 [-1.92, +3.85], d +0.83, 2/0/1 ‡ |
| no-residual | +0.39 [-3.78, +4.57], d +0.23, 2/0/1 ‡ | +1.17 [-1.89, +4.22], d +0.95, 2/0/1 ‡ |
| node-level-only | -0.40 [-0.70, -0.10], d -2.14, 0/0/4 ‡ | -0.33 [-9.54, +8.89], d -0.32, 1/0/1 ‡ |
| node-level-only-gate-off | -1.14 [-2.82, +0.54], d -1.08, 0/0/4 ‡ | -6.05 [-19.73, +7.63], d -3.97, 0/0/2 ‡ |
| one-head | +0.15 [-1.63, +1.93], d +0.21, 2/0/1 ‡ | +0.55 [-3.30, +4.40], d +0.35, 2/0/1 ‡ |
| start-dp | +0.01 [-9.68, +9.70], d +0.01, 1/0/1 ‡ | +1.45 [-18.89, +21.79], d +0.64, 1/0/1 ‡ |
| text-smoothed | -0.52 [-4.88, +3.85], d -0.29, 1/0/2 ‡ | -0.92 [-3.78, +1.94], d -0.80, 1/0/2 ‡ |
| two-levels | -3.01 [-5.66, -0.36], d -1.81, 0/0/4 ‡ | +1.36 [-1.55, +4.28], d +0.74, 3/0/1 ‡ |

| tag | tag | tag+noise=0.4 |
|---|---|---|
| atoms-16 | 1 / 1 ‡ | 1 / 0.25 ‡ |
| atoms-128 | 1 / 0.5 ‡ | 1 / 0.75 ‡ |
| depth-8 | 1 / 1 ‡ | 1 / 0.5 ‡ |
| depth-8-gate-off | 1 / 0.75 ‡ | 1 / 0.25 ‡ |
| gate-0.9 | 0.433 / 0.25 ‡ | 0.124 / 0.125 ‡ |
| gate-louvain | 0.433 / 0.0625 ‡ | 0.256 / 0.125 ‡ |
| gate-off | 1 / 0.0938 ‡ | 0.0667 / 0.0312 |
| gate-random | 0.000477 / 0.0625 ‡ | 0.00487 / 0.0625 ‡ |
| gate-top1 | 0.0667 / 0.25 ‡ | 1 / 0.375 ‡ |
| gate-top8 | 1 / 0.625 ‡ | 1 / 0.188 ‡ |
| gcn-operator | 1 / 0.25 ‡ | 0.191 / 0.25 ‡ |
| layer-norm | 1 / 0.5 ‡ | 1 / 0.25 ‡ |
| no-community-level | 0.128 / 0.125 ‡ | 1 / 0.25 ‡ |
| no-global-level | 1 / 0.125 ‡ | 1 / 0.5 ‡ |
| no-residual | 1 / 0.75 ‡ | 1 / 0.5 ‡ |
| node-level-only | 0.751 / 0.125 ‡ | 1 / 1 ‡ |
| node-level-only-gate-off | 1 / 0.125 ‡ | 1 / 0.5 ‡ |
| one-head | 1 / 1 ‡ | 1 / 0.75 ‡ |
| start-dp | 1 / 1 ‡ | 1 / 1 ‡ |
| text-smoothed | 1 / 0.75 ‡ | 1 / 0.5 ‡ |
| two-levels | 1 / 0.125 ‡ | 1 / 0.25 ‡ |

‡ Seeds left out of the pair because one of the two runs failed or is missing. *Shift*: the mean over the paired seeds minus the mean over all completed seeds, for the row and for full; a large shift means the comparison rests on unrepresentative seeds.

| group | row | column | pairs | seeds only the row has | seeds only the reference has | failed (row; reference) | shift of the row | shift of the reference |
|---|---|---|---|---|---|---|---|---|
| - | atoms-16 | tag | 3 | 4 | 3 | -; - | +0.71 | +0.01 |
| - | atoms-16 | tag+noise=0.4 | 3 | 3 | 3 | -; - | +0.43 | +0.23 |
| - | atoms-128 | tag | 3 | 2 | 3 | -; - | -0.16 | +0.01 |
| - | atoms-128 | tag+noise=0.4 | 3 | 3 | 3 | -; - | +0.20 | +0.23 |
| - | depth-8 | tag | 2 | 3 | 4 | -; - | +0.37 | -0.51 |
| - | depth-8 | tag+noise=0.4 | 2 | 3 | 4 | -; - | +0.44 | -0.12 |
| - | depth-8-gate-off | tag | 3 | 3 | 3 | -; - | +3.05 | -0.01 |
| - | depth-8-gate-off | tag+noise=0.4 | 3 | 3 | 3 | -; - | -1.47 | -0.23 |
| - | gate-0.9 | tag | 3 | 3 | 3 | -; - | +1.05 | +0.59 |
| - | gate-0.9 | tag+noise=0.4 | 4 | 3 | 2 | -; - | +0.71 | +0.08 |
| - | gate-louvain | tag | 5 | 2 | 1 | -; - | +0.68 | -0.20 |
| - | gate-louvain | tag+noise=0.4 | 4 | 1 | 2 | -; - | +0.83 | +0.05 |
| - | gate-off | tag | 6 | 1 | 0 | -; - | -0.06 | +0.00 |
| - | gate-random | tag | 5 | 2 | 1 | -; - | +0.13 | -0.20 |
| - | gate-random | tag+noise=0.4 | 5 | 1 | 1 | -; - | +0.17 | +0.09 |
| - | gate-top1 | tag | 3 | 2 | 3 | -; - | +0.40 | -0.36 |
| - | gate-top1 | tag+noise=0.4 | 4 | 2 | 2 | -; - | +1.01 | +0.66 |
| - | gate-top8 | tag | 4 | 2 | 2 | -; - | +0.46 | +0.08 |
| - | gate-top8 | tag+noise=0.4 | 5 | 2 | 1 | -; - | +0.75 | +0.09 |
| - | gcn-operator | tag | 3 | 2 | 3 | -; - | -1.49 | -0.09 |
| - | gcn-operator | tag+noise=0.4 | 3 | 4 | 3 | -; - | -0.95 | +0.77 |
| - | layer-norm | tag | 3 | 3 | 3 | -; - | +0.25 | -0.01 |
| - | layer-norm | tag+noise=0.4 | 3 | 4 | 3 | -; - | +0.45 | -0.23 |
| - | no-community-level | tag | 4 | 3 | 2 | -; - | +0.25 | +0.25 |
| - | no-community-level | tag+noise=0.4 | 3 | 3 | 3 | -; - | -0.27 | -0.01 |
| - | no-global-level | tag | 4 | 3 | 2 | -; - | -0.15 | +0.25 |
| - | no-global-level | tag+noise=0.4 | 3 | 4 | 3 | -; - | -0.01 | -0.01 |
| - | no-residual | tag | 3 | 3 | 3 | -; - | +0.22 | -0.01 |
| - | no-residual | tag+noise=0.4 | 3 | 3 | 3 | -; - | +0.30 | -0.23 |
| - | node-level-only | tag | 4 | 2 | 2 | -; - | +0.14 | -0.43 |
| - | node-level-only | tag+noise=0.4 | 2 | 3 | 4 | -; - | +0.29 | +1.08 |
| - | node-level-only-gate-off | tag | 4 | 3 | 2 | -; - | +1.52 | -0.43 |
| - | node-level-only-gate-off | tag+noise=0.4 | 2 | 4 | 4 | -; - | +1.74 | +1.08 |
| - | one-head | tag | 3 | 3 | 3 | -; - | +0.54 | -0.09 |
| - | one-head | tag+noise=0.4 | 3 | 4 | 3 | -; - | +0.64 | +0.77 |
| - | start-dp | tag | 2 | 4 | 4 | -; - | +1.23 | -0.01 |
| - | start-dp | tag+noise=0.4 | 2 | 3 | 4 | -; - | -0.59 | -0.96 |
| - | text-smoothed | tag | 3 | 3 | 3 | -; - | +1.65 | +0.01 |
| - | text-smoothed | tag+noise=0.4 | 3 | 4 | 3 | -; - | +1.32 | +0.23 |
| - | two-levels | tag | 4 | 3 | 2 | -; - | +0.09 | +0.08 |
| - | two-levels | tag+noise=0.4 | 4 | 3 | 2 | -; - | +0.57 | +0.08 |

## test_macro_f1 (macro-F1 in %)

**test_macro_f1**

| tag | tag | tag+noise=0.4 |
|---|---|---|
| atoms-16 | 75.19 ± 2.05 (n=7) | 65.64 ± 1.68 (n=6) |
| atoms-128 | 75.81 ± 2.02 (n=5) | 62.45 ± 1.64 (n=6) |
| depth-8 | 77.90 ± 3.05 (n=5) | 65.81 ± 2.49 (n=5) |
| depth-8-gate-off | 72.96 ± 5.02 (n=6) | 47.10 ± 14.84 (n=6) |
| full | 75.96 ± 1.38 (n=6) | 63.26 ± 1.88 (n=6) |
| gate-0.9 | 79.08 ± 2.41 (n=6) | 66.21 ± 1.46 (n=7) |
| gate-louvain | 71.44 ± 2.28 (n=7) | 55.92 ± 4.22 (n=5) |
| gate-off | 74.16 ± 2.94 (n=7) | 57.19 ± 2.32 (n=6) |
| gate-random | 47.98 ± 0.95 (n=7) | 45.06 ± 1.94 (n=6) |
| gate-top1 | 70.46 ± 1.37 (n=5) | 62.41 ± 2.66 (n=6) |
| gate-top8 | 74.99 ± 1.37 (n=6) | 63.38 ± 2.39 (n=7) |
| gcn-operator | 63.05 ± 5.06 (n=5) | 45.65 ± 5.72 (n=7) |
| layer-norm | 74.92 ± 0.75 (n=6) | 64.40 ± 0.73 (n=7) |
| no-community-level | 73.78 ± 0.78 (n=7) | 62.67 ± 2.19 (n=6) |
| no-global-level | 75.30 ± 1.00 (n=7) | 64.04 ± 1.29 (n=7) |
| no-residual | 76.05 ± 1.13 (n=6) | 63.87 ± 1.24 (n=6) |
| node-level-only | 74.99 ± 1.26 (n=6) | 63.85 ± 0.82 (n=5) |
| node-level-only-gate-off | 72.72 ± 2.29 (n=7) | 56.49 ± 1.99 (n=6) |
| one-head | 75.44 ± 0.95 (n=6) | 63.85 ± 0.98 (n=7) |
| start-dp | 74.49 ± 2.49 (n=6) | 64.44 ± 2.68 (n=5) |
| text-smoothed | 73.65 ± 3.42 (n=6) | 61.20 ± 2.82 (n=7) |
| two-levels | 72.85 ± 0.93 (n=7) | 64.42 ± 1.07 (n=7) |

## planted.gate_auc (chance that an edge inside a class has a larger gate than an edge between classes)

**planted.gate_auc**

| tag | tag | tag+noise=0.4 |
|---|---|---|
| atoms-16 | 0.86 ± 0.01 (n=7) | 0.81 ± 0.01 (n=6) |
| atoms-128 | 0.84 ± 0.01 (n=5) | 0.75 ± 0.01 (n=6) |
| depth-8 | 0.84 ± 0.02 (n=5) | 0.77 ± 0.01 (n=5) |
| depth-8-gate-off | 0.85 ± 0.01 (n=6) | 0.77 ± 0.01 (n=6) |
| full | 0.85 ± 0.01 (n=6) | 0.77 ± 0.01 (n=6) |
| gate-0.9 | 0.84 ± 0.01 (n=6) | 0.76 ± 0.01 (n=7) |
| gate-louvain | 0.60 ± 0.01 (n=7) | 0.66 ± 0.01 (n=5) |
| gate-off | 0.85 ± 0.01 (n=7) | 0.77 ± 0.01 (n=6) |
| gate-random | 0.50 ± 0.00 (n=7) | 0.50 ± 0.00 (n=6) |
| gate-top1 | 0.70 ± 0.01 (n=5) | 0.66 ± 0.01 (n=6) |
| gate-top8 | 0.85 ± 0.01 (n=6) | 0.77 ± 0.01 (n=7) |
| gcn-operator | 0.85 ± 0.01 (n=5) | 0.77 ± 0.01 (n=7) |
| layer-norm | 0.85 ± 0.01 (n=6) | 0.77 ± 0.01 (n=7) |
| no-community-level | 0.85 ± 0.01 (n=7) | 0.77 ± 0.01 (n=6) |
| no-global-level | 0.85 ± 0.01 (n=7) | 0.76 ± 0.01 (n=7) |
| no-residual | 0.85 ± 0.01 (n=6) | 0.77 ± 0.01 (n=6) |
| node-level-only | 0.85 ± 0.01 (n=6) | 0.77 ± 0.01 (n=5) |
| node-level-only-gate-off | 0.85 ± 0.01 (n=7) | 0.77 ± 0.01 (n=6) |
| one-head | 0.85 ± 0.01 (n=6) | 0.77 ± 0.01 (n=7) |
| start-dp | 0.84 ± 0.02 (n=6) | 0.79 ± 0.02 (n=5) |
| text-smoothed | 0.76 ± 0.01 (n=6) | 0.76 ± 0.01 (n=7) |
| two-levels | 0.84 ± 0.01 (n=7) | 0.78 ± 0.00 (n=7) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 0ab9f9abe388 | tag | nhdp | start-dp | 2 | 0 |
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
| 58f41fb00971 | tag | nhdp | node-level-only | 2 | 1 |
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
| 95b294c3403f | tag | nhdp | depth-8 | 8 | 2 |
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
| 7711764adb24 | tag | nhdp | gate-top1 | 2 | 4 |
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
| 328268a0af32 | tag | nhdp | atoms-128 | 2 | 5 |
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
| efb793ba45b9 | tag | nhdp | gcn-operator | 2 | 6 |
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
| 14c1bd2f1cb1 | tag | nhdp | full | 2 | 8 |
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
| ea3e4b77ad3c | tag | nhdp | gate-0.9 | 2 | 9 |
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
| c8a63c6d3585 | tag+noise=0.4 | nhdp | no-community-level | 2 | 0 |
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
| 47b966f7b6db | tag+noise=0.4 | nhdp | no-residual | 2 | 1 |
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
| 3009f5506261 | tag+noise=0.4 | nhdp | gate-louvain | 2 | 3 |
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
| 2ff948e742e8 | tag+noise=0.4 | nhdp | start-dp | 2 | 4 |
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
| e73399fdc30a | tag+noise=0.4 | nhdp | node-level-only | 2 | 5 |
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
| c5e4d26e9fc4 | tag+noise=0.4 | nhdp | depth-8 | 8 | 6 |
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
| 8b9a4c6aa451 | tag+noise=0.4 | nhdp | gate-top1 | 2 | 8 |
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
| 38fd87f14ffe | tag+noise=0.4 | nhdp | atoms-128 | 2 | 9 |
| 5833cac7c11e | tag+noise=0.4 | nhdp | depth-8 | 8 | 9 |
| 433d35640ad6 | tag+noise=0.4 | nhdp | depth-8-gate-off | 8 | 9 |
