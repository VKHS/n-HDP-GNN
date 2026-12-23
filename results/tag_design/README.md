# tag_design

Sweep `configs/tag_design.toml`: 440 runs expected, 380 completed, 0 failed, 60 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: c7a4e0a78fc653ae705f0b8ec15ecd647fa6e1ae

## test (accuracy in %)

**test**

| tag | tag | tag+noise=0.4 |
|---|---|---|
| atoms-16 | 76.21 ± 1.40 (n=9) | 66.86 ± 1.23 (n=8) |
| atoms-128 | 76.12 ± 1.25 (n=8) | 63.80 ± 1.14 (n=9) |
| depth-8 | 78.79 ± 1.48 (n=9) | 67.74 ± 1.62 (n=8) |
| depth-8-gate-off | 73.38 ± 4.42 (n=9) | 51.09 ± 6.91 (n=8) |
| full | 76.68 ± 1.13 (n=9) | 64.56 ± 1.13 (n=8) |
| gate-0.9 | 80.24 ± 1.37 (n=9) | 67.44 ± 1.04 (n=9) |
| gate-louvain | 73.00 ± 1.50 (n=9) | 56.83 ± 2.36 (n=8) |
| gate-off | 74.69 ± 2.06 (n=9) | 58.05 ± 2.14 (n=8) |
| gate-random | 48.98 ± 0.82 (n=9) | 45.89 ± 1.51 (n=8) |
| gate-top1 | 72.23 ± 1.32 (n=8) | 63.04 ± 1.72 (n=9) |
| gate-top8 | 76.15 ± 0.95 (n=8) | 64.61 ± 1.62 (n=9) |
| gcn-operator | 63.89 ± 3.09 (n=8) | 47.52 ± 4.04 (n=9) |
| layer-norm | 76.10 ± 0.71 (n=9) | 65.69 ± 1.01 (n=9) |
| no-community-level | 74.49 ± 1.09 (n=9) | 64.05 ± 1.16 (n=9) |
| no-global-level | 76.05 ± 1.21 (n=9) | 65.49 ± 0.81 (n=9) |
| no-residual | 76.78 ± 1.25 (n=9) | 65.28 ± 1.11 (n=9) |
| node-level-only | 75.46 ± 1.24 (n=9) | 64.28 ± 1.34 (n=8) |
| node-level-only-gate-off | 73.95 ± 1.96 (n=9) | 57.32 ± 1.61 (n=8) |
| one-head | 76.44 ± 0.85 (n=8) | 64.62 ± 1.16 (n=9) |
| start-dp | 75.42 ± 1.23 (n=9) | 65.82 ± 1.88 (n=8) |
| text-smoothed | 74.19 ± 2.21 (n=8) | 63.06 ± 2.09 (n=9) |
| two-levels | 74.05 ± 0.74 (n=9) | 65.72 ± 1.03 (n=9) |

**Paired comparison with full** -- test

Row minus full, in points, over the seeds both completed: mean difference [95% t-interval], Cohen's d_z, seeds above / equal / below. Then the p-values: paired t-test, Holm-adjusted over the 42 comparisons of this table, and the raw two-sided Wilcoxon signed-rank test. With 9 pairs the smallest possible Wilcoxon p-value is 0.0039.

| tag | tag | tag+noise=0.4 |
|---|---|---|
| atoms-16 | -0.36 [-1.14, +0.42], d -0.39, 3/0/5 ‡ | +2.42 [+1.07, +3.77], d +1.88, 6/0/0 ‡ |
| atoms-128 | -0.41 [-1.49, +0.66], d -0.36, 3/0/4 ‡ | -0.38 [-1.15, +0.40], d -0.45, 2/0/5 ‡ |
| depth-8 | +2.66 [+1.05, +4.28], d +1.38, 7/0/1 ‡ | +2.70 [+0.57, +4.82], d +1.33, 6/0/0 ‡ |
| depth-8-gate-off | -3.41 [-9.10, +2.28], d -0.50, 4/0/4 ‡ | -15.64 [-24.86, -6.43], d -1.78, 0/0/6 ‡ |
| gate-0.9 | +3.99 [+3.16, +4.83], d +4.00, 8/0/0 ‡ | +3.11 [+1.88, +4.34], d +2.35, 7/0/0 ‡ |
| gate-louvain | -3.41 [-4.59, -2.23], d -2.41, 0/0/8 ‡ | -7.21 [-9.78, -4.64], d -2.60, 0/0/7 ‡ |
| gate-off | -1.99 [-3.75, -0.23], d -0.87, 2/0/7 | -6.51 [-8.49, -4.53], d -2.75, 0/0/8 |
| gate-random | -27.50 [-29.24, -25.76], d -13.21, 0/0/8 ‡ | -18.47 [-20.64, -16.29], d -7.84, 0/0/7 ‡ |
| gate-top1 | -3.99 [-4.87, -3.11], d -4.21, 0/0/7 ‡ | -0.90 [-2.20, +0.39], d -0.64, 1/0/6 ‡ |
| gate-top8 | -0.15 [-1.23, +0.93], d -0.13, 4/0/3 ‡ | +0.72 [-0.09, +1.52], d +0.82, 6/0/1 ‡ |
| gcn-operator | -13.18 [-16.90, -9.47], d -3.28, 0/0/7 ‡ | -16.84 [-20.32, -13.36], d -4.48, 0/0/7 ‡ |
| layer-norm | -0.93 [-1.52, -0.33], d -1.31, 1/0/7 ‡ | +1.45 [+0.61, +2.28], d +1.60, 7/0/0 ‡ |
| no-community-level | -2.26 [-2.66, -1.86], d -4.68, 0/0/8 ‡ | -0.52 [-1.02, -0.03], d -0.97, 1/0/6 ‡ |
| no-global-level | -0.79 [-1.42, -0.17], d -1.06, 0/0/8 ‡ | +1.09 [+0.34, +1.83], d +1.34, 6/0/1 ‡ |
| no-residual | -0.21 [-1.32, +0.90], d -0.16, 4/0/4 ‡ | +1.01 [+0.19, +1.83], d +1.13, 6/0/1 ‡ |
| node-level-only | -1.03 [-1.61, -0.44], d -1.47, 0/0/8 ‡ | -0.44 [-1.28, +0.41], d -0.54, 2/0/4 ‡ |
| node-level-only-gate-off | -2.33 [-4.17, -0.48], d -1.05, 0/0/8 ‡ | -7.63 [-9.45, -5.80], d -4.38, 0/0/6 ‡ |
| one-head | -0.42 [-1.38, +0.53], d -0.41, 3/0/4 ‡ | +0.00 [-1.10, +1.10], d +0.00, 3/0/4 ‡ |
| start-dp | -0.98 [-1.81, -0.15], d -0.99, 1/0/7 ‡ | +1.00 [-0.49, +2.48], d +0.70, 4/0/2 ‡ |
| text-smoothed | -2.10 [-3.85, -0.36], d -1.12, 1/0/6 ‡ | -1.56 [-4.14, +1.03], d -0.56, 3/0/4 ‡ |
| two-levels | -2.37 [-3.52, -1.23], d -1.73, 0/0/8 ‡ | +1.67 [+0.13, +3.21], d +1.00, 6/0/1 ‡ |

| tag | tag | tag+noise=0.4 |
|---|---|---|
| atoms-16 | 1 / 0.383 ‡ | 0.156 / 0.0312 ‡ |
| atoms-128 | 1 / 0.375 ‡ | 1 / 0.453 ‡ |
| depth-8 | 0.156 / 0.0156 ‡ | 0.446 / 0.0312 ‡ |
| depth-8-gate-off | 1 / 0.383 ‡ | 0.182 / 0.0312 ‡ |
| gate-0.9 | 0.000368 / 0.00781 ‡ | 0.0251 / 0.0156 ‡ |
| gate-louvain | 0.00827 / 0.00781 ‡ | 0.015 / 0.0156 ‡ |
| gate-off | 0.503 / 0.0391 | 0.00393 / 0.00781 |
| gate-random | 1.08e-07 / 0.00781 ‡ | 3.36e-05 / 0.0156 ‡ |
| gate-top1 | 0.00115 / 0.0156 ‡ | 1 / 0.109 ‡ |
| gate-top8 | 1 / 0.812 ‡ | 0.936 / 0.0781 ‡ |
| gcn-operator | 0.00437 / 0.0156 ‡ | 0.000829 / 0.0156 ‡ |
| layer-norm | 0.186 / 0.0156 ‡ | 0.155 / 0.0156 ‡ |
| no-community-level | 0.000132 / 0.00781 ‡ | 0.588 / 0.0469 ‡ |
| no-global-level | 0.445 / 0.00781 ‡ | 0.275 / 0.0312 ‡ |
| no-residual | 1 / 0.641 ‡ | 0.455 / 0.0312 ‡ |
| node-level-only | 0.122 / 0.00781 ‡ | 1 / 0.312 ‡ |
| node-level-only-gate-off | 0.445 / 0.00781 ‡ | 0.00426 / 0.0312 ‡ |
| one-head | 1 / 0.219 ‡ | 1 / 0.812 ‡ |
| start-dp | 0.459 / 0.0547 ‡ | 1 / 0.312 ‡ |
| text-smoothed | 0.459 / 0.0469 ‡ | 1 / 0.375 ‡ |
| two-levels | 0.0527 / 0.00781 ‡ | 0.567 / 0.0312 ‡ |

‡ Seeds left out of the pair because one of the two runs failed or is missing. *Shift*: the mean over the paired seeds minus the mean over all completed seeds, for the row and for full; a large shift means the comparison rests on unrepresentative seeds.

| group | row | column | pairs | seeds only the row has | seeds only the reference has | failed (row; reference) | shift of the row | shift of the reference |
|---|---|---|---|---|---|---|---|---|
| - | atoms-16 | tag | 8 | 1 | 1 | -; - | -0.04 | -0.14 |
| - | atoms-16 | tag+noise=0.4 | 6 | 2 | 2 | -; - | +0.19 | +0.08 |
| - | atoms-128 | tag | 7 | 1 | 2 | -; - | +0.14 | +0.00 |
| - | atoms-128 | tag+noise=0.4 | 7 | 2 | 1 | -; - | +0.48 | +0.09 |
| - | depth-8 | tag | 8 | 1 | 1 | -; - | +0.35 | -0.20 |
| - | depth-8 | tag+noise=0.4 | 6 | 2 | 2 | -; - | -0.11 | +0.37 |
| - | depth-8-gate-off | tag | 8 | 1 | 1 | -; - | -0.31 | -0.20 |
| - | depth-8-gate-off | tag+noise=0.4 | 6 | 2 | 2 | -; - | -1.80 | +0.37 |
| - | gate-0.9 | tag | 8 | 1 | 1 | -; - | +0.24 | -0.19 |
| - | gate-0.9 | tag+noise=0.4 | 7 | 2 | 1 | -; - | +0.20 | -0.02 |
| - | gate-louvain | tag | 8 | 1 | 1 | -; - | +0.22 | -0.05 |
| - | gate-louvain | tag+noise=0.4 | 7 | 1 | 1 | -; - | +0.41 | -0.11 |
| - | gate-random | tag | 8 | 1 | 1 | -; - | +0.14 | -0.05 |
| - | gate-random | tag+noise=0.4 | 7 | 1 | 1 | -; - | +0.10 | -0.11 |
| - | gate-top1 | tag | 7 | 1 | 2 | -; - | +0.19 | -0.27 |
| - | gate-top1 | tag+noise=0.4 | 7 | 2 | 1 | -; - | +0.50 | -0.11 |
| - | gate-top8 | tag | 7 | 1 | 2 | -; - | +0.11 | -0.27 |
| - | gate-top8 | tag+noise=0.4 | 7 | 2 | 1 | -; - | +0.56 | -0.11 |
| - | gcn-operator | tag | 7 | 1 | 2 | -; - | -0.06 | +0.34 |
| - | gcn-operator | tag+noise=0.4 | 7 | 2 | 1 | -; - | +0.27 | +0.08 |
| - | layer-norm | tag | 8 | 1 | 1 | -; - | -0.00 | +0.35 |
| - | layer-norm | tag+noise=0.4 | 7 | 2 | 1 | -; - | +0.29 | -0.02 |
| - | no-community-level | tag | 8 | 1 | 1 | -; - | +0.07 | +0.15 |
| - | no-community-level | tag+noise=0.4 | 7 | 2 | 1 | -; - | -0.01 | +0.00 |
| - | no-global-level | tag | 8 | 1 | 1 | -; - | -0.02 | +0.15 |
| - | no-global-level | tag+noise=0.4 | 7 | 2 | 1 | -; - | +0.16 | +0.00 |
| - | no-residual | tag | 8 | 1 | 1 | -; - | +0.04 | +0.35 |
| - | no-residual | tag+noise=0.4 | 7 | 2 | 1 | -; - | +0.27 | -0.02 |
| - | node-level-only | tag | 8 | 1 | 1 | -; - | +0.13 | -0.06 |
| - | node-level-only | tag+noise=0.4 | 6 | 2 | 2 | -; - | -0.07 | +0.09 |
| - | node-level-only-gate-off | tag | 8 | 1 | 1 | -; - | +0.35 | -0.06 |
| - | node-level-only-gate-off | tag+noise=0.4 | 6 | 2 | 2 | -; - | -0.30 | +0.09 |
| - | one-head | tag | 7 | 1 | 2 | -; - | +0.15 | +0.34 |
| - | one-head | tag+noise=0.4 | 7 | 2 | 1 | -; - | +0.02 | +0.08 |
| - | start-dp | tag | 8 | 1 | 1 | -; - | +0.14 | -0.14 |
| - | start-dp | tag+noise=0.4 | 6 | 2 | 2 | -; - | -0.19 | +0.08 |
| - | text-smoothed | tag | 7 | 1 | 2 | -; - | +0.38 | +0.00 |
| - | text-smoothed | tag+noise=0.4 | 7 | 2 | 1 | -; - | +0.03 | +0.09 |
| - | two-levels | tag | 8 | 1 | 1 | -; - | +0.07 | -0.19 |
| - | two-levels | tag+noise=0.4 | 7 | 2 | 1 | -; - | +0.49 | -0.02 |

## test_macro_f1 (macro-F1 in %)

**test_macro_f1**

| tag | tag | tag+noise=0.4 |
|---|---|---|
| atoms-16 | 75.29 ± 1.49 (n=9) | 65.69 ± 1.27 (n=8) |
| atoms-128 | 75.11 ± 1.46 (n=8) | 62.39 ± 1.05 (n=9) |
| depth-8 | 77.78 ± 1.66 (n=9) | 66.61 ± 1.63 (n=8) |
| depth-8-gate-off | 72.20 ± 4.47 (n=9) | 47.40 ± 10.03 (n=8) |
| full | 75.67 ± 1.24 (n=9) | 63.21 ± 1.27 (n=8) |
| gate-0.9 | 79.36 ± 1.56 (n=9) | 66.11 ± 1.10 (n=9) |
| gate-louvain | 71.85 ± 1.76 (n=9) | 55.46 ± 2.78 (n=8) |
| gate-off | 73.83 ± 2.23 (n=9) | 56.37 ± 2.03 (n=8) |
| gate-random | 48.00 ± 0.69 (n=9) | 44.87 ± 1.38 (n=8) |
| gate-top1 | 71.21 ± 1.28 (n=8) | 61.94 ± 1.73 (n=9) |
| gate-top8 | 75.25 ± 1.01 (n=8) | 63.41 ± 1.73 (n=9) |
| gcn-operator | 64.23 ± 3.01 (n=8) | 46.29 ± 4.50 (n=9) |
| layer-norm | 74.95 ± 0.69 (n=9) | 64.23 ± 1.09 (n=9) |
| no-community-level | 73.35 ± 1.19 (n=9) | 62.69 ± 1.33 (n=9) |
| no-global-level | 74.94 ± 1.23 (n=9) | 64.21 ± 0.99 (n=9) |
| no-residual | 76.11 ± 1.17 (n=9) | 64.09 ± 1.21 (n=9) |
| node-level-only | 74.49 ± 1.32 (n=9) | 63.04 ± 1.46 (n=8) |
| node-level-only-gate-off | 72.78 ± 2.22 (n=9) | 56.04 ± 1.71 (n=8) |
| one-head | 75.56 ± 0.77 (n=8) | 63.20 ± 1.53 (n=9) |
| start-dp | 74.48 ± 1.48 (n=9) | 64.86 ± 1.86 (n=8) |
| text-smoothed | 73.18 ± 2.50 (n=8) | 61.80 ± 2.29 (n=9) |
| two-levels | 73.06 ± 0.74 (n=9) | 64.73 ± 0.92 (n=9) |

## planted.gate_auc (chance that an edge inside a class has a larger gate than an edge between classes)

**planted.gate_auc**

| tag | tag | tag+noise=0.4 |
|---|---|---|
| atoms-16 | 0.86 ± 0.01 (n=9) | 0.81 ± 0.01 (n=8) |
| atoms-128 | 0.84 ± 0.01 (n=8) | 0.75 ± 0.01 (n=9) |
| depth-8 | 0.85 ± 0.01 (n=9) | 0.77 ± 0.01 (n=8) |
| depth-8-gate-off | 0.85 ± 0.01 (n=9) | 0.77 ± 0.01 (n=8) |
| full | 0.85 ± 0.01 (n=9) | 0.77 ± 0.01 (n=8) |
| gate-0.9 | 0.85 ± 0.01 (n=9) | 0.77 ± 0.01 (n=9) |
| gate-louvain | 0.60 ± 0.01 (n=9) | 0.66 ± 0.01 (n=8) |
| gate-off | 0.85 ± 0.01 (n=9) | 0.77 ± 0.01 (n=8) |
| gate-random | 0.50 ± 0.00 (n=9) | 0.50 ± 0.00 (n=8) |
| gate-top1 | 0.70 ± 0.01 (n=8) | 0.66 ± 0.01 (n=9) |
| gate-top8 | 0.85 ± 0.01 (n=8) | 0.77 ± 0.01 (n=9) |
| gcn-operator | 0.85 ± 0.01 (n=8) | 0.77 ± 0.01 (n=9) |
| layer-norm | 0.85 ± 0.01 (n=9) | 0.77 ± 0.01 (n=9) |
| no-community-level | 0.85 ± 0.01 (n=9) | 0.76 ± 0.01 (n=9) |
| no-global-level | 0.85 ± 0.01 (n=9) | 0.76 ± 0.01 (n=9) |
| no-residual | 0.85 ± 0.01 (n=9) | 0.77 ± 0.01 (n=9) |
| node-level-only | 0.85 ± 0.01 (n=9) | 0.76 ± 0.01 (n=8) |
| node-level-only-gate-off | 0.85 ± 0.01 (n=9) | 0.76 ± 0.01 (n=8) |
| one-head | 0.85 ± 0.01 (n=8) | 0.77 ± 0.01 (n=9) |
| start-dp | 0.84 ± 0.01 (n=9) | 0.80 ± 0.01 (n=8) |
| text-smoothed | 0.76 ± 0.01 (n=8) | 0.76 ± 0.01 (n=9) |
| two-levels | 0.84 ± 0.01 (n=9) | 0.79 ± 0.00 (n=9) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| fd6776493891 | tag | nhdp | gate-louvain | 2 | 1 |
| a787812dc49d | tag | nhdp | gate-random | 2 | 1 |
| 186c22afb630 | tag | nhdp | gate-top1 | 2 | 1 |
| 2cbf889e7f85 | tag | nhdp | gate-top8 | 2 | 1 |
| cf3550dc28dd | tag | nhdp | start-dp | 2 | 2 |
| ecb5d9ab159f | tag | nhdp | atoms-16 | 2 | 2 |
| d0ffab1bdf2f | tag | nhdp | atoms-128 | 2 | 2 |
| be2ecc30dda8 | tag | nhdp | text-smoothed | 2 | 2 |
| 4985926d4ce2 | tag | nhdp | node-level-only | 2 | 3 |
| 82d8891ae4d6 | tag | nhdp | node-level-only-gate-off | 2 | 3 |
| 29b9386e2f6c | tag | nhdp | gcn-operator | 2 | 3 |
| a67922d97d7d | tag | nhdp | one-head | 2 | 3 |
| fed3119b9590 | tag | nhdp | depth-8 | 8 | 4 |
| 404282efb7ba | tag | nhdp | depth-8-gate-off | 8 | 4 |
| 5062b4772e8e | tag | nhdp | full | 2 | 5 |
| 524e559db89f | tag | nhdp | gate-off | 2 | 5 |
| 5f1c19fd1202 | tag | nhdp | gate-top1 | 2 | 6 |
| 93ad6c4bc124 | tag | nhdp | gate-top8 | 2 | 6 |
| 82f9776ae4e4 | tag | nhdp | gate-0.9 | 2 | 6 |
| 8e57cdb45f28 | tag | nhdp | two-levels | 2 | 6 |
| 04dfc48cc646 | tag | nhdp | atoms-128 | 2 | 7 |
| ee6138a1e14a | tag | nhdp | text-smoothed | 2 | 7 |
| b85aaffb8f0b | tag | nhdp | no-community-level | 2 | 7 |
| 67ad7288d91a | tag | nhdp | no-global-level | 2 | 7 |
| 6b8ac818b5ee | tag | nhdp | gcn-operator | 2 | 8 |
| 0876c9d74d36 | tag | nhdp | one-head | 2 | 8 |
| 6e1de61c3748 | tag | nhdp | no-residual | 2 | 8 |
| 1bb6d00a620e | tag | nhdp | layer-norm | 2 | 8 |
| f0681411ec1d | tag+noise=0.4 | nhdp | full | 2 | 0 |
| 68417ee2116b | tag+noise=0.4 | nhdp | gate-off | 2 | 0 |
| d8c6184e4ff6 | tag+noise=0.4 | nhdp | gate-louvain | 2 | 0 |
| 9012134b4b21 | tag+noise=0.4 | nhdp | gate-random | 2 | 0 |
| d9ff937728de | tag+noise=0.4 | nhdp | gate-0.9 | 2 | 1 |
| 9ed0f2d81bc0 | tag+noise=0.4 | nhdp | two-levels | 2 | 1 |
| 62a47ff12f82 | tag+noise=0.4 | nhdp | start-dp | 2 | 1 |
| 081206e637d7 | tag+noise=0.4 | nhdp | atoms-16 | 2 | 1 |
| 7a24d6e74e44 | tag+noise=0.4 | nhdp | no-community-level | 2 | 2 |
| 53883fe482df | tag+noise=0.4 | nhdp | no-global-level | 2 | 2 |
| 685ec2ea7b2f | tag+noise=0.4 | nhdp | node-level-only | 2 | 2 |
| 37359a958aa1 | tag+noise=0.4 | nhdp | node-level-only-gate-off | 2 | 2 |
| 9a33ced20085 | tag+noise=0.4 | nhdp | no-residual | 2 | 3 |
| 0af118e0b5ae | tag+noise=0.4 | nhdp | layer-norm | 2 | 3 |
| 462c9a658e19 | tag+noise=0.4 | nhdp | depth-8 | 8 | 3 |
| 5cbf6dfbf28c | tag+noise=0.4 | nhdp | depth-8-gate-off | 8 | 3 |
| 6dc25b400fca | tag+noise=0.4 | nhdp | gate-louvain | 2 | 5 |
| 80d71f3b0566 | tag+noise=0.4 | nhdp | gate-random | 2 | 5 |
| fb8a09f2d64c | tag+noise=0.4 | nhdp | gate-top1 | 2 | 5 |
| f5871378c4b0 | tag+noise=0.4 | nhdp | gate-top8 | 2 | 5 |
| 0bb91864d4bc | tag+noise=0.4 | nhdp | start-dp | 2 | 6 |
| b8a664b09777 | tag+noise=0.4 | nhdp | atoms-16 | 2 | 6 |
| 28900e9b2400 | tag+noise=0.4 | nhdp | atoms-128 | 2 | 6 |
| 5e17083777f5 | tag+noise=0.4 | nhdp | text-smoothed | 2 | 6 |
| 2a9f65c32716 | tag+noise=0.4 | nhdp | node-level-only | 2 | 7 |
| 80965d538eed | tag+noise=0.4 | nhdp | node-level-only-gate-off | 2 | 7 |
| e082eae54cef | tag+noise=0.4 | nhdp | gcn-operator | 2 | 7 |
| 7cbad811ae0b | tag+noise=0.4 | nhdp | one-head | 2 | 7 |
| 24f1f610cc5f | tag+noise=0.4 | nhdp | depth-8 | 8 | 8 |
| 5ea7f873a1c0 | tag+noise=0.4 | nhdp | depth-8-gate-off | 8 | 8 |
| ff1d7fac39cf | tag+noise=0.4 | nhdp | full | 2 | 9 |
| 078c7520d1f0 | tag+noise=0.4 | nhdp | gate-off | 2 | 9 |
