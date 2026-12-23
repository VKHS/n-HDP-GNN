# tag_design

Sweep `configs/tag_design.toml`: 440 runs expected, 395 completed, 0 failed, 45 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: c7a4e0a78fc653ae705f0b8ec15ecd647fa6e1ae

## test (accuracy in %)

**test**

| tag | tag | tag+noise=0.4 |
|---|---|---|
| atoms-16 | 76.21 ± 1.40 (n=9) | 66.86 ± 1.23 (n=8) |
| atoms-128 | 76.31 ± 1.16 (n=9) | 63.80 ± 1.14 (n=9) |
| depth-8 | 79.05 ± 1.43 (n=10) | 67.21 ± 1.85 (n=9) |
| depth-8-gate-off | 73.38 ± 4.42 (n=9) | 51.09 ± 6.91 (n=8) |
| full | 76.68 ± 1.13 (n=9) | 64.40 ± 1.05 (n=9) |
| gate-0.9 | 80.24 ± 1.37 (n=9) | 67.34 ± 0.94 (n=10) |
| gate-louvain | 73.12 ± 1.35 (n=10) | 56.64 ± 2.08 (n=9) |
| gate-off | 74.69 ± 2.06 (n=9) | 58.05 ± 2.14 (n=8) |
| gate-random | 48.98 ± 0.82 (n=9) | 45.89 ± 1.51 (n=8) |
| gate-top1 | 72.39 ± 1.20 (n=9) | 63.04 ± 1.72 (n=9) |
| gate-top8 | 76.15 ± 0.95 (n=8) | 64.61 ± 1.62 (n=9) |
| gcn-operator | 64.40 ± 2.91 (n=9) | 47.52 ± 4.04 (n=9) |
| layer-norm | 76.10 ± 0.71 (n=9) | 65.69 ± 1.01 (n=9) |
| no-community-level | 74.49 ± 1.09 (n=9) | 64.32 ± 1.19 (n=10) |
| no-global-level | 76.05 ± 1.21 (n=9) | 65.49 ± 0.81 (n=9) |
| no-residual | 76.78 ± 1.25 (n=9) | 65.07 ± 1.08 (n=10) |
| node-level-only | 75.40 ± 1.10 (n=10) | 64.18 ± 1.18 (n=9) |
| node-level-only-gate-off | 73.95 ± 1.96 (n=9) | 57.32 ± 1.61 (n=8) |
| one-head | 76.44 ± 0.85 (n=8) | 64.62 ± 1.16 (n=9) |
| start-dp | 75.70 ± 1.26 (n=10) | 66.16 ± 1.80 (n=9) |
| text-smoothed | 74.19 ± 2.21 (n=8) | 63.06 ± 2.09 (n=9) |
| two-levels | 74.05 ± 0.74 (n=9) | 65.72 ± 1.03 (n=9) |

**Paired comparison with full** -- test

Row minus full, in points, over the seeds both completed: mean difference [95% t-interval], Cohen's d_z, seeds above / equal / below. Then the p-values: paired t-test, Holm-adjusted over the 42 comparisons of this table, and the raw two-sided Wilcoxon signed-rank test. With 9 pairs the smallest possible Wilcoxon p-value is 0.0039.

| tag | tag | tag+noise=0.4 |
|---|---|---|
| atoms-16 | -0.36 [-1.14, +0.42], d -0.39, 3/0/5 ‡ | +2.33 [+1.23, +3.44], d +1.95, 7/0/0 ‡ |
| atoms-128 | -0.07 [-1.28, +1.14], d -0.05, 4/0/4 ‡ | -0.43 [-1.09, +0.24], d -0.54, 2/0/6 ‡ |
| depth-8 | +2.72 [+1.32, +4.12], d +1.50, 8/0/1 ‡ | +2.61 [+1.01, +4.21], d +1.36, 8/0/0 ‡ |
| depth-8-gate-off | -3.41 [-9.10, +2.28], d -0.50, 4/0/4 ‡ | -14.00 [-22.43, -5.57], d -1.54, 0/0/7 ‡ |
| gate-0.9 | +3.99 [+3.16, +4.83], d +4.00, 8/0/0 ‡ | +2.98 [+2.01, +3.94], d +2.38, 9/0/0 ‡ |
| gate-louvain | -3.35 [-4.38, -2.33], d -2.51, 0/0/9 ‡ | -7.58 [-9.90, -5.26], d -2.73, 0/0/8 ‡ |
| gate-off | -1.99 [-3.75, -0.23], d -0.87, 2/0/7 | -6.51 [-8.49, -4.53], d -2.75, 0/0/8 ‡ |
| gate-random | -27.50 [-29.24, -25.76], d -13.21, 0/0/8 ‡ | -18.47 [-20.64, -16.29], d -7.84, 0/0/7 ‡ |
| gate-top1 | -4.05 [-4.79, -3.30], d -4.54, 0/0/8 ‡ | -1.36 [-2.89, +0.17], d -0.74, 1/0/7 ‡ |
| gate-top8 | -0.15 [-1.23, +0.93], d -0.13, 4/0/3 ‡ | +0.26 [-1.03, +1.54], d +0.17, 6/0/2 ‡ |
| gcn-operator | -12.20 [-16.08, -8.33], d -2.63, 0/0/8 ‡ | -17.69 [-21.21, -14.16], d -4.19, 0/0/8 ‡ |
| layer-norm | -0.93 [-1.52, -0.33], d -1.31, 1/0/7 ‡ | +1.47 [+0.77, +2.17], d +1.75, 8/0/0 ‡ |
| no-community-level | -2.26 [-2.66, -1.86], d -4.68, 0/0/8 ‡ | -0.20 [-0.98, +0.58], d -0.20, 2/0/7 ‡ |
| no-global-level | -0.79 [-1.42, -0.17], d -1.06, 0/0/8 ‡ | +1.14 [+0.50, +1.78], d +1.49, 7/0/1 ‡ |
| no-residual | -0.21 [-1.32, +0.90], d -0.16, 4/0/4 ‡ | +0.63 [-0.26, +1.51], d +0.54, 7/0/2 ‡ |
| node-level-only | -1.16 [-1.75, -0.57], d -1.52, 0/0/9 ‡ | -0.27 [-1.02, +0.48], d -0.30, 3/0/5 ‡ |
| node-level-only-gate-off | -2.33 [-4.17, -0.48], d -1.05, 0/0/8 ‡ | -7.11 [-9.05, -5.18], d -3.40, 0/0/7 ‡ |
| one-head | -0.42 [-1.38, +0.53], d -0.41, 3/0/4 ‡ | +0.10 [-0.85, +1.05], d +0.09, 4/0/4 ‡ |
| start-dp | -0.82 [-1.63, -0.01], d -0.78, 2/0/7 ‡ | +1.66 [+0.11, +3.20], d +0.90, 6/0/2 ‡ |
| text-smoothed | -2.10 [-3.85, -0.36], d -1.12, 1/0/6 ‡ | -1.30 [-3.55, +0.94], d -0.49, 4/0/4 ‡ |
| two-levels | -2.37 [-3.52, -1.23], d -1.73, 0/0/8 ‡ | +1.49 [+0.13, +2.85], d +0.91, 7/0/1 ‡ |

| tag | tag | tag+noise=0.4 |
|---|---|---|
| atoms-16 | 1 / 0.383 ‡ | 0.0548 / 0.0156 ‡ |
| atoms-128 | 1 / 0.742 ‡ | 1 / 0.242 ‡ |
| depth-8 | 0.0546 / 0.00781 ‡ | 0.149 / 0.00781 ‡ |
| depth-8-gate-off | 1 / 0.383 ‡ | 0.153 / 0.0156 ‡ |
| gate-0.9 | 0.000349 / 0.00781 ‡ | 0.00343 / 0.00391 ‡ |
| gate-louvain | 0.00242 / 0.00391 ‡ | 0.00365 / 0.00781 ‡ |
| gate-off | 0.565 / 0.0391 | 0.0036 / 0.00781 ‡ |
| gate-random | 1.08e-07 / 0.00781 ‡ | 3.36e-05 / 0.0156 ‡ |
| gate-top1 | 0.000157 / 0.00781 ‡ | 1 / 0.0547 ‡ |
| gate-top8 | 1 / 0.812 ‡ | 1 / 0.383 ‡ |
| gcn-operator | 0.00445 / 0.00781 ‡ | 0.000263 / 0.00781 ‡ |
| layer-norm | 0.17 / 0.0156 ‡ | 0.0504 / 0.00781 ‡ |
| no-community-level | 0.000132 / 0.00781 ‡ | 1 / 0.203 ‡ |
| no-global-level | 0.425 / 0.00781 ‡ | 0.0975 / 0.0156 ‡ |
| no-residual | 1 / 0.641 ‡ | 1 / 0.164 ‡ |
| node-level-only | 0.0525 / 0.00391 ‡ | 1 / 0.461 ‡ |
| node-level-only-gate-off | 0.425 / 0.00781 ‡ | 0.0036 / 0.0156 ‡ |
| one-head | 1 / 0.219 ‡ | 1 / 0.945 ‡ |
| start-dp | 0.705 / 0.0742 ‡ | 0.623 / 0.0781 ‡ |
| text-smoothed | 0.485 / 0.0469 ‡ | 1 / 0.461 ‡ |
| two-levels | 0.0509 / 0.00781 ‡ | 0.616 / 0.0156 ‡ |

‡ Seeds left out of the pair because one of the two runs failed or is missing. *Shift*: the mean over the paired seeds minus the mean over all completed seeds, for the row and for full; a large shift means the comparison rests on unrepresentative seeds.

| group | row | column | pairs | seeds only the row has | seeds only the reference has | failed (row; reference) | shift of the row | shift of the reference |
|---|---|---|---|---|---|---|---|---|
| - | atoms-16 | tag | 8 | 1 | 1 | -; - | -0.04 | -0.14 |
| - | atoms-16 | tag+noise=0.4 | 7 | 1 | 2 | -; - | -0.12 | +0.02 |
| - | atoms-128 | tag | 8 | 1 | 1 | -; - | +0.15 | -0.14 |
| - | atoms-128 | tag+noise=0.4 | 8 | 1 | 1 | -; - | +0.23 | +0.06 |
| - | depth-8 | tag | 9 | 1 | 0 | -; - | +0.34 | +0.00 |
| - | depth-8 | tag+noise=0.4 | 8 | 1 | 1 | -; - | -0.24 | -0.04 |
| - | depth-8-gate-off | tag | 8 | 1 | 1 | -; - | -0.31 | -0.20 |
| - | depth-8-gate-off | tag+noise=0.4 | 7 | 1 | 2 | -; - | -0.42 | +0.27 |
| - | gate-0.9 | tag | 8 | 1 | 1 | -; - | +0.24 | -0.19 |
| - | gate-0.9 | tag+noise=0.4 | 9 | 1 | 0 | -; - | +0.03 | +0.00 |
| - | gate-louvain | tag | 9 | 1 | 0 | -; - | +0.21 | +0.00 |
| - | gate-louvain | tag+noise=0.4 | 8 | 1 | 1 | -; - | +0.34 | +0.16 |
| - | gate-off | tag+noise=0.4 | 8 | 0 | 1 | -; - | +0.00 | +0.16 |
| - | gate-random | tag | 8 | 1 | 1 | -; - | +0.14 | -0.05 |
| - | gate-random | tag+noise=0.4 | 7 | 1 | 2 | -; - | +0.10 | +0.06 |
| - | gate-top1 | tag | 8 | 1 | 1 | -; - | +0.19 | -0.05 |
| - | gate-top1 | tag+noise=0.4 | 8 | 1 | 1 | -; - | -0.12 | -0.11 |
| - | gate-top8 | tag | 7 | 1 | 2 | -; - | +0.11 | -0.27 |
| - | gate-top8 | tag+noise=0.4 | 8 | 1 | 1 | -; - | -0.07 | -0.11 |
| - | gcn-operator | tag | 8 | 1 | 1 | -; - | +0.01 | -0.06 |
| - | gcn-operator | tag+noise=0.4 | 8 | 1 | 1 | -; - | -0.77 | +0.05 |
| - | layer-norm | tag | 8 | 1 | 1 | -; - | -0.00 | +0.35 |
| - | layer-norm | tag+noise=0.4 | 8 | 1 | 1 | -; - | +0.13 | -0.04 |
| - | no-community-level | tag | 8 | 1 | 1 | -; - | +0.07 | +0.15 |
| - | no-community-level | tag+noise=0.4 | 9 | 1 | 0 | -; - | -0.12 | +0.00 |
| - | no-global-level | tag | 8 | 1 | 1 | -; - | -0.02 | +0.15 |
| - | no-global-level | tag+noise=0.4 | 8 | 1 | 1 | -; - | +0.03 | -0.02 |
| - | no-residual | tag | 8 | 1 | 1 | -; - | +0.04 | +0.35 |
| - | no-residual | tag+noise=0.4 | 9 | 1 | 0 | -; - | -0.05 | +0.00 |
| - | node-level-only | tag | 9 | 1 | 0 | -; - | +0.11 | +0.00 |
| - | node-level-only | tag+noise=0.4 | 8 | 1 | 1 | -; - | -0.07 | -0.02 |
| - | node-level-only-gate-off | tag | 8 | 1 | 1 | -; - | +0.35 | -0.06 |
| - | node-level-only-gate-off | tag+noise=0.4 | 7 | 1 | 2 | -; - | -0.00 | +0.03 |
| - | one-head | tag | 7 | 1 | 2 | -; - | +0.15 | +0.34 |
| - | one-head | tag+noise=0.4 | 8 | 1 | 1 | -; - | -0.08 | +0.05 |
| - | start-dp | tag | 9 | 1 | 0 | -; - | +0.15 | +0.00 |
| - | start-dp | tag+noise=0.4 | 8 | 1 | 1 | -; - | -0.15 | -0.04 |
| - | text-smoothed | tag | 7 | 1 | 2 | -; - | +0.38 | +0.00 |
| - | text-smoothed | tag+noise=0.4 | 8 | 1 | 1 | -; - | +0.09 | +0.06 |
| - | two-levels | tag | 8 | 1 | 1 | -; - | +0.07 | -0.19 |
| - | two-levels | tag+noise=0.4 | 8 | 1 | 1 | -; - | +0.12 | -0.04 |

## test_macro_f1 (macro-F1 in %)

**test_macro_f1**

| tag | tag | tag+noise=0.4 |
|---|---|---|
| atoms-16 | 75.29 ± 1.49 (n=9) | 65.69 ± 1.27 (n=8) |
| atoms-128 | 75.39 ± 1.41 (n=9) | 62.39 ± 1.05 (n=9) |
| depth-8 | 78.09 ± 1.62 (n=10) | 66.07 ± 1.88 (n=9) |
| depth-8-gate-off | 72.20 ± 4.47 (n=9) | 47.40 ± 10.03 (n=8) |
| full | 75.67 ± 1.24 (n=9) | 63.03 ± 1.16 (n=9) |
| gate-0.9 | 79.36 ± 1.56 (n=9) | 66.00 ± 1.00 (n=10) |
| gate-louvain | 71.96 ± 1.57 (n=10) | 55.35 ± 2.41 (n=9) |
| gate-off | 73.83 ± 2.23 (n=9) | 56.37 ± 2.03 (n=8) |
| gate-random | 48.00 ± 0.69 (n=9) | 44.87 ± 1.38 (n=8) |
| gate-top1 | 71.29 ± 1.12 (n=9) | 61.94 ± 1.73 (n=9) |
| gate-top8 | 75.25 ± 1.01 (n=8) | 63.41 ± 1.73 (n=9) |
| gcn-operator | 64.60 ± 2.73 (n=9) | 46.29 ± 4.50 (n=9) |
| layer-norm | 74.95 ± 0.69 (n=9) | 64.23 ± 1.09 (n=9) |
| no-community-level | 73.35 ± 1.19 (n=9) | 62.92 ± 1.27 (n=10) |
| no-global-level | 74.94 ± 1.23 (n=9) | 64.21 ± 0.99 (n=9) |
| no-residual | 76.11 ± 1.17 (n=9) | 63.87 ± 1.17 (n=10) |
| node-level-only | 74.47 ± 1.16 (n=10) | 62.98 ± 1.26 (n=9) |
| node-level-only-gate-off | 72.78 ± 2.22 (n=9) | 56.04 ± 1.71 (n=8) |
| one-head | 75.56 ± 0.77 (n=8) | 63.20 ± 1.53 (n=9) |
| start-dp | 74.75 ± 1.43 (n=10) | 65.11 ± 1.70 (n=9) |
| text-smoothed | 73.18 ± 2.50 (n=8) | 61.80 ± 2.29 (n=9) |
| two-levels | 73.06 ± 0.74 (n=9) | 64.73 ± 0.92 (n=9) |

## planted.gate_auc (chance that an edge inside a class has a larger gate than an edge between classes)

**planted.gate_auc**

| tag | tag | tag+noise=0.4 |
|---|---|---|
| atoms-16 | 0.86 ± 0.01 (n=9) | 0.81 ± 0.01 (n=8) |
| atoms-128 | 0.84 ± 0.01 (n=9) | 0.75 ± 0.01 (n=9) |
| depth-8 | 0.85 ± 0.01 (n=10) | 0.77 ± 0.01 (n=9) |
| depth-8-gate-off | 0.85 ± 0.01 (n=9) | 0.77 ± 0.01 (n=8) |
| full | 0.85 ± 0.01 (n=9) | 0.77 ± 0.01 (n=9) |
| gate-0.9 | 0.85 ± 0.01 (n=9) | 0.77 ± 0.01 (n=10) |
| gate-louvain | 0.60 ± 0.00 (n=10) | 0.66 ± 0.01 (n=9) |
| gate-off | 0.85 ± 0.01 (n=9) | 0.77 ± 0.01 (n=8) |
| gate-random | 0.50 ± 0.00 (n=9) | 0.50 ± 0.00 (n=8) |
| gate-top1 | 0.70 ± 0.01 (n=9) | 0.66 ± 0.01 (n=9) |
| gate-top8 | 0.85 ± 0.01 (n=8) | 0.77 ± 0.01 (n=9) |
| gcn-operator | 0.85 ± 0.01 (n=9) | 0.77 ± 0.01 (n=9) |
| layer-norm | 0.85 ± 0.01 (n=9) | 0.77 ± 0.01 (n=9) |
| no-community-level | 0.85 ± 0.01 (n=9) | 0.77 ± 0.01 (n=10) |
| no-global-level | 0.85 ± 0.01 (n=9) | 0.76 ± 0.01 (n=9) |
| no-residual | 0.85 ± 0.01 (n=9) | 0.77 ± 0.01 (n=10) |
| node-level-only | 0.85 ± 0.01 (n=10) | 0.76 ± 0.01 (n=9) |
| node-level-only-gate-off | 0.85 ± 0.01 (n=9) | 0.76 ± 0.01 (n=8) |
| one-head | 0.85 ± 0.01 (n=8) | 0.77 ± 0.01 (n=9) |
| start-dp | 0.84 ± 0.01 (n=10) | 0.80 ± 0.01 (n=9) |
| text-smoothed | 0.76 ± 0.01 (n=8) | 0.76 ± 0.01 (n=9) |
| two-levels | 0.84 ± 0.01 (n=9) | 0.79 ± 0.00 (n=9) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| a787812dc49d | tag | nhdp | gate-random | 2 | 1 |
| 186c22afb630 | tag | nhdp | gate-top1 | 2 | 1 |
| 2cbf889e7f85 | tag | nhdp | gate-top8 | 2 | 1 |
| ecb5d9ab159f | tag | nhdp | atoms-16 | 2 | 2 |
| d0ffab1bdf2f | tag | nhdp | atoms-128 | 2 | 2 |
| be2ecc30dda8 | tag | nhdp | text-smoothed | 2 | 2 |
| 82d8891ae4d6 | tag | nhdp | node-level-only-gate-off | 2 | 3 |
| 29b9386e2f6c | tag | nhdp | gcn-operator | 2 | 3 |
| a67922d97d7d | tag | nhdp | one-head | 2 | 3 |
| 404282efb7ba | tag | nhdp | depth-8-gate-off | 8 | 4 |
| 5062b4772e8e | tag | nhdp | full | 2 | 5 |
| 524e559db89f | tag | nhdp | gate-off | 2 | 5 |
| 93ad6c4bc124 | tag | nhdp | gate-top8 | 2 | 6 |
| 82f9776ae4e4 | tag | nhdp | gate-0.9 | 2 | 6 |
| 8e57cdb45f28 | tag | nhdp | two-levels | 2 | 6 |
| ee6138a1e14a | tag | nhdp | text-smoothed | 2 | 7 |
| b85aaffb8f0b | tag | nhdp | no-community-level | 2 | 7 |
| 67ad7288d91a | tag | nhdp | no-global-level | 2 | 7 |
| 0876c9d74d36 | tag | nhdp | one-head | 2 | 8 |
| 6e1de61c3748 | tag | nhdp | no-residual | 2 | 8 |
| 1bb6d00a620e | tag | nhdp | layer-norm | 2 | 8 |
| 68417ee2116b | tag+noise=0.4 | nhdp | gate-off | 2 | 0 |
| d8c6184e4ff6 | tag+noise=0.4 | nhdp | gate-louvain | 2 | 0 |
| 9012134b4b21 | tag+noise=0.4 | nhdp | gate-random | 2 | 0 |
| 9ed0f2d81bc0 | tag+noise=0.4 | nhdp | two-levels | 2 | 1 |
| 62a47ff12f82 | tag+noise=0.4 | nhdp | start-dp | 2 | 1 |
| 081206e637d7 | tag+noise=0.4 | nhdp | atoms-16 | 2 | 1 |
| 53883fe482df | tag+noise=0.4 | nhdp | no-global-level | 2 | 2 |
| 685ec2ea7b2f | tag+noise=0.4 | nhdp | node-level-only | 2 | 2 |
| 37359a958aa1 | tag+noise=0.4 | nhdp | node-level-only-gate-off | 2 | 2 |
| 0af118e0b5ae | tag+noise=0.4 | nhdp | layer-norm | 2 | 3 |
| 462c9a658e19 | tag+noise=0.4 | nhdp | depth-8 | 8 | 3 |
| 5cbf6dfbf28c | tag+noise=0.4 | nhdp | depth-8-gate-off | 8 | 3 |
| 80d71f3b0566 | tag+noise=0.4 | nhdp | gate-random | 2 | 5 |
| fb8a09f2d64c | tag+noise=0.4 | nhdp | gate-top1 | 2 | 5 |
| f5871378c4b0 | tag+noise=0.4 | nhdp | gate-top8 | 2 | 5 |
| b8a664b09777 | tag+noise=0.4 | nhdp | atoms-16 | 2 | 6 |
| 28900e9b2400 | tag+noise=0.4 | nhdp | atoms-128 | 2 | 6 |
| 5e17083777f5 | tag+noise=0.4 | nhdp | text-smoothed | 2 | 6 |
| 80965d538eed | tag+noise=0.4 | nhdp | node-level-only-gate-off | 2 | 7 |
| e082eae54cef | tag+noise=0.4 | nhdp | gcn-operator | 2 | 7 |
| 7cbad811ae0b | tag+noise=0.4 | nhdp | one-head | 2 | 7 |
| 5ea7f873a1c0 | tag+noise=0.4 | nhdp | depth-8-gate-off | 8 | 8 |
| ff1d7fac39cf | tag+noise=0.4 | nhdp | full | 2 | 9 |
| 078c7520d1f0 | tag+noise=0.4 | nhdp | gate-off | 2 | 9 |
