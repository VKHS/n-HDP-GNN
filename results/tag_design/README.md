# tag_design

Sweep `configs/tag_design.toml`: 440 runs expected, 425 completed, 0 failed, 15 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: c7a4e0a78fc653ae705f0b8ec15ecd647fa6e1ae

## test (accuracy in %)

**test**

| tag | tag | tag+noise=0.4 |
|---|---|---|
| atoms-16 | 76.21 ± 1.40 (n=9) | 66.75 ± 1.09 (n=9) |
| atoms-128 | 76.63 ± 1.26 (n=10) | 63.98 ± 1.08 (n=10) |
| depth-8 | 79.05 ± 1.43 (n=10) | 67.02 ± 1.68 (n=10) |
| depth-8-gate-off | 73.38 ± 4.42 (n=9) | 51.27 ± 5.96 (n=9) |
| full | 76.54 ± 1.04 (n=10) | 64.49 ± 0.94 (n=10) |
| gate-0.9 | 80.31 ± 1.21 (n=10) | 67.34 ± 0.94 (n=10) |
| gate-louvain | 73.12 ± 1.35 (n=10) | 56.80 ± 1.86 (n=10) |
| gate-off | 74.54 ± 1.84 (n=10) | 58.40 ± 2.01 (n=9) |
| gate-random | 48.98 ± 0.82 (n=9) | 45.99 ± 1.32 (n=9) |
| gate-top1 | 72.26 ± 1.10 (n=10) | 63.15 ± 1.53 (n=10) |
| gate-top8 | 76.13 ± 0.82 (n=9) | 64.65 ± 1.43 (n=10) |
| gcn-operator | 64.40 ± 2.55 (n=10) | 48.20 ± 3.86 (n=10) |
| layer-norm | 75.89 ± 0.78 (n=10) | 65.69 ± 1.01 (n=9) |
| no-community-level | 74.57 ± 0.98 (n=10) | 64.32 ± 1.19 (n=10) |
| no-global-level | 76.00 ± 1.07 (n=10) | 65.49 ± 0.81 (n=9) |
| no-residual | 76.71 ± 1.11 (n=10) | 65.07 ± 1.08 (n=10) |
| node-level-only | 75.40 ± 1.10 (n=10) | 64.53 ± 1.31 (n=10) |
| node-level-only-gate-off | 73.95 ± 1.96 (n=9) | 57.93 ± 1.97 (n=9) |
| one-head | 76.37 ± 0.75 (n=9) | 64.63 ± 1.02 (n=10) |
| start-dp | 75.70 ± 1.26 (n=10) | 66.35 ± 1.64 (n=10) |
| text-smoothed | 74.61 ± 2.13 (n=9) | 62.90 ± 1.87 (n=10) |
| two-levels | 74.07 ± 0.65 (n=10) | 65.72 ± 1.03 (n=9) |

**Paired comparison with full** -- test

Row minus full, in points, over the seeds both completed: mean difference [95% t-interval], Cohen's d_z, seeds above / equal / below. Then the p-values: paired t-test, Holm-adjusted over the 42 comparisons of this table, and the raw two-sided Wilcoxon signed-rank test. With 10 pairs the smallest possible Wilcoxon p-value is 0.002.

| tag | tag | tag+noise=0.4 |
|---|---|---|
| atoms-16 | -0.18 [-0.97, +0.61], d -0.18, 4/0/5 ‡ | +2.20 [+1.34, +3.06], d +1.97, 9/0/0 ‡ |
| atoms-128 | +0.10 [-0.90, +1.10], d +0.07, 5/0/5 | -0.51 [-1.50, +0.48], d -0.37, 3/0/7 |
| depth-8 | +2.52 [+1.21, +3.82], d +1.37, 9/0/1 | +2.54 [+1.21, +3.86], d +1.37, 10/0/0 |
| depth-8-gate-off | -2.97 [-7.97, +2.03], d -0.46, 5/0/4 ‡ | -13.47 [-19.60, -7.35], d -1.69, 0/0/9 ‡ |
| gate-0.9 | +3.77 [+3.05, +4.49], d +3.75, 10/0/0 | +2.85 [+1.96, +3.74], d +2.29, 10/0/0 |
| gate-louvain | -3.42 [-4.33, -2.51], d -2.68, 0/0/10 | -7.69 [-9.76, -5.61], d -2.65, 0/0/10 |
| gate-off | -1.99 [-3.54, -0.45], d -0.92, 2/0/8 | -6.24 [-8.05, -4.43], d -2.65, 0/0/9 ‡ |
| gate-random | -27.50 [-28.99, -26.00], d -14.11, 0/0/9 ‡ | -18.41 [-20.14, -16.68], d -8.18, 0/0/9 ‡ |
| gate-top1 | -4.28 [-5.00, -3.56], d -4.27, 0/0/10 | -1.34 [-2.50, -0.19], d -0.83, 1/0/9 |
| gate-top8 | -0.23 [-1.05, +0.60], d -0.21, 5/0/4 ‡ | +0.16 [-0.82, +1.14], d +0.12, 6/0/4 |
| gcn-operator | -12.14 [-15.08, -9.20], d -2.95, 0/0/10 | -16.29 [-19.70, -12.88], d -3.42, 0/0/10 |
| layer-norm | -0.64 [-1.27, -0.01], d -0.73, 3/0/7 | +1.23 [+0.41, +2.05], d +1.15, 8/0/1 ‡ |
| no-community-level | -1.96 [-2.54, -1.39], d -2.44, 0/0/10 | -0.17 [-0.86, +0.51], d -0.18, 3/0/7 |
| no-global-level | -0.54 [-1.17, +0.09], d -0.61, 1/1/8 | +1.01 [+0.38, +1.64], d +1.23, 7/0/2 ‡ |
| no-residual | +0.18 [-0.86, +1.21], d +0.12, 6/0/4 | +0.58 [-0.20, +1.36], d +0.53, 8/0/2 |
| node-level-only | -1.14 [-1.65, -0.62], d -1.56, 0/0/10 | +0.04 [-0.93, +1.02], d +0.03, 4/0/6 |
| node-level-only-gate-off | -2.52 [-4.18, -0.87], d -1.18, 0/0/9 ‡ | -6.61 [-8.60, -4.62], d -2.55, 0/0/9 ‡ |
| one-head | -0.46 [-1.21, +0.28], d -0.48, 4/0/5 ‡ | +0.14 [-0.59, +0.87], d +0.14, 5/0/5 |
| start-dp | -0.83 [-1.54, -0.13], d -0.84, 2/0/8 | +1.87 [+0.64, +3.09], d +1.09, 8/0/2 |
| text-smoothed | -2.04 [-3.51, -0.58], d -1.08, 2/0/7 ‡ | -1.58 [-3.33, +0.16], d -0.65, 4/0/6 |
| two-levels | -2.47 [-3.42, -1.52], d -1.85, 0/0/10 | +1.26 [-0.03, +2.54], d +0.75, 7/0/2 ‡ |

| tag | tag | tag+noise=0.4 |
|---|---|---|
| atoms-16 | 1 / 0.734 ‡ | 0.0104 / 0.00391 ‡ |
| atoms-128 | 1 / 1 | 1 / 0.311 |
| depth-8 | 0.0484 / 0.00391 | 0.0484 / 0.00195 |
| depth-8-gate-off | 1 / 0.496 ‡ | 0.026 / 0.00391 ‡ |
| gate-0.9 | 3.3e-05 / 0.00195 | 0.00154 / 0.00195 |
| gate-louvain | 0.000503 / 0.00195 | 0.000532 / 0.00195 |
| gate-off | 0.323 / 0.0195 | 0.00149 / 0.00391 ‡ |
| gate-random | 4.48e-09 / 0.00391 ‡ | 3.34e-07 / 0.00391 ‡ |
| gate-top1 | 1.13e-05 / 0.00195 | 0.467 / 0.0273 |
| gate-top8 | 1 / 0.652 ‡ | 1 / 0.492 |
| gcn-operator | 0.000234 / 0.00195 | 7.05e-05 / 0.00195 |
| layer-norm | 0.75 / 0.0645 | 0.183 / 0.0117 ‡ |
| no-community-level | 0.001 / 0.00195 | 1 / 0.232 |
| no-global-level | 1 / 0.0742 | 0.15 / 0.0195 ‡ |
| no-residual | 1 / 0.77 | 1 / 0.105 |
| node-level-only | 0.0225 / 0.00195 | 1 / 0.695 |
| node-level-only-gate-off | 0.171 / 0.00391 ‡ | 0.00187 / 0.00391 ‡ |
| one-head | 1 / 0.164 ‡ | 1 / 1 |
| start-dp | 0.467 / 0.0371 | 0.17 / 0.0195 |
| text-smoothed | 0.243 / 0.0273 ‡ | 0.989 / 0.131 |
| two-levels | 0.00722 / 0.00195 | 0.819 / 0.0547 ‡ |

‡ Seeds left out of the pair because one of the two runs failed or is missing. *Shift*: the mean over the paired seeds minus the mean over all completed seeds, for the row and for full; a large shift means the comparison rests on unrepresentative seeds.

| group | row | column | pairs | seeds only the row has | seeds only the reference has | failed (row; reference) | shift of the row | shift of the reference |
|---|---|---|---|---|---|---|---|---|
| - | atoms-16 | tag | 9 | 0 | 1 | -; - | +0.00 | -0.14 |
| - | atoms-16 | tag+noise=0.4 | 9 | 0 | 1 | -; - | +0.00 | +0.06 |
| - | depth-8-gate-off | tag | 9 | 0 | 1 | -; - | +0.00 | -0.19 |
| - | depth-8-gate-off | tag+noise=0.4 | 9 | 0 | 1 | -; - | +0.00 | +0.25 |
| - | gate-off | tag+noise=0.4 | 9 | 0 | 1 | -; - | +0.00 | +0.16 |
| - | gate-random | tag | 9 | 0 | 1 | -; - | +0.00 | -0.06 |
| - | gate-random | tag+noise=0.4 | 9 | 0 | 1 | -; - | +0.00 | -0.09 |
| - | gate-top8 | tag | 9 | 0 | 1 | -; - | +0.00 | -0.18 |
| - | layer-norm | tag+noise=0.4 | 9 | 0 | 1 | -; - | +0.00 | -0.02 |
| - | no-global-level | tag+noise=0.4 | 9 | 0 | 1 | -; - | +0.00 | -0.01 |
| - | node-level-only-gate-off | tag | 9 | 0 | 1 | -; - | +0.00 | -0.07 |
| - | node-level-only-gate-off | tag+noise=0.4 | 9 | 0 | 1 | -; - | +0.00 | +0.05 |
| - | one-head | tag | 9 | 0 | 1 | -; - | +0.00 | +0.30 |
| - | text-smoothed | tag | 9 | 0 | 1 | -; - | +0.00 | +0.11 |
| - | two-levels | tag+noise=0.4 | 9 | 0 | 1 | -; - | +0.00 | -0.02 |

## test_macro_f1 (macro-F1 in %)

**test_macro_f1**

| tag | tag | tag+noise=0.4 |
|---|---|---|
| atoms-16 | 75.29 ± 1.49 (n=9) | 65.58 ± 1.12 (n=9) |
| atoms-128 | 75.63 ± 1.36 (n=10) | 62.61 ± 1.04 (n=10) |
| depth-8 | 78.09 ± 1.62 (n=10) | 65.82 ± 1.74 (n=10) |
| depth-8-gate-off | 72.20 ± 4.47 (n=9) | 47.88 ± 8.70 (n=9) |
| full | 75.51 ± 1.15 (n=10) | 63.21 ± 1.09 (n=10) |
| gate-0.9 | 79.41 ± 1.37 (n=10) | 66.00 ± 1.00 (n=10) |
| gate-louvain | 71.96 ± 1.57 (n=10) | 55.59 ± 2.19 (n=10) |
| gate-off | 73.64 ± 2.00 (n=10) | 56.66 ± 1.87 (n=9) |
| gate-random | 48.00 ± 0.69 (n=9) | 45.11 ± 1.31 (n=9) |
| gate-top1 | 71.14 ± 1.04 (n=10) | 61.96 ± 1.51 (n=10) |
| gate-top8 | 75.17 ± 0.89 (n=9) | 63.38 ± 1.52 (n=10) |
| gcn-operator | 64.57 ± 2.39 (n=10) | 46.92 ± 4.20 (n=10) |
| layer-norm | 74.71 ± 0.83 (n=10) | 64.23 ± 1.09 (n=9) |
| no-community-level | 73.50 ± 1.10 (n=10) | 62.92 ± 1.27 (n=10) |
| no-global-level | 74.97 ± 1.08 (n=10) | 64.21 ± 0.99 (n=9) |
| no-residual | 75.94 ± 1.10 (n=10) | 63.87 ± 1.17 (n=10) |
| node-level-only | 74.47 ± 1.16 (n=10) | 63.29 ± 1.30 (n=10) |
| node-level-only-gate-off | 72.78 ± 2.22 (n=9) | 56.64 ± 2.03 (n=9) |
| one-head | 75.50 ± 0.68 (n=9) | 63.30 ± 1.37 (n=10) |
| start-dp | 74.75 ± 1.43 (n=10) | 65.31 ± 1.56 (n=10) |
| text-smoothed | 73.55 ± 2.32 (n=9) | 61.67 ± 2.04 (n=10) |
| two-levels | 73.03 ± 0.65 (n=10) | 64.73 ± 0.92 (n=9) |

## planted.gate_auc (chance that an edge inside a class has a larger gate than an edge between classes)

**planted.gate_auc**

| tag | tag | tag+noise=0.4 |
|---|---|---|
| atoms-16 | 0.86 ± 0.01 (n=9) | 0.81 ± 0.01 (n=9) |
| atoms-128 | 0.84 ± 0.01 (n=10) | 0.75 ± 0.01 (n=10) |
| depth-8 | 0.85 ± 0.01 (n=10) | 0.77 ± 0.01 (n=10) |
| depth-8-gate-off | 0.85 ± 0.01 (n=9) | 0.77 ± 0.01 (n=9) |
| full | 0.85 ± 0.01 (n=10) | 0.77 ± 0.01 (n=10) |
| gate-0.9 | 0.85 ± 0.01 (n=10) | 0.77 ± 0.01 (n=10) |
| gate-louvain | 0.60 ± 0.00 (n=10) | 0.66 ± 0.00 (n=10) |
| gate-off | 0.85 ± 0.01 (n=10) | 0.77 ± 0.01 (n=9) |
| gate-random | 0.50 ± 0.00 (n=9) | 0.50 ± 0.00 (n=9) |
| gate-top1 | 0.70 ± 0.01 (n=10) | 0.66 ± 0.00 (n=10) |
| gate-top8 | 0.85 ± 0.01 (n=9) | 0.77 ± 0.01 (n=10) |
| gcn-operator | 0.85 ± 0.01 (n=10) | 0.77 ± 0.01 (n=10) |
| layer-norm | 0.85 ± 0.01 (n=10) | 0.77 ± 0.01 (n=9) |
| no-community-level | 0.85 ± 0.01 (n=10) | 0.77 ± 0.01 (n=10) |
| no-global-level | 0.85 ± 0.01 (n=10) | 0.76 ± 0.01 (n=9) |
| no-residual | 0.85 ± 0.01 (n=10) | 0.77 ± 0.01 (n=10) |
| node-level-only | 0.85 ± 0.01 (n=10) | 0.77 ± 0.01 (n=10) |
| node-level-only-gate-off | 0.85 ± 0.01 (n=9) | 0.77 ± 0.01 (n=9) |
| one-head | 0.85 ± 0.01 (n=9) | 0.77 ± 0.01 (n=10) |
| start-dp | 0.84 ± 0.01 (n=10) | 0.80 ± 0.01 (n=10) |
| text-smoothed | 0.76 ± 0.01 (n=9) | 0.76 ± 0.01 (n=10) |
| two-levels | 0.84 ± 0.01 (n=10) | 0.79 ± 0.00 (n=9) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| a787812dc49d | tag | nhdp | gate-random | 2 | 1 |
| ecb5d9ab159f | tag | nhdp | atoms-16 | 2 | 2 |
| 82d8891ae4d6 | tag | nhdp | node-level-only-gate-off | 2 | 3 |
| 404282efb7ba | tag | nhdp | depth-8-gate-off | 8 | 4 |
| 93ad6c4bc124 | tag | nhdp | gate-top8 | 2 | 6 |
| ee6138a1e14a | tag | nhdp | text-smoothed | 2 | 7 |
| 0876c9d74d36 | tag | nhdp | one-head | 2 | 8 |
| 68417ee2116b | tag+noise=0.4 | nhdp | gate-off | 2 | 0 |
| 9ed0f2d81bc0 | tag+noise=0.4 | nhdp | two-levels | 2 | 1 |
| 53883fe482df | tag+noise=0.4 | nhdp | no-global-level | 2 | 2 |
| 0af118e0b5ae | tag+noise=0.4 | nhdp | layer-norm | 2 | 3 |
| 80d71f3b0566 | tag+noise=0.4 | nhdp | gate-random | 2 | 5 |
| b8a664b09777 | tag+noise=0.4 | nhdp | atoms-16 | 2 | 6 |
| 80965d538eed | tag+noise=0.4 | nhdp | node-level-only-gate-off | 2 | 7 |
| 5ea7f873a1c0 | tag+noise=0.4 | nhdp | depth-8-gate-off | 8 | 8 |
