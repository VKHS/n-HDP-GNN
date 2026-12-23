# tag_design

Sweep `configs/tag_design.toml`: 440 runs expected, 192 completed, 0 failed, 248 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: c7a4e0a78fc653ae705f0b8ec15ecd647fa6e1ae

## test (accuracy in %)

**test**

| tag | tag | tag+noise=0.4 |
|---|---|---|
| atoms-16 | 76.92 ± 1.04 (n=5) | 66.44 ± 1.43 (n=5) |
| atoms-128 | 76.03 ± 3.16 (n=3) | 64.20 ± 1.91 (n=5) |
| depth-8 | 78.02 ± 15.63 (n=2) | 67.76 ± 3.11 (n=4) |
| depth-8-gate-off | 73.20 ± 5.97 (n=5) | 53.12 ± 8.35 (n=4) |
| full | 77.12 ± 1.30 (n=5) | 64.31 ± 3.18 (n=4) |
| gate-0.9 | 79.93 ± 2.57 (n=5) | 66.87 ± 0.68 (n=4) |
| gate-louvain | 71.93 ± 3.20 (n=4) | 56.36 ± 30.59 (n=2) |
| gate-off | 74.41 ± 4.34 (n=5) | 58.59 ± 3.86 (n=5) |
| gate-random | 48.79 ± 1.32 (n=6) | 46.50 ± 2.47 (n=5) |
| gate-top1 | 72.26 ± 4.16 (n=2) | 63.16 ± 3.66 (n=5) |
| gate-top8 | 75.56 ± 1.12 (n=5) | 64.39 ± 3.54 (n=5) |
| gcn-operator | 61.84 ± 5.98 (n=4) | 48.04 ± 5.29 (n=5) |
| layer-norm | 76.30 ± 1.16 (n=5) | 65.96 ± 1.19 (n=5) |
| no-community-level | 75.05 ± 1.25 (n=5) | 63.51 ± 5.27 (n=3) |
| no-global-level | 76.18 ± 1.28 (n=6) | 65.90 ± 0.86 (n=5) |
| no-residual | 77.20 ± 1.81 (n=4) | 64.67 ± 3.15 (n=3) |
| node-level-only | 75.45 ± 1.79 (n=3) | 65.12 ± 2.14 (n=3) |
| node-level-only-gate-off | 74.31 ± 3.07 (n=5) | 58.13 ± 2.24 (n=5) |
| one-head | 76.47 ± 2.15 (n=4) | 64.94 ± 1.08 (n=6) |
| start-dp | 75.11 ± 6.34 (n=3) | 66.57 ± 14.77 (n=2) |
| text-smoothed | 75.31 ± 3.34 (n=5) | 62.26 ± 4.12 (n=5) |
| two-levels | 73.86 ± 1.01 (n=5) | 65.32 ± 1.35 (n=6) |

**Paired comparison with full** -- test

Row minus full, in points, over the seeds both completed: mean difference [95% t-interval], Cohen's d_z, seeds above / equal / below. Then the p-values: paired t-test, Holm-adjusted over the 30 comparisons of this table, and the raw two-sided Wilcoxon signed-rank test. With 4 pairs the smallest possible Wilcoxon p-value is 0.12.

| tag | tag | tag+noise=0.4 |
|---|---|---|
| atoms-16 | -0.63, 0/0/1 ‡ | +3.53, 1/0/0 ‡ |
| atoms-128 | -0.86 [-2.93, +1.21], d -3.75, 0/0/2 ‡ | +0.06 [-6.45, +6.58], d +0.09, 1/0/1 ‡ |
| depth-8 | no pairs | no pairs |
| depth-8-gate-off | +0.26 [-56.78, +57.31], d +0.04, 1/0/1 ‡ | -7.48, 0/0/1 ‡ |
| gate-0.9 | +3.88 [-0.25, +8.01], d +8.43, 2/0/0 ‡ | +3.98 [-7.46, +15.41], d +3.12, 2/0/0 ‡ |
| gate-louvain | -0.63, 0/0/1 ‡ | no pairs |
| gate-off | -1.78 [-5.80, +2.24], d -0.70, 1/0/3 ‡ | -6.39 [-6.57, -6.20], d -84.35, 0/0/3 ‡ |
| gate-random | -29.17 [-31.96, -26.38], d -25.97, 0/0/3 ‡ | -18.65 [-24.36, -12.94], d -8.11, 0/0/3 ‡ |
| gate-top1 | -4.75 [-7.27, -2.23], d -16.94, 0/0/2 ‡ | -1.24 [-11.25, +8.77], d -1.11, 0/0/2 ‡ |
| gate-top8 | -1.34 [-4.03, +1.36], d -4.46, 0/0/2 ‡ | +0.93 [+0.61, +1.24], d +26.16, 2/0/0 ‡ |
| gcn-operator | -18.65 [-37.13, -0.17], d -9.07, 0/0/2 ‡ | -18.93 [-49.37, +11.51], d -5.59, 0/0/2 ‡ |
| layer-norm | -0.31 [-1.40, +0.79], d -0.70, 1/0/2 ‡ | +1.88 [-5.74, +9.49], d +2.21, 2/0/0 ‡ |
| no-community-level | -2.06 [-5.40, +1.28], d -5.55, 0/0/2 ‡ | -0.51 [-6.71, +5.68], d -0.74, 0/0/2 ‡ |
| no-global-level | -1.24 [-16.00, +13.53], d -0.75, 0/0/2 ‡ | +0.80 [-13.50, +15.10], d +0.50, 1/0/1 ‡ |
| no-residual | +0.58 [-20.40, +21.55], d +0.25, 1/0/1 ‡ | +1.30, 1/0/0 ‡ |
| node-level-only | -0.53 [-1.48, +0.43], d -4.96, 0/0/2 ‡ | -1.05, 0/0/1 ‡ |
| node-level-only-gate-off | -0.86 [-3.59, +1.87], d -0.78, 0/0/3 ‡ | -6.05 [-19.73, +7.63], d -3.97, 0/0/2 ‡ |
| one-head | +0.56 [-0.23, +1.36], d +6.37, 2/0/0 ‡ | +0.60, 1/0/0 ‡ |
| start-dp | no pairs | no pairs |
| text-smoothed | +0.25 [-14.36, +14.87], d +0.15, 1/0/1 ‡ | -0.66 [-14.17, +12.84], d -0.44, 1/0/1 ‡ |
| two-levels | -3.45 [-4.74, -2.16], d -24.08, 0/0/2 ‡ | +1.99 [-23.91, +27.88], d +0.69, 1/0/1 ‡ |

| tag | tag | tag+noise=0.4 |
|---|---|---|
| atoms-16 | - / - ‡ | - / - ‡ |
| atoms-128 | 1 / 0.5 ‡ | 1 / 1 ‡ |
| depth-8 | no pairs | no pairs |
| depth-8-gate-off | 1 / 1 ‡ | - / - ‡ |
| gate-0.9 | 1 / 0.5 ‡ | 1 / 0.5 ‡ |
| gate-louvain | - / - ‡ | no pairs |
| gate-off | 1 / 0.25 ‡ | 0.00141 / 0.25 ‡ |
| gate-random | 0.0143 / 0.25 ‡ | 0.141 / 0.25 ‡ |
| gate-top1 | 0.664 / 0.5 ‡ | 1 / 0.5 ‡ |
| gate-top8 | 1 / 0.5 ‡ | 0.464 / 0.5 ‡ |
| gcn-operator | 1 / 0.5 ‡ | 1 / 0.5 ‡ |
| layer-norm | 1 / 0.5 ‡ | 1 / 0.5 ‡ |
| no-community-level | 1 / 0.5 ‡ | 1 / 0.5 ‡ |
| no-global-level | 1 / 0.5 ‡ | 1 / 1 ‡ |
| no-residual | 1 / 1 ‡ | - / - ‡ |
| node-level-only | 1 / 0.5 ‡ | - / - ‡ |
| node-level-only-gate-off | 1 / 0.25 ‡ | 1 / 0.5 ‡ |
| one-head | 1 / 0.5 ‡ | - / - ‡ |
| start-dp | no pairs | no pairs |
| text-smoothed | 1 / 1 ‡ | 1 / 1 ‡ |
| two-levels | 0.486 / 0.5 ‡ | 1 / 1 ‡ |

‡ Seeds left out of the pair because one of the two runs failed or is missing. *Shift*: the mean over the paired seeds minus the mean over all completed seeds, for the row and for full; a large shift means the comparison rests on unrepresentative seeds.

| group | row | column | pairs | seeds only the row has | seeds only the reference has | failed (row; reference) | shift of the row | shift of the reference |
|---|---|---|---|---|---|---|---|---|
| - | atoms-16 | tag | 1 | 4 | 4 | -; - | +0.70 | +1.12 |
| - | atoms-16 | tag+noise=0.4 | 1 | 4 | 3 | -; - | -0.70 | -2.09 |
| - | atoms-128 | tag | 2 | 1 | 3 | -; - | +0.67 | +0.44 |
| - | atoms-128 | tag+noise=0.4 | 2 | 3 | 2 | -; - | +0.48 | +0.32 |
| - | depth-8 | tag | 0 | 2 | 5 | -; - | +0.00 | +0.00 |
| - | depth-8 | tag+noise=0.4 | 0 | 4 | 4 | -; - | +0.00 | +0.00 |
| - | depth-8-gate-off | tag | 2 | 3 | 3 | -; - | +3.39 | -0.79 |
| - | depth-8-gate-off | tag+noise=0.4 | 1 | 3 | 3 | -; - | +3.43 | -0.28 |
| - | gate-0.9 | tag | 2 | 3 | 3 | -; - | +1.64 | +0.57 |
| - | gate-0.9 | tag+noise=0.4 | 2 | 2 | 2 | -; - | +0.23 | -1.18 |
| - | gate-louvain | tag | 1 | 3 | 4 | -; - | +2.95 | -1.61 |
| - | gate-louvain | tag+noise=0.4 | 0 | 2 | 4 | -; - | +0.00 | +0.00 |
| - | gate-off | tag | 4 | 1 | 1 | -; - | +0.76 | -0.18 |
| - | gate-off | tag+noise=0.4 | 3 | 2 | 1 | -; - | -0.55 | +0.12 |
| - | gate-random | tag | 3 | 3 | 2 | -; - | -0.54 | +0.30 |
| - | gate-random | tag+noise=0.4 | 3 | 2 | 1 | -; - | -0.72 | +0.12 |
| - | gate-top1 | tag | 2 | 0 | 3 | -; - | +0.00 | -0.11 |
| - | gate-top1 | tag+noise=0.4 | 2 | 3 | 2 | -; - | +1.14 | +1.22 |
| - | gate-top8 | tag | 2 | 3 | 3 | -; - | +0.11 | -0.11 |
| - | gate-top8 | tag+noise=0.4 | 2 | 3 | 2 | -; - | +2.07 | +1.22 |
| - | gcn-operator | tag | 2 | 2 | 3 | -; - | -3.14 | +0.23 |
| - | gcn-operator | tag+noise=0.4 | 2 | 3 | 2 | -; - | -1.48 | +1.18 |
| - | layer-norm | tag | 3 | 2 | 2 | -; - | +0.22 | -0.29 |
| - | layer-norm | tag+noise=0.4 | 2 | 3 | 2 | -; - | -0.10 | -0.32 |
| - | no-community-level | tag | 2 | 3 | 3 | -; - | +0.91 | +0.91 |
| - | no-community-level | tag+noise=0.4 | 2 | 1 | 2 | -; - | -0.94 | -1.22 |
| - | no-global-level | tag | 2 | 4 | 3 | -; - | -0.06 | +0.23 |
| - | no-global-level | tag+noise=0.4 | 2 | 3 | 2 | -; - | +0.40 | +1.18 |
| - | no-residual | tag | 2 | 2 | 3 | -; - | -0.29 | -0.79 |
| - | no-residual | tag+noise=0.4 | 1 | 2 | 3 | -; - | +0.66 | -0.28 |
| - | node-level-only | tag | 2 | 1 | 3 | -; - | +0.22 | -0.92 |
| - | node-level-only | tag+noise=0.4 | 1 | 2 | 3 | -; - | +0.87 | +2.73 |
| - | node-level-only-gate-off | tag | 3 | 2 | 2 | -; - | +1.57 | -0.38 |
| - | node-level-only-gate-off | tag+noise=0.4 | 2 | 3 | 2 | -; - | +1.31 | +1.18 |
| - | one-head | tag | 2 | 2 | 3 | -; - | +0.76 | -0.45 |
| - | one-head | tag+noise=0.4 | 1 | 5 | 3 | -; - | -0.39 | -0.36 |
| - | start-dp | tag | 0 | 3 | 5 | -; - | +0.00 | +0.00 |
| - | start-dp | tag+noise=0.4 | 0 | 2 | 4 | -; - | +0.00 | +0.00 |
| - | text-smoothed | tag | 2 | 3 | 3 | -; - | +2.50 | +0.44 |
| - | text-smoothed | tag+noise=0.4 | 2 | 3 | 2 | -; - | +1.71 | +0.32 |
| - | two-levels | tag | 2 | 3 | 3 | -; - | +0.25 | +0.44 |
| - | two-levels | tag+noise=0.4 | 2 | 4 | 2 | -; - | +1.30 | +0.32 |

## test_macro_f1 (macro-F1 in %)

**test_macro_f1**

| tag | tag | tag+noise=0.4 |
|---|---|---|
| atoms-16 | 75.81 ± 1.20 (n=5) | 65.20 ± 1.64 (n=5) |
| atoms-128 | 75.53 ± 4.75 (n=3) | 62.66 ± 2.05 (n=5) |
| depth-8 | 76.89 ± 19.14 (n=2) | 66.29 ± 3.12 (n=4) |
| depth-8-gate-off | 72.18 ± 6.09 (n=5) | 51.39 ± 8.42 (n=4) |
| full | 76.24 ± 1.56 (n=5) | 63.32 ± 3.67 (n=4) |
| gate-0.9 | 79.02 ± 3.18 (n=5) | 65.33 ± 1.22 (n=4) |
| gate-louvain | 70.42 ± 4.24 (n=4) | 55.36 ± 21.55 (n=2) |
| gate-off | 74.02 ± 4.66 (n=5) | 57.08 ± 3.05 (n=5) |
| gate-random | 47.92 ± 1.17 (n=6) | 45.42 ± 2.25 (n=5) |
| gate-top1 | 71.58 ± 5.17 (n=2) | 62.26 ± 3.48 (n=5) |
| gate-top8 | 74.68 ± 1.47 (n=5) | 63.46 ± 3.76 (n=5) |
| gcn-operator | 62.19 ± 6.61 (n=4) | 47.53 ± 3.81 (n=5) |
| layer-norm | 74.91 ± 0.99 (n=5) | 64.61 ± 1.02 (n=5) |
| no-community-level | 73.88 ± 1.20 (n=5) | 62.10 ± 5.76 (n=3) |
| no-global-level | 75.00 ± 0.87 (n=6) | 64.64 ± 1.13 (n=5) |
| no-residual | 76.48 ± 1.19 (n=4) | 63.99 ± 3.11 (n=3) |
| node-level-only | 74.98 ± 2.44 (n=3) | 63.97 ± 2.21 (n=3) |
| node-level-only-gate-off | 73.49 ± 3.07 (n=5) | 56.97 ± 2.07 (n=5) |
| one-head | 75.56 ± 1.52 (n=4) | 63.66 ± 1.08 (n=6) |
| start-dp | 73.70 ± 7.20 (n=3) | 65.72 ± 8.45 (n=2) |
| text-smoothed | 74.39 ± 3.76 (n=5) | 61.05 ± 4.63 (n=5) |
| two-levels | 72.89 ± 1.26 (n=5) | 64.43 ± 1.34 (n=6) |

## planted.gate_auc (chance that an edge inside a class has a larger gate than an edge between classes)

**planted.gate_auc**

| tag | tag | tag+noise=0.4 |
|---|---|---|
| atoms-16 | 0.86 ± 0.01 (n=5) | 0.81 ± 0.01 (n=5) |
| atoms-128 | 0.84 ± 0.02 (n=3) | 0.75 ± 0.01 (n=5) |
| depth-8 | 0.83 ± 0.12 (n=2) | 0.77 ± 0.02 (n=4) |
| depth-8-gate-off | 0.84 ± 0.02 (n=5) | 0.77 ± 0.01 (n=4) |
| full | 0.86 ± 0.00 (n=5) | 0.77 ± 0.02 (n=4) |
| gate-0.9 | 0.84 ± 0.02 (n=5) | 0.76 ± 0.01 (n=4) |
| gate-louvain | 0.59 ± 0.01 (n=4) | 0.66 ± 0.02 (n=2) |
| gate-off | 0.85 ± 0.01 (n=5) | 0.77 ± 0.02 (n=5) |
| gate-random | 0.50 ± 0.00 (n=6) | 0.50 ± 0.00 (n=5) |
| gate-top1 | 0.70 ± 0.12 (n=2) | 0.66 ± 0.01 (n=5) |
| gate-top8 | 0.84 ± 0.02 (n=5) | 0.77 ± 0.01 (n=5) |
| gcn-operator | 0.85 ± 0.02 (n=4) | 0.77 ± 0.01 (n=5) |
| layer-norm | 0.85 ± 0.01 (n=5) | 0.77 ± 0.01 (n=5) |
| no-community-level | 0.85 ± 0.01 (n=5) | 0.76 ± 0.03 (n=3) |
| no-global-level | 0.85 ± 0.01 (n=6) | 0.77 ± 0.01 (n=5) |
| no-residual | 0.85 ± 0.01 (n=4) | 0.76 ± 0.02 (n=3) |
| node-level-only | 0.85 ± 0.02 (n=3) | 0.77 ± 0.03 (n=3) |
| node-level-only-gate-off | 0.85 ± 0.01 (n=5) | 0.77 ± 0.01 (n=5) |
| one-head | 0.85 ± 0.02 (n=4) | 0.77 ± 0.01 (n=6) |
| start-dp | 0.84 ± 0.05 (n=3) | 0.79 ± 0.05 (n=2) |
| text-smoothed | 0.76 ± 0.01 (n=5) | 0.76 ± 0.02 (n=5) |
| two-levels | 0.84 ± 0.01 (n=5) | 0.78 ± 0.00 (n=6) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 6712810f1e76 | tag | nhdp | gate-louvain | 2 | 0 |
| 91331d19f4f8 | tag | nhdp | gate-0.9 | 2 | 0 |
| 0ab9f9abe388 | tag | nhdp | start-dp | 2 | 0 |
| bc4952610258 | tag | nhdp | atoms-16 | 2 | 0 |
| c3f7ddfbe005 | tag | nhdp | no-community-level | 2 | 0 |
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
| 87391ccd6880 | tag | nhdp | no-community-level | 2 | 1 |
| 58f41fb00971 | tag | nhdp | node-level-only | 2 | 1 |
| d15be5dc4cc2 | tag | nhdp | node-level-only-gate-off | 2 | 1 |
| f3a6b5bb0143 | tag | nhdp | no-residual | 2 | 1 |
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
| 0566e2c01285 | tag | nhdp | no-residual | 2 | 2 |
| 95b294c3403f | tag | nhdp | depth-8 | 8 | 2 |
| 6afe21fc5034 | tag | nhdp | depth-8-gate-off | 8 | 2 |
| aeabcb107ae5 | tag | nhdp | gate-louvain | 2 | 3 |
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
| 91328f346e19 | tag | nhdp | gate-louvain | 2 | 4 |
| 7711764adb24 | tag | nhdp | gate-top1 | 2 | 4 |
| 6948fec8986e | tag | nhdp | gate-top8 | 2 | 4 |
| e075fd74f6b3 | tag | nhdp | start-dp | 2 | 4 |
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
| 33adb030660a | tag | nhdp | start-dp | 2 | 5 |
| 328268a0af32 | tag | nhdp | atoms-128 | 2 | 5 |
| 489b9ef2de49 | tag | nhdp | text-smoothed | 2 | 5 |
| 132b5d345dc8 | tag | nhdp | node-level-only | 2 | 5 |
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
| b99b297cc686 | tag | nhdp | node-level-only | 2 | 6 |
| efb793ba45b9 | tag | nhdp | gcn-operator | 2 | 6 |
| 5f0b1a2ad0bb | tag | nhdp | one-head | 2 | 6 |
| 5c5743066274 | tag | nhdp | depth-8 | 8 | 6 |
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
| 9d1459cb162d | tag | nhdp | depth-8 | 8 | 7 |
| 14c1bd2f1cb1 | tag | nhdp | full | 2 | 8 |
| f54a43a9bbde | tag | nhdp | gate-off | 2 | 8 |
| 0d802059f4bd | tag | nhdp | gate-top1 | 2 | 8 |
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
| 211e6de6046d | tag | nhdp | gate-top1 | 2 | 9 |
| ea3e4b77ad3c | tag | nhdp | gate-0.9 | 2 | 9 |
| 9c77dc1b285b | tag | nhdp | two-levels | 2 | 9 |
| 7c2ba79b1406 | tag | nhdp | atoms-128 | 2 | 9 |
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
| 7731e1294669 | tag+noise=0.4 | nhdp | atoms-128 | 2 | 0 |
| c8a63c6d3585 | tag+noise=0.4 | nhdp | no-community-level | 2 | 0 |
| 16b20b5410fd | tag+noise=0.4 | nhdp | no-global-level | 2 | 0 |
| d45c62eb6647 | tag+noise=0.4 | nhdp | gcn-operator | 2 | 0 |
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
| 16d8b2d0cf49 | tag+noise=0.4 | nhdp | gcn-operator | 2 | 1 |
| 47b966f7b6db | tag+noise=0.4 | nhdp | no-residual | 2 | 1 |
| 39b646cf38e3 | tag+noise=0.4 | nhdp | layer-norm | 2 | 1 |
| 82a7f09e0b0f | tag+noise=0.4 | nhdp | full | 2 | 2 |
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
| 9432bf1d465c | tag+noise=0.4 | nhdp | full | 2 | 3 |
| 3009f5506261 | tag+noise=0.4 | nhdp | gate-louvain | 2 | 3 |
| 4d665eb09f50 | tag+noise=0.4 | nhdp | gate-random | 2 | 3 |
| b9ffbf98554b | tag+noise=0.4 | nhdp | gate-0.9 | 2 | 3 |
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
| 8708e6a95f05 | tag+noise=0.4 | nhdp | gate-0.9 | 2 | 4 |
| 2ff948e742e8 | tag+noise=0.4 | nhdp | start-dp | 2 | 4 |
| 949be68cd028 | tag+noise=0.4 | nhdp | atoms-16 | 2 | 4 |
| 0ffa01111e7e | tag+noise=0.4 | nhdp | no-community-level | 2 | 4 |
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
| 34510f1b23ed | tag+noise=0.4 | nhdp | no-community-level | 2 | 5 |
| e73399fdc30a | tag+noise=0.4 | nhdp | node-level-only | 2 | 5 |
| 7f6df9061951 | tag+noise=0.4 | nhdp | node-level-only-gate-off | 2 | 5 |
| afba6521900c | tag+noise=0.4 | nhdp | no-residual | 2 | 5 |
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
| c884c5cc7e71 | tag+noise=0.4 | nhdp | no-residual | 2 | 6 |
| c5e4d26e9fc4 | tag+noise=0.4 | nhdp | depth-8 | 8 | 6 |
| 31586c509534 | tag+noise=0.4 | nhdp | depth-8-gate-off | 8 | 6 |
| d04a64d4bf55 | tag+noise=0.4 | nhdp | gate-louvain | 2 | 7 |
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
| 84df6149fb7d | tag+noise=0.4 | nhdp | gate-louvain | 2 | 8 |
| 8b9a4c6aa451 | tag+noise=0.4 | nhdp | gate-top1 | 2 | 8 |
| 9bae90a0bcf1 | tag+noise=0.4 | nhdp | gate-top8 | 2 | 8 |
| f5b7fcdf0eb1 | tag+noise=0.4 | nhdp | start-dp | 2 | 8 |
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
| bc6ea4b6c3fb | tag+noise=0.4 | nhdp | start-dp | 2 | 9 |
| 38fd87f14ffe | tag+noise=0.4 | nhdp | atoms-128 | 2 | 9 |
| 9b73bdfd7b48 | tag+noise=0.4 | nhdp | text-smoothed | 2 | 9 |
| 097c5d5e5ae4 | tag+noise=0.4 | nhdp | node-level-only | 2 | 9 |
| aec8029462f2 | tag+noise=0.4 | nhdp | layer-norm | 2 | 9 |
| 5833cac7c11e | tag+noise=0.4 | nhdp | depth-8 | 8 | 9 |
| 433d35640ad6 | tag+noise=0.4 | nhdp | depth-8-gate-off | 8 | 9 |
