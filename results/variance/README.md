# variance

Sweep `configs/variance.toml`: 400 runs expected, 400 completed, 0 failed, 0 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 66270525eaf5bd3cbaf19a7238233ef6655d5546

## test: where the variance comes from

**Variance of test** (x100): ANOVA estimates of a two-way crossed random-effects model, split seed x initialisation seed, one run per pair. *Residual* holds the interaction and everything else that one run per pair cannot separate; *CPU share* is the part of the residual variance that lines up with the CPU model of the run (eta squared, F-test p-value).

| dataset / model / depth | split seeds x init seeds | sd | split | init | residual | CPU models | CPU share of the residual |
|---|---|---|---|---|---|---|---|
| citeseer / appnp / 2 | 5 x 5 | 2.68 | 98% | 1% | 1% | 6 | 0.08 (p 0.88) |
| citeseer / appnp / 10 | 5 x 5 | 2.54 | 94% | 0% | 6% (init < 0, set to 0) | 6 | 0.18 (p 0.55) |
| citeseer / gat / 2 | 5 x 5 | 2.68 | 97% | 0% | 3% | 6 | 0.13 (p 0.71) |
| citeseer / gat / 10 | 5 x 5 | 2.61 | 87% | 3% | 9% | 6 | 0.05 (p 0.96) |
| citeseer / gcn / 2 | 5 x 5 | 2.68 | 97% | 0% | 2% | 6 | 0.13 (p 0.71) |
| citeseer / gcn / 10 | 5 x 5 | 2.85 | 87% | 1% | 12% | 6 | 0.09 (p 0.85) |
| citeseer / nhdp / 2 | 5 x 5 | 1.55 | 70% | 3% | 27% | 6 | 0.18 (p 0.55) |
| citeseer / nhdp / 10 | 5 x 5 | 2.13 | 20% | 33% | 47% | 6 | 0.13 (p 0.71) |
| cora / appnp / 2 | 5 x 5 | 0.83 | 85% | 0% | 15% (init < 0, set to 0) | 6 | 0.13 (p 0.71) |
| cora / appnp / 10 | 5 x 5 | 1.69 | 95% | 0% | 5% (init < 0, set to 0) | 6 | 0.31 (p 0.19) |
| cora / gat / 2 | 5 x 5 | 1.39 | 86% | 0% | 14% (init < 0, set to 0) | 6 | 0.14 (p 0.68) |
| cora / gat / 10 | 5 x 5 | 1.72 | 84% | 1% | 16% | 6 | 0.10 (p 0.82) |
| cora / gcn / 2 | 5 x 5 | 1.37 | 91% | 1% | 8% | 6 | 0.27 (p 0.26) |
| cora / gcn / 10 | 5 x 5 | 1.62 | 48% | 0% | 52% (init < 0, set to 0) | 6 | 0.11 (p 0.79) |
| cora / nhdp / 2 | 5 x 5 | 1.61 | 20% | 29% | 51% | 6 | 0.36 (p 0.11) |
| cora / nhdp / 10 | 5 x 5 | 0.94 | 11% | 0% | 89% (init < 0, set to 0) | 6 | 0.30 (p 0.19) |

