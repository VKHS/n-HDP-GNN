# variance

Sweep `configs/variance.toml`: 400 runs expected, 384 completed, 0 failed, 16 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 66270525eaf5bd3cbaf19a7238233ef6655d5546

## test: where the variance comes from

**Variance of test** (x100): ANOVA estimates of a two-way crossed random-effects model, split seed x initialisation seed, one run per pair. *Residual* holds the interaction and everything else that one run per pair cannot separate; *CPU share* is the part of the residual variance that lines up with the CPU model of the run (eta squared, F-test p-value).

| dataset / model / depth | split seeds x init seeds | sd | split | init | residual | CPU models | CPU share of the residual |
|---|---|---|---|---|---|---|---|
| citeseer / appnp / 2 | 4 x 5 | 3.01 | 98% | 1% | 1% | 5 | 0.09 (p 0.83) |
| citeseer / appnp / 10 | 4 x 5 | 2.80 | 94% | 0% | 6% (init < 0, set to 0) | 5 | 0.23 (p 0.37) |
| citeseer / gat / 2 | 4 x 5 | 2.95 | 97% | 0% | 3% (init < 0, set to 0) | 5 | 0.14 (p 0.68) |
| citeseer / gat / 10 | 4 x 5 | 2.93 | 91% | 2% | 7% | 5 | 0.22 (p 0.42) |
| citeseer / gcn / 2 | 4 x 5 | 3.03 | 98% | 0% | 2% | 5 | 0.14 (p 0.67) |
| citeseer / gcn / 10 | 4 x 5 | 3.25 | 89% | 0% | 11% | 5 | 0.10 (p 0.79) |
| citeseer / nhdp / 2 | 4 x 5 | 1.75 | 74% | 0% | 26% (init < 0, set to 0) | 5 | 0.16 (p 0.58) |
| citeseer / nhdp / 10 | 4 x 5 | 2.36 | 24% | 38% | 38% | 5 | 0.12 (p 0.74) |
| cora / appnp / 2 | 4 x 5 | 0.59 | 83% | 1% | 15% | 5 | 0.13 (p 0.69) |
| cora / appnp / 10 | 4 x 5 | 1.86 | 95% | 0% | 5% (init < 0, set to 0) | 5 | 0.34 (p 0.15) |
| cora / gat / 2 | 4 x 5 | 1.45 | 83% | 0% | 17% (init < 0, set to 0) | 5 | 0.17 (p 0.57) |
| cora / gat / 10 | 4 x 5 | 1.81 | 82% | 0% | 18% (init < 0, set to 0) | 5 | 0.10 (p 0.78) |
| cora / gcn / 2 | 4 x 5 | 1.27 | 90% | 1% | 9% | 5 | 0.24 (p 0.37) |
| cora / gcn / 10 | 4 x 5 | 1.75 | 43% | 0% | 57% (init < 0, set to 0) | 5 | 0.07 (p 0.87) |
| cora / nhdp / 2 | 4 x 5 | 1.46 | 0% | 29% | 71% (split < 0, set to 0) | 5 | 0.34 (p 0.15) |
| cora / nhdp / 10 | 4 x 5 | 0.93 | 19% | 0% | 81% (init < 0, set to 0) | 5 | 0.25 (p 0.34) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| a7c4cf0ea480 | cora | nhdp |  | 2 | 4 |
| 3d1aca471089 | cora | nhdp |  | 10 | 4 |
| 772e53fb72be | cora | gcn |  | 2 | 4 |
| e563ea96a3b5 | cora | gcn |  | 10 | 4 |
| ff21b20f8a88 | cora | gat |  | 2 | 4 |
| f7d31679796c | cora | gat |  | 10 | 4 |
| a365644aa872 | cora | appnp |  | 2 | 4 |
| 74257f2ea02f | cora | appnp |  | 10 | 4 |
| 884cb46e97c4 | citeseer | nhdp |  | 2 | 4 |
| 3c422ca95f9c | citeseer | nhdp |  | 10 | 4 |
| 36d62e553b78 | citeseer | gcn |  | 2 | 4 |
| bba116eb31af | citeseer | gcn |  | 10 | 4 |
| 22da47737fac | citeseer | gat |  | 2 | 4 |
| e8c03aebf757 | citeseer | gat |  | 10 | 4 |
| 96f432c74cc3 | citeseer | appnp |  | 2 | 4 |
| 5cb8cb3efbbb | citeseer | appnp |  | 10 | 4 |
