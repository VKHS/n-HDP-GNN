# variance

Sweep `configs/variance.toml`: 400 runs expected, 320 completed, 0 failed, 80 missing.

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
| b2c250964d46 | cora | nhdp |  | 2 | 0 |
| 6d12d40d464d | cora | nhdp |  | 2 | 1 |
| eb6d728eb27b | cora | nhdp |  | 2 | 2 |
| db1b21dfcdbe | cora | nhdp |  | 2 | 3 |
| a7c4cf0ea480 | cora | nhdp |  | 2 | 4 |
| 2460ff2b7afa | cora | nhdp |  | 10 | 0 |
| 752379d9a0bb | cora | nhdp |  | 10 | 1 |
| 0c5cb01c549f | cora | nhdp |  | 10 | 2 |
| e48fd55d0c4b | cora | nhdp |  | 10 | 3 |
| 3d1aca471089 | cora | nhdp |  | 10 | 4 |
| 1aba06dc4ae0 | cora | gcn |  | 2 | 0 |
| 58352ef1efae | cora | gcn |  | 2 | 1 |
| b72853c10c8c | cora | gcn |  | 2 | 2 |
| 89e26d5fcbdf | cora | gcn |  | 2 | 3 |
| 772e53fb72be | cora | gcn |  | 2 | 4 |
| 1b038e42344f | cora | gcn |  | 10 | 0 |
| 8457617b5b7d | cora | gcn |  | 10 | 1 |
| 0990618baf95 | cora | gcn |  | 10 | 2 |
| 610e3d47f8bd | cora | gcn |  | 10 | 3 |
| e563ea96a3b5 | cora | gcn |  | 10 | 4 |
| 51651e0e3122 | cora | gat |  | 2 | 0 |
| 3941eefce3ba | cora | gat |  | 2 | 1 |
| eeaffdca8633 | cora | gat |  | 2 | 2 |
| 2db103043f70 | cora | gat |  | 2 | 3 |
| ff21b20f8a88 | cora | gat |  | 2 | 4 |
| 60d562cd527b | cora | gat |  | 10 | 0 |
| 21ed066a4633 | cora | gat |  | 10 | 1 |
| d000aa101b13 | cora | gat |  | 10 | 2 |
| 659723eb593e | cora | gat |  | 10 | 3 |
| f7d31679796c | cora | gat |  | 10 | 4 |
| 4aeedfc2e546 | cora | appnp |  | 2 | 0 |
| 5ed5190e6605 | cora | appnp |  | 2 | 1 |
| cbe549d39006 | cora | appnp |  | 2 | 2 |
| 067fd6825a0e | cora | appnp |  | 2 | 3 |
| a365644aa872 | cora | appnp |  | 2 | 4 |
| 52a1079ba093 | cora | appnp |  | 10 | 0 |
| 0e5bb305b4c0 | cora | appnp |  | 10 | 1 |
| 37e6b276ff32 | cora | appnp |  | 10 | 2 |
| 2a0ed0be4f78 | cora | appnp |  | 10 | 3 |
| 74257f2ea02f | cora | appnp |  | 10 | 4 |
| 1365827805cb | citeseer | nhdp |  | 2 | 0 |
| 5b0be33c691e | citeseer | nhdp |  | 2 | 1 |
| fc8ce9404411 | citeseer | nhdp |  | 2 | 2 |
| 8cafd2d78eca | citeseer | nhdp |  | 2 | 3 |
| 884cb46e97c4 | citeseer | nhdp |  | 2 | 4 |
| befb840d92bc | citeseer | nhdp |  | 10 | 0 |
| 232ec5922b8d | citeseer | nhdp |  | 10 | 1 |
| 83915ca2e30c | citeseer | nhdp |  | 10 | 2 |
| 28fe85eedff3 | citeseer | nhdp |  | 10 | 3 |
| 3c422ca95f9c | citeseer | nhdp |  | 10 | 4 |
| bd820c8df616 | citeseer | gcn |  | 2 | 0 |
| 5e5dfb926932 | citeseer | gcn |  | 2 | 1 |
| 12c099bb45ba | citeseer | gcn |  | 2 | 2 |
| 93f4294bdcc5 | citeseer | gcn |  | 2 | 3 |
| 36d62e553b78 | citeseer | gcn |  | 2 | 4 |
| 5f2af1935fcb | citeseer | gcn |  | 10 | 0 |
| 7623a82eda2e | citeseer | gcn |  | 10 | 1 |
| eec5f4134b21 | citeseer | gcn |  | 10 | 2 |
| d3dd07330928 | citeseer | gcn |  | 10 | 3 |
| bba116eb31af | citeseer | gcn |  | 10 | 4 |
| 63e9b523b08d | citeseer | gat |  | 2 | 0 |
| 1b2e793c8c8f | citeseer | gat |  | 2 | 1 |
| 0498a4824d27 | citeseer | gat |  | 2 | 2 |
| 07716c68622d | citeseer | gat |  | 2 | 3 |
| 22da47737fac | citeseer | gat |  | 2 | 4 |
| bee52ba79717 | citeseer | gat |  | 10 | 0 |
| 234394a88af3 | citeseer | gat |  | 10 | 1 |
| 5485e97b2709 | citeseer | gat |  | 10 | 2 |
| 785132660eb1 | citeseer | gat |  | 10 | 3 |
| e8c03aebf757 | citeseer | gat |  | 10 | 4 |
| 742defc52693 | citeseer | appnp |  | 2 | 0 |
| 2b99e63c66a5 | citeseer | appnp |  | 2 | 1 |
| f393b6ccf20a | citeseer | appnp |  | 2 | 2 |
| c462c17506f4 | citeseer | appnp |  | 2 | 3 |
| 96f432c74cc3 | citeseer | appnp |  | 2 | 4 |
| 351274b2c67e | citeseer | appnp |  | 10 | 0 |
| b25b2cd371ea | citeseer | appnp |  | 10 | 1 |
| 9eb8057f3159 | citeseer | appnp |  | 10 | 2 |
| ebf9c6dd8f5f | citeseer | appnp |  | 10 | 3 |
| 5cb8cb3efbbb | citeseer | appnp |  | 10 | 4 |
