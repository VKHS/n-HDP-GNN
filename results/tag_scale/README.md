# tag_scale

Sweep `configs/tag_scale.toml`: 102 runs expected, 102 completed, 0 failed, 0 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 08528dcac7cd2615ffc73e2087b84b7cc06d1adc, 36e7ddb88eff8591778985f29fbc68be31add228, cde04b27ed7fb4a4048befab59aeeb7174354e51

## test (accuracy in %)

**test**

| tag | tag+nodes=50000 | tag+nodes=100000 |
|---|---|---|
| appnp | 88.12 ± 1.50 (n=3) | 89.08 ± 1.61 (n=3) |
| appnp+cosine | 88.33 ± 1.75 (n=3) | 89.65 ± 1.19 (n=3) |
| appnp+gate | 89.50 ± 1.66 (n=3) | 90.52 ± 1.46 (n=3) |
| gat | 84.57 ± 1.74 (n=3) | 86.09 ± 1.90 (n=3) |
| gcn | 85.43 ± 1.70 (n=3) | 86.98 ± 1.51 (n=3) |
| gcn+cosine | 86.33 ± 2.24 (n=3) | 87.96 ± 1.66 (n=3) |
| gcn+gate | 87.87 ± 2.08 (n=3) | 89.13 ± 1.22 (n=3) |
| gcnii | 85.00 ± 3.88 (n=3) | 86.45 ± 3.17 (n=3) |
| gcnii+cosine | 84.68 ± 2.50 (n=3) | 85.80 ± 3.83 (n=3) |
| gcnii+gate | 85.88 ± 2.37 (n=3) | 86.86 ± 3.30 (n=3) |
| mlp | 57.75 ± 3.24 (n=3) | 56.13 ± 4.27 (n=3) |
| nhdp | 82.65 ± 2.13 (n=3) | 83.29 ± 2.80 (n=3) |
| nhdp-published | 78.88 ± 1.54 (n=3) | 80.48 ± 4.09 (n=3) |
| nhdp-published 8 parts | 76.85 ± 2.64 (n=3) | 79.62 ± 3.21 (n=3) |
| sgc | 79.92 ± 4.49 (n=3) | 82.09 ± 4.37 (n=3) |
| sgc+cosine | 82.72 ± 3.59 (n=3) | 84.73 ± 3.48 (n=3) |
| sgc+gate | 84.77 ± 2.84 (n=3) | 86.34 ± 3.89 (n=3) |

## timings.epoch_s_mean (seconds per training epoch (one thread))

**timings.epoch_s_mean**

| tag | tag+nodes=50000 | tag+nodes=100000 |
|---|---|---|
| appnp | 0.65 ± 0.32 (n=3) | 1.10 ± 0.08 (n=3) |
| appnp+cosine | 0.56 ± 0.29 (n=3) | 1.32 ± 0.90 (n=3) |
| appnp+gate | 0.67 ± 0.48 (n=3) | 1.05 ± 0.16 (n=3) |
| gat | 0.85 ± 0.53 (n=3) | 1.64 ± 0.26 (n=3) |
| gcn | 0.56 ± 0.03 (n=3) | 1.57 ± 0.36 (n=3) |
| gcn+cosine | 0.54 ± 0.05 (n=3) | 1.39 ± 0.05 (n=3) |
| gcn+gate | 0.65 ± 0.34 (n=3) | 1.33 ± 0.79 (n=3) |
| gcnii | 2.50 ± 1.12 (n=3) | 4.79 ± 2.03 (n=3) |
| gcnii+cosine | 3.87 ± 0.60 (n=3) | 7.98 ± 2.75 (n=3) |
| gcnii+gate | 4.41 ± 1.15 (n=3) | 8.60 ± 3.84 (n=3) |
| mlp | 0.41 ± 0.12 (n=3) | 0.86 ± 0.45 (n=3) |
| nhdp | 1.38 ± 0.24 (n=3) | 3.77 ± 1.69 (n=3) |
| nhdp-published | 2.00 ± 0.29 (n=3) | 5.08 ± 1.20 (n=3) |
| nhdp-published 8 parts | 1.25 ± 0.27 (n=3) | 3.58 ± 1.01 (n=3) |
| sgc | 0.05 ± 0.01 (n=3) | 0.09 ± 0.03 (n=3) |
| sgc+cosine | 0.05 ± 0.01 (n=3) | 0.08 ± 0.03 (n=3) |
| sgc+gate | 0.04 ± 0.01 (n=3) | 0.09 ± 0.02 (n=3) |

## peak_rss_mb (peak resident memory of the run's process in MB)

**peak_rss_mb**

| tag | tag+nodes=50000 | tag+nodes=100000 |
|---|---|---|
| appnp | 1047.11 ± 27.92 (n=3) | 1527.20 ± 13.44 (n=3) |
| appnp+cosine | 1074.09 ± 14.62 (n=3) | 1562.76 ± 4.44 (n=3) |
| appnp+gate | 1114.00 ± 5.93 (n=3) | 1622.83 ± 8.04 (n=3) |
| gat | 1462.51 ± 33.20 (n=3) | 2306.61 ± 77.84 (n=3) |
| gcn | 1127.40 ± 6.72 (n=3) | 1691.13 ± 5.91 (n=3) |
| gcn+cosine | 1142.24 ± 6.69 (n=3) | 1724.60 ± 0.94 (n=3) |
| gcn+gate | 1187.70 ± 6.82 (n=3) | 1776.35 ± 1.90 (n=3) |
| gcnii | 1639.77 ± 30.82 (n=3) | 2707.93 ± 83.75 (n=3) |
| gcnii+cosine | 2237.51 ± 103.73 (n=3) | 3913.81 ± 100.27 (n=3) |
| gcnii+gate | 2288.02 ± 42.33 (n=3) | 3921.54 ± 161.03 (n=3) |
| mlp | 972.61 ± 55.34 (n=3) | 1371.80 ± 0.72 (n=3) |
| nhdp | 1743.27 ± 43.27 (n=3) | 3951.10 ± 222.93 (n=3) |
| nhdp-published | 1891.55 ± 146.69 (n=3) | 4019.15 ± 228.11 (n=3) |
| nhdp-published 8 parts | 1098.81 ± 47.21 (n=3) | 1585.04 ± 19.57 (n=3) |
| sgc | 1097.51 ± 0.40 (n=3) | 1664.05 ± 0.76 (n=3) |
| sgc+cosine | 1056.43 ± 2.57 (n=3) | 1577.16 ± 3.57 (n=3) |
| sgc+gate | 1103.01 ± 1.61 (n=3) | 1635.75 ± 20.15 (n=3) |

