# tag_probe

Sweep `configs/tag_probe.toml`: 1050 runs expected, 32 completed, 0 failed, 1018 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: c7a4e0a78fc653ae705f0b8ec15ecd647fa6e1ae

## test (accuracy in %)

**test**

| tag | tag | tag+a0=1 | tag+a0=3 | tag+a0=10 | tag+community_size=10 | tag+community_size=30 | tag+community_size=300 | tag+community_size=1000 | tag+noise=0 | tag+noise=0.2 | tag+noise=0.6 | tag+noise=0.8 | tag+topics_per_class=1 | tag+topics_per_class=2 | tag+topics_per_class=8 | tag+topics_per_class=16 | tag+words=10 | tag+words=25 | tag+words=100 | tag+words=200 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HDP |  |  |  |  |  |  |  | 64.38 (n=1) |  | 84.60 (n=1) | 69.41 (n=1) |  | 92.68 (n=1) |  |  |  | 68.33 (n=1) | 77.15 (n=1) |  |  |
| Louvain | 82.23 (n=1) | 74.05 (n=1) |  |  | 85.30 (n=1) |  |  |  |  |  |  | 41.74 (n=1) |  | 84.63 (n=1) | 73.61 (n=1) |  |  |  |  | 84.58 (n=1) |
| n-HDP |  |  |  | 66.73 (n=1) |  | 89.45 (n=1) | 77.95 (n=1) |  | 87.67 (n=1) | 84.32 (n=1) |  |  |  |  |  |  | 68.46 (n=1) |  |  |  |
| n-HDP from DP |  |  |  |  |  |  |  |  |  |  | 71.39 (n=1) | 65.23 (n=1) | 91.60 (n=1) | 89.80 (n=1) |  |  |  | 73.29 (n=1) | 92.30 (n=1) |  |
| random | 84.95 (n=1) | 72.36 (n=1) | 65.16 (n=1) |  | 84.68 (n=1) | 85.71 (n=1) |  |  | 82.84 (n=1) |  |  |  |  |  |  | 65.00 (n=1) |  |  |  |  |

## probe.plain.test (accuracy in %: the same probe without a gate)

**probe.plain.test**

| tag | tag | tag+a0=1 | tag+a0=3 | tag+a0=10 | tag+community_size=10 | tag+community_size=30 | tag+community_size=300 | tag+community_size=1000 | tag+noise=0 | tag+noise=0.2 | tag+noise=0.6 | tag+noise=0.8 | tag+topics_per_class=1 | tag+topics_per_class=2 | tag+topics_per_class=8 | tag+topics_per_class=16 | tag+words=10 | tag+words=25 | tag+words=100 | tag+words=200 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HDP |  |  |  |  |  |  |  | 47.55 (n=1) |  | 79.35 (n=1) | 56.99 (n=1) |  | 88.83 (n=1) |  |  |  | 67.76 (n=1) | 76.00 (n=1) |  |  |
| Louvain | 82.18 (n=1) | 74.22 (n=1) |  |  | 84.42 (n=1) |  |  |  |  |  |  | 42.66 (n=1) |  | 84.38 (n=1) | 72.74 (n=1) |  |  |  |  | 84.85 (n=1) |
| n-HDP |  |  |  | 49.94 (n=1) |  | 85.55 (n=1) | 70.53 (n=1) |  | 84.23 (n=1) | 79.51 (n=1) |  |  |  |  |  |  | 67.93 (n=1) |  |  |  |
| n-HDP from DP |  |  |  |  |  |  |  |  |  |  | 59.94 (n=1) | 43.12 (n=1) | 86.73 (n=1) | 86.08 (n=1) |  |  |  | 73.19 (n=1) | 84.55 (n=1) |  |
| random | 84.55 (n=1) | 71.19 (n=1) | 60.56 (n=1) |  | 83.98 (n=1) | 85.81 (n=1) |  |  | 82.99 (n=1) |  |  |  |  |  |  | 64.30 (n=1) |  |  |  |  |

## planted.gate_auc (chance that an edge inside a class has a larger gate than an edge between classes)

**planted.gate_auc**

| tag | tag | tag+a0=1 | tag+a0=3 | tag+a0=10 | tag+community_size=10 | tag+community_size=30 | tag+community_size=300 | tag+community_size=1000 | tag+noise=0 | tag+noise=0.2 | tag+noise=0.6 | tag+noise=0.8 | tag+topics_per_class=1 | tag+topics_per_class=2 | tag+topics_per_class=8 | tag+topics_per_class=16 | tag+words=10 | tag+words=25 | tag+words=100 | tag+words=200 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HDP |  |  |  |  |  |  |  | 0.74 (n=1) |  | 0.84 (n=1) | 0.76 (n=1) |  | 0.89 (n=1) |  |  |  | 0.52 (n=1) | 0.69 (n=1) |  |  |
| Louvain | 0.60 (n=1) | 0.57 (n=1) |  |  | 0.64 (n=1) |  |  |  |  |  |  | 0.51 (n=1) |  | 0.60 (n=1) | 0.57 (n=1) |  |  |  |  | 0.59 (n=1) |
| n-HDP |  |  |  | 0.77 (n=1) |  | 0.87 (n=1) | 0.79 (n=1) |  | 0.84 (n=1) | 0.85 (n=1) |  |  |  |  |  |  | 0.54 (n=1) |  |  |  |
| n-HDP from DP |  |  |  |  |  |  |  |  |  |  | 0.77 (n=1) | 0.74 (n=1) | 0.88 (n=1) | 0.87 (n=1) |  |  |  | 0.58 (n=1) | 0.91 (n=1) |  |
| random | 0.50 (n=1) | 0.50 (n=1) | 0.50 (n=1) |  | 0.50 (n=1) | 0.50 (n=1) |  |  | 0.50 (n=1) |  |  |  |  |  |  | 0.50 (n=1) |  |  |  |  |

## planted.homophily_gated (share of the gated edge weight that stays inside a class)

**planted.homophily_gated**

| tag | tag | tag+a0=1 | tag+a0=3 | tag+a0=10 | tag+community_size=10 | tag+community_size=30 | tag+community_size=300 | tag+community_size=1000 | tag+noise=0 | tag+noise=0.2 | tag+noise=0.6 | tag+noise=0.8 | tag+topics_per_class=1 | tag+topics_per_class=2 | tag+topics_per_class=8 | tag+topics_per_class=16 | tag+words=10 | tag+words=25 | tag+words=100 | tag+words=200 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HDP |  |  |  |  |  |  |  | 0.62 (n=1) |  | 0.93 (n=1) | 0.80 (n=1) |  | 0.97 (n=1) |  |  |  | 0.62 (n=1) | 0.84 (n=1) |  |  |
| Louvain | 0.67 (n=1) | 0.55 (n=1) |  |  | 0.66 (n=1) |  |  |  |  |  |  | 0.21 (n=1) |  | 0.66 (n=1) | 0.53 (n=1) |  |  |  |  | 0.64 (n=1) |
| n-HDP |  |  |  | 0.58 (n=1) |  | 0.93 (n=1) | 0.79 (n=1) |  | 0.91 (n=1) | 0.91 (n=1) |  |  |  |  |  |  | 0.64 (n=1) |  |  |  |
| n-HDP from DP |  |  |  |  |  |  |  |  |  |  | 0.65 (n=1) | 0.49 (n=1) | 0.94 (n=1) | 0.93 (n=1) |  |  |  | 0.67 (n=1) | 0.96 (n=1) |  |
| random | 0.62 (n=1) | 0.48 (n=1) | 0.38 (n=1) |  | 0.57 (n=1) | 0.62 (n=1) |  |  | 0.63 (n=1) |  |  |  |  |  |  | 0.41 (n=1) |  |  |  |  |

## planted.gate_same_class (mean gate of the edges inside a class)

**planted.gate_same_class**

| tag | tag | tag+a0=1 | tag+a0=3 | tag+a0=10 | tag+community_size=10 | tag+community_size=30 | tag+community_size=300 | tag+community_size=1000 | tag+noise=0 | tag+noise=0.2 | tag+noise=0.6 | tag+noise=0.8 | tag+topics_per_class=1 | tag+topics_per_class=2 | tag+topics_per_class=8 | tag+topics_per_class=16 | tag+words=10 | tag+words=25 | tag+words=100 | tag+words=200 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HDP |  |  |  |  |  |  |  | 0.25 (n=1) |  | 0.33 (n=1) | 0.24 (n=1) |  | 0.31 (n=1) |  |  |  | 0.07 (n=1) | 0.16 (n=1) |  |  |
| Louvain | 0.97 (n=1) | 0.97 (n=1) |  |  | 0.97 (n=1) |  |  |  |  |  |  | 0.41 (n=1) |  | 0.97 (n=1) | 0.97 (n=1) |  |  |  |  | 0.97 (n=1) |
| n-HDP |  |  |  | 0.39 (n=1) |  | 0.53 (n=1) | 0.39 (n=1) |  | 0.47 (n=1) | 0.46 (n=1) |  |  |  |  |  |  | 0.15 (n=1) |  |  |  |
| n-HDP from DP |  |  |  |  |  |  |  |  |  |  | 0.41 (n=1) | 0.37 (n=1) | 0.42 (n=1) | 0.46 (n=1) |  |  |  | 0.23 (n=1) | 0.56 (n=1) |  |
| random | 0.05 (n=1) | 0.05 (n=1) | 0.05 (n=1) |  | 0.01 (n=1) | 0.01 (n=1) |  |  | 0.05 (n=1) |  |  |  |  |  |  | 0.05 (n=1) |  |  |  |  |

## planted.gate_cross_class (mean gate of the edges between classes)

**planted.gate_cross_class**

| tag | tag | tag+a0=1 | tag+a0=3 | tag+a0=10 | tag+community_size=10 | tag+community_size=30 | tag+community_size=300 | tag+community_size=1000 | tag+noise=0 | tag+noise=0.2 | tag+noise=0.6 | tag+noise=0.8 | tag+topics_per_class=1 | tag+topics_per_class=2 | tag+topics_per_class=8 | tag+topics_per_class=16 | tag+words=10 | tag+words=25 | tag+words=100 | tag+words=200 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HDP |  |  |  |  |  |  |  | 0.05 (n=1) |  | 0.03 (n=1) | 0.03 (n=1) |  | 0.02 (n=1) |  |  |  | 0.06 (n=1) | 0.05 (n=1) |  |  |
| Louvain | 0.77 (n=1) | 0.82 (n=1) |  |  | 0.68 (n=1) |  |  |  |  |  |  | 0.40 (n=1) |  | 0.78 (n=1) | 0.82 (n=1) |  |  |  |  | 0.79 (n=1) |
| n-HDP |  |  |  | 0.09 (n=1) |  | 0.07 (n=1) | 0.10 (n=1) |  | 0.09 (n=1) | 0.06 (n=1) |  |  |  |  |  |  | 0.12 (n=1) |  |  |  |
| n-HDP from DP |  |  |  |  |  |  |  |  |  |  | 0.11 (n=1) | 0.11 (n=1) | 0.05 (n=1) | 0.06 (n=1) |  |  |  | 0.15 (n=1) | 0.04 (n=1) |  |
| random | 0.05 (n=1) | 0.05 (n=1) | 0.05 (n=1) |  | 0.01 (n=1) | 0.01 (n=1) |  |  | 0.05 (n=1) |  |  |  |  |  |  | 0.05 (n=1) |  |  |  |  |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 2d97cf8aeff9 | tag | probe | n-HDP | 2 | 0 |
| eefc3947b0d0 | tag | probe | HDP | 2 | 0 |
| a0295c26d1f6 | tag | probe | n-HDP from DP | 2 | 0 |
| cfb5f5c568fc | tag | probe | random | 2 | 0 |
| c69fa8d55f2b | tag | probe | n-HDP | 2 | 1 |
| c8e84bc4857a | tag | probe | HDP | 2 | 1 |
| 79a1c97195fe | tag | probe | n-HDP from DP | 2 | 1 |
| 87550059ee1a | tag | probe | Louvain | 2 | 1 |
| d19955e5eea7 | tag | probe | random | 2 | 1 |
| 35aa433cdba5 | tag | probe | n-HDP | 2 | 2 |
| cd3a74ee5ccd | tag | probe | HDP | 2 | 2 |
| 0a58394a4157 | tag | probe | n-HDP from DP | 2 | 2 |
| f9a19a469059 | tag | probe | Louvain | 2 | 2 |
| 8feb6078546e | tag | probe | n-HDP | 2 | 3 |
| cb1c97d873de | tag | probe | HDP | 2 | 3 |
| e901a8355e5f | tag | probe | n-HDP from DP | 2 | 3 |
| b68ea73903fc | tag | probe | Louvain | 2 | 3 |
| 51f7764608d1 | tag | probe | random | 2 | 3 |
| ddf70e3aaf88 | tag | probe | n-HDP | 2 | 4 |
| 6c03f971ccd4 | tag | probe | HDP | 2 | 4 |
| 55cdf20748a2 | tag | probe | n-HDP from DP | 2 | 4 |
| e97aaeef488f | tag | probe | Louvain | 2 | 4 |
| f11f4c804cf8 | tag | probe | random | 2 | 4 |
| bf1e4eb01826 | tag | probe | n-HDP | 2 | 5 |
| 33130882d783 | tag | probe | HDP | 2 | 5 |
| 4b69d4aa93ae | tag | probe | n-HDP from DP | 2 | 5 |
| 00fdef555d68 | tag | probe | Louvain | 2 | 5 |
| e05b635fe281 | tag | probe | random | 2 | 5 |
| 4c60e9323b29 | tag | probe | n-HDP | 2 | 6 |
| e13156502501 | tag | probe | HDP | 2 | 6 |
| b0d34a796714 | tag | probe | n-HDP from DP | 2 | 6 |
| e92950f85890 | tag | probe | Louvain | 2 | 6 |
| 00ad511a3bef | tag | probe | random | 2 | 6 |
| 87a6c9d6a92b | tag | probe | n-HDP | 2 | 7 |
| 9170bd9f017f | tag | probe | HDP | 2 | 7 |
| ef44160c3d13 | tag | probe | n-HDP from DP | 2 | 7 |
| 969e2bc900c7 | tag | probe | Louvain | 2 | 7 |
| 239dbed91bf1 | tag | probe | random | 2 | 7 |
| 52e367efcd20 | tag | probe | n-HDP | 2 | 8 |
| 2d6082d347e2 | tag | probe | HDP | 2 | 8 |
| cde672573c35 | tag | probe | n-HDP from DP | 2 | 8 |
| 9d5e10e3ca3e | tag | probe | Louvain | 2 | 8 |
| c9b68e9b89d0 | tag | probe | random | 2 | 8 |
| 7723af7f37cb | tag | probe | n-HDP | 2 | 9 |
| 542d5cf60e70 | tag | probe | HDP | 2 | 9 |
| 64707dbb7227 | tag | probe | n-HDP from DP | 2 | 9 |
| 38b7e294d31d | tag | probe | Louvain | 2 | 9 |
| 9b44163567fc | tag | probe | random | 2 | 9 |
| fa73ce03ee9e | tag+noise=0 | probe | n-HDP | 2 | 0 |
| 4affffe0fd02 | tag+noise=0 | probe | HDP | 2 | 0 |
| 5dc6576aadb8 | tag+noise=0 | probe | n-HDP from DP | 2 | 0 |
| d323633c5c48 | tag+noise=0 | probe | Louvain | 2 | 0 |
| 1e15d6f3047e | tag+noise=0 | probe | random | 2 | 0 |
| 676716504a82 | tag+noise=0 | probe | n-HDP | 2 | 1 |
| 6f8c8f525bf0 | tag+noise=0 | probe | HDP | 2 | 1 |
| 1ae87adf4031 | tag+noise=0 | probe | n-HDP from DP | 2 | 1 |
| 311f3b2adbb3 | tag+noise=0 | probe | Louvain | 2 | 1 |
| 2d328f58e63f | tag+noise=0 | probe | random | 2 | 1 |
| b2978baff4aa | tag+noise=0 | probe | n-HDP | 2 | 2 |
| 8865db1d967a | tag+noise=0 | probe | HDP | 2 | 2 |
| cec5c3cd327e | tag+noise=0 | probe | n-HDP from DP | 2 | 2 |
| d2cf0888e3b1 | tag+noise=0 | probe | Louvain | 2 | 2 |
| 88df130a7313 | tag+noise=0 | probe | random | 2 | 2 |
| 4fea74d7b9ad | tag+noise=0 | probe | n-HDP | 2 | 3 |
| 3fc204b038c5 | tag+noise=0 | probe | HDP | 2 | 3 |
| 45be882eab5a | tag+noise=0 | probe | n-HDP from DP | 2 | 3 |
| 696fe7fa5d04 | tag+noise=0 | probe | Louvain | 2 | 3 |
| 029e37270a7b | tag+noise=0 | probe | n-HDP | 2 | 4 |
| 4d16ccece9bb | tag+noise=0 | probe | HDP | 2 | 4 |
| 44a655122f68 | tag+noise=0 | probe | n-HDP from DP | 2 | 4 |
| 2bf72ac7c10b | tag+noise=0 | probe | Louvain | 2 | 4 |
| 38c18f9608e7 | tag+noise=0 | probe | random | 2 | 4 |
| c136c2cc70f5 | tag+noise=0 | probe | n-HDP | 2 | 5 |
| 47a549a4a988 | tag+noise=0 | probe | HDP | 2 | 5 |
| 0d768cd487db | tag+noise=0 | probe | n-HDP from DP | 2 | 5 |
| 031c404e755c | tag+noise=0 | probe | Louvain | 2 | 5 |
| 6e5a6a9185da | tag+noise=0 | probe | random | 2 | 5 |
| 86833ba14d7c | tag+noise=0 | probe | HDP | 2 | 6 |
| efb9afd93333 | tag+noise=0 | probe | n-HDP from DP | 2 | 6 |
| ea5bd4270d2f | tag+noise=0 | probe | Louvain | 2 | 6 |
| 4d137b820b97 | tag+noise=0 | probe | random | 2 | 6 |
| 79c0597e6dcc | tag+noise=0 | probe | n-HDP | 2 | 7 |
| 2bebfc1eb3f5 | tag+noise=0 | probe | HDP | 2 | 7 |
| d975e6496a52 | tag+noise=0 | probe | n-HDP from DP | 2 | 7 |
| d8d13788ba2e | tag+noise=0 | probe | Louvain | 2 | 7 |
| e1f03dcbf2e9 | tag+noise=0 | probe | random | 2 | 7 |
| db4b915e4f2c | tag+noise=0 | probe | n-HDP | 2 | 8 |
| 3ed18804f060 | tag+noise=0 | probe | HDP | 2 | 8 |
| a5b1a9298cbf | tag+noise=0 | probe | n-HDP from DP | 2 | 8 |
| 5ef1fb958be5 | tag+noise=0 | probe | Louvain | 2 | 8 |
| 4134ad7b705e | tag+noise=0 | probe | random | 2 | 8 |
| 8e1a2cf73c66 | tag+noise=0 | probe | n-HDP | 2 | 9 |
| d708a1fa459e | tag+noise=0 | probe | HDP | 2 | 9 |
| fb80dbb72b75 | tag+noise=0 | probe | n-HDP from DP | 2 | 9 |
| f0f595f99718 | tag+noise=0 | probe | Louvain | 2 | 9 |
| 4adf43701bfc | tag+noise=0 | probe | random | 2 | 9 |
| a07b82af38ff | tag+noise=0.2 | probe | n-HDP | 2 | 0 |
| 6cf69da99d58 | tag+noise=0.2 | probe | HDP | 2 | 0 |
| 8801c00d03ba | tag+noise=0.2 | probe | n-HDP from DP | 2 | 0 |
| 6bb2ebf29cd4 | tag+noise=0.2 | probe | Louvain | 2 | 0 |
| f94ca19126e8 | tag+noise=0.2 | probe | random | 2 | 0 |
| d284d4b4ba3e | tag+noise=0.2 | probe | n-HDP | 2 | 1 |
| a26e2e40ea23 | tag+noise=0.2 | probe | HDP | 2 | 1 |
| 5ac5e9b8ae44 | tag+noise=0.2 | probe | n-HDP from DP | 2 | 1 |
| 7616877f2e3b | tag+noise=0.2 | probe | Louvain | 2 | 1 |
| 48cde32f1deb | tag+noise=0.2 | probe | random | 2 | 1 |
| 752a71007902 | tag+noise=0.2 | probe | n-HDP | 2 | 2 |
| df9029e61cf4 | tag+noise=0.2 | probe | HDP | 2 | 2 |
| cebd73af90c7 | tag+noise=0.2 | probe | n-HDP from DP | 2 | 2 |
| e4c931ce1780 | tag+noise=0.2 | probe | Louvain | 2 | 2 |
| b7d7b758e86c | tag+noise=0.2 | probe | random | 2 | 2 |
| c45e9f1ba64c | tag+noise=0.2 | probe | n-HDP | 2 | 3 |
| e97690f4dead | tag+noise=0.2 | probe | HDP | 2 | 3 |
| 9141541e5213 | tag+noise=0.2 | probe | n-HDP from DP | 2 | 3 |
| 6f548c99d3d0 | tag+noise=0.2 | probe | Louvain | 2 | 3 |
| 1bd3505b5658 | tag+noise=0.2 | probe | random | 2 | 3 |
| 6dfd0d7eecf4 | tag+noise=0.2 | probe | n-HDP | 2 | 4 |
| 2b23b9bb1c7d | tag+noise=0.2 | probe | HDP | 2 | 4 |
| 44abd6e6ecc5 | tag+noise=0.2 | probe | n-HDP from DP | 2 | 4 |
| a22449003fa5 | tag+noise=0.2 | probe | Louvain | 2 | 4 |
| 66d24d688f06 | tag+noise=0.2 | probe | random | 2 | 4 |
| ef62b0848d3d | tag+noise=0.2 | probe | n-HDP | 2 | 5 |
| 4f5de82df22f | tag+noise=0.2 | probe | HDP | 2 | 5 |
| 5b9d98476318 | tag+noise=0.2 | probe | n-HDP from DP | 2 | 5 |
| 3c987e6f20b2 | tag+noise=0.2 | probe | Louvain | 2 | 5 |
| a8f33c257374 | tag+noise=0.2 | probe | random | 2 | 5 |
| 6a837dc4ee86 | tag+noise=0.2 | probe | n-HDP | 2 | 6 |
| 9ed36bf95c26 | tag+noise=0.2 | probe | HDP | 2 | 6 |
| 0da8acee8ce5 | tag+noise=0.2 | probe | n-HDP from DP | 2 | 6 |
| 27e4e9452f90 | tag+noise=0.2 | probe | Louvain | 2 | 6 |
| 4d1de398bd48 | tag+noise=0.2 | probe | random | 2 | 6 |
| e21ba6192d79 | tag+noise=0.2 | probe | HDP | 2 | 7 |
| c097b16f74b0 | tag+noise=0.2 | probe | n-HDP from DP | 2 | 7 |
| bc67f2141130 | tag+noise=0.2 | probe | Louvain | 2 | 7 |
| 9c7449de58e1 | tag+noise=0.2 | probe | random | 2 | 7 |
| 53fb1ed328ff | tag+noise=0.2 | probe | n-HDP | 2 | 8 |
| 2720c291635e | tag+noise=0.2 | probe | HDP | 2 | 8 |
| 58252ff9e35f | tag+noise=0.2 | probe | n-HDP from DP | 2 | 8 |
| eeb842e4bd65 | tag+noise=0.2 | probe | Louvain | 2 | 8 |
| 705969fb90d3 | tag+noise=0.2 | probe | random | 2 | 8 |
| be28f73885ae | tag+noise=0.2 | probe | n-HDP | 2 | 9 |
| bc0dca48c7cc | tag+noise=0.2 | probe | n-HDP from DP | 2 | 9 |
| 8b7dbeca5791 | tag+noise=0.2 | probe | Louvain | 2 | 9 |
| 8922ea766ad8 | tag+noise=0.2 | probe | random | 2 | 9 |
| 321a1d71d534 | tag+noise=0.4 | probe | n-HDP | 2 | 0 |
| 8804383d8646 | tag+noise=0.4 | probe | HDP | 2 | 0 |
| f480ee5a5013 | tag+noise=0.4 | probe | n-HDP from DP | 2 | 0 |
| e11141ec3c66 | tag+noise=0.4 | probe | Louvain | 2 | 0 |
| 41beb82b87df | tag+noise=0.4 | probe | random | 2 | 0 |
| 6252561b9b76 | tag+noise=0.4 | probe | n-HDP | 2 | 1 |
| 73ef5f240425 | tag+noise=0.4 | probe | HDP | 2 | 1 |
| d4bb7d79f56b | tag+noise=0.4 | probe | n-HDP from DP | 2 | 1 |
| 63d6916efc26 | tag+noise=0.4 | probe | Louvain | 2 | 1 |
| 85abd20e732d | tag+noise=0.4 | probe | random | 2 | 1 |
| 33897805f67d | tag+noise=0.4 | probe | n-HDP | 2 | 2 |
| d9646ccf6445 | tag+noise=0.4 | probe | HDP | 2 | 2 |
| 68a67f8202ef | tag+noise=0.4 | probe | n-HDP from DP | 2 | 2 |
| 36186d33beef | tag+noise=0.4 | probe | Louvain | 2 | 2 |
| 0b350322cf20 | tag+noise=0.4 | probe | random | 2 | 2 |
| 4d1b1b380d76 | tag+noise=0.4 | probe | n-HDP | 2 | 3 |
| 7a496af3e86f | tag+noise=0.4 | probe | HDP | 2 | 3 |
| d626377e478c | tag+noise=0.4 | probe | n-HDP from DP | 2 | 3 |
| 534b5f93d46e | tag+noise=0.4 | probe | Louvain | 2 | 3 |
| 8402b6966f69 | tag+noise=0.4 | probe | random | 2 | 3 |
| b43bd6249385 | tag+noise=0.4 | probe | n-HDP | 2 | 4 |
| 322b03aa88b2 | tag+noise=0.4 | probe | HDP | 2 | 4 |
| 75c8b0ff4e70 | tag+noise=0.4 | probe | n-HDP from DP | 2 | 4 |
| 97c536f4a1ec | tag+noise=0.4 | probe | Louvain | 2 | 4 |
| 41a2ff0f6f8e | tag+noise=0.4 | probe | random | 2 | 4 |
| 39e2332071f7 | tag+noise=0.4 | probe | n-HDP | 2 | 5 |
| d7156af3beac | tag+noise=0.4 | probe | HDP | 2 | 5 |
| 53babdf6e34c | tag+noise=0.4 | probe | n-HDP from DP | 2 | 5 |
| b2d896d67d50 | tag+noise=0.4 | probe | Louvain | 2 | 5 |
| b2b5ae83a10c | tag+noise=0.4 | probe | random | 2 | 5 |
| 62fb566bbbcd | tag+noise=0.4 | probe | n-HDP | 2 | 6 |
| 3768a92afce6 | tag+noise=0.4 | probe | HDP | 2 | 6 |
| 00ac6a7c2476 | tag+noise=0.4 | probe | n-HDP from DP | 2 | 6 |
| c63df165aea5 | tag+noise=0.4 | probe | Louvain | 2 | 6 |
| 6e5f88dfb74a | tag+noise=0.4 | probe | random | 2 | 6 |
| 34d1690434c2 | tag+noise=0.4 | probe | n-HDP | 2 | 7 |
| 4664ee0b7e7a | tag+noise=0.4 | probe | HDP | 2 | 7 |
| 408105aed09a | tag+noise=0.4 | probe | n-HDP from DP | 2 | 7 |
| 8eaa695ecada | tag+noise=0.4 | probe | Louvain | 2 | 7 |
| fc880e473032 | tag+noise=0.4 | probe | random | 2 | 7 |
| aeda962fc2f7 | tag+noise=0.4 | probe | n-HDP | 2 | 8 |
| 3401dc328046 | tag+noise=0.4 | probe | HDP | 2 | 8 |
| 792e291d3359 | tag+noise=0.4 | probe | n-HDP from DP | 2 | 8 |
| 7fe083294e2a | tag+noise=0.4 | probe | Louvain | 2 | 8 |
| 2193ee3dea18 | tag+noise=0.4 | probe | random | 2 | 8 |
| 317de9d10537 | tag+noise=0.4 | probe | n-HDP | 2 | 9 |
| 10ead3ed0c28 | tag+noise=0.4 | probe | HDP | 2 | 9 |
| fe446c3dcad2 | tag+noise=0.4 | probe | n-HDP from DP | 2 | 9 |
| c15e9f275333 | tag+noise=0.4 | probe | Louvain | 2 | 9 |
| d4272af05612 | tag+noise=0.4 | probe | random | 2 | 9 |
| dddd63a23e9a | tag+noise=0.6 | probe | n-HDP | 2 | 0 |
| 13dde7cb66d8 | tag+noise=0.6 | probe | n-HDP from DP | 2 | 0 |
| 2907c249f652 | tag+noise=0.6 | probe | Louvain | 2 | 0 |
| 09e855209505 | tag+noise=0.6 | probe | random | 2 | 0 |
| e493ef853b0e | tag+noise=0.6 | probe | n-HDP | 2 | 1 |
| 45103d1a845a | tag+noise=0.6 | probe | HDP | 2 | 1 |
| 08455f23a95a | tag+noise=0.6 | probe | n-HDP from DP | 2 | 1 |
| 090df032f0ab | tag+noise=0.6 | probe | Louvain | 2 | 1 |
| 28367dc1e289 | tag+noise=0.6 | probe | random | 2 | 1 |
| 582fc625d658 | tag+noise=0.6 | probe | n-HDP | 2 | 2 |
| c4c0b2ef15d9 | tag+noise=0.6 | probe | HDP | 2 | 2 |
| 39fdc56ba371 | tag+noise=0.6 | probe | Louvain | 2 | 2 |
| d5e1efb87323 | tag+noise=0.6 | probe | random | 2 | 2 |
| 36eb2edf73af | tag+noise=0.6 | probe | n-HDP | 2 | 3 |
| 11a60fc355c5 | tag+noise=0.6 | probe | HDP | 2 | 3 |
| 91cce17fea05 | tag+noise=0.6 | probe | n-HDP from DP | 2 | 3 |
| f99c599b429c | tag+noise=0.6 | probe | Louvain | 2 | 3 |
| 6e4c2e11b81d | tag+noise=0.6 | probe | random | 2 | 3 |
| aa543dc41a57 | tag+noise=0.6 | probe | n-HDP | 2 | 4 |
| 8d04f1d025b0 | tag+noise=0.6 | probe | HDP | 2 | 4 |
| a946eb02d7e7 | tag+noise=0.6 | probe | n-HDP from DP | 2 | 4 |
| 1172e25580b4 | tag+noise=0.6 | probe | Louvain | 2 | 4 |
| 61566d272505 | tag+noise=0.6 | probe | random | 2 | 4 |
| 98c2add0726a | tag+noise=0.6 | probe | n-HDP | 2 | 5 |
| 6d396030827f | tag+noise=0.6 | probe | HDP | 2 | 5 |
| 88891fa4d228 | tag+noise=0.6 | probe | n-HDP from DP | 2 | 5 |
| 74737c43809b | tag+noise=0.6 | probe | Louvain | 2 | 5 |
| 174dbfb82d09 | tag+noise=0.6 | probe | random | 2 | 5 |
| 7e66e8a06bfb | tag+noise=0.6 | probe | n-HDP | 2 | 6 |
| 167ddb06fb16 | tag+noise=0.6 | probe | HDP | 2 | 6 |
| 531865b2d50d | tag+noise=0.6 | probe | n-HDP from DP | 2 | 6 |
| dbed83d685c8 | tag+noise=0.6 | probe | Louvain | 2 | 6 |
| 6158698a1b43 | tag+noise=0.6 | probe | random | 2 | 6 |
| 1924a28b5696 | tag+noise=0.6 | probe | n-HDP | 2 | 7 |
| e8b85af993b6 | tag+noise=0.6 | probe | HDP | 2 | 7 |
| 90a3bc66a0a3 | tag+noise=0.6 | probe | n-HDP from DP | 2 | 7 |
| 9a5b1d6d176b | tag+noise=0.6 | probe | Louvain | 2 | 7 |
| b166f1beb062 | tag+noise=0.6 | probe | random | 2 | 7 |
| 18b6376b22e7 | tag+noise=0.6 | probe | n-HDP | 2 | 8 |
| 262efff219dc | tag+noise=0.6 | probe | HDP | 2 | 8 |
| 612e144cbad5 | tag+noise=0.6 | probe | n-HDP from DP | 2 | 8 |
| b24247445d64 | tag+noise=0.6 | probe | Louvain | 2 | 8 |
| 1be9948cd00f | tag+noise=0.6 | probe | random | 2 | 8 |
| 4e996cba2002 | tag+noise=0.6 | probe | n-HDP | 2 | 9 |
| d78fefd0543b | tag+noise=0.6 | probe | HDP | 2 | 9 |
| 95128412a763 | tag+noise=0.6 | probe | n-HDP from DP | 2 | 9 |
| b9afa5c07ce0 | tag+noise=0.6 | probe | Louvain | 2 | 9 |
| 4a328fc58618 | tag+noise=0.6 | probe | random | 2 | 9 |
| 5b7a0f1e24c0 | tag+noise=0.8 | probe | n-HDP | 2 | 0 |
| 8016312e767d | tag+noise=0.8 | probe | HDP | 2 | 0 |
| 272586e14d79 | tag+noise=0.8 | probe | n-HDP from DP | 2 | 0 |
| 51d61982dd2e | tag+noise=0.8 | probe | Louvain | 2 | 0 |
| 088babd027aa | tag+noise=0.8 | probe | random | 2 | 0 |
| 7fc247242fb9 | tag+noise=0.8 | probe | n-HDP | 2 | 1 |
| f102a289e039 | tag+noise=0.8 | probe | HDP | 2 | 1 |
| 366435d3245a | tag+noise=0.8 | probe | n-HDP from DP | 2 | 1 |
| fc467ab88d32 | tag+noise=0.8 | probe | Louvain | 2 | 1 |
| 53c7ef86017a | tag+noise=0.8 | probe | random | 2 | 1 |
| 2e8f6f4c87c0 | tag+noise=0.8 | probe | n-HDP | 2 | 2 |
| 776ba1885d9c | tag+noise=0.8 | probe | HDP | 2 | 2 |
| 443f70e1b9aa | tag+noise=0.8 | probe | n-HDP from DP | 2 | 2 |
| 3826b8ff4f90 | tag+noise=0.8 | probe | Louvain | 2 | 2 |
| fece171e0948 | tag+noise=0.8 | probe | random | 2 | 2 |
| 5f165f1388d3 | tag+noise=0.8 | probe | n-HDP | 2 | 3 |
| 14a8f5d165b8 | tag+noise=0.8 | probe | HDP | 2 | 3 |
| a83dc3cf784c | tag+noise=0.8 | probe | Louvain | 2 | 3 |
| 7fe4a500122b | tag+noise=0.8 | probe | random | 2 | 3 |
| 40e0157dd55a | tag+noise=0.8 | probe | n-HDP | 2 | 4 |
| 98169870fd7f | tag+noise=0.8 | probe | HDP | 2 | 4 |
| 9535900a247b | tag+noise=0.8 | probe | n-HDP from DP | 2 | 4 |
| b8ba42f49312 | tag+noise=0.8 | probe | Louvain | 2 | 4 |
| 16b0657426e4 | tag+noise=0.8 | probe | random | 2 | 4 |
| 71d57be1ec90 | tag+noise=0.8 | probe | n-HDP | 2 | 5 |
| b997a64138e5 | tag+noise=0.8 | probe | HDP | 2 | 5 |
| f96e7d4499dd | tag+noise=0.8 | probe | n-HDP from DP | 2 | 5 |
| 622dc81e3915 | tag+noise=0.8 | probe | random | 2 | 5 |
| 340702594d17 | tag+noise=0.8 | probe | n-HDP | 2 | 6 |
| db2e4ca4bdad | tag+noise=0.8 | probe | HDP | 2 | 6 |
| 7c2451f6dc59 | tag+noise=0.8 | probe | n-HDP from DP | 2 | 6 |
| 9f65726af9ce | tag+noise=0.8 | probe | Louvain | 2 | 6 |
| 090fe6fc0182 | tag+noise=0.8 | probe | random | 2 | 6 |
| 6e84036b70fe | tag+noise=0.8 | probe | n-HDP | 2 | 7 |
| 8ec37e2d802f | tag+noise=0.8 | probe | HDP | 2 | 7 |
| c9bb4e58658e | tag+noise=0.8 | probe | n-HDP from DP | 2 | 7 |
| 4f704b12c67a | tag+noise=0.8 | probe | Louvain | 2 | 7 |
| 336f20879cd4 | tag+noise=0.8 | probe | random | 2 | 7 |
| c0f26c1e88b2 | tag+noise=0.8 | probe | n-HDP | 2 | 8 |
| 567f2d42f68a | tag+noise=0.8 | probe | HDP | 2 | 8 |
| b06bf92cf100 | tag+noise=0.8 | probe | n-HDP from DP | 2 | 8 |
| 37cbf6782f9c | tag+noise=0.8 | probe | Louvain | 2 | 8 |
| b0e883897ec9 | tag+noise=0.8 | probe | random | 2 | 8 |
| 0e00f777053c | tag+noise=0.8 | probe | n-HDP | 2 | 9 |
| 028a2ba6d5ea | tag+noise=0.8 | probe | HDP | 2 | 9 |
| 90f9be4c25be | tag+noise=0.8 | probe | n-HDP from DP | 2 | 9 |
| 46d7a7c76d19 | tag+noise=0.8 | probe | Louvain | 2 | 9 |
| 049d6ca1c5c0 | tag+noise=0.8 | probe | random | 2 | 9 |
| fbcf3f49abc6 | tag+a0=1 | probe | n-HDP | 2 | 0 |
| cd1dbc8bb1df | tag+a0=1 | probe | HDP | 2 | 0 |
| 6f980de67473 | tag+a0=1 | probe | n-HDP from DP | 2 | 0 |
| 0a3d63a3ea7d | tag+a0=1 | probe | Louvain | 2 | 0 |
| 56e1b4626659 | tag+a0=1 | probe | random | 2 | 0 |
| c2e2e81f3102 | tag+a0=1 | probe | n-HDP | 2 | 1 |
| ec7a84138d07 | tag+a0=1 | probe | HDP | 2 | 1 |
| d3b029457753 | tag+a0=1 | probe | n-HDP from DP | 2 | 1 |
| ee34c3976b56 | tag+a0=1 | probe | Louvain | 2 | 1 |
| fd845f6b7a18 | tag+a0=1 | probe | random | 2 | 1 |
| f9de95167b97 | tag+a0=1 | probe | n-HDP | 2 | 2 |
| 500ab2536f09 | tag+a0=1 | probe | HDP | 2 | 2 |
| ec3d53aeb9e5 | tag+a0=1 | probe | n-HDP from DP | 2 | 2 |
| c0f9d11708d9 | tag+a0=1 | probe | Louvain | 2 | 2 |
| 65e82e497b41 | tag+a0=1 | probe | random | 2 | 2 |
| 3a16b4bb7aef | tag+a0=1 | probe | n-HDP | 2 | 3 |
| cbbef4858848 | tag+a0=1 | probe | HDP | 2 | 3 |
| 87f5e22ec81b | tag+a0=1 | probe | n-HDP from DP | 2 | 3 |
| 4c729a83facc | tag+a0=1 | probe | Louvain | 2 | 3 |
| 421a5313568e | tag+a0=1 | probe | random | 2 | 3 |
| 097d43d8d7c4 | tag+a0=1 | probe | n-HDP | 2 | 4 |
| f00f8ad9e88d | tag+a0=1 | probe | HDP | 2 | 4 |
| d7d2d74768af | tag+a0=1 | probe | n-HDP from DP | 2 | 4 |
| 66d01ac2fd8d | tag+a0=1 | probe | Louvain | 2 | 4 |
| 6907f064dff0 | tag+a0=1 | probe | random | 2 | 4 |
| 4342086c24c1 | tag+a0=1 | probe | n-HDP | 2 | 5 |
| 6e83fee71faf | tag+a0=1 | probe | HDP | 2 | 5 |
| 2fff5a14788d | tag+a0=1 | probe | n-HDP from DP | 2 | 5 |
| cd4e6b643d1e | tag+a0=1 | probe | Louvain | 2 | 5 |
| e426cb90331a | tag+a0=1 | probe | random | 2 | 5 |
| 2cdd35ea1207 | tag+a0=1 | probe | n-HDP | 2 | 6 |
| b6301b1c1094 | tag+a0=1 | probe | HDP | 2 | 6 |
| e72784fa2ee5 | tag+a0=1 | probe | n-HDP from DP | 2 | 6 |
| 3101f5c4ba21 | tag+a0=1 | probe | random | 2 | 6 |
| b399ff100e3a | tag+a0=1 | probe | n-HDP | 2 | 7 |
| bd4767f1aa66 | tag+a0=1 | probe | HDP | 2 | 7 |
| 596d16e39134 | tag+a0=1 | probe | n-HDP from DP | 2 | 7 |
| a1fde2428e22 | tag+a0=1 | probe | Louvain | 2 | 7 |
| d5286418e485 | tag+a0=1 | probe | random | 2 | 7 |
| bac9b39336ac | tag+a0=1 | probe | n-HDP | 2 | 8 |
| 1e7483dc169b | tag+a0=1 | probe | HDP | 2 | 8 |
| 2f58c793832a | tag+a0=1 | probe | n-HDP from DP | 2 | 8 |
| 00f86d994336 | tag+a0=1 | probe | Louvain | 2 | 8 |
| 9a47af96bbdc | tag+a0=1 | probe | n-HDP | 2 | 9 |
| ed5da177781d | tag+a0=1 | probe | HDP | 2 | 9 |
| fb3449690dda | tag+a0=1 | probe | n-HDP from DP | 2 | 9 |
| 28e0efab854f | tag+a0=1 | probe | Louvain | 2 | 9 |
| 77d300be3046 | tag+a0=1 | probe | random | 2 | 9 |
| eb0161fad7d3 | tag+a0=3 | probe | n-HDP | 2 | 0 |
| d268ef887eac | tag+a0=3 | probe | HDP | 2 | 0 |
| 0faef1ed1770 | tag+a0=3 | probe | n-HDP from DP | 2 | 0 |
| f4d6bb2b547b | tag+a0=3 | probe | Louvain | 2 | 0 |
| f9419ade01bd | tag+a0=3 | probe | random | 2 | 0 |
| 54dfad3c598c | tag+a0=3 | probe | n-HDP | 2 | 1 |
| 28463c7c6753 | tag+a0=3 | probe | HDP | 2 | 1 |
| 9d288ddb16b0 | tag+a0=3 | probe | n-HDP from DP | 2 | 1 |
| 475781866cbf | tag+a0=3 | probe | Louvain | 2 | 1 |
| 13c514deb5bf | tag+a0=3 | probe | random | 2 | 1 |
| c54f71f8cc57 | tag+a0=3 | probe | n-HDP | 2 | 2 |
| 28a62eead10a | tag+a0=3 | probe | HDP | 2 | 2 |
| fbe2d00333f8 | tag+a0=3 | probe | n-HDP from DP | 2 | 2 |
| a1ed15835a6f | tag+a0=3 | probe | Louvain | 2 | 2 |
| 965e6a5caf9b | tag+a0=3 | probe | random | 2 | 2 |
| d7a9f301191f | tag+a0=3 | probe | n-HDP | 2 | 3 |
| 3d822e491355 | tag+a0=3 | probe | HDP | 2 | 3 |
| f93733e41649 | tag+a0=3 | probe | n-HDP from DP | 2 | 3 |
| 770a292988c2 | tag+a0=3 | probe | Louvain | 2 | 3 |
| ec134146d6e6 | tag+a0=3 | probe | random | 2 | 3 |
| ec76dc10c4f7 | tag+a0=3 | probe | n-HDP | 2 | 4 |
| e0bd3515f419 | tag+a0=3 | probe | HDP | 2 | 4 |
| 58fa14e89855 | tag+a0=3 | probe | n-HDP from DP | 2 | 4 |
| 1ed6f6cb01ce | tag+a0=3 | probe | Louvain | 2 | 4 |
| e59d6a95467d | tag+a0=3 | probe | random | 2 | 4 |
| 842011efc83e | tag+a0=3 | probe | n-HDP | 2 | 5 |
| 380e057a7705 | tag+a0=3 | probe | HDP | 2 | 5 |
| 75732c7b2f59 | tag+a0=3 | probe | n-HDP from DP | 2 | 5 |
| eee7ff03bbe8 | tag+a0=3 | probe | Louvain | 2 | 5 |
| 0226a08ad1a6 | tag+a0=3 | probe | random | 2 | 5 |
| e492fee231dc | tag+a0=3 | probe | n-HDP | 2 | 6 |
| 0548d808237e | tag+a0=3 | probe | HDP | 2 | 6 |
| e6f549b3dbad | tag+a0=3 | probe | n-HDP from DP | 2 | 6 |
| 5374896d58b0 | tag+a0=3 | probe | Louvain | 2 | 6 |
| 726bbaa852cb | tag+a0=3 | probe | random | 2 | 6 |
| 58e8e30f42ab | tag+a0=3 | probe | n-HDP | 2 | 7 |
| 3e2ce26cd001 | tag+a0=3 | probe | HDP | 2 | 7 |
| b8fece8ddd8d | tag+a0=3 | probe | n-HDP from DP | 2 | 7 |
| 78d5ce93e962 | tag+a0=3 | probe | Louvain | 2 | 7 |
| 5c7801724165 | tag+a0=3 | probe | random | 2 | 7 |
| 532e621651bd | tag+a0=3 | probe | n-HDP | 2 | 8 |
| f84ebb1ada5c | tag+a0=3 | probe | HDP | 2 | 8 |
| 6089a758db11 | tag+a0=3 | probe | n-HDP from DP | 2 | 8 |
| 6bcdc42d70a5 | tag+a0=3 | probe | Louvain | 2 | 8 |
| b95b51aa0752 | tag+a0=3 | probe | random | 2 | 8 |
| c22d05530bf5 | tag+a0=3 | probe | n-HDP | 2 | 9 |
| 6a967b3e388d | tag+a0=3 | probe | HDP | 2 | 9 |
| fa30a2b69b7c | tag+a0=3 | probe | n-HDP from DP | 2 | 9 |
| d03bcd339669 | tag+a0=3 | probe | Louvain | 2 | 9 |
| 7b44f8dd85ff | tag+a0=10 | probe | n-HDP | 2 | 0 |
| 674f76e6613d | tag+a0=10 | probe | HDP | 2 | 0 |
| 99e636b45344 | tag+a0=10 | probe | n-HDP from DP | 2 | 0 |
| 364e4f08478d | tag+a0=10 | probe | Louvain | 2 | 0 |
| 98bf23461ce8 | tag+a0=10 | probe | random | 2 | 0 |
| fd849f13e6b7 | tag+a0=10 | probe | n-HDP | 2 | 1 |
| ebe1051797d0 | tag+a0=10 | probe | HDP | 2 | 1 |
| 249eddf79e14 | tag+a0=10 | probe | n-HDP from DP | 2 | 1 |
| eccaa8e5090e | tag+a0=10 | probe | Louvain | 2 | 1 |
| 0983f3f12a2a | tag+a0=10 | probe | random | 2 | 1 |
| c7e7211a3be3 | tag+a0=10 | probe | HDP | 2 | 2 |
| 08d7150c9486 | tag+a0=10 | probe | n-HDP from DP | 2 | 2 |
| b96ba8f7ed72 | tag+a0=10 | probe | Louvain | 2 | 2 |
| ad555b5a2350 | tag+a0=10 | probe | random | 2 | 2 |
| 238af95ad8aa | tag+a0=10 | probe | n-HDP | 2 | 3 |
| e9d725fc84a7 | tag+a0=10 | probe | HDP | 2 | 3 |
| 829f07e72269 | tag+a0=10 | probe | n-HDP from DP | 2 | 3 |
| 76593e9962f0 | tag+a0=10 | probe | Louvain | 2 | 3 |
| 894016b750d2 | tag+a0=10 | probe | random | 2 | 3 |
| a17760d6557b | tag+a0=10 | probe | n-HDP | 2 | 4 |
| d0ea5d62b30a | tag+a0=10 | probe | HDP | 2 | 4 |
| cda29b9a2a15 | tag+a0=10 | probe | n-HDP from DP | 2 | 4 |
| c05a83f4a906 | tag+a0=10 | probe | Louvain | 2 | 4 |
| c9a782905c52 | tag+a0=10 | probe | random | 2 | 4 |
| e98cb7bba795 | tag+a0=10 | probe | n-HDP | 2 | 5 |
| 750f9650bdc6 | tag+a0=10 | probe | HDP | 2 | 5 |
| c9e14a31a7e2 | tag+a0=10 | probe | n-HDP from DP | 2 | 5 |
| b667799fb7d7 | tag+a0=10 | probe | Louvain | 2 | 5 |
| 97ddc471fbe0 | tag+a0=10 | probe | random | 2 | 5 |
| 32762692d369 | tag+a0=10 | probe | n-HDP | 2 | 6 |
| 32f08a489ca9 | tag+a0=10 | probe | HDP | 2 | 6 |
| 5b7d4cce97ba | tag+a0=10 | probe | n-HDP from DP | 2 | 6 |
| 4b2cbb8fb839 | tag+a0=10 | probe | Louvain | 2 | 6 |
| 456a5e7e1e07 | tag+a0=10 | probe | random | 2 | 6 |
| a1f004305529 | tag+a0=10 | probe | n-HDP | 2 | 7 |
| e3b633969081 | tag+a0=10 | probe | HDP | 2 | 7 |
| d8162469d022 | tag+a0=10 | probe | n-HDP from DP | 2 | 7 |
| 2a9af695debb | tag+a0=10 | probe | Louvain | 2 | 7 |
| 1142aecc6783 | tag+a0=10 | probe | random | 2 | 7 |
| 1d20d0b9efe0 | tag+a0=10 | probe | n-HDP | 2 | 8 |
| a7724e78faca | tag+a0=10 | probe | HDP | 2 | 8 |
| 4bd2eeabd193 | tag+a0=10 | probe | n-HDP from DP | 2 | 8 |
| b527f4d195a9 | tag+a0=10 | probe | Louvain | 2 | 8 |
| 168f3c92a1e8 | tag+a0=10 | probe | random | 2 | 8 |
| 4978b4329988 | tag+a0=10 | probe | n-HDP | 2 | 9 |
| 8e5ef3910809 | tag+a0=10 | probe | HDP | 2 | 9 |
| db184705058d | tag+a0=10 | probe | n-HDP from DP | 2 | 9 |
| 1f8316511c03 | tag+a0=10 | probe | Louvain | 2 | 9 |
| 504e21489021 | tag+a0=10 | probe | random | 2 | 9 |
| ca06f9b961ee | tag+words=10 | probe | n-HDP | 2 | 0 |
| 25b8d5a3b21d | tag+words=10 | probe | HDP | 2 | 0 |
| 66bd44d8a978 | tag+words=10 | probe | n-HDP from DP | 2 | 0 |
| 54a05504c394 | tag+words=10 | probe | Louvain | 2 | 0 |
| 5afc8e2184b8 | tag+words=10 | probe | random | 2 | 0 |
| b5bf60e15d7b | tag+words=10 | probe | n-HDP | 2 | 1 |
| c0fe1cae7b03 | tag+words=10 | probe | HDP | 2 | 1 |
| 0d6395719e75 | tag+words=10 | probe | n-HDP from DP | 2 | 1 |
| 156346d03209 | tag+words=10 | probe | Louvain | 2 | 1 |
| f60a5a7bf562 | tag+words=10 | probe | random | 2 | 1 |
| 84729d837595 | tag+words=10 | probe | n-HDP | 2 | 2 |
| a5f7839d5f88 | tag+words=10 | probe | HDP | 2 | 2 |
| 710f8916abdf | tag+words=10 | probe | n-HDP from DP | 2 | 2 |
| 45b1fa8366fa | tag+words=10 | probe | Louvain | 2 | 2 |
| 50462ffc25a0 | tag+words=10 | probe | random | 2 | 2 |
| 39be1ec30d65 | tag+words=10 | probe | HDP | 2 | 3 |
| 1d825cc78c79 | tag+words=10 | probe | n-HDP from DP | 2 | 3 |
| 6125105cee82 | tag+words=10 | probe | Louvain | 2 | 3 |
| 83f4581c8812 | tag+words=10 | probe | random | 2 | 3 |
| d7cdf0173624 | tag+words=10 | probe | n-HDP | 2 | 4 |
| cde8a94457a8 | tag+words=10 | probe | HDP | 2 | 4 |
| 839115dac94a | tag+words=10 | probe | n-HDP from DP | 2 | 4 |
| 4a6707e00dd2 | tag+words=10 | probe | Louvain | 2 | 4 |
| 8f404163ae80 | tag+words=10 | probe | random | 2 | 4 |
| 372be8240ceb | tag+words=10 | probe | n-HDP | 2 | 5 |
| 3b00916db975 | tag+words=10 | probe | n-HDP from DP | 2 | 5 |
| 22e9ae83a621 | tag+words=10 | probe | Louvain | 2 | 5 |
| 8271b85254bc | tag+words=10 | probe | random | 2 | 5 |
| dfa804806983 | tag+words=10 | probe | n-HDP | 2 | 6 |
| 7141e6386c45 | tag+words=10 | probe | HDP | 2 | 6 |
| 0bb332aabd65 | tag+words=10 | probe | n-HDP from DP | 2 | 6 |
| eda39573d12a | tag+words=10 | probe | Louvain | 2 | 6 |
| cfe47994939d | tag+words=10 | probe | random | 2 | 6 |
| 28ee30f8d053 | tag+words=10 | probe | n-HDP | 2 | 7 |
| e088f9599b94 | tag+words=10 | probe | HDP | 2 | 7 |
| ef427f407470 | tag+words=10 | probe | n-HDP from DP | 2 | 7 |
| 0e2bcae3edd6 | tag+words=10 | probe | Louvain | 2 | 7 |
| 8f22dd45108e | tag+words=10 | probe | random | 2 | 7 |
| c4d67578b954 | tag+words=10 | probe | n-HDP | 2 | 8 |
| 3c0d7fdb507b | tag+words=10 | probe | HDP | 2 | 8 |
| eb9cf2da1a22 | tag+words=10 | probe | n-HDP from DP | 2 | 8 |
| f50864e25257 | tag+words=10 | probe | Louvain | 2 | 8 |
| c6a87664a8ad | tag+words=10 | probe | random | 2 | 8 |
| c1c6e0caf932 | tag+words=10 | probe | n-HDP | 2 | 9 |
| 596f80f78162 | tag+words=10 | probe | HDP | 2 | 9 |
| 9d6c128cb4bb | tag+words=10 | probe | n-HDP from DP | 2 | 9 |
| 549436e4f6be | tag+words=10 | probe | Louvain | 2 | 9 |
| 152bd36f1861 | tag+words=10 | probe | random | 2 | 9 |
| 41b4ce13c87c | tag+words=25 | probe | n-HDP | 2 | 0 |
| f7448afe7465 | tag+words=25 | probe | HDP | 2 | 0 |
| 59bd54e3c768 | tag+words=25 | probe | n-HDP from DP | 2 | 0 |
| 2d6f5255f905 | tag+words=25 | probe | Louvain | 2 | 0 |
| cf7cb64c8728 | tag+words=25 | probe | random | 2 | 0 |
| ad44b4636769 | tag+words=25 | probe | n-HDP | 2 | 1 |
| df5e27bb2a18 | tag+words=25 | probe | HDP | 2 | 1 |
| 91b08a386470 | tag+words=25 | probe | n-HDP from DP | 2 | 1 |
| e128c2e64774 | tag+words=25 | probe | Louvain | 2 | 1 |
| 0401e50427de | tag+words=25 | probe | random | 2 | 1 |
| c205028150ac | tag+words=25 | probe | n-HDP | 2 | 2 |
| e1f1bf548a26 | tag+words=25 | probe | HDP | 2 | 2 |
| a1bd47e68045 | tag+words=25 | probe | n-HDP from DP | 2 | 2 |
| 4c56a644dddd | tag+words=25 | probe | Louvain | 2 | 2 |
| 9b4e26729c35 | tag+words=25 | probe | random | 2 | 2 |
| 26db34ae753e | tag+words=25 | probe | n-HDP | 2 | 3 |
| 9d9ac08d6734 | tag+words=25 | probe | HDP | 2 | 3 |
| 0f70884cf5dc | tag+words=25 | probe | n-HDP from DP | 2 | 3 |
| 4f3d81d3f740 | tag+words=25 | probe | Louvain | 2 | 3 |
| 2bc3b5b909d7 | tag+words=25 | probe | random | 2 | 3 |
| 3e5ba65b2c60 | tag+words=25 | probe | n-HDP | 2 | 4 |
| 7061bd9dd598 | tag+words=25 | probe | HDP | 2 | 4 |
| 8b7c90271807 | tag+words=25 | probe | n-HDP from DP | 2 | 4 |
| a76e0dcf66b6 | tag+words=25 | probe | Louvain | 2 | 4 |
| 3c0f7e534280 | tag+words=25 | probe | random | 2 | 4 |
| 1d901ca41ad1 | tag+words=25 | probe | n-HDP | 2 | 5 |
| efa1f956980a | tag+words=25 | probe | HDP | 2 | 5 |
| 567a200e722e | tag+words=25 | probe | n-HDP from DP | 2 | 5 |
| 4d2de6658299 | tag+words=25 | probe | Louvain | 2 | 5 |
| 8e000eeea745 | tag+words=25 | probe | random | 2 | 5 |
| cb5c102f032b | tag+words=25 | probe | n-HDP | 2 | 6 |
| da4ecbda9a90 | tag+words=25 | probe | n-HDP from DP | 2 | 6 |
| 52f874ef9aad | tag+words=25 | probe | Louvain | 2 | 6 |
| 8fe40e5771e8 | tag+words=25 | probe | random | 2 | 6 |
| 7cdebfc90403 | tag+words=25 | probe | n-HDP | 2 | 7 |
| 86eb854eb95b | tag+words=25 | probe | HDP | 2 | 7 |
| d1789d47806c | tag+words=25 | probe | n-HDP from DP | 2 | 7 |
| becb8cfc8580 | tag+words=25 | probe | Louvain | 2 | 7 |
| a0991d7f19ae | tag+words=25 | probe | random | 2 | 7 |
| a3bdf98f4a31 | tag+words=25 | probe | n-HDP | 2 | 8 |
| 0e1752ce1248 | tag+words=25 | probe | HDP | 2 | 8 |
| 27b053fead9c | tag+words=25 | probe | Louvain | 2 | 8 |
| 860131d49717 | tag+words=25 | probe | random | 2 | 8 |
| 8e74e005d069 | tag+words=25 | probe | n-HDP | 2 | 9 |
| ea1fbcb3065c | tag+words=25 | probe | HDP | 2 | 9 |
| e92644baadc2 | tag+words=25 | probe | n-HDP from DP | 2 | 9 |
| 273d07c395f8 | tag+words=25 | probe | Louvain | 2 | 9 |
| 32396f157ad7 | tag+words=25 | probe | random | 2 | 9 |
| 3a38cae5d236 | tag+words=100 | probe | n-HDP | 2 | 0 |
| 69f9a43fd9cd | tag+words=100 | probe | HDP | 2 | 0 |
| 08c8650f879e | tag+words=100 | probe | n-HDP from DP | 2 | 0 |
| 6307d0e0b07b | tag+words=100 | probe | Louvain | 2 | 0 |
| 060d8b22a0b2 | tag+words=100 | probe | random | 2 | 0 |
| 664b045e8481 | tag+words=100 | probe | n-HDP | 2 | 1 |
| fad24e78d54f | tag+words=100 | probe | HDP | 2 | 1 |
| 8b19f9f5a105 | tag+words=100 | probe | n-HDP from DP | 2 | 1 |
| 22574c6b8530 | tag+words=100 | probe | Louvain | 2 | 1 |
| 9c2309c5b6b6 | tag+words=100 | probe | random | 2 | 1 |
| 67fce7790405 | tag+words=100 | probe | n-HDP | 2 | 2 |
| 5591280da583 | tag+words=100 | probe | HDP | 2 | 2 |
| 9ae8fc4a27e5 | tag+words=100 | probe | n-HDP from DP | 2 | 2 |
| eec0b9e75a6a | tag+words=100 | probe | Louvain | 2 | 2 |
| 86ac4caa35a0 | tag+words=100 | probe | random | 2 | 2 |
| 86740addd460 | tag+words=100 | probe | n-HDP | 2 | 3 |
| 3b3738f207b8 | tag+words=100 | probe | HDP | 2 | 3 |
| d296f8b46da2 | tag+words=100 | probe | n-HDP from DP | 2 | 3 |
| 4a042c126977 | tag+words=100 | probe | Louvain | 2 | 3 |
| 40e3fb932f4d | tag+words=100 | probe | random | 2 | 3 |
| ad71a2407984 | tag+words=100 | probe | n-HDP | 2 | 4 |
| 80cf522d4ab7 | tag+words=100 | probe | HDP | 2 | 4 |
| 9d51ebf43b84 | tag+words=100 | probe | n-HDP from DP | 2 | 4 |
| cb2d2b090ae2 | tag+words=100 | probe | Louvain | 2 | 4 |
| 9f474007f9e6 | tag+words=100 | probe | random | 2 | 4 |
| 1e8893b214c1 | tag+words=100 | probe | n-HDP | 2 | 5 |
| 3fa0af06669e | tag+words=100 | probe | HDP | 2 | 5 |
| 409967ebdd96 | tag+words=100 | probe | n-HDP from DP | 2 | 5 |
| 6111baf670be | tag+words=100 | probe | Louvain | 2 | 5 |
| c85c24ba8f3c | tag+words=100 | probe | random | 2 | 5 |
| c6dd6d0b1482 | tag+words=100 | probe | n-HDP | 2 | 6 |
| dd67a055aef0 | tag+words=100 | probe | HDP | 2 | 6 |
| 695c75f68066 | tag+words=100 | probe | n-HDP from DP | 2 | 6 |
| b0c0cba6416f | tag+words=100 | probe | Louvain | 2 | 6 |
| 2a3de6baf0d5 | tag+words=100 | probe | random | 2 | 6 |
| 9f445be9b664 | tag+words=100 | probe | n-HDP | 2 | 7 |
| f8f452f8322d | tag+words=100 | probe | HDP | 2 | 7 |
| 0a48eb659b7a | tag+words=100 | probe | n-HDP from DP | 2 | 7 |
| 020e3efb4a7f | tag+words=100 | probe | Louvain | 2 | 7 |
| d84c290e3005 | tag+words=100 | probe | random | 2 | 7 |
| 100912e33da7 | tag+words=100 | probe | n-HDP | 2 | 8 |
| 7af51cdfe3d1 | tag+words=100 | probe | HDP | 2 | 8 |
| 38648c0e9dfe | tag+words=100 | probe | n-HDP from DP | 2 | 8 |
| d957b1bafa63 | tag+words=100 | probe | Louvain | 2 | 8 |
| dcad4a725dee | tag+words=100 | probe | random | 2 | 8 |
| b1674bb45050 | tag+words=100 | probe | n-HDP | 2 | 9 |
| 60549edfbda0 | tag+words=100 | probe | HDP | 2 | 9 |
| 85b0e214abe9 | tag+words=100 | probe | Louvain | 2 | 9 |
| 7d72fe8d5364 | tag+words=100 | probe | random | 2 | 9 |
| 1b4e8d168202 | tag+words=200 | probe | n-HDP | 2 | 0 |
| 96b1bea92fef | tag+words=200 | probe | HDP | 2 | 0 |
| e1577dc7d9ee | tag+words=200 | probe | n-HDP from DP | 2 | 0 |
| 75093ee9db8d | tag+words=200 | probe | Louvain | 2 | 0 |
| b1667ffbd6a1 | tag+words=200 | probe | random | 2 | 0 |
| 51880370fe49 | tag+words=200 | probe | n-HDP | 2 | 1 |
| 42f25479675f | tag+words=200 | probe | HDP | 2 | 1 |
| b083a67c3993 | tag+words=200 | probe | n-HDP from DP | 2 | 1 |
| e1fd5f283e99 | tag+words=200 | probe | random | 2 | 1 |
| 702b0a6e0114 | tag+words=200 | probe | n-HDP | 2 | 2 |
| 847c8417cc1c | tag+words=200 | probe | HDP | 2 | 2 |
| 83ff84a91df3 | tag+words=200 | probe | n-HDP from DP | 2 | 2 |
| b3a202810f26 | tag+words=200 | probe | Louvain | 2 | 2 |
| 8088b2f32121 | tag+words=200 | probe | random | 2 | 2 |
| 8ac653a783fa | tag+words=200 | probe | n-HDP | 2 | 3 |
| 81e4360b9d54 | tag+words=200 | probe | HDP | 2 | 3 |
| 61451c8880c3 | tag+words=200 | probe | n-HDP from DP | 2 | 3 |
| 34a5dd44ba0c | tag+words=200 | probe | Louvain | 2 | 3 |
| 3bf5d8dddff6 | tag+words=200 | probe | random | 2 | 3 |
| 7d82f28e26e1 | tag+words=200 | probe | n-HDP | 2 | 4 |
| 4422fce699ef | tag+words=200 | probe | HDP | 2 | 4 |
| 96c532132dce | tag+words=200 | probe | n-HDP from DP | 2 | 4 |
| 341baa732ada | tag+words=200 | probe | Louvain | 2 | 4 |
| cacc2aabe81c | tag+words=200 | probe | random | 2 | 4 |
| 1eaa7f8a1f67 | tag+words=200 | probe | n-HDP | 2 | 5 |
| cd7e2ab718d2 | tag+words=200 | probe | HDP | 2 | 5 |
| 07378e03a279 | tag+words=200 | probe | n-HDP from DP | 2 | 5 |
| b97c9a168688 | tag+words=200 | probe | Louvain | 2 | 5 |
| 6a749f8dcdf5 | tag+words=200 | probe | random | 2 | 5 |
| d1bf0a73f7b9 | tag+words=200 | probe | n-HDP | 2 | 6 |
| 9682a08504c5 | tag+words=200 | probe | HDP | 2 | 6 |
| c24c3477f1cb | tag+words=200 | probe | n-HDP from DP | 2 | 6 |
| 4dbb98b02d44 | tag+words=200 | probe | Louvain | 2 | 6 |
| a8bc55f4bd77 | tag+words=200 | probe | random | 2 | 6 |
| 3ef8590354e9 | tag+words=200 | probe | n-HDP | 2 | 7 |
| 1cdb4bb2317a | tag+words=200 | probe | HDP | 2 | 7 |
| 80daf706c2de | tag+words=200 | probe | n-HDP from DP | 2 | 7 |
| 2479dccb7b7c | tag+words=200 | probe | Louvain | 2 | 7 |
| edb6cb98e20b | tag+words=200 | probe | random | 2 | 7 |
| 17fa87906c4d | tag+words=200 | probe | n-HDP | 2 | 8 |
| 1f95cd3de469 | tag+words=200 | probe | HDP | 2 | 8 |
| 046af7855c06 | tag+words=200 | probe | n-HDP from DP | 2 | 8 |
| 5daa823bda0d | tag+words=200 | probe | Louvain | 2 | 8 |
| 86b86313c57a | tag+words=200 | probe | random | 2 | 8 |
| 31bf85211277 | tag+words=200 | probe | n-HDP | 2 | 9 |
| 68cb099b6787 | tag+words=200 | probe | HDP | 2 | 9 |
| d767790a8c21 | tag+words=200 | probe | n-HDP from DP | 2 | 9 |
| 9c71c4018dea | tag+words=200 | probe | Louvain | 2 | 9 |
| 997396ec5302 | tag+words=200 | probe | random | 2 | 9 |
| b505a8c01112 | tag+community_size=10 | probe | n-HDP | 2 | 0 |
| 732f01948cde | tag+community_size=10 | probe | HDP | 2 | 0 |
| 73c0cc8f1146 | tag+community_size=10 | probe | n-HDP from DP | 2 | 0 |
| 29d529bd3625 | tag+community_size=10 | probe | Louvain | 2 | 0 |
| d701204af93c | tag+community_size=10 | probe | random | 2 | 0 |
| c1e6ce9455e1 | tag+community_size=10 | probe | n-HDP | 2 | 1 |
| f5b92649fca1 | tag+community_size=10 | probe | HDP | 2 | 1 |
| e1e76fecafd6 | tag+community_size=10 | probe | n-HDP from DP | 2 | 1 |
| cb11afdcddbc | tag+community_size=10 | probe | Louvain | 2 | 1 |
| f4daefd7db97 | tag+community_size=10 | probe | random | 2 | 1 |
| 4fd0280dd6d7 | tag+community_size=10 | probe | n-HDP | 2 | 2 |
| 5b0522bb5cc7 | tag+community_size=10 | probe | HDP | 2 | 2 |
| 678a4ce887fc | tag+community_size=10 | probe | n-HDP from DP | 2 | 2 |
| 1a15f8f9e6dc | tag+community_size=10 | probe | random | 2 | 2 |
| 6f2401d2ccdc | tag+community_size=10 | probe | n-HDP | 2 | 3 |
| 19c29aa5e4ea | tag+community_size=10 | probe | HDP | 2 | 3 |
| bc09d369bfd4 | tag+community_size=10 | probe | n-HDP from DP | 2 | 3 |
| fcb66b269214 | tag+community_size=10 | probe | Louvain | 2 | 3 |
| a99d19a61436 | tag+community_size=10 | probe | random | 2 | 3 |
| b7340717876e | tag+community_size=10 | probe | n-HDP | 2 | 4 |
| 3f4de2f70f87 | tag+community_size=10 | probe | HDP | 2 | 4 |
| ce2379058c4d | tag+community_size=10 | probe | n-HDP from DP | 2 | 4 |
| fd87f96e388e | tag+community_size=10 | probe | Louvain | 2 | 4 |
| a2890c4a5940 | tag+community_size=10 | probe | n-HDP | 2 | 5 |
| 1fe7ffe4be90 | tag+community_size=10 | probe | HDP | 2 | 5 |
| 86d50f07a848 | tag+community_size=10 | probe | n-HDP from DP | 2 | 5 |
| 0d191cb3f90b | tag+community_size=10 | probe | Louvain | 2 | 5 |
| c5c670412808 | tag+community_size=10 | probe | random | 2 | 5 |
| 38e46f1052c5 | tag+community_size=10 | probe | n-HDP | 2 | 6 |
| 648241092fb4 | tag+community_size=10 | probe | HDP | 2 | 6 |
| 0c5d659a7978 | tag+community_size=10 | probe | n-HDP from DP | 2 | 6 |
| b7bab07c8b98 | tag+community_size=10 | probe | Louvain | 2 | 6 |
| 46be0bada17e | tag+community_size=10 | probe | random | 2 | 6 |
| 88151ce3f620 | tag+community_size=10 | probe | n-HDP | 2 | 7 |
| 0d71303fc859 | tag+community_size=10 | probe | HDP | 2 | 7 |
| a4265cb56599 | tag+community_size=10 | probe | n-HDP from DP | 2 | 7 |
| c054140b1c77 | tag+community_size=10 | probe | Louvain | 2 | 7 |
| 7dc9289b9549 | tag+community_size=10 | probe | random | 2 | 7 |
| 13f2a471f884 | tag+community_size=10 | probe | n-HDP | 2 | 8 |
| e6b4ffea513d | tag+community_size=10 | probe | HDP | 2 | 8 |
| ec6a1a2935e9 | tag+community_size=10 | probe | n-HDP from DP | 2 | 8 |
| 419e8e33594c | tag+community_size=10 | probe | Louvain | 2 | 8 |
| 221df36523d8 | tag+community_size=10 | probe | random | 2 | 8 |
| 18936e42ddf3 | tag+community_size=10 | probe | n-HDP | 2 | 9 |
| b4e065e67ed6 | tag+community_size=10 | probe | HDP | 2 | 9 |
| 4da3f33699f8 | tag+community_size=10 | probe | n-HDP from DP | 2 | 9 |
| c49546e77ede | tag+community_size=10 | probe | Louvain | 2 | 9 |
| ea91ae7c5e21 | tag+community_size=10 | probe | random | 2 | 9 |
| 29ff8489a0a5 | tag+community_size=30 | probe | n-HDP | 2 | 0 |
| 728c6b934d34 | tag+community_size=30 | probe | HDP | 2 | 0 |
| ba06b73bf02a | tag+community_size=30 | probe | n-HDP from DP | 2 | 0 |
| ec3204614c0a | tag+community_size=30 | probe | Louvain | 2 | 0 |
| 4064bbcde486 | tag+community_size=30 | probe | random | 2 | 0 |
| dd6bca1d424e | tag+community_size=30 | probe | n-HDP | 2 | 1 |
| c25044579328 | tag+community_size=30 | probe | HDP | 2 | 1 |
| 0c2c818a4ebe | tag+community_size=30 | probe | n-HDP from DP | 2 | 1 |
| f0c174d176c7 | tag+community_size=30 | probe | Louvain | 2 | 1 |
| 94b457a14ed0 | tag+community_size=30 | probe | random | 2 | 1 |
| e0abe4ee46ed | tag+community_size=30 | probe | n-HDP | 2 | 2 |
| 72e162938458 | tag+community_size=30 | probe | HDP | 2 | 2 |
| c876107f4a75 | tag+community_size=30 | probe | n-HDP from DP | 2 | 2 |
| ddd7ada3d8c1 | tag+community_size=30 | probe | Louvain | 2 | 2 |
| 36cd9db0a6c4 | tag+community_size=30 | probe | random | 2 | 2 |
| 64ac2c24747d | tag+community_size=30 | probe | n-HDP | 2 | 3 |
| 9bd9d73d205f | tag+community_size=30 | probe | HDP | 2 | 3 |
| 0215b98ca7b2 | tag+community_size=30 | probe | n-HDP from DP | 2 | 3 |
| a07c669b9bc1 | tag+community_size=30 | probe | Louvain | 2 | 3 |
| 070f64f18c87 | tag+community_size=30 | probe | random | 2 | 3 |
| 283f0c951ae5 | tag+community_size=30 | probe | n-HDP | 2 | 4 |
| 6c1c80877a04 | tag+community_size=30 | probe | HDP | 2 | 4 |
| 75669e4978e3 | tag+community_size=30 | probe | n-HDP from DP | 2 | 4 |
| 623ae02f1235 | tag+community_size=30 | probe | Louvain | 2 | 4 |
| 8cc98595085c | tag+community_size=30 | probe | random | 2 | 4 |
| 4285e753a974 | tag+community_size=30 | probe | n-HDP | 2 | 5 |
| 0d37443b07e1 | tag+community_size=30 | probe | HDP | 2 | 5 |
| 241c789b9e54 | tag+community_size=30 | probe | n-HDP from DP | 2 | 5 |
| 2ebaf458e045 | tag+community_size=30 | probe | Louvain | 2 | 5 |
| 1a642ad2e9e9 | tag+community_size=30 | probe | n-HDP | 2 | 6 |
| 93afd0d23451 | tag+community_size=30 | probe | HDP | 2 | 6 |
| 7c6eff35ea6f | tag+community_size=30 | probe | n-HDP from DP | 2 | 6 |
| b92b886a5fc2 | tag+community_size=30 | probe | Louvain | 2 | 6 |
| a2abb0994f0e | tag+community_size=30 | probe | random | 2 | 6 |
| f00a5e1efe24 | tag+community_size=30 | probe | n-HDP | 2 | 7 |
| 6f1916925821 | tag+community_size=30 | probe | HDP | 2 | 7 |
| 91608ad1511b | tag+community_size=30 | probe | n-HDP from DP | 2 | 7 |
| 296930a44f05 | tag+community_size=30 | probe | Louvain | 2 | 7 |
| 44fdae1cc51f | tag+community_size=30 | probe | random | 2 | 7 |
| 951ddb054809 | tag+community_size=30 | probe | HDP | 2 | 8 |
| f88169e637d9 | tag+community_size=30 | probe | n-HDP from DP | 2 | 8 |
| 385fcc3cbd4b | tag+community_size=30 | probe | Louvain | 2 | 8 |
| a2c62fc35280 | tag+community_size=30 | probe | random | 2 | 8 |
| 01f64cdd0557 | tag+community_size=30 | probe | n-HDP | 2 | 9 |
| d947335dea5d | tag+community_size=30 | probe | HDP | 2 | 9 |
| 7c4f8d0ca963 | tag+community_size=30 | probe | n-HDP from DP | 2 | 9 |
| 522119fbd376 | tag+community_size=30 | probe | Louvain | 2 | 9 |
| c30157181235 | tag+community_size=30 | probe | random | 2 | 9 |
| 3adfde7aa597 | tag+community_size=300 | probe | n-HDP | 2 | 0 |
| 446aa27cdb56 | tag+community_size=300 | probe | HDP | 2 | 0 |
| 72323b73f1ac | tag+community_size=300 | probe | n-HDP from DP | 2 | 0 |
| 3afd1d4e6a32 | tag+community_size=300 | probe | Louvain | 2 | 0 |
| 57087fbbe721 | tag+community_size=300 | probe | random | 2 | 0 |
| 510f160e2c76 | tag+community_size=300 | probe | n-HDP | 2 | 1 |
| f24d50d00f32 | tag+community_size=300 | probe | HDP | 2 | 1 |
| 63503b52aabf | tag+community_size=300 | probe | n-HDP from DP | 2 | 1 |
| 65b5966e64e4 | tag+community_size=300 | probe | Louvain | 2 | 1 |
| 995be2e8393f | tag+community_size=300 | probe | random | 2 | 1 |
| 78250822ad26 | tag+community_size=300 | probe | n-HDP | 2 | 2 |
| cbbc603723e9 | tag+community_size=300 | probe | HDP | 2 | 2 |
| 5e1887972208 | tag+community_size=300 | probe | n-HDP from DP | 2 | 2 |
| 0b85fd37fbf1 | tag+community_size=300 | probe | Louvain | 2 | 2 |
| e324416cc25f | tag+community_size=300 | probe | random | 2 | 2 |
| 033b1f13cc87 | tag+community_size=300 | probe | n-HDP | 2 | 3 |
| 35eb73288484 | tag+community_size=300 | probe | HDP | 2 | 3 |
| 9451f18b65b4 | tag+community_size=300 | probe | n-HDP from DP | 2 | 3 |
| 881eb91c73e3 | tag+community_size=300 | probe | Louvain | 2 | 3 |
| 238873b89508 | tag+community_size=300 | probe | random | 2 | 3 |
| 8b23a66c95e4 | tag+community_size=300 | probe | n-HDP | 2 | 4 |
| e1094ab5b4f6 | tag+community_size=300 | probe | HDP | 2 | 4 |
| 0b5fef28d7a5 | tag+community_size=300 | probe | n-HDP from DP | 2 | 4 |
| 6d76c7d74bd3 | tag+community_size=300 | probe | Louvain | 2 | 4 |
| 33fc1e154fe0 | tag+community_size=300 | probe | random | 2 | 4 |
| 0846dd893988 | tag+community_size=300 | probe | n-HDP | 2 | 5 |
| 950e2762e5bb | tag+community_size=300 | probe | HDP | 2 | 5 |
| c79627f20960 | tag+community_size=300 | probe | n-HDP from DP | 2 | 5 |
| 1ae77ba6a76a | tag+community_size=300 | probe | Louvain | 2 | 5 |
| f8959aa22cbd | tag+community_size=300 | probe | random | 2 | 5 |
| 598bf5c7b623 | tag+community_size=300 | probe | n-HDP | 2 | 6 |
| 79a22d0112ff | tag+community_size=300 | probe | HDP | 2 | 6 |
| b4c89e43b671 | tag+community_size=300 | probe | n-HDP from DP | 2 | 6 |
| e2256febe924 | tag+community_size=300 | probe | Louvain | 2 | 6 |
| 3c87d105c4fc | tag+community_size=300 | probe | random | 2 | 6 |
| 6ff0b939ccf8 | tag+community_size=300 | probe | n-HDP | 2 | 7 |
| af99dbc45f4e | tag+community_size=300 | probe | HDP | 2 | 7 |
| 072c59c7ce35 | tag+community_size=300 | probe | n-HDP from DP | 2 | 7 |
| 7123bb536e6c | tag+community_size=300 | probe | Louvain | 2 | 7 |
| de0277de8dbc | tag+community_size=300 | probe | random | 2 | 7 |
| 26f04206d044 | tag+community_size=300 | probe | n-HDP | 2 | 8 |
| ea674204df25 | tag+community_size=300 | probe | HDP | 2 | 8 |
| 1800ecb01ca3 | tag+community_size=300 | probe | n-HDP from DP | 2 | 8 |
| 24baeaaa4400 | tag+community_size=300 | probe | Louvain | 2 | 8 |
| fba5e41dce3f | tag+community_size=300 | probe | random | 2 | 8 |
| ce866f9dfa27 | tag+community_size=300 | probe | HDP | 2 | 9 |
| f224cb5a5515 | tag+community_size=300 | probe | n-HDP from DP | 2 | 9 |
| 00f63de345d7 | tag+community_size=300 | probe | Louvain | 2 | 9 |
| 452f629d70cb | tag+community_size=300 | probe | random | 2 | 9 |
| 7b2e34e7fadf | tag+community_size=1000 | probe | n-HDP | 2 | 0 |
| 6a552c5a34df | tag+community_size=1000 | probe | HDP | 2 | 0 |
| 61052f19b5ad | tag+community_size=1000 | probe | n-HDP from DP | 2 | 0 |
| 1a8e82f8fec4 | tag+community_size=1000 | probe | Louvain | 2 | 0 |
| 38a1ec21d300 | tag+community_size=1000 | probe | random | 2 | 0 |
| a115af3f03b9 | tag+community_size=1000 | probe | n-HDP | 2 | 1 |
| fd5daca4ccff | tag+community_size=1000 | probe | n-HDP from DP | 2 | 1 |
| 9e7c936a8979 | tag+community_size=1000 | probe | Louvain | 2 | 1 |
| 2ccc685f4f97 | tag+community_size=1000 | probe | random | 2 | 1 |
| bf17be6080fd | tag+community_size=1000 | probe | n-HDP | 2 | 2 |
| e64f1e02254a | tag+community_size=1000 | probe | HDP | 2 | 2 |
| 294726d402d7 | tag+community_size=1000 | probe | n-HDP from DP | 2 | 2 |
| eaea5b1ab9a3 | tag+community_size=1000 | probe | Louvain | 2 | 2 |
| 69ce9ca90dcc | tag+community_size=1000 | probe | random | 2 | 2 |
| 2fb33e0a3e27 | tag+community_size=1000 | probe | n-HDP | 2 | 3 |
| a0c1059c630f | tag+community_size=1000 | probe | HDP | 2 | 3 |
| 1c9129553b16 | tag+community_size=1000 | probe | n-HDP from DP | 2 | 3 |
| 61b202296156 | tag+community_size=1000 | probe | Louvain | 2 | 3 |
| 3212e5337d27 | tag+community_size=1000 | probe | random | 2 | 3 |
| da927868f5d4 | tag+community_size=1000 | probe | n-HDP | 2 | 4 |
| 45c6905ebb92 | tag+community_size=1000 | probe | HDP | 2 | 4 |
| 203c82e5dca0 | tag+community_size=1000 | probe | n-HDP from DP | 2 | 4 |
| 72ef88b2589c | tag+community_size=1000 | probe | Louvain | 2 | 4 |
| d48fc202a7f1 | tag+community_size=1000 | probe | random | 2 | 4 |
| e094fd0a8d5b | tag+community_size=1000 | probe | n-HDP | 2 | 5 |
| a9f62e629306 | tag+community_size=1000 | probe | HDP | 2 | 5 |
| f4959c5f4a88 | tag+community_size=1000 | probe | n-HDP from DP | 2 | 5 |
| 78d3734d7de3 | tag+community_size=1000 | probe | Louvain | 2 | 5 |
| c69f788b399f | tag+community_size=1000 | probe | random | 2 | 5 |
| ef15985335c0 | tag+community_size=1000 | probe | n-HDP | 2 | 6 |
| 8894a209a1e9 | tag+community_size=1000 | probe | HDP | 2 | 6 |
| 2d134a2c0404 | tag+community_size=1000 | probe | n-HDP from DP | 2 | 6 |
| ebdd9fb31d60 | tag+community_size=1000 | probe | Louvain | 2 | 6 |
| e55b437eb71f | tag+community_size=1000 | probe | random | 2 | 6 |
| d553b20b557e | tag+community_size=1000 | probe | n-HDP | 2 | 7 |
| af1094d339a0 | tag+community_size=1000 | probe | HDP | 2 | 7 |
| 1124390ad53e | tag+community_size=1000 | probe | n-HDP from DP | 2 | 7 |
| 5f8ffafb4dd6 | tag+community_size=1000 | probe | Louvain | 2 | 7 |
| c4879c75ba74 | tag+community_size=1000 | probe | random | 2 | 7 |
| 64056a578885 | tag+community_size=1000 | probe | n-HDP | 2 | 8 |
| 030805f104a2 | tag+community_size=1000 | probe | HDP | 2 | 8 |
| ff5fd2448c01 | tag+community_size=1000 | probe | n-HDP from DP | 2 | 8 |
| bc50f86bc9f6 | tag+community_size=1000 | probe | Louvain | 2 | 8 |
| c3c6fa0513d6 | tag+community_size=1000 | probe | random | 2 | 8 |
| c32860210838 | tag+community_size=1000 | probe | n-HDP | 2 | 9 |
| a31327447b77 | tag+community_size=1000 | probe | HDP | 2 | 9 |
| 6e1b8833405d | tag+community_size=1000 | probe | n-HDP from DP | 2 | 9 |
| 1f8c2da35245 | tag+community_size=1000 | probe | Louvain | 2 | 9 |
| e4afd9916292 | tag+community_size=1000 | probe | random | 2 | 9 |
| 06fb26260c7a | tag+topics_per_class=1 | probe | n-HDP | 2 | 0 |
| 5b41b49d8d03 | tag+topics_per_class=1 | probe | HDP | 2 | 0 |
| 099ece53b62b | tag+topics_per_class=1 | probe | n-HDP from DP | 2 | 0 |
| 6b88f40578a1 | tag+topics_per_class=1 | probe | Louvain | 2 | 0 |
| 5f40372bd42f | tag+topics_per_class=1 | probe | random | 2 | 0 |
| 40c0e78c7dc5 | tag+topics_per_class=1 | probe | n-HDP | 2 | 1 |
| 52609e70a800 | tag+topics_per_class=1 | probe | HDP | 2 | 1 |
| 9ecc3210eb34 | tag+topics_per_class=1 | probe | n-HDP from DP | 2 | 1 |
| 55d7d45062e2 | tag+topics_per_class=1 | probe | Louvain | 2 | 1 |
| 6ae7bd1b7483 | tag+topics_per_class=1 | probe | random | 2 | 1 |
| a785bb7e81e2 | tag+topics_per_class=1 | probe | n-HDP | 2 | 2 |
| 9767ab5eed88 | tag+topics_per_class=1 | probe | n-HDP from DP | 2 | 2 |
| 80b9b91fba9a | tag+topics_per_class=1 | probe | Louvain | 2 | 2 |
| 4eecbbe2c304 | tag+topics_per_class=1 | probe | random | 2 | 2 |
| 3a927c4f6859 | tag+topics_per_class=1 | probe | n-HDP | 2 | 3 |
| a8a277ca10fe | tag+topics_per_class=1 | probe | HDP | 2 | 3 |
| 5d243f13c9e6 | tag+topics_per_class=1 | probe | n-HDP from DP | 2 | 3 |
| 8ab67e264659 | tag+topics_per_class=1 | probe | Louvain | 2 | 3 |
| c666e2da8a9f | tag+topics_per_class=1 | probe | random | 2 | 3 |
| e59bfb96909b | tag+topics_per_class=1 | probe | n-HDP | 2 | 4 |
| 0264ab0acac6 | tag+topics_per_class=1 | probe | HDP | 2 | 4 |
| dc6eedcabf84 | tag+topics_per_class=1 | probe | Louvain | 2 | 4 |
| a010710ffc66 | tag+topics_per_class=1 | probe | random | 2 | 4 |
| de004a0abcc4 | tag+topics_per_class=1 | probe | n-HDP | 2 | 5 |
| 9dbe8a2086fa | tag+topics_per_class=1 | probe | HDP | 2 | 5 |
| 06a5c9c41640 | tag+topics_per_class=1 | probe | n-HDP from DP | 2 | 5 |
| 4902eadca360 | tag+topics_per_class=1 | probe | Louvain | 2 | 5 |
| 5a1c852a9273 | tag+topics_per_class=1 | probe | random | 2 | 5 |
| 1ea0b14b4f97 | tag+topics_per_class=1 | probe | n-HDP | 2 | 6 |
| 41607b610d4c | tag+topics_per_class=1 | probe | HDP | 2 | 6 |
| 040e1151bd06 | tag+topics_per_class=1 | probe | n-HDP from DP | 2 | 6 |
| 70f6a509d9db | tag+topics_per_class=1 | probe | Louvain | 2 | 6 |
| fcc1900ed0e5 | tag+topics_per_class=1 | probe | random | 2 | 6 |
| da30bcdca298 | tag+topics_per_class=1 | probe | n-HDP | 2 | 7 |
| 0cd08ead04e6 | tag+topics_per_class=1 | probe | HDP | 2 | 7 |
| 84235e7f739b | tag+topics_per_class=1 | probe | n-HDP from DP | 2 | 7 |
| 75a7777897f8 | tag+topics_per_class=1 | probe | Louvain | 2 | 7 |
| c76f29e5786a | tag+topics_per_class=1 | probe | random | 2 | 7 |
| f0ecb6c34fa3 | tag+topics_per_class=1 | probe | n-HDP | 2 | 8 |
| d8f0c20efd80 | tag+topics_per_class=1 | probe | HDP | 2 | 8 |
| ef1d6f510ae9 | tag+topics_per_class=1 | probe | n-HDP from DP | 2 | 8 |
| c9cca37c69ab | tag+topics_per_class=1 | probe | Louvain | 2 | 8 |
| e47b508436b1 | tag+topics_per_class=1 | probe | random | 2 | 8 |
| 2808fa655d13 | tag+topics_per_class=1 | probe | n-HDP | 2 | 9 |
| 4eb5bc401119 | tag+topics_per_class=1 | probe | HDP | 2 | 9 |
| 7b0be94b5d66 | tag+topics_per_class=1 | probe | n-HDP from DP | 2 | 9 |
| c67f2f10a86d | tag+topics_per_class=1 | probe | Louvain | 2 | 9 |
| 6be85b431db5 | tag+topics_per_class=1 | probe | random | 2 | 9 |
| 8c37314f8406 | tag+topics_per_class=2 | probe | n-HDP | 2 | 0 |
| f8382c3bf56f | tag+topics_per_class=2 | probe | HDP | 2 | 0 |
| f26d4351d93b | tag+topics_per_class=2 | probe | n-HDP from DP | 2 | 0 |
| 6ddc6f5f3cdf | tag+topics_per_class=2 | probe | Louvain | 2 | 0 |
| 6a3a4449f94b | tag+topics_per_class=2 | probe | random | 2 | 0 |
| 1b87321c78bc | tag+topics_per_class=2 | probe | n-HDP | 2 | 1 |
| 7bc1a06bc041 | tag+topics_per_class=2 | probe | HDP | 2 | 1 |
| c5517581ec1f | tag+topics_per_class=2 | probe | n-HDP from DP | 2 | 1 |
| a2fa0d3ab9ea | tag+topics_per_class=2 | probe | Louvain | 2 | 1 |
| 7063215ab9af | tag+topics_per_class=2 | probe | random | 2 | 1 |
| c20264e987a2 | tag+topics_per_class=2 | probe | n-HDP | 2 | 2 |
| 3fed86dc8648 | tag+topics_per_class=2 | probe | HDP | 2 | 2 |
| 5c1cc411cbbb | tag+topics_per_class=2 | probe | n-HDP from DP | 2 | 2 |
| c4e66ddfa298 | tag+topics_per_class=2 | probe | Louvain | 2 | 2 |
| 2760c45ed261 | tag+topics_per_class=2 | probe | random | 2 | 2 |
| 4aec35da5110 | tag+topics_per_class=2 | probe | n-HDP | 2 | 3 |
| 79a4cb21134f | tag+topics_per_class=2 | probe | HDP | 2 | 3 |
| 7acdab941120 | tag+topics_per_class=2 | probe | n-HDP from DP | 2 | 3 |
| a447ca4abdf7 | tag+topics_per_class=2 | probe | Louvain | 2 | 3 |
| 6daa5c053af1 | tag+topics_per_class=2 | probe | random | 2 | 3 |
| f76bf819adf7 | tag+topics_per_class=2 | probe | n-HDP | 2 | 4 |
| f4efc26024dd | tag+topics_per_class=2 | probe | HDP | 2 | 4 |
| 8079141661e3 | tag+topics_per_class=2 | probe | n-HDP from DP | 2 | 4 |
| 210935675005 | tag+topics_per_class=2 | probe | Louvain | 2 | 4 |
| 1bead0e4b792 | tag+topics_per_class=2 | probe | random | 2 | 4 |
| 5ee06dd2aa80 | tag+topics_per_class=2 | probe | n-HDP | 2 | 5 |
| 3f9411da3131 | tag+topics_per_class=2 | probe | HDP | 2 | 5 |
| 5836b02a9733 | tag+topics_per_class=2 | probe | Louvain | 2 | 5 |
| 0eb04a208a26 | tag+topics_per_class=2 | probe | random | 2 | 5 |
| 9058c1741e04 | tag+topics_per_class=2 | probe | n-HDP | 2 | 6 |
| 486602a33fd0 | tag+topics_per_class=2 | probe | HDP | 2 | 6 |
| 6ddd4a2701f0 | tag+topics_per_class=2 | probe | n-HDP from DP | 2 | 6 |
| 391a4ef2de48 | tag+topics_per_class=2 | probe | Louvain | 2 | 6 |
| 7da540e2499c | tag+topics_per_class=2 | probe | random | 2 | 6 |
| 17eb79a9fd2b | tag+topics_per_class=2 | probe | n-HDP | 2 | 7 |
| 50cfaf5cd184 | tag+topics_per_class=2 | probe | HDP | 2 | 7 |
| 8542ba693ae6 | tag+topics_per_class=2 | probe | n-HDP from DP | 2 | 7 |
| 7e2518a051d3 | tag+topics_per_class=2 | probe | random | 2 | 7 |
| 3422514e50b7 | tag+topics_per_class=2 | probe | n-HDP | 2 | 8 |
| 3584a43b0cdb | tag+topics_per_class=2 | probe | HDP | 2 | 8 |
| fa1fea159b32 | tag+topics_per_class=2 | probe | n-HDP from DP | 2 | 8 |
| df0f79dd2ac0 | tag+topics_per_class=2 | probe | Louvain | 2 | 8 |
| 201d572daf3c | tag+topics_per_class=2 | probe | random | 2 | 8 |
| 8b34fc9292e0 | tag+topics_per_class=2 | probe | n-HDP | 2 | 9 |
| 97efe25cc3ec | tag+topics_per_class=2 | probe | HDP | 2 | 9 |
| 5d0bb0f4c159 | tag+topics_per_class=2 | probe | n-HDP from DP | 2 | 9 |
| b160470f9af9 | tag+topics_per_class=2 | probe | Louvain | 2 | 9 |
| 0e3b1dcd61bd | tag+topics_per_class=2 | probe | random | 2 | 9 |
| f33f537b4714 | tag+topics_per_class=8 | probe | n-HDP | 2 | 0 |
| 6c7f8bdea982 | tag+topics_per_class=8 | probe | HDP | 2 | 0 |
| a37769bd4567 | tag+topics_per_class=8 | probe | n-HDP from DP | 2 | 0 |
| ae3f873d79fb | tag+topics_per_class=8 | probe | Louvain | 2 | 0 |
| 3bb182195901 | tag+topics_per_class=8 | probe | random | 2 | 0 |
| 8a23dc12cc44 | tag+topics_per_class=8 | probe | n-HDP | 2 | 1 |
| 75964b3e4759 | tag+topics_per_class=8 | probe | HDP | 2 | 1 |
| eaa62506b020 | tag+topics_per_class=8 | probe | n-HDP from DP | 2 | 1 |
| 7eef14b74b82 | tag+topics_per_class=8 | probe | Louvain | 2 | 1 |
| 48a0c29fbc67 | tag+topics_per_class=8 | probe | random | 2 | 1 |
| a265cf0a3af3 | tag+topics_per_class=8 | probe | n-HDP | 2 | 2 |
| 1ab21fb2d6c1 | tag+topics_per_class=8 | probe | HDP | 2 | 2 |
| 0dade0d02053 | tag+topics_per_class=8 | probe | n-HDP from DP | 2 | 2 |
| 3bf3281500f4 | tag+topics_per_class=8 | probe | Louvain | 2 | 2 |
| f15366c7be16 | tag+topics_per_class=8 | probe | random | 2 | 2 |
| dcb0aa5ed0f5 | tag+topics_per_class=8 | probe | n-HDP | 2 | 3 |
| 66338de818ce | tag+topics_per_class=8 | probe | HDP | 2 | 3 |
| 3a38653dd78f | tag+topics_per_class=8 | probe | n-HDP from DP | 2 | 3 |
| 1992e1747e5f | tag+topics_per_class=8 | probe | Louvain | 2 | 3 |
| 8a1f077404dd | tag+topics_per_class=8 | probe | random | 2 | 3 |
| 70811b94f949 | tag+topics_per_class=8 | probe | n-HDP | 2 | 4 |
| 72635c2d9bed | tag+topics_per_class=8 | probe | HDP | 2 | 4 |
| 021173c46870 | tag+topics_per_class=8 | probe | n-HDP from DP | 2 | 4 |
| 204865887a13 | tag+topics_per_class=8 | probe | Louvain | 2 | 4 |
| 0298b7647ca4 | tag+topics_per_class=8 | probe | random | 2 | 4 |
| ed981ed899e1 | tag+topics_per_class=8 | probe | n-HDP | 2 | 5 |
| 94d021fd2829 | tag+topics_per_class=8 | probe | HDP | 2 | 5 |
| 8dae687e25fd | tag+topics_per_class=8 | probe | n-HDP from DP | 2 | 5 |
| 1d6049f43be6 | tag+topics_per_class=8 | probe | Louvain | 2 | 5 |
| 17f0a477b97c | tag+topics_per_class=8 | probe | random | 2 | 5 |
| 08c3ed0cb679 | tag+topics_per_class=8 | probe | n-HDP | 2 | 6 |
| 94b7eba103e8 | tag+topics_per_class=8 | probe | HDP | 2 | 6 |
| a89c14b308ac | tag+topics_per_class=8 | probe | n-HDP from DP | 2 | 6 |
| 70673c8259fe | tag+topics_per_class=8 | probe | Louvain | 2 | 6 |
| aa88ef00c7cd | tag+topics_per_class=8 | probe | random | 2 | 6 |
| 9b2bb97266a9 | tag+topics_per_class=8 | probe | n-HDP | 2 | 7 |
| 3c945c002be7 | tag+topics_per_class=8 | probe | HDP | 2 | 7 |
| e2f0553da09d | tag+topics_per_class=8 | probe | n-HDP from DP | 2 | 7 |
| 822e4a7a7206 | tag+topics_per_class=8 | probe | Louvain | 2 | 7 |
| 9d2a51991adc | tag+topics_per_class=8 | probe | random | 2 | 7 |
| b6b53bdeb130 | tag+topics_per_class=8 | probe | n-HDP | 2 | 8 |
| 7c8bbbbc42c9 | tag+topics_per_class=8 | probe | HDP | 2 | 8 |
| 274cd00e4af6 | tag+topics_per_class=8 | probe | n-HDP from DP | 2 | 8 |
| dae61f5560ac | tag+topics_per_class=8 | probe | random | 2 | 8 |
| 6fbd74148300 | tag+topics_per_class=8 | probe | n-HDP | 2 | 9 |
| 144aea9e3aa6 | tag+topics_per_class=8 | probe | HDP | 2 | 9 |
| cd470299e4f7 | tag+topics_per_class=8 | probe | n-HDP from DP | 2 | 9 |
| 69f5fe22b4e4 | tag+topics_per_class=8 | probe | Louvain | 2 | 9 |
| 72aa488bcf67 | tag+topics_per_class=8 | probe | random | 2 | 9 |
| 15e8a197dc70 | tag+topics_per_class=16 | probe | n-HDP | 2 | 0 |
| 0f2609f9bd49 | tag+topics_per_class=16 | probe | HDP | 2 | 0 |
| b872b1393795 | tag+topics_per_class=16 | probe | n-HDP from DP | 2 | 0 |
| f06b850ff6f9 | tag+topics_per_class=16 | probe | Louvain | 2 | 0 |
| afd9674b0260 | tag+topics_per_class=16 | probe | n-HDP | 2 | 1 |
| c67143eaf96d | tag+topics_per_class=16 | probe | HDP | 2 | 1 |
| 24389c6a6be4 | tag+topics_per_class=16 | probe | n-HDP from DP | 2 | 1 |
| 4f6215a43acb | tag+topics_per_class=16 | probe | Louvain | 2 | 1 |
| 2512428ec6d3 | tag+topics_per_class=16 | probe | random | 2 | 1 |
| a42117429a82 | tag+topics_per_class=16 | probe | n-HDP | 2 | 2 |
| edbb2c6ac91b | tag+topics_per_class=16 | probe | HDP | 2 | 2 |
| a0f611c0acb5 | tag+topics_per_class=16 | probe | n-HDP from DP | 2 | 2 |
| 7b52e5d2c36f | tag+topics_per_class=16 | probe | Louvain | 2 | 2 |
| ad92ddaff287 | tag+topics_per_class=16 | probe | random | 2 | 2 |
| 1ee83f879fbc | tag+topics_per_class=16 | probe | n-HDP | 2 | 3 |
| e02805f2df83 | tag+topics_per_class=16 | probe | HDP | 2 | 3 |
| 360b098e6d28 | tag+topics_per_class=16 | probe | n-HDP from DP | 2 | 3 |
| 1ad1384f42be | tag+topics_per_class=16 | probe | Louvain | 2 | 3 |
| 58046ce071a0 | tag+topics_per_class=16 | probe | random | 2 | 3 |
| f88668ad654d | tag+topics_per_class=16 | probe | n-HDP | 2 | 4 |
| 0f64cb06168a | tag+topics_per_class=16 | probe | HDP | 2 | 4 |
| 771f0b4efdb6 | tag+topics_per_class=16 | probe | n-HDP from DP | 2 | 4 |
| 19a7d9ad8e93 | tag+topics_per_class=16 | probe | Louvain | 2 | 4 |
| 7f5049e216dc | tag+topics_per_class=16 | probe | random | 2 | 4 |
| dbe2a15f128a | tag+topics_per_class=16 | probe | n-HDP | 2 | 5 |
| 646331ce26e0 | tag+topics_per_class=16 | probe | HDP | 2 | 5 |
| c1c7763ddc80 | tag+topics_per_class=16 | probe | n-HDP from DP | 2 | 5 |
| fb10373753e8 | tag+topics_per_class=16 | probe | Louvain | 2 | 5 |
| 95adfe8e5053 | tag+topics_per_class=16 | probe | random | 2 | 5 |
| 7a1a6eb89715 | tag+topics_per_class=16 | probe | n-HDP | 2 | 6 |
| aefaeec28905 | tag+topics_per_class=16 | probe | HDP | 2 | 6 |
| b148f584f830 | tag+topics_per_class=16 | probe | n-HDP from DP | 2 | 6 |
| 06b5a6f2291e | tag+topics_per_class=16 | probe | Louvain | 2 | 6 |
| f24e6121006f | tag+topics_per_class=16 | probe | random | 2 | 6 |
| aaf500d6c14d | tag+topics_per_class=16 | probe | n-HDP | 2 | 7 |
| 1146eb8eb5bd | tag+topics_per_class=16 | probe | HDP | 2 | 7 |
| 01f0650023ab | tag+topics_per_class=16 | probe | n-HDP from DP | 2 | 7 |
| 0b2d465ef6e4 | tag+topics_per_class=16 | probe | Louvain | 2 | 7 |
| 7bb473e1a9df | tag+topics_per_class=16 | probe | random | 2 | 7 |
| 639d68708ecd | tag+topics_per_class=16 | probe | n-HDP | 2 | 8 |
| c390e66cef39 | tag+topics_per_class=16 | probe | HDP | 2 | 8 |
| 29b598af43b1 | tag+topics_per_class=16 | probe | n-HDP from DP | 2 | 8 |
| f32c37b929f6 | tag+topics_per_class=16 | probe | Louvain | 2 | 8 |
| 723bb563f20f | tag+topics_per_class=16 | probe | random | 2 | 8 |
| a670a62d5e97 | tag+topics_per_class=16 | probe | n-HDP | 2 | 9 |
| 14010cbe843c | tag+topics_per_class=16 | probe | HDP | 2 | 9 |
| 72d672d55394 | tag+topics_per_class=16 | probe | n-HDP from DP | 2 | 9 |
| ddfe2c4732f9 | tag+topics_per_class=16 | probe | Louvain | 2 | 9 |
| 30dd26b5a2f2 | tag+topics_per_class=16 | probe | random | 2 | 9 |
