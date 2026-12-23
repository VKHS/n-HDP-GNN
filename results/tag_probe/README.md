# tag_probe

Sweep `configs/tag_probe.toml`: 1050 runs expected, 736 completed, 0 failed, 314 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 74cc7b0404bfee46976a9299d7e9f8ee44577f97, c7a4e0a78fc653ae705f0b8ec15ecd647fa6e1ae

## test (accuracy in %)

**test**

| tag | tag | tag+a0=1 | tag+a0=3 | tag+a0=10 | tag+community_size=10 | tag+community_size=30 | tag+community_size=300 | tag+community_size=1000 | tag+noise=0 | tag+noise=0.2 | tag+noise=0.4 | tag+noise=0.6 | tag+noise=0.8 | tag+topics_per_class=1 | tag+topics_per_class=2 | tag+topics_per_class=8 | tag+topics_per_class=16 | tag+words=10 | tag+words=25 | tag+words=100 | tag+words=200 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HDP | 85.92 ± 1.03 (n=8) | 80.90 ± 1.22 (n=8) | 73.74 ± 1.46 (n=6) | 67.30 ± 0.89 (n=8) | 88.60 ± 0.37 (n=6) | 89.11 ± 0.56 (n=8) | 77.45 ± 1.21 (n=6) | 64.92 ± 1.43 (n=8) | 87.15 ± 1.28 (n=6) | 84.35 ± 0.97 (n=8) | 77.95 ± 1.20 (n=6) | 70.07 ± 0.85 (n=8) | 63.94 ± 0.96 (n=6) | 91.95 ± 0.78 (n=6) | 89.42 ± 0.62 (n=8) | 79.60 ± 1.11 (n=6) | 70.64 ± 1.38 (n=7) | 70.40 ± 2.96 (n=6) | 78.19 ± 1.68 (n=8) | 92.84 ± 0.76 (n=6) | 95.91 ± 0.50 (n=8) |
| Louvain | 82.40 ± 1.17 (n=8) | 73.23 ± 1.57 (n=8) | 60.38 ± 1.24 (n=6) | 48.80 ± 1.24 (n=8) | 85.04 ± 0.44 (n=6) | 86.20 ± 0.36 (n=8) | 69.04 ± 2.71 (n=6) | 48.46 ± 2.40 (n=7) | 83.67 ± 2.18 (n=6) | 80.53 ± 1.43 (n=8) | 72.18 ± 1.91 (n=6) | 56.92 ± 1.72 (n=8) | 42.65 ± 1.91 (n=6) | 87.99 ± 0.75 (n=7) | 85.79 ± 1.06 (n=7) | 75.50 ± 1.54 (n=7) | 63.78 ± 2.04 (n=7) | 72.08 ± 3.87 (n=6) | 76.91 ± 1.79 (n=8) | 84.26 ± 2.32 (n=6) | 84.85 ± 1.27 (n=8) |
| n-HDP | 86.02 ± 1.16 (n=8) | 81.23 ± 1.01 (n=8) | 73.28 ± 1.01 (n=6) | 66.15 ± 0.54 (n=8) | 89.17 ± 0.52 (n=6) | 89.56 ± 0.58 (n=8) | 76.46 ± 1.69 (n=6) | 62.43 ± 1.52 (n=8) | 87.37 ± 1.48 (n=6) | 83.94 ± 1.17 (n=8) | 75.77 ± 0.94 (n=6) | 65.79 ± 1.52 (n=8) | 57.33 ± 1.96 (n=6) | 91.58 ± 0.42 (n=6) | 89.72 ± 0.54 (n=8) | 79.54 ± 1.62 (n=6) | 69.88 ± 1.35 (n=8) | 70.26 ± 2.90 (n=6) | 78.12 ± 1.75 (n=8) | 91.82 ± 0.93 (n=6) | 95.01 ± 0.72 (n=8) |
| n-HDP from DP | 85.93 ± 1.16 (n=8) | 81.16 ± 1.02 (n=8) | 74.22 ± 0.48 (n=6) | 67.17 ± 1.19 (n=8) | 89.18 ± 0.47 (n=6) | 89.46 ± 0.41 (n=8) | 75.74 ± 2.60 (n=6) | 63.36 ± 1.17 (n=8) | 87.58 ± 1.74 (n=6) | 83.87 ± 1.37 (n=8) | 77.26 ± 1.45 (n=6) | 69.56 ± 1.41 (n=8) | 63.96 ± 1.13 (n=6) | 92.00 ± 0.42 (n=6) | 89.88 ± 0.43 (n=7) | 80.17 ± 1.54 (n=7) | 70.30 ± 1.77 (n=7) | 70.60 ± 3.09 (n=6) | 77.55 ± 1.79 (n=8) | 92.40 ± 0.99 (n=6) | 95.35 ± 0.68 (n=8) |
| random | 81.78 ± 1.42 (n=8) | 73.50 ± 1.62 (n=8) | 64.19 ± 1.41 (n=6) | 57.89 ± 1.40 (n=8) | 84.37 ± 0.64 (n=6) | 85.70 ± 0.48 (n=7) | 69.92 ± 3.01 (n=7) | 54.83 ± 2.52 (n=7) | 83.59 ± 1.92 (n=6) | 79.12 ± 1.75 (n=8) | 71.31 ± 1.89 (n=6) | 62.29 ± 1.40 (n=8) | 56.47 ± 1.27 (n=6) | 89.05 ± 0.45 (n=7) | 86.05 ± 0.88 (n=7) | 74.80 ± 1.50 (n=7) | 64.07 ± 2.19 (n=7) | 70.35 ± 3.36 (n=6) | 76.51 ± 2.01 (n=8) | 87.16 ± 1.36 (n=6) | 91.34 ± 0.64 (n=8) |

## probe.plain.test (accuracy in %: the same probe without a gate)

**probe.plain.test**

| tag | tag | tag+a0=1 | tag+a0=3 | tag+a0=10 | tag+community_size=10 | tag+community_size=30 | tag+community_size=300 | tag+community_size=1000 | tag+noise=0 | tag+noise=0.2 | tag+noise=0.4 | tag+noise=0.6 | tag+noise=0.8 | tag+topics_per_class=1 | tag+topics_per_class=2 | tag+topics_per_class=8 | tag+topics_per_class=16 | tag+words=10 | tag+words=25 | tag+words=100 | tag+words=200 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HDP | 82.25 ± 1.35 (n=8) | 72.77 ± 1.50 (n=8) | 60.46 ± 1.34 (n=6) | 48.25 ± 1.37 (n=8) | 84.11 ± 0.70 (n=6) | 85.69 ± 0.30 (n=8) | 68.96 ± 2.24 (n=6) | 47.36 ± 1.94 (n=8) | 83.67 ± 2.18 (n=6) | 79.68 ± 1.52 (n=8) | 71.13 ± 1.62 (n=6) | 57.04 ± 1.46 (n=8) | 42.55 ± 0.51 (n=6) | 87.93 ± 0.82 (n=6) | 85.49 ± 0.97 (n=8) | 74.90 ± 1.83 (n=6) | 63.11 ± 1.70 (n=7) | 70.33 ± 3.35 (n=6) | 76.69 ± 1.63 (n=8) | 84.38 ± 2.09 (n=6) | 85.19 ± 0.97 (n=8) |
| Louvain | 81.99 ± 1.14 (n=8) | 72.77 ± 1.50 (n=8) | 60.18 ± 1.08 (n=6) | 48.25 ± 1.37 (n=8) | 83.88 ± 0.40 (n=6) | 85.69 ± 0.30 (n=8) | 68.40 ± 2.77 (n=6) | 47.54 ± 2.26 (n=7) | 83.67 ± 2.18 (n=6) | 79.62 ± 1.46 (n=8) | 71.17 ± 1.61 (n=6) | 57.04 ± 1.46 (n=8) | 42.87 ± 0.63 (n=6) | 87.87 ± 0.68 (n=7) | 85.64 ± 1.07 (n=7) | 75.14 ± 1.58 (n=7) | 63.28 ± 1.65 (n=7) | 71.01 ± 3.91 (n=6) | 76.32 ± 1.92 (n=8) | 84.38 ± 2.09 (n=6) | 84.84 ± 1.39 (n=8) |
| n-HDP | 82.25 ± 1.35 (n=8) | 72.77 ± 1.50 (n=8) | 60.01 ± 1.73 (n=6) | 48.25 ± 1.37 (n=8) | 84.11 ± 0.70 (n=6) | 85.84 ± 0.51 (n=8) | 68.96 ± 2.24 (n=6) | 47.36 ± 1.94 (n=8) | 83.58 ± 2.23 (n=6) | 79.68 ± 1.52 (n=8) | 71.13 ± 1.62 (n=6) | 57.25 ± 1.63 (n=8) | 42.55 ± 0.51 (n=6) | 87.65 ± 0.78 (n=6) | 85.49 ± 0.97 (n=8) | 74.90 ± 1.83 (n=6) | 62.50 ± 2.03 (n=8) | 70.33 ± 3.35 (n=6) | 76.69 ± 1.63 (n=8) | 84.00 ± 1.80 (n=6) | 85.19 ± 0.97 (n=8) |
| n-HDP from DP | 82.25 ± 1.35 (n=8) | 72.77 ± 1.50 (n=8) | 60.46 ± 1.34 (n=6) | 48.25 ± 1.37 (n=8) | 84.11 ± 0.70 (n=6) | 85.69 ± 0.30 (n=8) | 68.40 ± 2.77 (n=6) | 47.36 ± 1.94 (n=8) | 83.67 ± 2.18 (n=6) | 79.62 ± 1.46 (n=8) | 71.13 ± 1.62 (n=6) | 57.04 ± 1.46 (n=8) | 42.87 ± 0.63 (n=6) | 87.93 ± 0.82 (n=6) | 85.64 ± 1.07 (n=7) | 75.14 ± 1.58 (n=7) | 63.11 ± 1.70 (n=7) | 71.01 ± 3.91 (n=6) | 76.69 ± 1.63 (n=8) | 84.38 ± 2.09 (n=6) | 84.84 ± 1.39 (n=8) |
| random | 81.99 ± 1.14 (n=8) | 72.77 ± 1.50 (n=8) | 60.18 ± 1.08 (n=6) | 48.21 ± 1.42 (n=8) | 83.88 ± 0.40 (n=6) | 85.63 ± 0.33 (n=7) | 69.28 ± 3.11 (n=7) | 47.54 ± 2.26 (n=7) | 83.47 ± 2.10 (n=6) | 79.62 ± 1.46 (n=8) | 71.17 ± 1.61 (n=6) | 57.04 ± 1.46 (n=8) | 43.11 ± 0.66 (n=6) | 87.87 ± 0.68 (n=7) | 85.83 ± 1.01 (n=7) | 75.14 ± 1.58 (n=7) | 63.28 ± 1.65 (n=7) | 71.01 ± 3.91 (n=6) | 76.32 ± 1.92 (n=8) | 84.09 ± 2.20 (n=6) | 84.84 ± 1.39 (n=8) |

## planted.gate_auc (chance that an edge inside a class has a larger gate than an edge between classes)

**planted.gate_auc**

| tag | tag | tag+a0=1 | tag+a0=3 | tag+a0=10 | tag+community_size=10 | tag+community_size=30 | tag+community_size=300 | tag+community_size=1000 | tag+noise=0 | tag+noise=0.2 | tag+noise=0.4 | tag+noise=0.6 | tag+noise=0.8 | tag+topics_per_class=1 | tag+topics_per_class=2 | tag+topics_per_class=8 | tag+topics_per_class=16 | tag+words=10 | tag+words=25 | tag+words=100 | tag+words=200 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HDP | 0.84 ± 0.01 (n=8) | 0.82 ± 0.01 (n=8) | 0.79 ± 0.01 (n=6) | 0.76 ± 0.01 (n=8) | 0.86 ± 0.00 (n=6) | 0.86 ± 0.00 (n=8) | 0.80 ± 0.01 (n=6) | 0.75 ± 0.01 (n=8) | 0.84 ± 0.01 (n=6) | 0.83 ± 0.01 (n=8) | 0.79 ± 0.00 (n=6) | 0.76 ± 0.00 (n=8) | 0.73 ± 0.00 (n=6) | 0.88 ± 0.00 (n=6) | 0.87 ± 0.00 (n=8) | 0.79 ± 0.01 (n=6) | 0.77 ± 0.01 (n=7) | 0.53 ± 0.01 (n=6) | 0.69 ± 0.01 (n=8) | 0.91 ± 0.00 (n=6) | 0.94 ± 0.01 (n=8) |
| Louvain | 0.60 ± 0.00 (n=8) | 0.57 ± 0.00 (n=8) | 0.55 ± 0.00 (n=6) | 0.54 ± 0.00 (n=8) | 0.64 ± 0.00 (n=6) | 0.62 ± 0.00 (n=8) | 0.57 ± 0.01 (n=6) | 0.56 ± 0.01 (n=7) | 0.50 ± 0.00 (n=6) | 0.65 ± 0.01 (n=8) | 0.66 ± 0.01 (n=6) | 0.55 ± 0.01 (n=8) | 0.51 ± 0.00 (n=6) | 0.61 ± 0.00 (n=7) | 0.61 ± 0.00 (n=7) | 0.58 ± 0.00 (n=7) | 0.56 ± 0.00 (n=7) | 0.60 ± 0.01 (n=6) | 0.60 ± 0.01 (n=8) | 0.60 ± 0.01 (n=6) | 0.60 ± 0.01 (n=8) |
| n-HDP | 0.85 ± 0.01 (n=8) | 0.83 ± 0.01 (n=8) | 0.79 ± 0.01 (n=6) | 0.76 ± 0.01 (n=8) | 0.89 ± 0.00 (n=6) | 0.88 ± 0.00 (n=8) | 0.79 ± 0.01 (n=6) | 0.72 ± 0.02 (n=8) | 0.84 ± 0.01 (n=6) | 0.84 ± 0.01 (n=8) | 0.76 ± 0.01 (n=6) | 0.67 ± 0.01 (n=8) | 0.61 ± 0.01 (n=6) | 0.87 ± 0.00 (n=6) | 0.87 ± 0.00 (n=8) | 0.80 ± 0.01 (n=6) | 0.76 ± 0.01 (n=8) | 0.54 ± 0.01 (n=6) | 0.69 ± 0.02 (n=8) | 0.90 ± 0.01 (n=6) | 0.92 ± 0.01 (n=8) |
| n-HDP from DP | 0.84 ± 0.01 (n=8) | 0.83 ± 0.00 (n=8) | 0.80 ± 0.01 (n=6) | 0.77 ± 0.01 (n=8) | 0.88 ± 0.01 (n=6) | 0.87 ± 0.01 (n=8) | 0.78 ± 0.02 (n=6) | 0.74 ± 0.01 (n=8) | 0.85 ± 0.01 (n=6) | 0.84 ± 0.01 (n=8) | 0.80 ± 0.01 (n=6) | 0.76 ± 0.01 (n=8) | 0.74 ± 0.01 (n=6) | 0.89 ± 0.00 (n=6) | 0.87 ± 0.00 (n=7) | 0.80 ± 0.01 (n=7) | 0.77 ± 0.01 (n=7) | 0.52 ± 0.01 (n=6) | 0.63 ± 0.02 (n=8) | 0.91 ± 0.00 (n=6) | 0.93 ± 0.01 (n=8) |
| random | 0.50 ± 0.00 (n=8) | 0.50 ± 0.00 (n=8) | 0.50 ± 0.00 (n=6) | 0.50 ± 0.00 (n=8) | 0.50 ± 0.00 (n=6) | 0.50 ± 0.00 (n=7) | 0.50 ± 0.00 (n=7) | 0.50 ± 0.00 (n=7) | 0.50 ± 0.00 (n=6) | 0.50 ± 0.00 (n=8) | 0.50 ± 0.00 (n=6) | 0.50 ± 0.00 (n=8) | 0.50 ± 0.00 (n=6) | 0.50 ± 0.00 (n=7) | 0.50 ± 0.00 (n=7) | 0.50 ± 0.00 (n=7) | 0.50 ± 0.00 (n=7) | 0.50 ± 0.00 (n=6) | 0.50 ± 0.00 (n=8) | 0.50 ± 0.00 (n=6) | 0.50 ± 0.00 (n=8) |

## planted.homophily_gated (share of the gated edge weight that stays inside a class)

**planted.homophily_gated**

| tag | tag | tag+a0=1 | tag+a0=3 | tag+a0=10 | tag+community_size=10 | tag+community_size=30 | tag+community_size=300 | tag+community_size=1000 | tag+noise=0 | tag+noise=0.2 | tag+noise=0.4 | tag+noise=0.6 | tag+noise=0.8 | tag+topics_per_class=1 | tag+topics_per_class=2 | tag+topics_per_class=8 | tag+topics_per_class=16 | tag+words=10 | tag+words=25 | tag+words=100 | tag+words=200 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HDP | 0.94 ± 0.01 (n=8) | 0.90 ± 0.01 (n=8) | 0.80 ± 0.01 (n=6) | 0.68 ± 0.01 (n=8) | 0.96 ± 0.00 (n=6) | 0.96 ± 0.00 (n=8) | 0.85 ± 0.02 (n=6) | 0.62 ± 0.02 (n=8) | 0.95 ± 0.01 (n=6) | 0.93 ± 0.01 (n=8) | 0.88 ± 0.01 (n=6) | 0.79 ± 0.01 (n=8) | 0.65 ± 0.01 (n=6) | 0.96 ± 0.00 (n=6) | 0.96 ± 0.00 (n=8) | 0.87 ± 0.01 (n=6) | 0.77 ± 0.01 (n=7) | 0.66 ± 0.03 (n=6) | 0.84 ± 0.03 (n=8) | 0.97 ± 0.00 (n=6) | 0.99 ± 0.00 (n=8) |
| Louvain | 0.65 ± 0.02 (n=8) | 0.53 ± 0.01 (n=8) | 0.38 ± 0.02 (n=6) | 0.27 ± 0.01 (n=8) | 0.67 ± 0.00 (n=6) | 0.70 ± 0.01 (n=8) | 0.48 ± 0.04 (n=6) | 0.27 ± 0.02 (n=7) | 0.66 ± 0.03 (n=6) | 0.64 ± 0.02 (n=8) | 0.57 ± 0.02 (n=6) | 0.37 ± 0.01 (n=8) | 0.22 ± 0.01 (n=6) | 0.71 ± 0.01 (n=7) | 0.69 ± 0.01 (n=7) | 0.56 ± 0.02 (n=7) | 0.44 ± 0.01 (n=7) | 0.65 ± 0.03 (n=6) | 0.65 ± 0.02 (n=8) | 0.65 ± 0.03 (n=6) | 0.65 ± 0.02 (n=8) |
| n-HDP | 0.91 ± 0.01 (n=8) | 0.84 ± 0.01 (n=8) | 0.71 ± 0.02 (n=6) | 0.56 ± 0.02 (n=8) | 0.92 ± 0.01 (n=6) | 0.94 ± 0.00 (n=8) | 0.77 ± 0.03 (n=6) | 0.49 ± 0.03 (n=8) | 0.92 ± 0.01 (n=6) | 0.88 ± 0.02 (n=8) | 0.78 ± 0.02 (n=6) | 0.58 ± 0.03 (n=8) | 0.37 ± 0.02 (n=6) | 0.93 ± 0.00 (n=6) | 0.93 ± 0.00 (n=8) | 0.82 ± 0.02 (n=6) | 0.69 ± 0.02 (n=8) | 0.66 ± 0.03 (n=6) | 0.78 ± 0.03 (n=8) | 0.95 ± 0.01 (n=6) | 0.97 ± 0.01 (n=8) |
| n-HDP from DP | 0.91 ± 0.01 (n=8) | 0.84 ± 0.01 (n=8) | 0.73 ± 0.02 (n=6) | 0.56 ± 0.01 (n=8) | 0.92 ± 0.01 (n=6) | 0.93 ± 0.00 (n=8) | 0.76 ± 0.04 (n=6) | 0.50 ± 0.04 (n=8) | 0.93 ± 0.01 (n=6) | 0.88 ± 0.01 (n=8) | 0.78 ± 0.02 (n=6) | 0.64 ± 0.02 (n=8) | 0.48 ± 0.03 (n=6) | 0.95 ± 0.00 (n=6) | 0.94 ± 0.01 (n=7) | 0.83 ± 0.02 (n=7) | 0.72 ± 0.02 (n=7) | 0.62 ± 0.03 (n=6) | 0.74 ± 0.03 (n=8) | 0.96 ± 0.01 (n=6) | 0.98 ± 0.01 (n=8) |
| random | 0.60 ± 0.02 (n=8) | 0.49 ± 0.01 (n=8) | 0.35 ± 0.02 (n=6) | 0.25 ± 0.01 (n=8) | 0.58 ± 0.02 (n=6) | 0.64 ± 0.02 (n=7) | 0.45 ± 0.03 (n=7) | 0.24 ± 0.02 (n=7) | 0.65 ± 0.02 (n=6) | 0.55 ± 0.02 (n=8) | 0.43 ± 0.02 (n=6) | 0.32 ± 0.01 (n=8) | 0.22 ± 0.01 (n=6) | 0.66 ± 0.01 (n=7) | 0.64 ± 0.01 (n=7) | 0.52 ± 0.02 (n=7) | 0.41 ± 0.02 (n=7) | 0.60 ± 0.02 (n=6) | 0.60 ± 0.02 (n=8) | 0.60 ± 0.03 (n=6) | 0.60 ± 0.02 (n=8) |

## planted.gate_same_class (mean gate of the edges inside a class)

**planted.gate_same_class**

| tag | tag | tag+a0=1 | tag+a0=3 | tag+a0=10 | tag+community_size=10 | tag+community_size=30 | tag+community_size=300 | tag+community_size=1000 | tag+noise=0 | tag+noise=0.2 | tag+noise=0.4 | tag+noise=0.6 | tag+noise=0.8 | tag+topics_per_class=1 | tag+topics_per_class=2 | tag+topics_per_class=8 | tag+topics_per_class=16 | tag+words=10 | tag+words=25 | tag+words=100 | tag+words=200 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HDP | 0.35 ± 0.01 (n=8) | 0.34 ± 0.01 (n=8) | 0.31 ± 0.01 (n=6) | 0.29 ± 0.01 (n=8) | 0.43 ± 0.02 (n=6) | 0.40 ± 0.01 (n=8) | 0.31 ± 0.01 (n=6) | 0.26 ± 0.01 (n=8) | 0.37 ± 0.01 (n=6) | 0.33 ± 0.01 (n=8) | 0.28 ± 0.01 (n=6) | 0.24 ± 0.01 (n=8) | 0.21 ± 0.00 (n=6) | 0.30 ± 0.01 (n=6) | 0.34 ± 0.01 (n=8) | 0.29 ± 0.02 (n=6) | 0.26 ± 0.01 (n=7) | 0.07 ± 0.00 (n=6) | 0.16 ± 0.01 (n=8) | 0.44 ± 0.01 (n=6) | 0.50 ± 0.01 (n=8) |
| Louvain | 0.97 ± 0.00 (n=8) | 0.97 ± 0.00 (n=8) | 0.96 ± 0.00 (n=6) | 0.95 ± 0.00 (n=8) | 0.97 ± 0.00 (n=6) | 0.97 ± 0.00 (n=8) | 0.97 ± 0.00 (n=6) | 0.87 ± 0.02 (n=7) | 1.00 ± 0.00 (n=6) | 0.93 ± 0.00 (n=8) | 0.76 ± 0.01 (n=6) | 0.53 ± 0.01 (n=8) | 0.44 ± 0.02 (n=6) | 0.97 ± 0.00 (n=7) | 0.97 ± 0.00 (n=7) | 0.97 ± 0.00 (n=7) | 0.96 ± 0.00 (n=7) | 0.97 ± 0.00 (n=6) | 0.97 ± 0.00 (n=8) | 0.97 ± 0.00 (n=6) | 0.97 ± 0.00 (n=8) |
| n-HDP | 0.46 ± 0.01 (n=8) | 0.44 ± 0.01 (n=8) | 0.41 ± 0.02 (n=6) | 0.38 ± 0.02 (n=8) | 0.59 ± 0.02 (n=6) | 0.52 ± 0.01 (n=8) | 0.41 ± 0.02 (n=6) | 0.36 ± 0.02 (n=8) | 0.46 ± 0.01 (n=6) | 0.45 ± 0.01 (n=8) | 0.39 ± 0.01 (n=6) | 0.32 ± 0.01 (n=8) | 0.26 ± 0.01 (n=6) | 0.40 ± 0.02 (n=6) | 0.45 ± 0.01 (n=8) | 0.41 ± 0.03 (n=6) | 0.37 ± 0.01 (n=8) | 0.15 ± 0.01 (n=6) | 0.28 ± 0.01 (n=8) | 0.51 ± 0.01 (n=6) | 0.54 ± 0.01 (n=8) |
| n-HDP from DP | 0.45 ± 0.02 (n=8) | 0.44 ± 0.01 (n=8) | 0.40 ± 0.02 (n=6) | 0.39 ± 0.02 (n=8) | 0.52 ± 0.02 (n=6) | 0.48 ± 0.02 (n=8) | 0.42 ± 0.02 (n=6) | 0.38 ± 0.02 (n=8) | 0.47 ± 0.03 (n=6) | 0.44 ± 0.02 (n=8) | 0.42 ± 0.03 (n=6) | 0.39 ± 0.02 (n=8) | 0.38 ± 0.01 (n=6) | 0.41 ± 0.01 (n=6) | 0.45 ± 0.02 (n=7) | 0.39 ± 0.03 (n=7) | 0.37 ± 0.02 (n=7) | 0.14 ± 0.01 (n=6) | 0.25 ± 0.01 (n=8) | 0.56 ± 0.01 (n=6) | 0.63 ± 0.02 (n=8) |
| random | 0.05 ± 0.00 (n=8) | 0.05 ± 0.00 (n=8) | 0.05 ± 0.00 (n=6) | 0.05 ± 0.00 (n=8) | 0.01 ± 0.00 (n=6) | 0.01 ± 0.00 (n=7) | 0.12 ± 0.01 (n=7) | 0.12 ± 0.02 (n=7) | 0.05 ± 0.00 (n=6) | 0.05 ± 0.00 (n=8) | 0.05 ± 0.00 (n=6) | 0.05 ± 0.00 (n=8) | 0.05 ± 0.02 (n=6) | 0.05 ± 0.00 (n=7) | 0.05 ± 0.00 (n=7) | 0.05 ± 0.00 (n=7) | 0.05 ± 0.00 (n=7) | 0.05 ± 0.00 (n=6) | 0.05 ± 0.00 (n=8) | 0.05 ± 0.00 (n=6) | 0.05 ± 0.00 (n=8) |

## planted.gate_cross_class (mean gate of the edges between classes)

**planted.gate_cross_class**

| tag | tag | tag+a0=1 | tag+a0=3 | tag+a0=10 | tag+community_size=10 | tag+community_size=30 | tag+community_size=300 | tag+community_size=1000 | tag+noise=0 | tag+noise=0.2 | tag+noise=0.4 | tag+noise=0.6 | tag+noise=0.8 | tag+topics_per_class=1 | tag+topics_per_class=2 | tag+topics_per_class=8 | tag+topics_per_class=16 | tag+words=10 | tag+words=25 | tag+words=100 | tag+words=200 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HDP | 0.04 ± 0.00 (n=8) | 0.04 ± 0.00 (n=8) | 0.04 ± 0.00 (n=6) | 0.05 ± 0.00 (n=8) | 0.03 ± 0.00 (n=6) | 0.03 ± 0.00 (n=8) | 0.05 ± 0.00 (n=6) | 0.05 ± 0.00 (n=8) | 0.04 ± 0.00 (n=6) | 0.03 ± 0.00 (n=8) | 0.03 ± 0.00 (n=6) | 0.03 ± 0.00 (n=8) | 0.03 ± 0.00 (n=6) | 0.02 ± 0.00 (n=6) | 0.02 ± 0.00 (n=8) | 0.05 ± 0.00 (n=6) | 0.05 ± 0.00 (n=7) | 0.05 ± 0.01 (n=6) | 0.05 ± 0.00 (n=8) | 0.02 ± 0.00 (n=6) | 0.01 ± 0.00 (n=8) |
| Louvain | 0.78 ± 0.01 (n=8) | 0.83 ± 0.00 (n=8) | 0.86 ± 0.00 (n=6) | 0.88 ± 0.00 (n=8) | 0.68 ± 0.00 (n=6) | 0.72 ± 0.00 (n=8) | 0.83 ± 0.02 (n=6) | 0.75 ± 0.02 (n=7) | 1.00 ± 0.00 (n=6) | 0.63 ± 0.01 (n=8) | 0.44 ± 0.01 (n=6) | 0.42 ± 0.01 (n=8) | 0.43 ± 0.02 (n=6) | 0.75 ± 0.01 (n=7) | 0.76 ± 0.01 (n=7) | 0.82 ± 0.01 (n=7) | 0.85 ± 0.00 (n=7) | 0.78 ± 0.01 (n=6) | 0.78 ± 0.01 (n=8) | 0.78 ± 0.01 (n=6) | 0.78 ± 0.01 (n=8) |
| n-HDP | 0.07 ± 0.01 (n=8) | 0.08 ± 0.00 (n=8) | 0.09 ± 0.00 (n=6) | 0.10 ± 0.00 (n=8) | 0.07 ± 0.01 (n=6) | 0.06 ± 0.00 (n=8) | 0.10 ± 0.01 (n=6) | 0.12 ± 0.01 (n=8) | 0.08 ± 0.01 (n=6) | 0.07 ± 0.01 (n=8) | 0.08 ± 0.00 (n=6) | 0.11 ± 0.01 (n=8) | 0.12 ± 0.01 (n=6) | 0.06 ± 0.01 (n=6) | 0.05 ± 0.00 (n=8) | 0.10 ± 0.00 (n=6) | 0.11 ± 0.00 (n=8) | 0.12 ± 0.01 (n=6) | 0.12 ± 0.01 (n=8) | 0.04 ± 0.00 (n=6) | 0.03 ± 0.00 (n=8) |
| n-HDP from DP | 0.07 ± 0.01 (n=8) | 0.08 ± 0.01 (n=8) | 0.08 ± 0.00 (n=6) | 0.10 ± 0.01 (n=8) | 0.06 ± 0.01 (n=6) | 0.06 ± 0.00 (n=8) | 0.11 ± 0.01 (n=6) | 0.12 ± 0.01 (n=8) | 0.07 ± 0.01 (n=6) | 0.07 ± 0.01 (n=8) | 0.09 ± 0.01 (n=6) | 0.10 ± 0.01 (n=8) | 0.12 ± 0.01 (n=6) | 0.04 ± 0.00 (n=6) | 0.05 ± 0.00 (n=7) | 0.09 ± 0.00 (n=7) | 0.10 ± 0.01 (n=7) | 0.13 ± 0.01 (n=6) | 0.13 ± 0.01 (n=8) | 0.04 ± 0.00 (n=6) | 0.02 ± 0.00 (n=8) |
| random | 0.05 ± 0.00 (n=8) | 0.05 ± 0.00 (n=8) | 0.05 ± 0.00 (n=6) | 0.05 ± 0.00 (n=8) | 0.01 ± 0.00 (n=6) | 0.01 ± 0.00 (n=7) | 0.12 ± 0.01 (n=7) | 0.11 ± 0.02 (n=7) | 0.05 ± 0.00 (n=6) | 0.05 ± 0.00 (n=8) | 0.05 ± 0.00 (n=6) | 0.05 ± 0.00 (n=8) | 0.05 ± 0.02 (n=6) | 0.05 ± 0.00 (n=7) | 0.05 ± 0.00 (n=7) | 0.05 ± 0.00 (n=7) | 0.05 ± 0.00 (n=7) | 0.05 ± 0.00 (n=6) | 0.05 ± 0.00 (n=8) | 0.05 ± 0.00 (n=6) | 0.05 ± 0.00 (n=8) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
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
| 14010cbe843c | tag+topics_per_class=16 | probe | HDP | 2 | 9 |
| 72d672d55394 | tag+topics_per_class=16 | probe | n-HDP from DP | 2 | 9 |
| ddfe2c4732f9 | tag+topics_per_class=16 | probe | Louvain | 2 | 9 |
| 30dd26b5a2f2 | tag+topics_per_class=16 | probe | random | 2 | 9 |
