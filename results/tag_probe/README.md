# tag_probe

Sweep `configs/tag_probe.toml`: 1260 runs expected, 1071 completed, 0 failed, 189 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 74cc7b0404bfee46976a9299d7e9f8ee44577f97, ae9b3a03cb12851fbb4bb3c6c22ca743aa467e55, c7a4e0a78fc653ae705f0b8ec15ecd647fa6e1ae

## test (accuracy in %)

**test**

| tag | tag | tag+a0=1 | tag+a0=3 | tag+a0=10 | tag+community_size=10 | tag+community_size=30 | tag+community_size=300 | tag+community_size=1000 | tag+noise=0 | tag+noise=0.2 | tag+noise=0.4 | tag+noise=0.6 | tag+noise=0.8 | tag+topics_per_class=1 | tag+topics_per_class=2 | tag+topics_per_class=8 | tag+topics_per_class=16 | tag+words=10 | tag+words=25 | tag+words=100 | tag+words=200 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HDP | 85.73 ± 0.98 (n=10) | 80.84 ± 1.00 (n=10) | 73.62 ± 0.87 (n=10) | 67.13 ± 0.98 (n=10) | 88.51 ± 0.28 (n=10) | 89.23 ± 0.50 (n=10) | 77.83 ± 1.25 (n=10) | 64.73 ± 1.27 (n=10) | 87.09 ± 0.91 (n=10) | 84.15 ± 0.91 (n=10) | 77.64 ± 1.05 (n=10) | 69.94 ± 0.71 (n=10) | 63.96 ± 0.77 (n=10) | 91.75 ± 0.51 (n=10) | 89.49 ± 0.54 (n=10) | 79.91 ± 0.84 (n=10) | 70.24 ± 1.09 (n=10) | 70.76 ± 1.98 (n=10) | 78.19 ± 1.68 (n=10) | 92.44 ± 0.79 (n=10) | 95.89 ± 0.40 (n=10) |
| Louvain | 82.26 ± 1.35 (n=10) | 73.48 ± 1.43 (n=10) | 60.09 ± 0.86 (n=10) | 48.84 ± 1.25 (n=10) | 85.36 ± 0.49 (n=10) | 86.25 ± 0.48 (n=10) | 70.24 ± 2.04 (n=10) | 47.47 ± 1.96 (n=10) | 83.54 ± 1.35 (n=10) | 80.39 ± 1.44 (n=10) | 72.28 ± 1.28 (n=10) | 56.92 ± 1.36 (n=10) | 42.47 ± 1.14 (n=10) | 87.86 ± 0.54 (n=10) | 85.72 ± 0.79 (n=10) | 75.65 ± 1.19 (n=10) | 63.04 ± 1.62 (n=10) | 71.73 ± 2.31 (n=10) | 77.40 ± 1.65 (n=10) | 84.12 ± 1.25 (n=10) | 85.03 ± 1.06 (n=10) |
| cosine | 84.84 (n=1) | 80.16 (n=1) | 71.43 (n=1) | 62.82 (n=1) | 86.58 (n=1) | 87.52 (n=1) | 76.02 (n=1) | 65.60 (n=1) | 86.94 (n=1) | 82.99 (n=1) | 77.99 (n=1) | 70.89 (n=1) | 62.98 (n=1) | 90.33 (n=1) | 87.81 (n=1) | 77.48 (n=1) | 70.63 (n=1) | 75.59 (n=1) | 78.04 (n=1) | 93.37 (n=1) | 96.60 (n=1) |
| n-HDP | 85.89 ± 1.00 (n=10) | 81.25 ± 0.85 (n=10) | 73.32 ± 0.63 (n=10) | 66.01 ± 0.59 (n=10) | 89.21 ± 0.37 (n=10) | 89.45 ± 0.47 (n=10) | 76.92 ± 1.70 (n=10) | 62.27 ± 1.33 (n=10) | 87.29 ± 0.98 (n=10) | 83.78 ± 1.01 (n=10) | 75.72 ± 0.96 (n=10) | 65.63 ± 1.19 (n=10) | 57.91 ± 1.57 (n=10) | 91.70 ± 0.25 (n=10) | 89.85 ± 0.48 (n=10) | 79.81 ± 1.15 (n=10) | 69.72 ± 1.18 (n=10) | 70.61 ± 1.99 (n=10) | 78.21 ± 1.75 (n=10) | 91.64 ± 0.94 (n=10) | 95.03 ± 0.57 (n=10) |
| n-HDP from DP | 85.71 ± 1.06 (n=10) | 81.37 ± 0.90 (n=10) | 73.85 ± 0.80 (n=10) | 66.94 ± 1.18 (n=10) | 89.13 ± 0.30 (n=10) | 89.51 ± 0.32 (n=10) | 76.61 ± 1.83 (n=10) | 63.34 ± 0.89 (n=10) | 87.27 ± 1.07 (n=10) | 83.84 ± 1.19 (n=10) | 77.19 ± 1.10 (n=10) | 69.38 ± 1.21 (n=10) | 63.35 ± 1.08 (n=10) | 92.02 ± 0.33 (n=10) | 89.78 ± 0.49 (n=10) | 80.16 ± 1.25 (n=10) | 69.93 ± 1.31 (n=10) | 70.41 ± 1.89 (n=10) | 77.55 ± 1.82 (n=10) | 91.99 ± 0.85 (n=10) | 95.41 ± 0.52 (n=10) |
| random | 81.65 ± 1.48 (n=10) | 73.60 ± 1.32 (n=10) | 64.28 ± 1.07 (n=10) | 57.85 ± 1.12 (n=10) | 84.64 ± 0.57 (n=10) | 85.89 ± 0.43 (n=10) | 70.32 ± 2.03 (n=10) | 54.07 ± 1.86 (n=10) | 83.60 ± 1.37 (n=10) | 79.08 ± 1.62 (n=10) | 71.06 ± 1.11 (n=10) | 62.09 ± 1.10 (n=10) | 56.50 ± 0.97 (n=10) | 88.99 ± 0.37 (n=10) | 85.75 ± 0.81 (n=10) | 74.92 ± 1.15 (n=10) | 63.77 ± 1.55 (n=10) | 70.22 ± 1.99 (n=10) | 76.98 ± 1.81 (n=10) | 87.26 ± 0.76 (n=10) | 91.35 ± 0.49 (n=10) |

## probe.plain.test (accuracy in %: the same probe without a gate)

**probe.plain.test**

| tag | tag | tag+a0=1 | tag+a0=3 | tag+a0=10 | tag+community_size=10 | tag+community_size=30 | tag+community_size=300 | tag+community_size=1000 | tag+noise=0 | tag+noise=0.2 | tag+noise=0.4 | tag+noise=0.6 | tag+noise=0.8 | tag+topics_per_class=1 | tag+topics_per_class=2 | tag+topics_per_class=8 | tag+topics_per_class=16 | tag+words=10 | tag+words=25 | tag+words=100 | tag+words=200 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HDP | 81.93 ± 1.27 (n=10) | 72.99 ± 1.36 (n=10) | 59.74 ± 1.10 (n=10) | 48.24 ± 1.25 (n=10) | 84.09 ± 0.41 (n=10) | 85.79 ± 0.40 (n=10) | 69.77 ± 2.15 (n=10) | 46.70 ± 1.80 (n=10) | 83.54 ± 1.35 (n=10) | 79.52 ± 1.41 (n=10) | 70.98 ± 1.14 (n=10) | 57.27 ± 1.25 (n=10) | 42.45 ± 0.92 (n=10) | 87.76 ± 0.51 (n=10) | 85.53 ± 0.74 (n=10) | 75.27 ± 1.18 (n=10) | 62.47 ± 1.57 (n=10) | 70.78 ± 2.30 (n=10) | 76.75 ± 1.77 (n=10) | 84.14 ± 1.14 (n=10) | 85.06 ± 1.18 (n=10) |
| Louvain | 81.93 ± 1.27 (n=10) | 72.99 ± 1.36 (n=10) | 59.74 ± 1.10 (n=10) | 48.24 ± 1.25 (n=10) | 84.09 ± 0.41 (n=10) | 85.79 ± 0.40 (n=10) | 69.77 ± 2.15 (n=10) | 46.70 ± 1.80 (n=10) | 83.54 ± 1.35 (n=10) | 79.52 ± 1.41 (n=10) | 70.98 ± 1.14 (n=10) | 57.27 ± 1.25 (n=10) | 42.45 ± 0.92 (n=10) | 87.76 ± 0.51 (n=10) | 85.53 ± 0.74 (n=10) | 75.27 ± 1.18 (n=10) | 62.47 ± 1.57 (n=10) | 70.78 ± 2.30 (n=10) | 76.75 ± 1.77 (n=10) | 84.14 ± 1.14 (n=10) | 85.06 ± 1.18 (n=10) |
| cosine | 82.59 (n=1) | 74.12 (n=1) | 60.58 (n=1) | 47.70 (n=1) | 83.98 (n=1) | 85.65 (n=1) | 72.28 (n=1) | 51.90 (n=1) | 85.94 (n=1) | 79.51 (n=1) | 73.21 (n=1) | 57.63 (n=1) | 43.05 (n=1) | 86.73 (n=1) | 84.38 (n=1) | 74.91 (n=1) | 64.77 (n=1) | 76.29 (n=1) | 77.71 (n=1) | 86.34 (n=1) | 86.17 (n=1) |
| n-HDP | 81.93 ± 1.27 (n=10) | 72.99 ± 1.36 (n=10) | 59.74 ± 1.10 (n=10) | 48.24 ± 1.25 (n=10) | 84.09 ± 0.41 (n=10) | 85.79 ± 0.40 (n=10) | 69.77 ± 2.15 (n=10) | 46.70 ± 1.80 (n=10) | 83.54 ± 1.35 (n=10) | 79.52 ± 1.41 (n=10) | 70.98 ± 1.14 (n=10) | 57.27 ± 1.25 (n=10) | 42.45 ± 0.92 (n=10) | 87.76 ± 0.51 (n=10) | 85.53 ± 0.74 (n=10) | 75.27 ± 1.18 (n=10) | 62.47 ± 1.57 (n=10) | 70.78 ± 2.30 (n=10) | 76.75 ± 1.77 (n=10) | 84.14 ± 1.14 (n=10) | 85.06 ± 1.18 (n=10) |
| n-HDP from DP | 81.93 ± 1.27 (n=10) | 72.99 ± 1.36 (n=10) | 59.74 ± 1.10 (n=10) | 48.24 ± 1.25 (n=10) | 84.09 ± 0.41 (n=10) | 85.79 ± 0.40 (n=10) | 69.77 ± 2.15 (n=10) | 46.70 ± 1.80 (n=10) | 83.54 ± 1.35 (n=10) | 79.52 ± 1.41 (n=10) | 70.98 ± 1.14 (n=10) | 57.27 ± 1.25 (n=10) | 42.45 ± 0.92 (n=10) | 87.76 ± 0.51 (n=10) | 85.53 ± 0.74 (n=10) | 75.27 ± 1.18 (n=10) | 62.47 ± 1.57 (n=10) | 70.78 ± 2.30 (n=10) | 76.75 ± 1.77 (n=10) | 84.14 ± 1.14 (n=10) | 85.06 ± 1.18 (n=10) |
| random | 81.93 ± 1.27 (n=10) | 72.99 ± 1.36 (n=10) | 59.74 ± 1.10 (n=10) | 48.24 ± 1.25 (n=10) | 84.09 ± 0.41 (n=10) | 85.79 ± 0.40 (n=10) | 69.77 ± 2.15 (n=10) | 46.70 ± 1.80 (n=10) | 83.54 ± 1.35 (n=10) | 79.52 ± 1.41 (n=10) | 70.98 ± 1.14 (n=10) | 57.27 ± 1.25 (n=10) | 42.45 ± 0.92 (n=10) | 87.76 ± 0.51 (n=10) | 85.53 ± 0.74 (n=10) | 75.27 ± 1.18 (n=10) | 62.47 ± 1.57 (n=10) | 70.78 ± 2.30 (n=10) | 76.75 ± 1.77 (n=10) | 84.14 ± 1.14 (n=10) | 85.06 ± 1.18 (n=10) |

## planted.gate_auc (chance that an edge inside a class has a larger gate than an edge between classes)

**planted.gate_auc**

| tag | tag | tag+a0=1 | tag+a0=3 | tag+a0=10 | tag+community_size=10 | tag+community_size=30 | tag+community_size=300 | tag+community_size=1000 | tag+noise=0 | tag+noise=0.2 | tag+noise=0.4 | tag+noise=0.6 | tag+noise=0.8 | tag+topics_per_class=1 | tag+topics_per_class=2 | tag+topics_per_class=8 | tag+topics_per_class=16 | tag+words=10 | tag+words=25 | tag+words=100 | tag+words=200 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HDP | 0.84 ± 0.01 (n=10) | 0.82 ± 0.00 (n=10) | 0.79 ± 0.01 (n=10) | 0.76 ± 0.01 (n=10) | 0.86 ± 0.00 (n=10) | 0.85 ± 0.00 (n=10) | 0.80 ± 0.01 (n=10) | 0.75 ± 0.01 (n=10) | 0.84 ± 0.01 (n=10) | 0.83 ± 0.01 (n=10) | 0.79 ± 0.00 (n=10) | 0.75 ± 0.00 (n=10) | 0.73 ± 0.00 (n=10) | 0.88 ± 0.00 (n=10) | 0.87 ± 0.00 (n=10) | 0.80 ± 0.01 (n=10) | 0.76 ± 0.01 (n=10) | 0.53 ± 0.01 (n=10) | 0.68 ± 0.01 (n=10) | 0.91 ± 0.00 (n=10) | 0.94 ± 0.00 (n=10) |
| Louvain | 0.60 ± 0.00 (n=10) | 0.57 ± 0.00 (n=10) | 0.55 ± 0.00 (n=10) | 0.54 ± 0.00 (n=10) | 0.64 ± 0.00 (n=10) | 0.62 ± 0.00 (n=10) | 0.57 ± 0.00 (n=10) | 0.56 ± 0.01 (n=10) | 0.50 ± 0.00 (n=10) | 0.65 ± 0.01 (n=10) | 0.66 ± 0.00 (n=10) | 0.55 ± 0.00 (n=10) | 0.51 ± 0.00 (n=10) | 0.61 ± 0.00 (n=10) | 0.61 ± 0.00 (n=10) | 0.58 ± 0.00 (n=10) | 0.56 ± 0.00 (n=10) | 0.60 ± 0.00 (n=10) | 0.60 ± 0.00 (n=10) | 0.60 ± 0.00 (n=10) | 0.60 ± 0.00 (n=10) |
| cosine | 0.74 (n=1) | 0.74 (n=1) | 0.72 (n=1) | 0.72 (n=1) | 0.73 (n=1) | 0.74 (n=1) | 0.73 (n=1) | 0.71 (n=1) | 0.73 (n=1) | 0.74 (n=1) | 0.72 (n=1) | 0.72 (n=1) | 0.71 (n=1) | 0.72 (n=1) | 0.76 (n=1) | 0.69 (n=1) | 0.68 (n=1) | 0.51 (n=1) | 0.61 (n=1) | 0.87 (n=1) | 0.93 (n=1) |
| n-HDP | 0.85 ± 0.01 (n=10) | 0.83 ± 0.01 (n=10) | 0.79 ± 0.01 (n=10) | 0.76 ± 0.01 (n=10) | 0.89 ± 0.00 (n=10) | 0.88 ± 0.00 (n=10) | 0.79 ± 0.01 (n=10) | 0.72 ± 0.01 (n=10) | 0.84 ± 0.01 (n=10) | 0.84 ± 0.01 (n=10) | 0.77 ± 0.01 (n=10) | 0.67 ± 0.01 (n=10) | 0.62 ± 0.01 (n=10) | 0.87 ± 0.00 (n=10) | 0.87 ± 0.00 (n=10) | 0.80 ± 0.01 (n=10) | 0.76 ± 0.01 (n=10) | 0.54 ± 0.01 (n=10) | 0.68 ± 0.01 (n=10) | 0.89 ± 0.01 (n=10) | 0.92 ± 0.01 (n=10) |
| n-HDP from DP | 0.84 ± 0.01 (n=10) | 0.83 ± 0.00 (n=10) | 0.80 ± 0.01 (n=10) | 0.77 ± 0.01 (n=10) | 0.88 ± 0.00 (n=10) | 0.87 ± 0.00 (n=10) | 0.79 ± 0.01 (n=10) | 0.74 ± 0.01 (n=10) | 0.85 ± 0.01 (n=10) | 0.84 ± 0.01 (n=10) | 0.80 ± 0.01 (n=10) | 0.76 ± 0.01 (n=10) | 0.74 ± 0.01 (n=10) | 0.89 ± 0.00 (n=10) | 0.87 ± 0.00 (n=10) | 0.80 ± 0.01 (n=10) | 0.77 ± 0.01 (n=10) | 0.52 ± 0.01 (n=10) | 0.63 ± 0.02 (n=10) | 0.91 ± 0.01 (n=10) | 0.93 ± 0.01 (n=10) |
| random | 0.50 ± 0.00 (n=10) | 0.50 ± 0.00 (n=10) | 0.50 ± 0.00 (n=10) | 0.50 ± 0.00 (n=10) | 0.50 ± 0.00 (n=10) | 0.50 ± 0.00 (n=10) | 0.50 ± 0.00 (n=10) | 0.50 ± 0.00 (n=10) | 0.50 ± 0.00 (n=10) | 0.50 ± 0.00 (n=10) | 0.50 ± 0.00 (n=10) | 0.50 ± 0.00 (n=10) | 0.50 ± 0.00 (n=10) | 0.50 ± 0.00 (n=10) | 0.50 ± 0.00 (n=10) | 0.50 ± 0.00 (n=10) | 0.50 ± 0.00 (n=10) | 0.50 ± 0.00 (n=10) | 0.50 ± 0.00 (n=10) | 0.50 ± 0.00 (n=10) | 0.50 ± 0.00 (n=10) |

## planted.homophily_gated (share of the gated edge weight that stays inside a class)

**planted.homophily_gated**

| tag | tag | tag+a0=1 | tag+a0=3 | tag+a0=10 | tag+community_size=10 | tag+community_size=30 | tag+community_size=300 | tag+community_size=1000 | tag+noise=0 | tag+noise=0.2 | tag+noise=0.4 | tag+noise=0.6 | tag+noise=0.8 | tag+topics_per_class=1 | tag+topics_per_class=2 | tag+topics_per_class=8 | tag+topics_per_class=16 | tag+words=10 | tag+words=25 | tag+words=100 | tag+words=200 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HDP | 0.94 ± 0.01 (n=10) | 0.90 ± 0.01 (n=10) | 0.80 ± 0.01 (n=10) | 0.68 ± 0.01 (n=10) | 0.96 ± 0.00 (n=10) | 0.96 ± 0.00 (n=10) | 0.85 ± 0.01 (n=10) | 0.62 ± 0.02 (n=10) | 0.95 ± 0.01 (n=10) | 0.93 ± 0.01 (n=10) | 0.88 ± 0.01 (n=10) | 0.79 ± 0.01 (n=10) | 0.65 ± 0.01 (n=10) | 0.96 ± 0.00 (n=10) | 0.96 ± 0.00 (n=10) | 0.87 ± 0.01 (n=10) | 0.76 ± 0.01 (n=10) | 0.66 ± 0.02 (n=10) | 0.83 ± 0.02 (n=10) | 0.97 ± 0.00 (n=10) | 0.99 ± 0.00 (n=10) |
| Louvain | 0.65 ± 0.02 (n=10) | 0.53 ± 0.01 (n=10) | 0.38 ± 0.01 (n=10) | 0.27 ± 0.01 (n=10) | 0.67 ± 0.00 (n=10) | 0.70 ± 0.01 (n=10) | 0.49 ± 0.03 (n=10) | 0.26 ± 0.02 (n=10) | 0.66 ± 0.02 (n=10) | 0.64 ± 0.02 (n=10) | 0.57 ± 0.02 (n=10) | 0.37 ± 0.01 (n=10) | 0.22 ± 0.01 (n=10) | 0.71 ± 0.01 (n=10) | 0.69 ± 0.01 (n=10) | 0.57 ± 0.02 (n=10) | 0.43 ± 0.01 (n=10) | 0.65 ± 0.02 (n=10) | 0.65 ± 0.02 (n=10) | 0.65 ± 0.02 (n=10) | 0.65 ± 0.02 (n=10) |
| cosine | 0.84 (n=1) | 0.76 (n=1) | 0.64 (n=1) | 0.50 (n=1) | 0.82 (n=1) | 0.86 (n=1) | 0.74 (n=1) | 0.53 (n=1) | 0.87 (n=1) | 0.81 (n=1) | 0.71 (n=1) | 0.61 (n=1) | 0.45 (n=1) | 0.84 (n=1) | 0.84 (n=1) | 0.74 (n=1) | 0.64 (n=1) | 0.65 (n=1) | 0.75 (n=1) | 0.91 (n=1) | 0.93 (n=1) |
| n-HDP | 0.90 ± 0.01 (n=10) | 0.85 ± 0.01 (n=10) | 0.71 ± 0.01 (n=10) | 0.56 ± 0.01 (n=10) | 0.92 ± 0.00 (n=10) | 0.93 ± 0.00 (n=10) | 0.78 ± 0.02 (n=10) | 0.48 ± 0.03 (n=10) | 0.92 ± 0.01 (n=10) | 0.88 ± 0.01 (n=10) | 0.78 ± 0.01 (n=10) | 0.58 ± 0.02 (n=10) | 0.38 ± 0.02 (n=10) | 0.93 ± 0.00 (n=10) | 0.93 ± 0.00 (n=10) | 0.82 ± 0.01 (n=10) | 0.68 ± 0.02 (n=10) | 0.65 ± 0.02 (n=10) | 0.78 ± 0.02 (n=10) | 0.95 ± 0.01 (n=10) | 0.97 ± 0.01 (n=10) |
| n-HDP from DP | 0.91 ± 0.01 (n=10) | 0.84 ± 0.01 (n=10) | 0.72 ± 0.01 (n=10) | 0.56 ± 0.01 (n=10) | 0.92 ± 0.00 (n=10) | 0.93 ± 0.01 (n=10) | 0.77 ± 0.03 (n=10) | 0.49 ± 0.03 (n=10) | 0.92 ± 0.01 (n=10) | 0.88 ± 0.01 (n=10) | 0.78 ± 0.02 (n=10) | 0.64 ± 0.02 (n=10) | 0.48 ± 0.02 (n=10) | 0.95 ± 0.00 (n=10) | 0.94 ± 0.00 (n=10) | 0.83 ± 0.01 (n=10) | 0.71 ± 0.02 (n=10) | 0.62 ± 0.02 (n=10) | 0.73 ± 0.03 (n=10) | 0.96 ± 0.01 (n=10) | 0.98 ± 0.00 (n=10) |
| random | 0.60 ± 0.02 (n=10) | 0.49 ± 0.01 (n=10) | 0.35 ± 0.01 (n=10) | 0.25 ± 0.01 (n=10) | 0.57 ± 0.02 (n=10) | 0.64 ± 0.02 (n=10) | 0.45 ± 0.02 (n=10) | 0.24 ± 0.01 (n=10) | 0.66 ± 0.02 (n=10) | 0.55 ± 0.02 (n=10) | 0.44 ± 0.01 (n=10) | 0.32 ± 0.01 (n=10) | 0.22 ± 0.01 (n=10) | 0.66 ± 0.01 (n=10) | 0.63 ± 0.01 (n=10) | 0.52 ± 0.01 (n=10) | 0.40 ± 0.01 (n=10) | 0.60 ± 0.02 (n=10) | 0.60 ± 0.02 (n=10) | 0.60 ± 0.02 (n=10) | 0.60 ± 0.02 (n=10) |

## planted.gate_same_class (mean gate of the edges inside a class)

**planted.gate_same_class**

| tag | tag | tag+a0=1 | tag+a0=3 | tag+a0=10 | tag+community_size=10 | tag+community_size=30 | tag+community_size=300 | tag+community_size=1000 | tag+noise=0 | tag+noise=0.2 | tag+noise=0.4 | tag+noise=0.6 | tag+noise=0.8 | tag+topics_per_class=1 | tag+topics_per_class=2 | tag+topics_per_class=8 | tag+topics_per_class=16 | tag+words=10 | tag+words=25 | tag+words=100 | tag+words=200 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HDP | 0.35 ± 0.01 (n=10) | 0.34 ± 0.01 (n=10) | 0.32 ± 0.01 (n=10) | 0.29 ± 0.01 (n=10) | 0.43 ± 0.01 (n=10) | 0.40 ± 0.01 (n=10) | 0.31 ± 0.01 (n=10) | 0.26 ± 0.01 (n=10) | 0.37 ± 0.01 (n=10) | 0.33 ± 0.01 (n=10) | 0.28 ± 0.00 (n=10) | 0.24 ± 0.00 (n=10) | 0.21 ± 0.00 (n=10) | 0.30 ± 0.01 (n=10) | 0.35 ± 0.01 (n=10) | 0.29 ± 0.01 (n=10) | 0.26 ± 0.01 (n=10) | 0.07 ± 0.00 (n=10) | 0.16 ± 0.01 (n=10) | 0.44 ± 0.01 (n=10) | 0.50 ± 0.01 (n=10) |
| Louvain | 0.97 ± 0.00 (n=10) | 0.97 ± 0.00 (n=10) | 0.96 ± 0.00 (n=10) | 0.95 ± 0.00 (n=10) | 0.97 ± 0.00 (n=10) | 0.97 ± 0.00 (n=10) | 0.97 ± 0.00 (n=10) | 0.87 ± 0.02 (n=10) | 1.00 ± 0.00 (n=10) | 0.93 ± 0.00 (n=10) | 0.76 ± 0.01 (n=10) | 0.53 ± 0.01 (n=10) | 0.45 ± 0.02 (n=10) | 0.97 ± 0.00 (n=10) | 0.97 ± 0.00 (n=10) | 0.97 ± 0.00 (n=10) | 0.96 ± 0.00 (n=10) | 0.97 ± 0.00 (n=10) | 0.97 ± 0.00 (n=10) | 0.97 ± 0.00 (n=10) | 0.97 ± 0.00 (n=10) |
| cosine | 0.20 (n=1) | 0.19 (n=1) | 0.18 (n=1) | 0.18 (n=1) | 0.19 (n=1) | 0.19 (n=1) | 0.19 (n=1) | 0.17 (n=1) | 0.19 (n=1) | 0.20 (n=1) | 0.19 (n=1) | 0.19 (n=1) | 0.17 (n=1) | 0.17 (n=1) | 0.21 (n=1) | 0.16 (n=1) | 0.15 (n=1) | 0.08 (n=1) | 0.12 (n=1) | 0.34 (n=1) | 0.45 (n=1) |
| n-HDP | 0.46 ± 0.01 (n=10) | 0.44 ± 0.01 (n=10) | 0.41 ± 0.01 (n=10) | 0.38 ± 0.01 (n=10) | 0.58 ± 0.01 (n=10) | 0.52 ± 0.01 (n=10) | 0.41 ± 0.01 (n=10) | 0.36 ± 0.01 (n=10) | 0.46 ± 0.01 (n=10) | 0.45 ± 0.01 (n=10) | 0.39 ± 0.01 (n=10) | 0.31 ± 0.01 (n=10) | 0.27 ± 0.01 (n=10) | 0.40 ± 0.01 (n=10) | 0.45 ± 0.01 (n=10) | 0.40 ± 0.02 (n=10) | 0.37 ± 0.01 (n=10) | 0.15 ± 0.01 (n=10) | 0.28 ± 0.01 (n=10) | 0.51 ± 0.01 (n=10) | 0.54 ± 0.01 (n=10) |
| n-HDP from DP | 0.45 ± 0.02 (n=10) | 0.44 ± 0.01 (n=10) | 0.41 ± 0.01 (n=10) | 0.39 ± 0.02 (n=10) | 0.52 ± 0.01 (n=10) | 0.48 ± 0.02 (n=10) | 0.43 ± 0.01 (n=10) | 0.38 ± 0.01 (n=10) | 0.46 ± 0.02 (n=10) | 0.45 ± 0.02 (n=10) | 0.41 ± 0.02 (n=10) | 0.39 ± 0.01 (n=10) | 0.38 ± 0.01 (n=10) | 0.42 ± 0.01 (n=10) | 0.45 ± 0.01 (n=10) | 0.39 ± 0.02 (n=10) | 0.37 ± 0.02 (n=10) | 0.15 ± 0.01 (n=10) | 0.25 ± 0.01 (n=10) | 0.57 ± 0.01 (n=10) | 0.63 ± 0.01 (n=10) |
| random | 0.05 ± 0.00 (n=10) | 0.05 ± 0.00 (n=10) | 0.05 ± 0.00 (n=10) | 0.05 ± 0.00 (n=10) | 0.01 ± 0.00 (n=10) | 0.01 ± 0.00 (n=10) | 0.11 ± 0.01 (n=10) | 0.11 ± 0.02 (n=10) | 0.05 ± 0.00 (n=10) | 0.05 ± 0.00 (n=10) | 0.05 ± 0.00 (n=10) | 0.05 ± 0.00 (n=10) | 0.05 ± 0.01 (n=10) | 0.05 ± 0.00 (n=10) | 0.05 ± 0.00 (n=10) | 0.05 ± 0.00 (n=10) | 0.05 ± 0.00 (n=10) | 0.05 ± 0.00 (n=10) | 0.05 ± 0.00 (n=10) | 0.05 ± 0.00 (n=10) | 0.05 ± 0.00 (n=10) |

## planted.gate_cross_class (mean gate of the edges between classes)

**planted.gate_cross_class**

| tag | tag | tag+a0=1 | tag+a0=3 | tag+a0=10 | tag+community_size=10 | tag+community_size=30 | tag+community_size=300 | tag+community_size=1000 | tag+noise=0 | tag+noise=0.2 | tag+noise=0.4 | tag+noise=0.6 | tag+noise=0.8 | tag+topics_per_class=1 | tag+topics_per_class=2 | tag+topics_per_class=8 | tag+topics_per_class=16 | tag+words=10 | tag+words=25 | tag+words=100 | tag+words=200 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HDP | 0.03 ± 0.00 (n=10) | 0.04 ± 0.00 (n=10) | 0.04 ± 0.00 (n=10) | 0.05 ± 0.00 (n=10) | 0.03 ± 0.00 (n=10) | 0.03 ± 0.00 (n=10) | 0.05 ± 0.00 (n=10) | 0.05 ± 0.00 (n=10) | 0.04 ± 0.00 (n=10) | 0.03 ± 0.00 (n=10) | 0.03 ± 0.00 (n=10) | 0.03 ± 0.00 (n=10) | 0.03 ± 0.00 (n=10) | 0.02 ± 0.00 (n=10) | 0.02 ± 0.00 (n=10) | 0.05 ± 0.00 (n=10) | 0.05 ± 0.00 (n=10) | 0.05 ± 0.00 (n=10) | 0.05 ± 0.00 (n=10) | 0.02 ± 0.00 (n=10) | 0.01 ± 0.00 (n=10) |
| Louvain | 0.78 ± 0.01 (n=10) | 0.83 ± 0.00 (n=10) | 0.86 ± 0.00 (n=10) | 0.88 ± 0.00 (n=10) | 0.68 ± 0.00 (n=10) | 0.72 ± 0.00 (n=10) | 0.82 ± 0.01 (n=10) | 0.75 ± 0.02 (n=10) | 1.00 ± 0.00 (n=10) | 0.63 ± 0.01 (n=10) | 0.44 ± 0.01 (n=10) | 0.43 ± 0.01 (n=10) | 0.44 ± 0.01 (n=10) | 0.75 ± 0.01 (n=10) | 0.76 ± 0.01 (n=10) | 0.82 ± 0.00 (n=10) | 0.85 ± 0.00 (n=10) | 0.78 ± 0.01 (n=10) | 0.78 ± 0.01 (n=10) | 0.78 ± 0.01 (n=10) | 0.78 ± 0.01 (n=10) |
| cosine | 0.06 (n=1) | 0.06 (n=1) | 0.06 (n=1) | 0.06 (n=1) | 0.06 (n=1) | 0.06 (n=1) | 0.06 (n=1) | 0.06 (n=1) | 0.06 (n=1) | 0.06 (n=1) | 0.06 (n=1) | 0.06 (n=1) | 0.06 (n=1) | 0.06 (n=1) | 0.06 (n=1) | 0.06 (n=1) | 0.06 (n=1) | 0.07 (n=1) | 0.07 (n=1) | 0.06 (n=1) | 0.05 (n=1) |
| n-HDP | 0.07 ± 0.00 (n=10) | 0.08 ± 0.00 (n=10) | 0.09 ± 0.00 (n=10) | 0.10 ± 0.00 (n=10) | 0.07 ± 0.00 (n=10) | 0.06 ± 0.00 (n=10) | 0.10 ± 0.00 (n=10) | 0.12 ± 0.01 (n=10) | 0.08 ± 0.00 (n=10) | 0.07 ± 0.00 (n=10) | 0.08 ± 0.00 (n=10) | 0.11 ± 0.01 (n=10) | 0.12 ± 0.01 (n=10) | 0.06 ± 0.00 (n=10) | 0.05 ± 0.00 (n=10) | 0.10 ± 0.00 (n=10) | 0.11 ± 0.00 (n=10) | 0.12 ± 0.01 (n=10) | 0.12 ± 0.01 (n=10) | 0.04 ± 0.00 (n=10) | 0.03 ± 0.00 (n=10) |
| n-HDP from DP | 0.07 ± 0.00 (n=10) | 0.08 ± 0.00 (n=10) | 0.09 ± 0.00 (n=10) | 0.10 ± 0.01 (n=10) | 0.06 ± 0.00 (n=10) | 0.06 ± 0.00 (n=10) | 0.11 ± 0.01 (n=10) | 0.12 ± 0.01 (n=10) | 0.07 ± 0.00 (n=10) | 0.07 ± 0.00 (n=10) | 0.09 ± 0.01 (n=10) | 0.11 ± 0.01 (n=10) | 0.12 ± 0.01 (n=10) | 0.04 ± 0.00 (n=10) | 0.05 ± 0.00 (n=10) | 0.08 ± 0.00 (n=10) | 0.10 ± 0.01 (n=10) | 0.13 ± 0.01 (n=10) | 0.13 ± 0.01 (n=10) | 0.04 ± 0.00 (n=10) | 0.02 ± 0.00 (n=10) |
| random | 0.05 ± 0.00 (n=10) | 0.05 ± 0.00 (n=10) | 0.05 ± 0.00 (n=10) | 0.05 ± 0.00 (n=10) | 0.01 ± 0.00 (n=10) | 0.01 ± 0.00 (n=10) | 0.11 ± 0.01 (n=10) | 0.11 ± 0.02 (n=10) | 0.05 ± 0.00 (n=10) | 0.05 ± 0.00 (n=10) | 0.05 ± 0.00 (n=10) | 0.05 ± 0.00 (n=10) | 0.05 ± 0.01 (n=10) | 0.05 ± 0.00 (n=10) | 0.05 ± 0.00 (n=10) | 0.05 ± 0.00 (n=10) | 0.05 ± 0.00 (n=10) | 0.05 ± 0.00 (n=10) | 0.05 ± 0.00 (n=10) | 0.05 ± 0.00 (n=10) | 0.05 ± 0.00 (n=10) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| d78994679b59 | tag | probe | cosine | 2 | 0 |
| 015a01444ae0 | tag | probe | cosine | 2 | 1 |
| 7527486534d5 | tag | probe | cosine | 2 | 2 |
| 0b6d821af9a9 | tag | probe | cosine | 2 | 3 |
| 40104bdfc8c2 | tag | probe | cosine | 2 | 4 |
| 969a372747a1 | tag | probe | cosine | 2 | 5 |
| 4427e3e20dda | tag | probe | cosine | 2 | 6 |
| c2cccc3b5b0c | tag | probe | cosine | 2 | 8 |
| 7469b4210d4b | tag | probe | cosine | 2 | 9 |
| 1c0663ffb809 | tag+noise=0 | probe | cosine | 2 | 0 |
| 40fa12f0d443 | tag+noise=0 | probe | cosine | 2 | 1 |
| 5208faf01f06 | tag+noise=0 | probe | cosine | 2 | 2 |
| a597d80270a8 | tag+noise=0 | probe | cosine | 2 | 3 |
| 1c343e049763 | tag+noise=0 | probe | cosine | 2 | 5 |
| fa0ba8aa58e0 | tag+noise=0 | probe | cosine | 2 | 6 |
| 9c38a3d5ebbb | tag+noise=0 | probe | cosine | 2 | 7 |
| b0c5d69ac793 | tag+noise=0 | probe | cosine | 2 | 8 |
| d789f2b10c73 | tag+noise=0 | probe | cosine | 2 | 9 |
| 2ccf69ef0e91 | tag+noise=0.2 | probe | cosine | 2 | 0 |
| 7fd621426f2f | tag+noise=0.2 | probe | cosine | 2 | 1 |
| 116e38c42bac | tag+noise=0.2 | probe | cosine | 2 | 2 |
| 7f346164a306 | tag+noise=0.2 | probe | cosine | 2 | 3 |
| da58480b8c40 | tag+noise=0.2 | probe | cosine | 2 | 4 |
| fa20b0072f3d | tag+noise=0.2 | probe | cosine | 2 | 5 |
| 306bd40d9073 | tag+noise=0.2 | probe | cosine | 2 | 6 |
| b13a1be4d4fa | tag+noise=0.2 | probe | cosine | 2 | 8 |
| cc66f0743c78 | tag+noise=0.2 | probe | cosine | 2 | 9 |
| ce5681dd7d93 | tag+noise=0.4 | probe | cosine | 2 | 0 |
| eb4d17675d57 | tag+noise=0.4 | probe | cosine | 2 | 1 |
| 2563478b5f44 | tag+noise=0.4 | probe | cosine | 2 | 2 |
| 36082cc4ccff | tag+noise=0.4 | probe | cosine | 2 | 3 |
| af0acdf7172e | tag+noise=0.4 | probe | cosine | 2 | 5 |
| b7aedc425400 | tag+noise=0.4 | probe | cosine | 2 | 6 |
| 76c64f951333 | tag+noise=0.4 | probe | cosine | 2 | 7 |
| d41434c63a42 | tag+noise=0.4 | probe | cosine | 2 | 8 |
| 736a63119378 | tag+noise=0.4 | probe | cosine | 2 | 9 |
| 31d71e43cc14 | tag+noise=0.6 | probe | cosine | 2 | 0 |
| 5ae2eb67682d | tag+noise=0.6 | probe | cosine | 2 | 1 |
| c8721132af4c | tag+noise=0.6 | probe | cosine | 2 | 2 |
| a91b78e2f12a | tag+noise=0.6 | probe | cosine | 2 | 3 |
| 690bef69d357 | tag+noise=0.6 | probe | cosine | 2 | 4 |
| b042fe403179 | tag+noise=0.6 | probe | cosine | 2 | 5 |
| 04b29b23adc4 | tag+noise=0.6 | probe | cosine | 2 | 6 |
| 375c8fe07287 | tag+noise=0.6 | probe | cosine | 2 | 8 |
| 346a6d3a56c7 | tag+noise=0.6 | probe | cosine | 2 | 9 |
| 346efd76bd8f | tag+noise=0.8 | probe | cosine | 2 | 0 |
| b544f1e44702 | tag+noise=0.8 | probe | cosine | 2 | 1 |
| 6cb92f4c86b2 | tag+noise=0.8 | probe | cosine | 2 | 2 |
| 397badd17ece | tag+noise=0.8 | probe | cosine | 2 | 3 |
| 96ac4d1c38e3 | tag+noise=0.8 | probe | cosine | 2 | 5 |
| c85eaacbe126 | tag+noise=0.8 | probe | cosine | 2 | 6 |
| cc23d2e972de | tag+noise=0.8 | probe | cosine | 2 | 7 |
| a8123d640be4 | tag+noise=0.8 | probe | cosine | 2 | 8 |
| 2f85a8b6be2b | tag+noise=0.8 | probe | cosine | 2 | 9 |
| 9dd75689d848 | tag+a0=1 | probe | cosine | 2 | 0 |
| 8d1c9106bf26 | tag+a0=1 | probe | cosine | 2 | 1 |
| 062f338f7521 | tag+a0=1 | probe | cosine | 2 | 2 |
| a13ec4f9ccaa | tag+a0=1 | probe | cosine | 2 | 3 |
| 1524b23bc6f7 | tag+a0=1 | probe | cosine | 2 | 4 |
| f1224f4491d1 | tag+a0=1 | probe | cosine | 2 | 5 |
| 5fe3949153a4 | tag+a0=1 | probe | cosine | 2 | 6 |
| 29ebc007532d | tag+a0=1 | probe | cosine | 2 | 8 |
| e3adc77c5398 | tag+a0=1 | probe | cosine | 2 | 9 |
| cd614181ea05 | tag+a0=3 | probe | cosine | 2 | 0 |
| d91cfdcc2166 | tag+a0=3 | probe | cosine | 2 | 1 |
| b92bc75926a6 | tag+a0=3 | probe | cosine | 2 | 2 |
| 868a72faf6d9 | tag+a0=3 | probe | cosine | 2 | 3 |
| 3f903173171a | tag+a0=3 | probe | cosine | 2 | 5 |
| 75b1095f7d5d | tag+a0=3 | probe | cosine | 2 | 6 |
| b09b3c1689ae | tag+a0=3 | probe | cosine | 2 | 7 |
| 40edcc95ef74 | tag+a0=3 | probe | cosine | 2 | 8 |
| ca2acede903c | tag+a0=3 | probe | cosine | 2 | 9 |
| d05cec15250a | tag+a0=10 | probe | cosine | 2 | 0 |
| acd162abfd5a | tag+a0=10 | probe | cosine | 2 | 1 |
| e4994cc54303 | tag+a0=10 | probe | cosine | 2 | 2 |
| f72f272e585e | tag+a0=10 | probe | cosine | 2 | 3 |
| 747fd0c99d99 | tag+a0=10 | probe | cosine | 2 | 4 |
| 31b39cb955f1 | tag+a0=10 | probe | cosine | 2 | 5 |
| bbec06ee63f0 | tag+a0=10 | probe | cosine | 2 | 6 |
| ce60aca1c9a0 | tag+a0=10 | probe | cosine | 2 | 8 |
| 06327c0d50a1 | tag+a0=10 | probe | cosine | 2 | 9 |
| 35535a03d06c | tag+words=10 | probe | cosine | 2 | 0 |
| 181b273e8594 | tag+words=10 | probe | cosine | 2 | 1 |
| c1956cf17f8c | tag+words=10 | probe | cosine | 2 | 2 |
| 9cd74ac79306 | tag+words=10 | probe | cosine | 2 | 3 |
| 15bc0392cf0c | tag+words=10 | probe | cosine | 2 | 5 |
| 0b0a7f8ac32d | tag+words=10 | probe | cosine | 2 | 6 |
| 0d40a4a9b8db | tag+words=10 | probe | cosine | 2 | 7 |
| 3efda46cc23d | tag+words=10 | probe | cosine | 2 | 8 |
| 15f94994b96d | tag+words=10 | probe | cosine | 2 | 9 |
| 66e0bce3ebfe | tag+words=25 | probe | cosine | 2 | 0 |
| 9c5fe9f6679d | tag+words=25 | probe | cosine | 2 | 1 |
| 1e7ccabf9c1d | tag+words=25 | probe | cosine | 2 | 2 |
| 9f896d4b5ab4 | tag+words=25 | probe | cosine | 2 | 3 |
| 22c27dc668fc | tag+words=25 | probe | cosine | 2 | 4 |
| 303c174bfb0a | tag+words=25 | probe | cosine | 2 | 5 |
| 5bd5935f78ff | tag+words=25 | probe | cosine | 2 | 6 |
| 30288e9ef690 | tag+words=25 | probe | cosine | 2 | 8 |
| 5b747af96215 | tag+words=25 | probe | cosine | 2 | 9 |
| 1d79ca664a2a | tag+words=100 | probe | cosine | 2 | 0 |
| f377f93ab18b | tag+words=100 | probe | cosine | 2 | 1 |
| b7783a1df5a1 | tag+words=100 | probe | cosine | 2 | 2 |
| 8cc2cfb9f63d | tag+words=100 | probe | cosine | 2 | 3 |
| 86aa6ef4855b | tag+words=100 | probe | cosine | 2 | 5 |
| fc103468d390 | tag+words=100 | probe | cosine | 2 | 6 |
| 045505118d7f | tag+words=100 | probe | cosine | 2 | 7 |
| f80270889a95 | tag+words=100 | probe | cosine | 2 | 8 |
| 7ed9e65cb265 | tag+words=100 | probe | cosine | 2 | 9 |
| 873eea2b8c5d | tag+words=200 | probe | cosine | 2 | 0 |
| cf71df146b2e | tag+words=200 | probe | cosine | 2 | 1 |
| 34f312239402 | tag+words=200 | probe | cosine | 2 | 2 |
| 035c77c0a436 | tag+words=200 | probe | cosine | 2 | 3 |
| 13ca1304c3db | tag+words=200 | probe | cosine | 2 | 4 |
| a81575986b2a | tag+words=200 | probe | cosine | 2 | 5 |
| 69d864ef54a2 | tag+words=200 | probe | cosine | 2 | 6 |
| 9524fada433a | tag+words=200 | probe | cosine | 2 | 8 |
| da158faf0751 | tag+words=200 | probe | cosine | 2 | 9 |
| 9bc58baf88e9 | tag+community_size=10 | probe | cosine | 2 | 0 |
| ccc383921206 | tag+community_size=10 | probe | cosine | 2 | 1 |
| 7c77220f9f3a | tag+community_size=10 | probe | cosine | 2 | 2 |
| f2c8d847bf18 | tag+community_size=10 | probe | cosine | 2 | 3 |
| 2f6f313f1ea6 | tag+community_size=10 | probe | cosine | 2 | 5 |
| fc3b4f759fdf | tag+community_size=10 | probe | cosine | 2 | 6 |
| e6ca30c49a4b | tag+community_size=10 | probe | cosine | 2 | 7 |
| 6629e02c33c8 | tag+community_size=10 | probe | cosine | 2 | 8 |
| b86e9f7c921a | tag+community_size=10 | probe | cosine | 2 | 9 |
| 18a25b2867d5 | tag+community_size=30 | probe | cosine | 2 | 0 |
| ecafdc784126 | tag+community_size=30 | probe | cosine | 2 | 1 |
| ad5432822890 | tag+community_size=30 | probe | cosine | 2 | 2 |
| a39304e3484d | tag+community_size=30 | probe | cosine | 2 | 3 |
| ceb9e8dcdf00 | tag+community_size=30 | probe | cosine | 2 | 4 |
| b19ea97b60a0 | tag+community_size=30 | probe | cosine | 2 | 5 |
| 4134612a99a9 | tag+community_size=30 | probe | cosine | 2 | 6 |
| 6636568790e0 | tag+community_size=30 | probe | cosine | 2 | 8 |
| fd6fb6153ffc | tag+community_size=30 | probe | cosine | 2 | 9 |
| 3670d406f410 | tag+community_size=300 | probe | cosine | 2 | 0 |
| 6e5a346c9d59 | tag+community_size=300 | probe | cosine | 2 | 1 |
| 7d9e03cc52a4 | tag+community_size=300 | probe | cosine | 2 | 2 |
| 9125e1e7126e | tag+community_size=300 | probe | cosine | 2 | 3 |
| 4d441b5b70e5 | tag+community_size=300 | probe | cosine | 2 | 5 |
| 40a75c697541 | tag+community_size=300 | probe | cosine | 2 | 6 |
| 0b56914137b7 | tag+community_size=300 | probe | cosine | 2 | 7 |
| 91373323f087 | tag+community_size=300 | probe | cosine | 2 | 8 |
| 47628aa4f4b1 | tag+community_size=300 | probe | cosine | 2 | 9 |
| 077bdac91ad2 | tag+community_size=1000 | probe | cosine | 2 | 0 |
| c6af697b7efd | tag+community_size=1000 | probe | cosine | 2 | 1 |
| 8b1c3c01b293 | tag+community_size=1000 | probe | cosine | 2 | 2 |
| 1e4e75b177c0 | tag+community_size=1000 | probe | cosine | 2 | 3 |
| 1744e1dfb482 | tag+community_size=1000 | probe | cosine | 2 | 4 |
| 4f776d6d789b | tag+community_size=1000 | probe | cosine | 2 | 5 |
| 56bd3045f117 | tag+community_size=1000 | probe | cosine | 2 | 6 |
| ed8ef80e8a55 | tag+community_size=1000 | probe | cosine | 2 | 8 |
| 4ace0900962e | tag+community_size=1000 | probe | cosine | 2 | 9 |
| 36df83ec0f7a | tag+topics_per_class=1 | probe | cosine | 2 | 0 |
| 3abfb1018971 | tag+topics_per_class=1 | probe | cosine | 2 | 1 |
| 26dafec8575c | tag+topics_per_class=1 | probe | cosine | 2 | 2 |
| 70d45977eda9 | tag+topics_per_class=1 | probe | cosine | 2 | 3 |
| 9a5f99e141c5 | tag+topics_per_class=1 | probe | cosine | 2 | 5 |
| 62b5a9860b2f | tag+topics_per_class=1 | probe | cosine | 2 | 6 |
| 54c9e138c777 | tag+topics_per_class=1 | probe | cosine | 2 | 7 |
| dd8c9c82c2aa | tag+topics_per_class=1 | probe | cosine | 2 | 8 |
| 6dcd69a0e9be | tag+topics_per_class=1 | probe | cosine | 2 | 9 |
| b07c128b5f71 | tag+topics_per_class=2 | probe | cosine | 2 | 0 |
| eea780142d63 | tag+topics_per_class=2 | probe | cosine | 2 | 1 |
| 1030bb6391ea | tag+topics_per_class=2 | probe | cosine | 2 | 2 |
| 5158dec224ad | tag+topics_per_class=2 | probe | cosine | 2 | 3 |
| bd5778759ab7 | tag+topics_per_class=2 | probe | cosine | 2 | 4 |
| 206f3e9b1c6d | tag+topics_per_class=2 | probe | cosine | 2 | 5 |
| 97e24b4295b0 | tag+topics_per_class=2 | probe | cosine | 2 | 6 |
| 5fa30c611c21 | tag+topics_per_class=2 | probe | cosine | 2 | 8 |
| 1f0997f5dcff | tag+topics_per_class=2 | probe | cosine | 2 | 9 |
| cf27bd68c4bd | tag+topics_per_class=8 | probe | cosine | 2 | 0 |
| 464355f093db | tag+topics_per_class=8 | probe | cosine | 2 | 1 |
| 108ebd82df6b | tag+topics_per_class=8 | probe | cosine | 2 | 2 |
| 8f9876e2258a | tag+topics_per_class=8 | probe | cosine | 2 | 3 |
| a89949aa6bca | tag+topics_per_class=8 | probe | cosine | 2 | 5 |
| 6eab929827d6 | tag+topics_per_class=8 | probe | cosine | 2 | 6 |
| 9883d2cd20a0 | tag+topics_per_class=8 | probe | cosine | 2 | 7 |
| 6b9924a57157 | tag+topics_per_class=8 | probe | cosine | 2 | 8 |
| a0a39eddeb46 | tag+topics_per_class=8 | probe | cosine | 2 | 9 |
| 767cafcd0feb | tag+topics_per_class=16 | probe | cosine | 2 | 0 |
| 3c8af0642849 | tag+topics_per_class=16 | probe | cosine | 2 | 1 |
| 380ba19c927e | tag+topics_per_class=16 | probe | cosine | 2 | 2 |
| 81386175d3ee | tag+topics_per_class=16 | probe | cosine | 2 | 3 |
| 84aacedaaad4 | tag+topics_per_class=16 | probe | cosine | 2 | 4 |
| 97a1ebfddcd1 | tag+topics_per_class=16 | probe | cosine | 2 | 5 |
| 5e32df0eb3e7 | tag+topics_per_class=16 | probe | cosine | 2 | 6 |
| e3b3c1c8151e | tag+topics_per_class=16 | probe | cosine | 2 | 8 |
| e66400cdb5c9 | tag+topics_per_class=16 | probe | cosine | 2 | 9 |
