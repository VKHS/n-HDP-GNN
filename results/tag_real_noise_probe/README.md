# tag_real_noise_probe

Sweep `configs/tag_real_noise_probe.toml`: 360 runs expected, 330 completed, 0 failed, 30 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: ae9b3a03cb12851fbb4bb3c6c22ca743aa467e55

## test (accuracy in %)

**test**

| tag | citeseer+noise=0.2 | citeseer+noise=0.4 | citeseer+noise=0.6 | cora+noise=0.2 | cora+noise=0.4 | cora+noise=0.6 | photo+noise=0.2 | photo+noise=0.4 | photo+noise=0.6 | pubmed+noise=0.2 | pubmed+noise=0.4 | pubmed+noise=0.6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Louvain | 69.34 ± 0.51 (n=10) | 66.37 ± 0.65 (n=10) | 60.28 ± 1.32 (n=10) | 76.57 ± 0.85 (n=10) | 72.80 ± 0.86 (n=10) | 66.20 ± 0.79 (n=10) | 87.50 ± 1.39 (n=10) | 85.37 ± 1.05 (n=10) | 82.12 ± 1.21 (n=10) | 73.81 ± 0.87 (n=10) | 70.33 ± 0.74 (n=10) | 67.26 ± 0.85 (n=10) |
| cosine | 70.95 ± 0.45 (n=10) | 69.78 ± 0.58 (n=10) | 67.90 ± 0.78 (n=10) | 77.26 ± 0.74 (n=10) | 75.14 ± 0.80 (n=10) | 71.23 ± 1.45 (n=10) | 89.06 ± 0.77 (n=10) | 88.27 ± 0.81 (n=10) | 87.98 ± 0.81 (n=10) | 78.35 ± 0.46 (n=10) | 77.27 ± 0.88 (n=10) | 75.62 ± 1.01 (n=10) |
| n-HDP | 70.06 ± 0.41 (n=8) | 67.61 ± 1.00 (n=7) | 65.04 ± 0.91 (n=8) | 76.86 ± 1.00 (n=7) | 72.90 ± 1.27 (n=8) | 66.33 ± 1.18 (n=7) | 88.19 ± 1.24 (n=8) | 86.69 ± 1.13 (n=7) | 83.53 ± 1.84 (n=8) | 74.60 ± 0.78 (n=7) | 72.64 ± 1.12 (n=8) | 68.57 ± 1.67 (n=7) |

## probe.plain.test (accuracy in %: the same probe without a gate)

**probe.plain.test**

| tag | citeseer+noise=0.2 | citeseer+noise=0.4 | citeseer+noise=0.6 | cora+noise=0.2 | cora+noise=0.4 | cora+noise=0.6 | photo+noise=0.2 | photo+noise=0.4 | photo+noise=0.6 | pubmed+noise=0.2 | pubmed+noise=0.4 | pubmed+noise=0.6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Louvain | 69.83 ± 0.61 (n=10) | 65.54 ± 1.21 (n=10) | 59.67 ± 1.32 (n=10) | 76.12 ± 1.11 (n=10) | 72.03 ± 0.93 (n=10) | 63.98 ± 0.63 (n=10) | 87.21 ± 1.15 (n=10) | 85.64 ± 0.95 (n=10) | 83.67 ± 1.59 (n=10) | 74.96 ± 1.15 (n=10) | 71.26 ± 0.76 (n=10) | 67.20 ± 1.07 (n=10) |
| cosine | 69.83 ± 0.61 (n=10) | 65.54 ± 1.21 (n=10) | 59.67 ± 1.32 (n=10) | 76.12 ± 1.11 (n=10) | 72.03 ± 0.93 (n=10) | 63.98 ± 0.63 (n=10) | 87.21 ± 1.15 (n=10) | 85.64 ± 0.95 (n=10) | 83.67 ± 1.59 (n=10) | 74.96 ± 1.15 (n=10) | 71.26 ± 0.76 (n=10) | 67.20 ± 1.07 (n=10) |
| n-HDP | 69.91 ± 0.74 (n=8) | 65.10 ± 1.54 (n=7) | 59.70 ± 1.52 (n=8) | 76.17 ± 1.31 (n=7) | 71.91 ± 0.77 (n=8) | 64.11 ± 0.80 (n=7) | 86.96 ± 1.17 (n=8) | 86.13 ± 1.00 (n=7) | 83.32 ± 1.89 (n=8) | 75.71 ± 0.43 (n=7) | 71.37 ± 0.97 (n=8) | 67.24 ± 1.64 (n=7) |

## by_class.gate_auc (chance that an edge inside a class has a larger gate than an edge between classes)

**by_class.gate_auc**

| tag | citeseer+noise=0.2 | citeseer+noise=0.4 | citeseer+noise=0.6 | cora+noise=0.2 | cora+noise=0.4 | cora+noise=0.6 | photo+noise=0.2 | photo+noise=0.4 | photo+noise=0.6 | pubmed+noise=0.2 | pubmed+noise=0.4 | pubmed+noise=0.6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Louvain | 0.56 ± 0.00 (n=10) | 0.60 ± 0.00 (n=10) | 0.60 ± 0.00 (n=10) | 0.67 ± 0.01 (n=10) | 0.69 ± 0.01 (n=10) | 0.65 ± 0.00 (n=10) | 0.82 ± 0.01 (n=10) | 0.85 ± 0.01 (n=10) | 0.84 ± 0.01 (n=10) | 0.56 ± 0.00 (n=10) | 0.59 ± 0.00 (n=10) | 0.58 ± 0.00 (n=10) |
| cosine | 0.68 ± 0.00 (n=10) | 0.72 ± 0.00 (n=10) | 0.73 ± 0.00 (n=10) | 0.68 ± 0.00 (n=10) | 0.71 ± 0.00 (n=10) | 0.71 ± 0.00 (n=10) | 0.70 ± 0.00 (n=10) | 0.74 ± 0.00 (n=10) | 0.75 ± 0.00 (n=10) | 0.67 ± 0.00 (n=10) | 0.71 ± 0.00 (n=10) | 0.70 ± 0.00 (n=10) |
| n-HDP | 0.65 ± 0.01 (n=8) | 0.67 ± 0.01 (n=7) | 0.66 ± 0.00 (n=8) | 0.67 ± 0.01 (n=7) | 0.67 ± 0.01 (n=8) | 0.63 ± 0.01 (n=7) | 0.75 ± 0.01 (n=8) | 0.76 ± 0.01 (n=7) | 0.76 ± 0.01 (n=8) | 0.60 ± 0.01 (n=7) | 0.63 ± 0.01 (n=8) | 0.61 ± 0.01 (n=7) |

## by_class.homophily_gated (share of the gated edge weight that stays inside a class)

**by_class.homophily_gated**

| tag | citeseer+noise=0.2 | citeseer+noise=0.4 | citeseer+noise=0.6 | cora+noise=0.2 | cora+noise=0.4 | cora+noise=0.6 | photo+noise=0.2 | photo+noise=0.4 | photo+noise=0.6 | pubmed+noise=0.2 | pubmed+noise=0.4 | pubmed+noise=0.6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Louvain | 0.66 ± 0.00 (n=10) | 0.59 ± 0.00 (n=10) | 0.50 ± 0.01 (n=10) | 0.79 ± 0.00 (n=10) | 0.72 ± 0.00 (n=10) | 0.60 ± 0.01 (n=10) | 0.88 ± 0.00 (n=10) | 0.86 ± 0.01 (n=10) | 0.82 ± 0.01 (n=10) | 0.75 ± 0.00 (n=10) | 0.69 ± 0.00 (n=10) | 0.62 ± 0.00 (n=10) |
| cosine | 0.75 ± 0.00 (n=10) | 0.71 ± 0.00 (n=10) | 0.64 ± 0.00 (n=10) | 0.82 ± 0.00 (n=10) | 0.76 ± 0.00 (n=10) | 0.68 ± 0.00 (n=10) | 0.81 ± 0.00 (n=10) | 0.76 ± 0.00 (n=10) | 0.68 ± 0.00 (n=10) | 0.81 ± 0.00 (n=10) | 0.79 ± 0.00 (n=10) | 0.76 ± 0.00 (n=10) |
| n-HDP | 0.74 ± 0.01 (n=8) | 0.68 ± 0.01 (n=7) | 0.62 ± 0.01 (n=8) | 0.83 ± 0.01 (n=7) | 0.78 ± 0.01 (n=8) | 0.64 ± 0.03 (n=7) | 0.87 ± 0.00 (n=8) | 0.84 ± 0.00 (n=7) | 0.79 ± 0.01 (n=8) | 0.79 ± 0.01 (n=7) | 0.77 ± 0.01 (n=8) | 0.72 ± 0.01 (n=7) |

## by_class.gate_same_class (mean gate of the edges inside a class)

**by_class.gate_same_class**

| tag | citeseer+noise=0.2 | citeseer+noise=0.4 | citeseer+noise=0.6 | cora+noise=0.2 | cora+noise=0.4 | cora+noise=0.6 | photo+noise=0.2 | photo+noise=0.4 | photo+noise=0.6 | pubmed+noise=0.2 | pubmed+noise=0.4 | pubmed+noise=0.6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Louvain | 0.87 ± 0.01 (n=10) | 0.76 ± 0.00 (n=10) | 0.62 ± 0.01 (n=10) | 0.83 ± 0.01 (n=10) | 0.73 ± 0.01 (n=10) | 0.60 ± 0.01 (n=10) | 0.93 ± 0.01 (n=10) | 0.88 ± 0.02 (n=10) | 0.82 ± 0.01 (n=10) | 0.74 ± 0.00 (n=10) | 0.64 ± 0.01 (n=10) | 0.54 ± 0.01 (n=10) |
| cosine | 0.29 ± 0.00 (n=10) | 0.28 ± 0.00 (n=10) | 0.25 ± 0.00 (n=10) | 0.26 ± 0.00 (n=10) | 0.25 ± 0.00 (n=10) | 0.23 ± 0.00 (n=10) | 0.35 ± 0.00 (n=10) | 0.34 ± 0.00 (n=10) | 0.32 ± 0.00 (n=10) | 0.40 ± 0.00 (n=10) | 0.36 ± 0.00 (n=10) | 0.30 ± 0.00 (n=10) |
| n-HDP | 0.39 ± 0.01 (n=8) | 0.36 ± 0.01 (n=7) | 0.29 ± 0.01 (n=8) | 0.29 ± 0.01 (n=7) | 0.26 ± 0.01 (n=8) | 0.23 ± 0.01 (n=7) | 0.25 ± 0.01 (n=8) | 0.24 ± 0.01 (n=7) | 0.22 ± 0.00 (n=8) | 0.27 ± 0.01 (n=7) | 0.24 ± 0.00 (n=8) | 0.21 ± 0.01 (n=7) |

## by_class.gate_cross_class (mean gate of the edges between classes)

**by_class.gate_cross_class**

| tag | citeseer+noise=0.2 | citeseer+noise=0.4 | citeseer+noise=0.6 | cora+noise=0.2 | cora+noise=0.4 | cora+noise=0.6 | photo+noise=0.2 | photo+noise=0.4 | photo+noise=0.6 | pubmed+noise=0.2 | pubmed+noise=0.4 | pubmed+noise=0.6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Louvain | 0.74 ± 0.00 (n=10) | 0.55 ± 0.00 (n=10) | 0.42 ± 0.00 (n=10) | 0.48 ± 0.01 (n=10) | 0.36 ± 0.01 (n=10) | 0.31 ± 0.01 (n=10) | 0.29 ± 0.01 (n=10) | 0.19 ± 0.01 (n=10) | 0.13 ± 0.01 (n=10) | 0.62 ± 0.01 (n=10) | 0.47 ± 0.00 (n=10) | 0.37 ± 0.01 (n=10) |
| cosine | 0.16 ± 0.00 (n=10) | 0.12 ± 0.00 (n=10) | 0.09 ± 0.00 (n=10) | 0.13 ± 0.00 (n=10) | 0.10 ± 0.00 (n=10) | 0.08 ± 0.00 (n=10) | 0.18 ± 0.00 (n=10) | 0.13 ± 0.00 (n=10) | 0.11 ± 0.00 (n=10) | 0.23 ± 0.00 (n=10) | 0.16 ± 0.00 (n=10) | 0.11 ± 0.00 (n=10) |
| n-HDP | 0.23 ± 0.01 (n=8) | 0.17 ± 0.01 (n=7) | 0.12 ± 0.00 (n=8) | 0.12 ± 0.01 (n=7) | 0.09 ± 0.01 (n=8) | 0.10 ± 0.02 (n=7) | 0.08 ± 0.00 (n=8) | 0.06 ± 0.00 (n=7) | 0.04 ± 0.00 (n=8) | 0.18 ± 0.01 (n=7) | 0.12 ± 0.00 (n=8) | 0.10 ± 0.01 (n=7) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 21be11ea4af0 | cora+noise=0.2 | probe | n-HDP | 2 | 0 |
| 0e802baef8ab | cora+noise=0.2 | probe | n-HDP | 2 | 4 |
| 9f4f6f246644 | cora+noise=0.2 | probe | n-HDP | 2 | 8 |
| b255abfe48cc | cora+noise=0.4 | probe | n-HDP | 2 | 2 |
| 54e881767e96 | cora+noise=0.4 | probe | n-HDP | 2 | 6 |
| aa68a273bf4b | cora+noise=0.6 | probe | n-HDP | 2 | 0 |
| 054cf9ad852f | cora+noise=0.6 | probe | n-HDP | 2 | 4 |
| 3e34ea378a69 | cora+noise=0.6 | probe | n-HDP | 2 | 8 |
| b6d3cfa6f54e | citeseer+noise=0.2 | probe | n-HDP | 2 | 2 |
| 2c8d49cd6ed4 | citeseer+noise=0.2 | probe | n-HDP | 2 | 6 |
| 841210753d4e | citeseer+noise=0.4 | probe | n-HDP | 2 | 0 |
| 03289a2ca4aa | citeseer+noise=0.4 | probe | n-HDP | 2 | 4 |
| d4e7c7aae44d | citeseer+noise=0.4 | probe | n-HDP | 2 | 8 |
| 0385d3c81a81 | citeseer+noise=0.6 | probe | n-HDP | 2 | 2 |
| bda06249ada2 | citeseer+noise=0.6 | probe | n-HDP | 2 | 6 |
| f36e1a02bcb8 | pubmed+noise=0.2 | probe | n-HDP | 2 | 0 |
| 34eceeb37d57 | pubmed+noise=0.2 | probe | n-HDP | 2 | 4 |
| 98c320e7792b | pubmed+noise=0.2 | probe | n-HDP | 2 | 8 |
| 2fadd6c081e2 | pubmed+noise=0.4 | probe | n-HDP | 2 | 2 |
| 735454f2370d | pubmed+noise=0.4 | probe | n-HDP | 2 | 6 |
| 4b1d1ec01a8d | pubmed+noise=0.6 | probe | n-HDP | 2 | 0 |
| fdc1764ef413 | pubmed+noise=0.6 | probe | n-HDP | 2 | 4 |
| 0560d5f176dd | pubmed+noise=0.6 | probe | n-HDP | 2 | 8 |
| 3436aa7496ec | photo+noise=0.2 | probe | n-HDP | 2 | 2 |
| 9b7960f57451 | photo+noise=0.2 | probe | n-HDP | 2 | 6 |
| e59504384b79 | photo+noise=0.4 | probe | n-HDP | 2 | 0 |
| 5f9788239364 | photo+noise=0.4 | probe | n-HDP | 2 | 4 |
| eba9f73d97c7 | photo+noise=0.4 | probe | n-HDP | 2 | 8 |
| e957b592eaa5 | photo+noise=0.6 | probe | n-HDP | 2 | 2 |
| 0e5e6bd81c68 | photo+noise=0.6 | probe | n-HDP | 2 | 6 |
