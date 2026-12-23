# tag_real_noise

Sweep `configs/tag_real_noise.toml`: 720 runs expected, 281 completed, 0 failed, 439 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: c4bcf353559642c3745a092f3bb9ccd325887982

## test (accuracy in %)

**test**

| tag | citeseer+noise=0.2 | citeseer+noise=0.4 | citeseer+noise=0.6 | cora+noise=0.2 | cora+noise=0.4 | cora+noise=0.6 | photo+noise=0.2 | photo+noise=0.4 | photo+noise=0.6 | pubmed+noise=0.2 | pubmed+noise=0.4 | pubmed+noise=0.6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| appnp | 65.00 (n=1) | 58.55 ± 4.45 (n=2) | 52.03 ± 2.01 (n=3) | 76.85 ± 13.34 (n=2) | 73.15 ± 5.72 (n=2) | 68.50 ± 7.62 (n=2) | 86.85 ± 13.30 (n=2) | 84.30 ± 3.30 (n=3) | 82.01 (n=1) | 74.50 ± 7.62 (n=2) | 71.30 (n=1) | 69.20 ± 2.54 (n=2) |
| appnp+cosine | 65.35 ± 13.34 (n=2) | 61.60 ± 3.58 (n=3) | 57.70 ± 16.52 (n=2) | 77.23 ± 0.52 (n=3) | 74.90 (n=1) | 72.00 ± 2.54 (n=2) | 87.88 ± 4.25 (n=3) | 86.20 ± 6.65 (n=2) | 79.73 (n=1) | 73.90 (n=1) | 74.50 (n=1) | 73.35 ± 9.53 (n=2) |
| appnp+gate | 64.55 ± 0.64 (n=2) | 60.45 ± 18.42 (n=2) | 56.47 ± 2.83 (n=3) | 75.27 ± 2.31 (n=3) | 73.35 ± 1.91 (n=2) | 69.30 (n=1) | 88.40 ± 2.85 (n=3) | 84.96 ± 2.49 (n=2) | 85.09 (n=1) | 72.70 (n=1) | 71.45 ± 9.53 (n=2) | 71.60 ± 2.54 (n=2) |
| gcn | 62.40 ± 34.31 (n=2) | 57.17 ± 6.72 (n=3) | 50.55 ± 27.32 (n=2) | 74.95 ± 34.94 (n=2) | 70.40 (n=1) | 62.80 (n=1) | 81.16 ± 32.41 (n=2) | 79.30 ± 0.42 (n=2) | 72.27 (n=1) | 73.30 (n=1) | 69.63 ± 4.08 (n=3) | 65.80 ± 20.33 (n=2) |
| gcn+cosine | 64.00 ± 2.37 (n=3) | 61.45 ± 13.34 (n=2) | 56.70 (n=1) | 77.40 ± 3.81 (n=2) | 73.60 (n=1) | 67.50 ± 22.87 (n=2) | 87.84 (n=1) | 83.13 ± 4.99 (n=2) | 78.12 ± 36.15 (n=2) | 75.25 ± 10.80 (n=2) | 73.90 ± 6.35 (n=2) | 70.93 ± 3.37 (n=3) |
| gcn+gate | 66.85 ± 17.15 (n=2) | 60.75 ± 9.53 (n=2) | 55.20 ± 1.27 (n=2) | 75.50 ± 0.00 (n=2) | 73.00 (n=1) | 66.20 ± 7.65 (n=3) | 86.66 ± 4.16 (n=2) | 80.25 (n=1) | 77.63 ± 4.99 (n=2) | 73.50 (n=1) | 70.65 ± 5.72 (n=2) | 67.87 ± 2.11 (n=3) |
| gcnii | 55.70 ± 1.88 (n=3) | 46.90 (n=1) | 44.75 ± 34.94 (n=2) | 71.70 (n=1) | 64.60 ± 16.52 (n=2) | 59.65 ± 5.72 (n=2) | 80.44 (n=1) | 76.98 (n=1) | 67.04 ± 16.62 (n=2) | 73.15 ± 6.99 (n=2) | 69.07 ± 1.74 (n=3) | 68.15 ± 22.24 (n=2) |
| gcnii+cosine | 59.65 ± 9.53 (n=2) | 53.50 (n=1) | 50.60 ± 11.75 (n=3) | 72.00 (n=1) | 70.35 ± 23.51 (n=2) | 63.80 ± 3.52 (n=3) | 85.02 (n=1) | 83.55 ± 10.39 (n=2) | 77.50 ± 10.54 (n=3) | 75.20 ± 8.89 (n=2) | 73.70 ± 7.62 (n=2) | 71.00 ± 10.16 (n=2) |
| gcnii+gate | 57.50 ± 3.81 (n=2) | 56.40 (n=1) | 49.70 (n=1) | 71.55 ± 4.45 (n=2) | 65.55 ± 27.32 (n=2) | 60.53 ± 1.76 (n=3) | 85.68 (n=1) | 78.96 ± 3.69 (n=3) | 75.93 ± 26.59 (n=2) | 73.35 ± 0.64 (n=2) | 71.40 ± 1.74 (n=3) | 69.10 ± 6.35 (n=2) |
| sgc | 61.40 (n=1) | 55.75 ± 31.13 (n=2) | 47.55 ± 0.64 (n=2) | 71.95 ± 4.45 (n=2) | 66.40 ± 24.14 (n=2) | 55.57 ± 3.79 (n=3) | 55.26 (n=1) | 48.86 ± 24.10 (n=2) | 49.31 ± 7.80 (n=3) | 71.80 ± 5.62 (n=3) | 65.10 ± 12.71 (n=2) | 62.50 (n=1) |
| sgc+cosine | 62.70 (n=1) | 60.07 ± 3.20 (n=3) | 54.25 ± 10.80 (n=2) | 71.25 ± 8.26 (n=2) | 69.43 ± 0.38 (n=3) | 63.70 ± 3.81 (n=2) | 60.14 ± 5.40 (n=2) | 57.66 ± 16.38 (n=3) | 51.47 ± 55.68 (n=2) | 71.65 ± 1.91 (n=2) | 71.35 ± 3.18 (n=2) | 68.00 (n=1) |
| sgc+gate | 65.80 (n=1) | 58.80 (n=1) | 52.85 ± 0.64 (n=2) | 70.60 ± 0.00 (n=2) | 67.40 ± 5.13 (n=3) | 59.10 ± 1.27 (n=2) | 66.34 ± 12.75 (n=3) | 64.81 ± 61.50 (n=2) | 52.19 ± 100.55 (n=2) | 71.03 ± 2.31 (n=3) | 69.70 ± 2.54 (n=2) | 65.10 (n=1) |

## test_macro_f1 (macro-F1 in %)

**test_macro_f1**

| tag | citeseer+noise=0.2 | citeseer+noise=0.4 | citeseer+noise=0.6 | cora+noise=0.2 | cora+noise=0.4 | cora+noise=0.6 | photo+noise=0.2 | photo+noise=0.4 | photo+noise=0.6 | pubmed+noise=0.2 | pubmed+noise=0.4 | pubmed+noise=0.6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| appnp | 61.42 (n=1) | 56.50 ± 2.96 (n=2) | 49.89 ± 2.00 (n=3) | 76.02 ± 16.04 (n=2) | 72.02 ± 5.36 (n=2) | 67.10 ± 9.59 (n=2) | 86.02 ± 7.59 (n=2) | 83.45 ± 3.86 (n=3) | 80.92 (n=1) | 74.38 ± 6.48 (n=2) | 71.29 (n=1) | 69.24 ± 4.54 (n=2) |
| appnp+cosine | 62.58 ± 12.72 (n=2) | 59.29 ± 3.75 (n=3) | 55.65 ± 9.21 (n=2) | 75.95 ± 1.20 (n=3) | 73.74 (n=1) | 70.42 ± 3.42 (n=2) | 86.96 ± 2.85 (n=3) | 85.40 ± 12.12 (n=2) | 78.66 (n=1) | 74.22 (n=1) | 74.71 (n=1) | 73.67 ± 6.74 (n=2) |
| appnp+gate | 61.66 ± 0.24 (n=2) | 57.79 ± 16.09 (n=2) | 54.18 ± 1.66 (n=3) | 74.01 ± 1.30 (n=3) | 71.82 ± 1.03 (n=2) | 68.18 (n=1) | 87.04 ± 3.53 (n=3) | 83.72 ± 9.26 (n=2) | 83.72 (n=1) | 72.80 (n=1) | 71.57 ± 13.14 (n=2) | 71.54 ± 2.33 (n=2) |
| gcn | 60.21 ± 23.01 (n=2) | 54.91 ± 5.66 (n=3) | 48.55 ± 27.09 (n=2) | 74.38 ± 32.45 (n=2) | 69.80 (n=1) | 61.21 (n=1) | 79.71 ± 30.69 (n=2) | 77.98 ± 1.34 (n=2) | 70.12 (n=1) | 72.91 (n=1) | 69.28 ± 3.65 (n=3) | 65.73 ± 19.77 (n=2) |
| gcn+cosine | 61.66 ± 1.34 (n=3) | 59.06 ± 5.23 (n=2) | 54.53 (n=1) | 75.83 ± 6.75 (n=2) | 71.71 (n=1) | 66.06 ± 37.58 (n=2) | 86.38 (n=1) | 82.03 ± 2.27 (n=2) | 76.96 ± 31.33 (n=2) | 75.11 ± 12.12 (n=2) | 73.78 ± 6.79 (n=2) | 71.07 ± 3.02 (n=3) |
| gcn+gate | 62.81 ± 17.75 (n=2) | 57.89 ± 12.08 (n=2) | 52.18 ± 7.67 (n=2) | 74.06 ± 2.93 (n=2) | 72.11 (n=1) | 64.98 ± 6.86 (n=3) | 85.15 ± 4.04 (n=2) | 78.48 (n=1) | 76.28 ± 0.35 (n=2) | 73.07 (n=1) | 70.65 ± 5.39 (n=2) | 67.87 ± 1.09 (n=3) |
| gcnii | 54.05 ± 0.66 (n=3) | 45.98 (n=1) | 42.14 ± 22.10 (n=2) | 71.26 (n=1) | 63.59 ± 16.60 (n=2) | 54.65 ± 31.40 (n=2) | 79.53 (n=1) | 75.98 (n=1) | 66.65 ± 4.93 (n=2) | 72.99 ± 11.19 (n=2) | 68.93 ± 1.34 (n=3) | 67.68 ± 20.17 (n=2) |
| gcnii+cosine | 56.38 ± 4.50 (n=2) | 51.73 (n=1) | 47.99 ± 11.87 (n=3) | 71.47 (n=1) | 68.38 ± 32.20 (n=2) | 62.41 ± 1.73 (n=3) | 83.52 (n=1) | 81.93 ± 7.58 (n=2) | 76.40 ± 10.46 (n=3) | 75.24 ± 10.86 (n=2) | 73.95 ± 5.26 (n=2) | 71.43 ± 11.04 (n=2) |
| gcnii+gate | 55.22 ± 11.04 (n=2) | 53.24 (n=1) | 46.94 (n=1) | 69.82 ± 2.76 (n=2) | 64.82 ± 16.58 (n=2) | 59.21 ± 2.59 (n=3) | 84.42 (n=1) | 77.67 ± 3.46 (n=3) | 74.81 ± 27.68 (n=2) | 73.76 ± 4.52 (n=2) | 71.58 ± 1.26 (n=3) | 69.20 ± 0.03 (n=2) |
| sgc | 57.84 (n=1) | 52.99 ± 34.01 (n=2) | 42.63 ± 16.38 (n=2) | 71.22 ± 1.46 (n=2) | 64.31 ± 31.79 (n=2) | 53.87 ± 2.91 (n=3) | 56.74 (n=1) | 49.00 ± 19.73 (n=2) | 49.42 ± 6.74 (n=3) | 71.37 ± 4.62 (n=3) | 65.08 ± 11.37 (n=2) | 62.67 (n=1) |
| sgc+cosine | 59.33 (n=1) | 56.40 ± 6.83 (n=3) | 51.03 ± 7.61 (n=2) | 69.68 ± 14.61 (n=2) | 68.29 ± 0.75 (n=3) | 61.66 ± 13.08 (n=2) | 63.93 ± 9.77 (n=2) | 60.61 ± 8.79 (n=3) | 53.85 ± 26.91 (n=2) | 71.82 ± 3.21 (n=2) | 71.42 ± 2.24 (n=2) | 68.89 (n=1) |
| sgc+gate | 59.78 (n=1) | 55.03 (n=1) | 50.30 ± 1.73 (n=2) | 69.95 ± 3.05 (n=2) | 66.36 ± 3.50 (n=3) | 58.88 ± 2.34 (n=2) | 66.46 ± 11.94 (n=3) | 64.70 ± 47.14 (n=2) | 51.38 ± 96.32 (n=2) | 71.08 ± 2.05 (n=3) | 69.75 ± 5.17 (n=2) | 64.97 (n=1) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 288caa598a56 | cora+noise=0.2 | sgc | sgc | 2 | 0 |
| 878cbab8dce3 | cora+noise=0.2 | sgc | sgc+gate | 2 | 0 |
| fd9b0146ee3e | cora+noise=0.2 | appnp | appnp | 2 | 0 |
| 4ff4f4f41bc0 | cora+noise=0.2 | appnp | appnp+gate | 2 | 0 |
| 1615a0012c4b | cora+noise=0.2 | gcn | gcn | 2 | 0 |
| c2181f36caea | cora+noise=0.2 | gcnii | gcnii | 2 | 0 |
| f9f3924ca3f2 | cora+noise=0.2 | gcnii | gcnii+cosine | 2 | 0 |
| 235a5d45290e | cora+noise=0.2 | sgc | sgc+gate | 2 | 1 |
| a0e4d176c5a5 | cora+noise=0.2 | appnp | appnp | 2 | 1 |
| 72f61f5cbce5 | cora+noise=0.2 | gcn | gcn | 2 | 1 |
| 9c06376d44ee | cora+noise=0.2 | gcn | gcn+gate | 2 | 1 |
| 782e907f5252 | cora+noise=0.2 | gcn | gcn+cosine | 2 | 1 |
| 8f97aeb65c9c | cora+noise=0.2 | gcnii | gcnii | 2 | 1 |
| 751e1df579b9 | cora+noise=0.2 | gcnii | gcnii+gate | 2 | 1 |
| bf44db0b9873 | cora+noise=0.2 | gcnii | gcnii+cosine | 2 | 1 |
| e5bd3de85755 | cora+noise=0.2 | sgc | sgc | 2 | 2 |
| 1ed26b0feeda | cora+noise=0.2 | sgc | sgc+cosine | 2 | 2 |
| 483c7611f9c3 | cora+noise=0.2 | appnp | appnp | 2 | 2 |
| 462df00d1dcc | cora+noise=0.2 | appnp | appnp+cosine | 2 | 2 |
| fb3e6db13fc4 | cora+noise=0.2 | gcn | gcn+cosine | 2 | 2 |
| 2680b7c6bde4 | cora+noise=0.2 | gcnii | gcnii+gate | 2 | 2 |
| 24c2e6569e0e | cora+noise=0.2 | sgc | sgc | 2 | 3 |
| 3338ff484832 | cora+noise=0.2 | sgc | sgc+cosine | 2 | 3 |
| 8d3a54a4f248 | cora+noise=0.2 | appnp | appnp+cosine | 2 | 3 |
| 5a8f8bcb9df4 | cora+noise=0.2 | gcn | gcn | 2 | 3 |
| 3d4a42fb7fe0 | cora+noise=0.2 | gcn | gcn+gate | 2 | 3 |
| fbb3ce3356e9 | cora+noise=0.2 | gcn | gcn+cosine | 2 | 3 |
| bcc68b6e720c | cora+noise=0.2 | gcnii | gcnii | 2 | 3 |
| 7a3a95ced638 | cora+noise=0.2 | gcnii | gcnii+gate | 2 | 3 |
| 25dde3c2b83b | cora+noise=0.2 | gcnii | gcnii+cosine | 2 | 3 |
| 0cf69d2726f6 | cora+noise=0.2 | sgc | sgc+gate | 2 | 4 |
| 72d7a14f9c3c | cora+noise=0.2 | sgc | sgc+cosine | 2 | 4 |
| 5f9268950fe6 | cora+noise=0.2 | appnp | appnp+gate | 2 | 4 |
| 688d9353e064 | cora+noise=0.2 | gcn | gcn+gate | 2 | 4 |
| 9a9b661d4c31 | cora+noise=0.2 | gcnii | gcnii | 2 | 4 |
| 0d17ec35d4ee | cora+noise=0.2 | gcnii | gcnii+cosine | 2 | 4 |
| 8bb016bb8191 | cora+noise=0.4 | sgc | sgc+gate | 2 | 0 |
| 63f461545fa8 | cora+noise=0.4 | appnp | appnp+gate | 2 | 0 |
| 60ffca18567b | cora+noise=0.4 | appnp | appnp+cosine | 2 | 0 |
| 6fe8b42483bc | cora+noise=0.4 | gcn | gcn | 2 | 0 |
| 4e0dd481d353 | cora+noise=0.4 | gcn | gcn+gate | 2 | 0 |
| 363ce22beb85 | cora+noise=0.4 | gcn | gcn+cosine | 2 | 0 |
| e1c92939889e | cora+noise=0.4 | gcnii | gcnii | 2 | 0 |
| bb1c60104243 | cora+noise=0.4 | gcnii | gcnii+gate | 2 | 0 |
| 9de946ee6580 | cora+noise=0.4 | sgc | sgc | 2 | 1 |
| 2718d5584d5d | cora+noise=0.4 | sgc | sgc+gate | 2 | 1 |
| 2f38b542078e | cora+noise=0.4 | appnp | appnp | 2 | 1 |
| bfc2cc54c5d1 | cora+noise=0.4 | gcn | gcn | 2 | 1 |
| 0dd3d965accb | cora+noise=0.4 | gcn | gcn+cosine | 2 | 1 |
| a2feddf38827 | cora+noise=0.4 | gcnii | gcnii+gate | 2 | 1 |
| 131db0971cb5 | cora+noise=0.4 | sgc | sgc | 2 | 2 |
| caa72d9a73b8 | cora+noise=0.4 | appnp | appnp | 2 | 2 |
| 80fff58f1e54 | cora+noise=0.4 | appnp | appnp+gate | 2 | 2 |
| f8b67d95053d | cora+noise=0.4 | appnp | appnp+cosine | 2 | 2 |
| 68058da49be2 | cora+noise=0.4 | gcn | gcn | 2 | 2 |
| 5ba7a38106d5 | cora+noise=0.4 | gcn | gcn+gate | 2 | 2 |
| e0c4012c02f6 | cora+noise=0.4 | gcn | gcn+cosine | 2 | 2 |
| 5c77d23f019c | cora+noise=0.4 | gcnii | gcnii | 2 | 2 |
| fbb685406998 | cora+noise=0.4 | gcnii | gcnii+cosine | 2 | 2 |
| 4d17116c2cdd | cora+noise=0.4 | sgc | sgc | 2 | 3 |
| a03781e81efa | cora+noise=0.4 | sgc | sgc+cosine | 2 | 3 |
| cac0724d32c8 | cora+noise=0.4 | appnp | appnp+cosine | 2 | 3 |
| dbee9ef2fade | cora+noise=0.4 | gcn | gcn+gate | 2 | 3 |
| 85f26b234dd7 | cora+noise=0.4 | gcnii | gcnii | 2 | 3 |
| 25ff60928d63 | cora+noise=0.4 | gcnii | gcnii+cosine | 2 | 3 |
| 3814316c3f06 | cora+noise=0.4 | sgc | sgc+cosine | 2 | 4 |
| 195886dd5db3 | cora+noise=0.4 | appnp | appnp | 2 | 4 |
| 2ccd9ac391bd | cora+noise=0.4 | appnp | appnp+gate | 2 | 4 |
| 3607c96ca5f4 | cora+noise=0.4 | appnp | appnp+cosine | 2 | 4 |
| e88525289264 | cora+noise=0.4 | gcn | gcn | 2 | 4 |
| 5c89d7117205 | cora+noise=0.4 | gcn | gcn+gate | 2 | 4 |
| 628d294ced87 | cora+noise=0.4 | gcn | gcn+cosine | 2 | 4 |
| a2c50a11ef78 | cora+noise=0.4 | gcnii | gcnii+gate | 2 | 4 |
| 1b3a5edd7518 | cora+noise=0.4 | gcnii | gcnii+cosine | 2 | 4 |
| 9cbf9c510f49 | cora+noise=0.6 | sgc | sgc+gate | 2 | 0 |
| 9abd226b335b | cora+noise=0.6 | appnp | appnp+gate | 2 | 0 |
| c5631e99f902 | cora+noise=0.6 | gcn | gcn | 2 | 0 |
| 7dafa8c1a5b6 | cora+noise=0.6 | gcn | gcn+cosine | 2 | 0 |
| a1caa1f7f5ff | cora+noise=0.6 | gcnii | gcnii+gate | 2 | 0 |
| f5008c94dd4d | cora+noise=0.6 | sgc | sgc+gate | 2 | 1 |
| 6072c080abfd | cora+noise=0.6 | sgc | sgc+cosine | 2 | 1 |
| df87505be529 | cora+noise=0.6 | appnp | appnp | 2 | 1 |
| 4dfce809d55e | cora+noise=0.6 | appnp | appnp+gate | 2 | 1 |
| 97cdbe677715 | cora+noise=0.6 | appnp | appnp+cosine | 2 | 1 |
| 479cb7098c92 | cora+noise=0.6 | gcn | gcn | 2 | 1 |
| 21432b569425 | cora+noise=0.6 | gcn | gcn+gate | 2 | 1 |
| 9c987790e7b7 | cora+noise=0.6 | gcnii | gcnii | 2 | 1 |
| b7ef79f07bbd | cora+noise=0.6 | gcnii | gcnii+gate | 2 | 1 |
| b01845f4bcf6 | cora+noise=0.6 | sgc | sgc | 2 | 2 |
| 111b10422c8c | cora+noise=0.6 | appnp | appnp | 2 | 2 |
| 4f72d955b6a9 | cora+noise=0.6 | appnp | appnp+cosine | 2 | 2 |
| 84c623e6534f | cora+noise=0.6 | gcn | gcn+gate | 2 | 2 |
| 6415913934e4 | cora+noise=0.6 | gcnii | gcnii | 2 | 2 |
| f9c2cc4e26e1 | cora+noise=0.6 | sgc | sgc | 2 | 3 |
| afe9933641d0 | cora+noise=0.6 | sgc | sgc+gate | 2 | 3 |
| 3c5638f52f9f | cora+noise=0.6 | sgc | sgc+cosine | 2 | 3 |
| 02ef84baed25 | cora+noise=0.6 | appnp | appnp | 2 | 3 |
| a552aa4dc849 | cora+noise=0.6 | appnp | appnp+gate | 2 | 3 |
| 73d098dc1183 | cora+noise=0.6 | appnp | appnp+cosine | 2 | 3 |
| 8d083361b0d4 | cora+noise=0.6 | gcn | gcn | 2 | 3 |
| aa8a1306daf8 | cora+noise=0.6 | gcn | gcn+cosine | 2 | 3 |
| 07dd93244780 | cora+noise=0.6 | gcnii | gcnii | 2 | 3 |
| 9a0886a4437d | cora+noise=0.6 | gcnii | gcnii+cosine | 2 | 3 |
| 83960bd7e45e | cora+noise=0.6 | sgc | sgc+cosine | 2 | 4 |
| 10194954e72d | cora+noise=0.6 | appnp | appnp+gate | 2 | 4 |
| f56af77091fd | cora+noise=0.6 | gcn | gcn | 2 | 4 |
| c1e42ba587b1 | cora+noise=0.6 | gcn | gcn+cosine | 2 | 4 |
| 696640b15ce7 | cora+noise=0.6 | gcnii | gcnii+cosine | 2 | 4 |
| 9693e7e9ec1c | citeseer+noise=0.2 | sgc | sgc | 2 | 0 |
| ae05c728881e | citeseer+noise=0.2 | sgc | sgc+gate | 2 | 0 |
| 03ea731bee4d | citeseer+noise=0.2 | sgc | sgc+cosine | 2 | 0 |
| 379731945abc | citeseer+noise=0.2 | appnp | appnp | 2 | 0 |
| cb43506adb47 | citeseer+noise=0.2 | appnp | appnp+gate | 2 | 0 |
| 220bbd12c947 | citeseer+noise=0.2 | appnp | appnp+cosine | 2 | 0 |
| 4ad307228032 | citeseer+noise=0.2 | gcn | gcn+gate | 2 | 0 |
| ba647b24ce15 | citeseer+noise=0.2 | gcn | gcn+cosine | 2 | 0 |
| ffc0caa518f6 | citeseer+noise=0.2 | gcnii | gcnii+gate | 2 | 0 |
| 9996f305be9c | citeseer+noise=0.2 | sgc | sgc+gate | 2 | 1 |
| 48bcc2a6defb | citeseer+noise=0.2 | appnp | appnp | 2 | 1 |
| 813ac985a158 | citeseer+noise=0.2 | appnp | appnp+cosine | 2 | 1 |
| 80724d76f928 | citeseer+noise=0.2 | gcn | gcn+gate | 2 | 1 |
| a3ca4b0c925f | citeseer+noise=0.2 | gcnii | gcnii+gate | 2 | 1 |
| a958ed56c711 | citeseer+noise=0.2 | gcnii | gcnii+cosine | 2 | 1 |
| b3a0a0a4f8da | citeseer+noise=0.2 | sgc | sgc | 2 | 2 |
| fac9b5f0c680 | citeseer+noise=0.2 | sgc | sgc+gate | 2 | 2 |
| 9136d1d5dd74 | citeseer+noise=0.2 | sgc | sgc+cosine | 2 | 2 |
| 259244113d57 | citeseer+noise=0.2 | appnp | appnp | 2 | 2 |
| f7ec101bcd2b | citeseer+noise=0.2 | appnp | appnp+gate | 2 | 2 |
| 226a7c914a6c | citeseer+noise=0.2 | gcn | gcn | 2 | 2 |
| 873e0b503513 | citeseer+noise=0.2 | gcn | gcn+gate | 2 | 2 |
| 6f4db7038b18 | citeseer+noise=0.2 | gcnii | gcnii | 2 | 2 |
| 4b69ccbab6fa | citeseer+noise=0.2 | sgc | sgc | 2 | 3 |
| 6b65d3772d40 | citeseer+noise=0.2 | sgc | sgc+cosine | 2 | 3 |
| 61b764d76e9f | citeseer+noise=0.2 | appnp | appnp+gate | 2 | 3 |
| 5a2e6795c48a | citeseer+noise=0.2 | gcn | gcn | 2 | 3 |
| d36afa549ca3 | citeseer+noise=0.2 | gcnii | gcnii | 2 | 3 |
| b70c8bbf1d4a | citeseer+noise=0.2 | gcnii | gcnii+gate | 2 | 3 |
| 1b7a889ec9d7 | citeseer+noise=0.2 | gcnii | gcnii+cosine | 2 | 3 |
| 91b6ee7af9d1 | citeseer+noise=0.2 | sgc | sgc | 2 | 4 |
| 334d02ca3ddd | citeseer+noise=0.2 | sgc | sgc+gate | 2 | 4 |
| cb0d05527aea | citeseer+noise=0.2 | sgc | sgc+cosine | 2 | 4 |
| 13eacf852901 | citeseer+noise=0.2 | appnp | appnp | 2 | 4 |
| 5f58ae2a41b3 | citeseer+noise=0.2 | appnp | appnp+cosine | 2 | 4 |
| fbefe818b831 | citeseer+noise=0.2 | gcn | gcn | 2 | 4 |
| c3c4364c23b0 | citeseer+noise=0.2 | gcn | gcn+cosine | 2 | 4 |
| b319b8d220c1 | citeseer+noise=0.2 | gcnii | gcnii+cosine | 2 | 4 |
| 9e94dbaf5d7b | citeseer+noise=0.4 | sgc | sgc+gate | 2 | 0 |
| a51c3b8e8af3 | citeseer+noise=0.4 | appnp | appnp | 2 | 0 |
| 81c128553605 | citeseer+noise=0.4 | appnp | appnp+cosine | 2 | 0 |
| ecb7401ce51c | citeseer+noise=0.4 | gcn | gcn+cosine | 2 | 0 |
| 796f5383ee48 | citeseer+noise=0.4 | gcnii | gcnii | 2 | 0 |
| 0354f71b43da | citeseer+noise=0.4 | gcnii | gcnii+gate | 2 | 0 |
| b48efb84c171 | citeseer+noise=0.4 | gcnii | gcnii+cosine | 2 | 0 |
| 8328a15d465a | citeseer+noise=0.4 | sgc | sgc | 2 | 1 |
| 1d25bf187b03 | citeseer+noise=0.4 | sgc | sgc+gate | 2 | 1 |
| c31b678ebfc7 | citeseer+noise=0.4 | sgc | sgc+cosine | 2 | 1 |
| 29048edd6e4d | citeseer+noise=0.4 | appnp | appnp+gate | 2 | 1 |
| f384eb1b3097 | citeseer+noise=0.4 | appnp | appnp+cosine | 2 | 1 |
| f138e79b3e45 | citeseer+noise=0.4 | gcn | gcn+gate | 2 | 1 |
| 0886cdd30c48 | citeseer+noise=0.4 | gcnii | gcnii+gate | 2 | 1 |
| 59fe5e1c637a | citeseer+noise=0.4 | sgc | sgc | 2 | 2 |
| 3406b35caafb | citeseer+noise=0.4 | sgc | sgc+cosine | 2 | 2 |
| b014a344a1cd | citeseer+noise=0.4 | appnp | appnp+gate | 2 | 2 |
| 51fe13551578 | citeseer+noise=0.4 | gcn | gcn+gate | 2 | 2 |
| 6c7610adcc6b | citeseer+noise=0.4 | gcn | gcn+cosine | 2 | 2 |
| d02d44011d37 | citeseer+noise=0.4 | gcnii | gcnii | 2 | 2 |
| 781f4315f7e2 | citeseer+noise=0.4 | gcnii | gcnii+gate | 2 | 2 |
| 1910edc0c557 | citeseer+noise=0.4 | gcnii | gcnii+cosine | 2 | 2 |
| db2e099321e9 | citeseer+noise=0.4 | sgc | sgc | 2 | 3 |
| bc72d77f1ee4 | citeseer+noise=0.4 | sgc | sgc+gate | 2 | 3 |
| 911049d5398f | citeseer+noise=0.4 | appnp | appnp | 2 | 3 |
| 4402c717079d | citeseer+noise=0.4 | appnp | appnp+gate | 2 | 3 |
| 58737bbd84bf | citeseer+noise=0.4 | gcn | gcn | 2 | 3 |
| bbc829bc6706 | citeseer+noise=0.4 | gcnii | gcnii | 2 | 3 |
| 0305e08a381d | citeseer+noise=0.4 | gcnii | gcnii+cosine | 2 | 3 |
| 4d365de60ca8 | citeseer+noise=0.4 | sgc | sgc+gate | 2 | 4 |
| e283692bdbda | citeseer+noise=0.4 | appnp | appnp | 2 | 4 |
| a6503e699355 | citeseer+noise=0.4 | gcn | gcn | 2 | 4 |
| 126b285dfe2d | citeseer+noise=0.4 | gcn | gcn+gate | 2 | 4 |
| 9b1fffa71b9d | citeseer+noise=0.4 | gcn | gcn+cosine | 2 | 4 |
| 881ae48c71a6 | citeseer+noise=0.4 | gcnii | gcnii | 2 | 4 |
| 72578d327fcd | citeseer+noise=0.4 | gcnii | gcnii+gate | 2 | 4 |
| a08227931a37 | citeseer+noise=0.4 | gcnii | gcnii+cosine | 2 | 4 |
| 84459474d9a4 | citeseer+noise=0.6 | sgc | sgc | 2 | 0 |
| cbcf77591665 | citeseer+noise=0.6 | sgc | sgc+cosine | 2 | 0 |
| 6c27ae97a47a | citeseer+noise=0.6 | appnp | appnp | 2 | 0 |
| 000e4345eb59 | citeseer+noise=0.6 | appnp | appnp+cosine | 2 | 0 |
| 03715c4165ae | citeseer+noise=0.6 | gcn | gcn+cosine | 2 | 0 |
| 324f477890a2 | citeseer+noise=0.6 | gcnii | gcnii+gate | 2 | 0 |
| 2a4876fcec86 | citeseer+noise=0.6 | sgc | sgc | 2 | 1 |
| e97d9b0f7838 | citeseer+noise=0.6 | sgc | sgc+cosine | 2 | 1 |
| 7e7ad3d421d6 | citeseer+noise=0.6 | appnp | appnp+cosine | 2 | 1 |
| 34aa2d98b32b | citeseer+noise=0.6 | gcn | gcn | 2 | 1 |
| f669386494ef | citeseer+noise=0.6 | gcn | gcn+gate | 2 | 1 |
| f937557a8dbb | citeseer+noise=0.6 | gcn | gcn+cosine | 2 | 1 |
| 49e90303f726 | citeseer+noise=0.6 | gcnii | gcnii | 2 | 1 |
| 8ed8f43baed3 | citeseer+noise=0.6 | gcnii | gcnii+gate | 2 | 1 |
| 67052ceb4e04 | citeseer+noise=0.6 | gcnii | gcnii+cosine | 2 | 1 |
| 0a7fd7b5a332 | citeseer+noise=0.6 | sgc | sgc+gate | 2 | 2 |
| dc636d0ab5b8 | citeseer+noise=0.6 | sgc | sgc+cosine | 2 | 2 |
| 868a17c59b8d | citeseer+noise=0.6 | appnp | appnp+gate | 2 | 2 |
| ae3dc257adb3 | citeseer+noise=0.6 | gcn | gcn+gate | 2 | 2 |
| 8cfd623c7543 | citeseer+noise=0.6 | gcnii | gcnii | 2 | 2 |
| 9ef19858da85 | citeseer+noise=0.6 | gcnii | gcnii+cosine | 2 | 2 |
| 572fa6c1fbba | citeseer+noise=0.6 | sgc | sgc+gate | 2 | 3 |
| b3fd36b27195 | citeseer+noise=0.6 | appnp | appnp+gate | 2 | 3 |
| 7d66e92208b7 | citeseer+noise=0.6 | appnp | appnp+cosine | 2 | 3 |
| 648c042e4298 | citeseer+noise=0.6 | gcn | gcn | 2 | 3 |
| c861b9ea71b7 | citeseer+noise=0.6 | gcn | gcn+gate | 2 | 3 |
| abde652fb501 | citeseer+noise=0.6 | gcn | gcn+cosine | 2 | 3 |
| b976512fb863 | citeseer+noise=0.6 | gcnii | gcnii | 2 | 3 |
| 4ca6d0b4a944 | citeseer+noise=0.6 | gcnii | gcnii+gate | 2 | 3 |
| db30d4ce9228 | citeseer+noise=0.6 | sgc | sgc | 2 | 4 |
| d2fd54e1f061 | citeseer+noise=0.6 | sgc | sgc+gate | 2 | 4 |
| 536f950ac127 | citeseer+noise=0.6 | appnp | appnp | 2 | 4 |
| eeb24c74dfb3 | citeseer+noise=0.6 | gcn | gcn | 2 | 4 |
| f89abaf76fb0 | citeseer+noise=0.6 | gcn | gcn+cosine | 2 | 4 |
| 99831a85df0a | citeseer+noise=0.6 | gcnii | gcnii+gate | 2 | 4 |
| f911122fd360 | pubmed+noise=0.2 | sgc | sgc | 2 | 0 |
| 1cd8e26298f3 | pubmed+noise=0.2 | appnp | appnp | 2 | 0 |
| 6fba2492cf95 | pubmed+noise=0.2 | appnp | appnp+gate | 2 | 0 |
| 2105d5b88658 | pubmed+noise=0.2 | appnp | appnp+cosine | 2 | 0 |
| 3e808b26435a | pubmed+noise=0.2 | gcn | gcn | 2 | 0 |
| 5375eab53126 | pubmed+noise=0.2 | gcn | gcn+gate | 2 | 0 |
| 7003eb45c3f7 | pubmed+noise=0.2 | gcn | gcn+cosine | 2 | 0 |
| 66b1a90e9ea7 | pubmed+noise=0.2 | gcnii | gcnii | 2 | 0 |
| 52c93a5eeb20 | pubmed+noise=0.2 | gcnii | gcnii+cosine | 2 | 0 |
| d5fb79a0088c | pubmed+noise=0.2 | sgc | sgc | 2 | 1 |
| 121c9e7dca64 | pubmed+noise=0.2 | sgc | sgc+cosine | 2 | 1 |
| 4a1e25de8793 | pubmed+noise=0.2 | appnp | appnp+cosine | 2 | 1 |
| 3916bbb5db00 | pubmed+noise=0.2 | gcn | gcn+gate | 2 | 1 |
| 85685f54eb9d | pubmed+noise=0.2 | gcnii | gcnii | 2 | 1 |
| 5d0575aee99e | pubmed+noise=0.2 | gcnii | gcnii+cosine | 2 | 1 |
| 5f997634dec1 | pubmed+noise=0.2 | sgc | sgc+cosine | 2 | 2 |
| 3f3198a9cc05 | pubmed+noise=0.2 | appnp | appnp | 2 | 2 |
| d4042eb99db0 | pubmed+noise=0.2 | appnp | appnp+gate | 2 | 2 |
| bb803f8a5341 | pubmed+noise=0.2 | appnp | appnp+cosine | 2 | 2 |
| fc54fdcf5b36 | pubmed+noise=0.2 | gcn | gcn | 2 | 2 |
| 6e104b4bdb47 | pubmed+noise=0.2 | gcn | gcn+gate | 2 | 2 |
| c47db9f4b08b | pubmed+noise=0.2 | gcn | gcn+cosine | 2 | 2 |
| 298843afff96 | pubmed+noise=0.2 | gcnii | gcnii+gate | 2 | 2 |
| b7fb8f5911b2 | pubmed+noise=0.2 | gcnii | gcnii+cosine | 2 | 2 |
| 7d546e8e9e6e | pubmed+noise=0.2 | sgc | sgc+gate | 2 | 3 |
| 075baeae211c | pubmed+noise=0.2 | appnp | appnp+gate | 2 | 3 |
| 448cebc0dcb2 | pubmed+noise=0.2 | gcn | gcn | 2 | 3 |
| af6940a54cf5 | pubmed+noise=0.2 | gcn | gcn+cosine | 2 | 3 |
| dfce2ebd2fd0 | pubmed+noise=0.2 | gcnii | gcnii+gate | 2 | 3 |
| 538de6655064 | pubmed+noise=0.2 | sgc | sgc+gate | 2 | 4 |
| 0a293a1428c4 | pubmed+noise=0.2 | sgc | sgc+cosine | 2 | 4 |
| e4e309108244 | pubmed+noise=0.2 | appnp | appnp | 2 | 4 |
| bfdb5f2448bd | pubmed+noise=0.2 | appnp | appnp+gate | 2 | 4 |
| cefa6427ddd5 | pubmed+noise=0.2 | appnp | appnp+cosine | 2 | 4 |
| fc86ed108523 | pubmed+noise=0.2 | gcn | gcn | 2 | 4 |
| 69838dd947ac | pubmed+noise=0.2 | gcn | gcn+gate | 2 | 4 |
| a671e5f02037 | pubmed+noise=0.2 | gcnii | gcnii | 2 | 4 |
| dee0dfac0669 | pubmed+noise=0.2 | gcnii | gcnii+gate | 2 | 4 |
| 467363d9b150 | pubmed+noise=0.4 | sgc | sgc | 2 | 0 |
| cad0e1d73ea3 | pubmed+noise=0.4 | appnp | appnp | 2 | 0 |
| 62a54742fc82 | pubmed+noise=0.4 | appnp | appnp+cosine | 2 | 0 |
| fd97fba97213 | pubmed+noise=0.4 | gcn | gcn+gate | 2 | 0 |
| 8bb804ddb8a7 | pubmed+noise=0.4 | gcnii | gcnii | 2 | 0 |
| 49924786993f | pubmed+noise=0.4 | sgc | sgc | 2 | 1 |
| 659a4e1585eb | pubmed+noise=0.4 | sgc | sgc+gate | 2 | 1 |
| 3351a0d822b6 | pubmed+noise=0.4 | sgc | sgc+cosine | 2 | 1 |
| f989c6895a08 | pubmed+noise=0.4 | appnp | appnp | 2 | 1 |
| e574061d48d3 | pubmed+noise=0.4 | appnp | appnp+gate | 2 | 1 |
| e46513e4f1aa | pubmed+noise=0.4 | appnp | appnp+cosine | 2 | 1 |
| f6dd81ad0850 | pubmed+noise=0.4 | gcn | gcn | 2 | 1 |
| 5dbbdd758750 | pubmed+noise=0.4 | gcn | gcn+cosine | 2 | 1 |
| b0b3a8348819 | pubmed+noise=0.4 | gcnii | gcnii | 2 | 1 |
| 2639c690bde9 | pubmed+noise=0.4 | gcnii | gcnii+cosine | 2 | 1 |
| 3cd3bbe1b53a | pubmed+noise=0.4 | sgc | sgc+cosine | 2 | 2 |
| 5afa9499cd02 | pubmed+noise=0.4 | appnp | appnp+gate | 2 | 2 |
| 6b68f9c51743 | pubmed+noise=0.4 | gcn | gcn | 2 | 2 |
| 398bb9bcc2bc | pubmed+noise=0.4 | gcn | gcn+cosine | 2 | 2 |
| 47498caf2527 | pubmed+noise=0.4 | gcnii | gcnii+cosine | 2 | 2 |
| 702358172dd3 | pubmed+noise=0.4 | sgc | sgc | 2 | 3 |
| 7e3601218ff6 | pubmed+noise=0.4 | sgc | sgc+gate | 2 | 3 |
| f53fa8286cdd | pubmed+noise=0.4 | sgc | sgc+cosine | 2 | 3 |
| 48c79d773c90 | pubmed+noise=0.4 | appnp | appnp | 2 | 3 |
| 25cf3f3f9725 | pubmed+noise=0.4 | appnp | appnp+gate | 2 | 3 |
| 72fbcac8c2c3 | pubmed+noise=0.4 | appnp | appnp+cosine | 2 | 3 |
| 2044ac89f724 | pubmed+noise=0.4 | gcn | gcn+gate | 2 | 3 |
| 0f27ef558a90 | pubmed+noise=0.4 | gcn | gcn+cosine | 2 | 3 |
| b85586f64334 | pubmed+noise=0.4 | gcnii | gcnii+gate | 2 | 3 |
| 6935b8b570d0 | pubmed+noise=0.4 | sgc | sgc+gate | 2 | 4 |
| 8b5f432308e8 | pubmed+noise=0.4 | appnp | appnp | 2 | 4 |
| 764b38adb782 | pubmed+noise=0.4 | appnp | appnp+cosine | 2 | 4 |
| 6ea60e2b605d | pubmed+noise=0.4 | gcn | gcn+gate | 2 | 4 |
| 214cea41c233 | pubmed+noise=0.4 | gcnii | gcnii+gate | 2 | 4 |
| 330d833a291b | pubmed+noise=0.4 | gcnii | gcnii+cosine | 2 | 4 |
| 054de6986726 | pubmed+noise=0.6 | sgc | sgc | 2 | 0 |
| 5cdf3483796c | pubmed+noise=0.6 | sgc | sgc+gate | 2 | 0 |
| 3fadaeef7254 | pubmed+noise=0.6 | sgc | sgc+cosine | 2 | 0 |
| 16ead76401f4 | pubmed+noise=0.6 | appnp | appnp | 2 | 0 |
| f9698e250ba5 | pubmed+noise=0.6 | appnp | appnp+gate | 2 | 0 |
| 74ebc30c7c48 | pubmed+noise=0.6 | gcn | gcn | 2 | 0 |
| 1d22d941eb3f | pubmed+noise=0.6 | gcn | gcn+gate | 2 | 0 |
| dfc9201259c1 | pubmed+noise=0.6 | gcnii | gcnii | 2 | 0 |
| 93e53ae7da50 | pubmed+noise=0.6 | sgc | sgc | 2 | 1 |
| ceb9854cf75b | pubmed+noise=0.6 | sgc | sgc+cosine | 2 | 1 |
| fa77341fd157 | pubmed+noise=0.6 | appnp | appnp+gate | 2 | 1 |
| a9175df88777 | pubmed+noise=0.6 | gcn | gcn | 2 | 1 |
| 72f29e8578a3 | pubmed+noise=0.6 | gcnii | gcnii | 2 | 1 |
| 080d331a1718 | pubmed+noise=0.6 | gcnii | gcnii+gate | 2 | 1 |
| d61bb178f9aa | pubmed+noise=0.6 | gcnii | gcnii+cosine | 2 | 1 |
| de8d0825860a | pubmed+noise=0.6 | sgc | sgc | 2 | 2 |
| 79f3ca4f7e6b | pubmed+noise=0.6 | sgc | sgc+gate | 2 | 2 |
| f47ad8aa7513 | pubmed+noise=0.6 | sgc | sgc+cosine | 2 | 2 |
| c2a2f6d9e057 | pubmed+noise=0.6 | appnp | appnp | 2 | 2 |
| a530823a61cb | pubmed+noise=0.6 | appnp | appnp+cosine | 2 | 2 |
| a085c9c0e775 | pubmed+noise=0.6 | gcn | gcn | 2 | 2 |
| 692739fe5257 | pubmed+noise=0.6 | gcn | gcn+cosine | 2 | 2 |
| e8af3ae41e25 | pubmed+noise=0.6 | gcnii | gcnii+cosine | 2 | 2 |
| ead7153fc892 | pubmed+noise=0.6 | sgc | sgc+gate | 2 | 3 |
| bba765ca3fe5 | pubmed+noise=0.6 | appnp | appnp | 2 | 3 |
| 8c62193ce5a9 | pubmed+noise=0.6 | appnp | appnp+cosine | 2 | 3 |
| 667325943731 | pubmed+noise=0.6 | gcn | gcn+cosine | 2 | 3 |
| cd2b8da611f9 | pubmed+noise=0.6 | gcnii | gcnii | 2 | 3 |
| dfa6f26279c0 | pubmed+noise=0.6 | gcnii | gcnii+gate | 2 | 3 |
| f0ec9cf35902 | pubmed+noise=0.6 | gcnii | gcnii+cosine | 2 | 3 |
| 017e9e20fa21 | pubmed+noise=0.6 | sgc | sgc | 2 | 4 |
| 6ec035fa98aa | pubmed+noise=0.6 | sgc | sgc+gate | 2 | 4 |
| 62e0b66d979e | pubmed+noise=0.6 | sgc | sgc+cosine | 2 | 4 |
| 99a26f1aea70 | pubmed+noise=0.6 | appnp | appnp+gate | 2 | 4 |
| 937422c57b1e | pubmed+noise=0.6 | appnp | appnp+cosine | 2 | 4 |
| 8154b8369750 | pubmed+noise=0.6 | gcn | gcn+gate | 2 | 4 |
| e15f35877e6f | pubmed+noise=0.6 | gcnii | gcnii+gate | 2 | 4 |
| e229a1a70cff | photo+noise=0.2 | sgc | sgc | 2 | 0 |
| 52902b620de4 | photo+noise=0.2 | sgc | sgc+cosine | 2 | 0 |
| 86ce71d61cc2 | photo+noise=0.2 | appnp | appnp+gate | 2 | 0 |
| ac28fcca0b71 | photo+noise=0.2 | gcn | gcn+gate | 2 | 0 |
| 64774b68f013 | photo+noise=0.2 | gcn | gcn+cosine | 2 | 0 |
| d7133494fac1 | photo+noise=0.2 | gcnii | gcnii | 2 | 0 |
| f4740c36135b | photo+noise=0.2 | gcnii | gcnii+gate | 2 | 0 |
| c937006c7c7a | photo+noise=0.2 | gcnii | gcnii+cosine | 2 | 0 |
| 2477add29102 | photo+noise=0.2 | sgc | sgc | 2 | 1 |
| b4c5d4b2eb47 | photo+noise=0.2 | sgc | sgc+gate | 2 | 1 |
| 4e06de1fb3f6 | photo+noise=0.2 | appnp | appnp | 2 | 1 |
| 031c47a710f9 | photo+noise=0.2 | appnp | appnp+gate | 2 | 1 |
| 3e57c92351ab | photo+noise=0.2 | gcn | gcn | 2 | 1 |
| 6f8ff59cc54d | photo+noise=0.2 | gcnii | gcnii | 2 | 1 |
| 1e5375115203 | photo+noise=0.2 | gcnii | gcnii+cosine | 2 | 1 |
| b8209188bce3 | photo+noise=0.2 | sgc | sgc+gate | 2 | 2 |
| b8c7c4d969ef | photo+noise=0.2 | appnp | appnp | 2 | 2 |
| ec30505858e6 | photo+noise=0.2 | gcn | gcn | 2 | 2 |
| c82e6380a587 | photo+noise=0.2 | gcn | gcn+gate | 2 | 2 |
| ab852e9e6191 | photo+noise=0.2 | gcn | gcn+cosine | 2 | 2 |
| e224882a7220 | photo+noise=0.2 | gcnii | gcnii | 2 | 2 |
| c2f97b3b109a | photo+noise=0.2 | gcnii | gcnii+gate | 2 | 2 |
| 39ac6756c120 | photo+noise=0.2 | gcnii | gcnii+cosine | 2 | 2 |
| 7d40a0b32ff1 | photo+noise=0.2 | sgc | sgc | 2 | 3 |
| e7eb25384c71 | photo+noise=0.2 | sgc | sgc+cosine | 2 | 3 |
| fcc7d07ced71 | photo+noise=0.2 | appnp | appnp | 2 | 3 |
| 8e9609d3a392 | photo+noise=0.2 | appnp | appnp+cosine | 2 | 3 |
| 00e2feacae8e | photo+noise=0.2 | gcn | gcn+cosine | 2 | 3 |
| c83741dec76d | photo+noise=0.2 | gcnii | gcnii+gate | 2 | 3 |
| f383d3ca4f1e | photo+noise=0.2 | sgc | sgc | 2 | 4 |
| cdf690f013c8 | photo+noise=0.2 | sgc | sgc+cosine | 2 | 4 |
| dd73d1ad251c | photo+noise=0.2 | appnp | appnp+cosine | 2 | 4 |
| 96fd00b5dc18 | photo+noise=0.2 | gcn | gcn | 2 | 4 |
| 9a1e66e33c73 | photo+noise=0.2 | gcn | gcn+gate | 2 | 4 |
| 6d517a6191a3 | photo+noise=0.2 | gcn | gcn+cosine | 2 | 4 |
| 3b7913747e49 | photo+noise=0.2 | gcnii | gcnii | 2 | 4 |
| 7f6b72bf91df | photo+noise=0.2 | gcnii | gcnii+gate | 2 | 4 |
| 7602e2727eb9 | photo+noise=0.2 | gcnii | gcnii+cosine | 2 | 4 |
| d5f0b35a9a65 | photo+noise=0.4 | sgc | sgc+gate | 2 | 0 |
| 5aa8367b5e6a | photo+noise=0.4 | sgc | sgc+cosine | 2 | 0 |
| 688f9c500909 | photo+noise=0.4 | appnp | appnp+gate | 2 | 0 |
| 356ff577a0c4 | photo+noise=0.4 | gcn | gcn+gate | 2 | 0 |
| 6c663a31e1a9 | photo+noise=0.4 | gcnii | gcnii | 2 | 0 |
| 4c69b65eb760 | photo+noise=0.4 | gcnii | gcnii+cosine | 2 | 0 |
| 8632179daddf | photo+noise=0.4 | sgc | sgc+gate | 2 | 1 |
| b48eb05f3498 | photo+noise=0.4 | appnp | appnp+gate | 2 | 1 |
| 58cef2049228 | photo+noise=0.4 | appnp | appnp+cosine | 2 | 1 |
| 3b64700e5ae4 | photo+noise=0.4 | gcn | gcn | 2 | 1 |
| 7d3ab0b68e97 | photo+noise=0.4 | gcn | gcn+gate | 2 | 1 |
| ebd2e82943ef | photo+noise=0.4 | gcn | gcn+cosine | 2 | 1 |
| a7386031c8e9 | photo+noise=0.4 | gcnii | gcnii | 2 | 1 |
| 36d3050d5cea | photo+noise=0.4 | gcnii | gcnii+gate | 2 | 1 |
| b4d022674f60 | photo+noise=0.4 | sgc | sgc | 2 | 2 |
| 8d189dd0517a | photo+noise=0.4 | sgc | sgc+gate | 2 | 2 |
| 2172c7499eb8 | photo+noise=0.4 | appnp | appnp | 2 | 2 |
| e454a64af736 | photo+noise=0.4 | gcn | gcn | 2 | 2 |
| a3372c58a580 | photo+noise=0.4 | gcn | gcn+cosine | 2 | 2 |
| 2a3c59ba7205 | photo+noise=0.4 | gcnii | gcnii+gate | 2 | 2 |
| 30c781b36260 | photo+noise=0.4 | sgc | sgc | 2 | 3 |
| d66a9c10623f | photo+noise=0.4 | appnp | appnp | 2 | 3 |
| b3a6c54b91ec | photo+noise=0.4 | appnp | appnp+gate | 2 | 3 |
| c3c8555b011a | photo+noise=0.4 | appnp | appnp+cosine | 2 | 3 |
| e523a7b19f3d | photo+noise=0.4 | gcn | gcn | 2 | 3 |
| 185252d2b254 | photo+noise=0.4 | gcn | gcn+gate | 2 | 3 |
| 7affabe9eb88 | photo+noise=0.4 | gcn | gcn+cosine | 2 | 3 |
| c059ab5242b7 | photo+noise=0.4 | gcnii | gcnii | 2 | 3 |
| add9b60633b8 | photo+noise=0.4 | gcnii | gcnii+cosine | 2 | 3 |
| 86ba5e18b2b2 | photo+noise=0.4 | sgc | sgc | 2 | 4 |
| 925f8ffeb767 | photo+noise=0.4 | sgc | sgc+cosine | 2 | 4 |
| 396ee9c0b1e7 | photo+noise=0.4 | appnp | appnp+cosine | 2 | 4 |
| 7f52770887e2 | photo+noise=0.4 | gcn | gcn+gate | 2 | 4 |
| 93a126c7d068 | photo+noise=0.4 | gcnii | gcnii | 2 | 4 |
| 1bbbb78d53f5 | photo+noise=0.4 | gcnii | gcnii+cosine | 2 | 4 |
| e8aabaf8cf1f | photo+noise=0.6 | sgc | sgc+cosine | 2 | 0 |
| b2b43251bdd4 | photo+noise=0.6 | appnp | appnp | 2 | 0 |
| 6ecf6be05900 | photo+noise=0.6 | appnp | appnp+gate | 2 | 0 |
| 48fb239801b9 | photo+noise=0.6 | appnp | appnp+cosine | 2 | 0 |
| b551c351277c | photo+noise=0.6 | gcn | gcn | 2 | 0 |
| 58524dc6a1d5 | photo+noise=0.6 | gcn | gcn+gate | 2 | 0 |
| 6022c873fe3e | photo+noise=0.6 | gcn | gcn+cosine | 2 | 0 |
| 3270325b0cf0 | photo+noise=0.6 | gcnii | gcnii+gate | 2 | 0 |
| bf232450c042 | photo+noise=0.6 | gcnii | gcnii+cosine | 2 | 0 |
| 99450667a04e | photo+noise=0.6 | sgc | sgc+gate | 2 | 1 |
| 16e9e22fa7c5 | photo+noise=0.6 | appnp | appnp+gate | 2 | 1 |
| 164c7e0ea012 | photo+noise=0.6 | gcn | gcn | 2 | 1 |
| aba2c6b95d05 | photo+noise=0.6 | gcn | gcn+cosine | 2 | 1 |
| faf627c8452f | photo+noise=0.6 | gcnii | gcnii+gate | 2 | 1 |
| 9a5c92b26a5e | photo+noise=0.6 | sgc | sgc+gate | 2 | 2 |
| 0366b8001c1f | photo+noise=0.6 | sgc | sgc+cosine | 2 | 2 |
| 7f4ebc696052 | photo+noise=0.6 | appnp | appnp | 2 | 2 |
| 39f70990192b | photo+noise=0.6 | appnp | appnp+gate | 2 | 2 |
| 0315be7fddbd | photo+noise=0.6 | appnp | appnp+cosine | 2 | 2 |
| eac68376462e | photo+noise=0.6 | gcn | gcn | 2 | 2 |
| aff031fa990d | photo+noise=0.6 | gcn | gcn+gate | 2 | 2 |
| 2678e6e14c53 | photo+noise=0.6 | gcnii | gcnii | 2 | 2 |
| 37636e5f56a7 | photo+noise=0.6 | gcnii | gcnii+gate | 2 | 2 |
| d1a430704802 | photo+noise=0.6 | sgc | sgc | 2 | 3 |
| f9b5db9e5fce | photo+noise=0.6 | appnp | appnp | 2 | 3 |
| 443d0b40acd2 | photo+noise=0.6 | appnp | appnp+cosine | 2 | 3 |
| 1e244203ed14 | photo+noise=0.6 | gcn | gcn+gate | 2 | 3 |
| b957f72648f6 | photo+noise=0.6 | gcnii | gcnii | 2 | 3 |
| bd1da516c4eb | photo+noise=0.6 | sgc | sgc | 2 | 4 |
| d9eb44e8be90 | photo+noise=0.6 | sgc | sgc+gate | 2 | 4 |
| 769109e764bd | photo+noise=0.6 | sgc | sgc+cosine | 2 | 4 |
| 18794ee411f3 | photo+noise=0.6 | appnp | appnp | 2 | 4 |
| c706f0fc7d18 | photo+noise=0.6 | appnp | appnp+gate | 2 | 4 |
| afd5c63902b7 | photo+noise=0.6 | appnp | appnp+cosine | 2 | 4 |
| 94f2f1016022 | photo+noise=0.6 | gcn | gcn | 2 | 4 |
| 2b1fb5a923cb | photo+noise=0.6 | gcn | gcn+cosine | 2 | 4 |
| b0dcbd479a08 | photo+noise=0.6 | gcnii | gcnii | 2 | 4 |
| 7762c22814a6 | photo+noise=0.6 | gcnii | gcnii+cosine | 2 | 4 |
