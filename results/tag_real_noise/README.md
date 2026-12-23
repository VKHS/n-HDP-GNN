# tag_real_noise

Sweep `configs/tag_real_noise.toml`: 720 runs expected, 534 completed, 0 failed, 186 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: c4bcf353559642c3745a092f3bb9ccd325887982

## test (accuracy in %)

**test**

| tag | citeseer+noise=0.2 | citeseer+noise=0.4 | citeseer+noise=0.6 | cora+noise=0.2 | cora+noise=0.4 | cora+noise=0.6 | photo+noise=0.2 | photo+noise=0.4 | photo+noise=0.6 | pubmed+noise=0.2 | pubmed+noise=0.4 | pubmed+noise=0.6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| appnp | 63.25 ± 2.05 (n=4) | 57.55 ± 1.95 (n=4) | 52.12 ± 2.19 (n=5) | 76.82 ± 1.16 (n=5) | 73.07 ± 1.17 (n=3) | 68.37 ± 1.60 (n=3) | 87.68 ± 1.45 (n=5) | 84.58 ± 1.94 (n=4) | 83.03 ± 12.88 (n=2) | 74.50 ± 7.62 (n=2) | 72.27 ± 2.79 (n=3) | 70.17 ± 2.43 (n=4) |
| appnp+cosine | 65.20 ± 2.24 (n=4) | 62.14 ± 1.77 (n=5) | 58.57 ± 4.93 (n=3) | 77.38 ± 0.53 (n=4) | 74.90 ± 0.00 (n=2) | 72.15 ± 0.64 (n=4) | 88.21 ± 2.46 (n=4) | 86.13 ± 1.33 (n=3) | 82.89 ± 7.10 (n=3) | 74.70 ± 10.16 (n=2) | 74.52 ± 2.28 (n=4) | 73.66 ± 1.26 (n=5) |
| appnp+gate | 64.33 ± 0.77 (n=4) | 60.06 ± 1.74 (n=5) | 56.47 ± 1.48 (n=4) | 75.32 ± 0.98 (n=5) | 73.35 ± 1.91 (n=2) | 68.23 ± 2.31 (n=3) | 87.95 ± 1.43 (n=5) | 85.61 ± 2.86 (n=3) | 82.67 ± 30.75 (n=2) | 73.00 ± 3.81 (n=2) | 71.45 ± 1.78 (n=4) | 71.00 ± 1.45 (n=4) |
| gcn | 63.52 ± 3.01 (n=5) | 56.67 ± 3.85 (n=4) | 50.17 ± 5.59 (n=3) | 75.83 ± 7.82 (n=3) | 70.45 ± 0.64 (n=2) | 63.90 ± 1.23 (n=4) | 82.41 ± 8.29 (n=3) | 78.83 ± 2.02 (n=3) | 71.76 ± 0.60 (n=4) | 73.87 ± 1.65 (n=3) | 69.92 ± 2.33 (n=4) | 66.30 ± 1.98 (n=5) |
| gcn+cosine | 64.86 ± 1.70 (n=5) | 61.45 ± 13.34 (n=2) | 57.07 ± 1.80 (n=3) | 77.23 ± 1.03 (n=3) | 74.67 ± 1.17 (n=4) | 68.70 ± 3.22 (n=4) | 87.48 ± 4.57 (n=2) | 83.36 ± 2.06 (n=4) | 78.73 ± 3.91 (n=4) | 75.05 ± 1.44 (n=4) | 73.18 ± 1.31 (n=5) | 71.08 ± 1.82 (n=4) |
| gcn+gate | 64.76 ± 3.12 (n=5) | 60.60 ± 1.97 (n=3) | 54.67 ± 2.31 (n=3) | 75.97 ± 2.01 (n=3) | 72.87 ± 1.03 (n=3) | 66.20 ± 4.00 (n=4) | 86.66 ± 4.16 (n=2) | 81.69 ± 3.42 (n=3) | 76.23 ± 2.72 (n=4) | 72.97 ± 1.40 (n=4) | 70.82 ± 0.93 (n=4) | 67.52 ± 1.42 (n=5) |
| gcnii | 55.97 ± 1.31 (n=4) | 49.25 ± 29.86 (n=2) | 45.25 ± 3.69 (n=4) | 71.77 ± 1.00 (n=3) | 65.15 ± 2.29 (n=4) | 58.04 ± 2.22 (n=5) | 81.43 ± 12.47 (n=2) | 73.97 ± 3.57 (n=4) | 66.34 ± 2.13 (n=5) | 73.15 ± 0.92 (n=4) | 69.60 ± 1.10 (n=5) | 68.23 ± 4.36 (n=3) |
| gcnii+cosine | 59.17 ± 2.79 (n=3) | 54.33 ± 7.54 (n=3) | 51.80 ± 7.24 (n=4) | 72.52 ± 1.84 (n=4) | 69.36 ± 2.20 (n=5) | 63.90 ± 1.87 (n=4) | 86.05 ± 1.67 (n=4) | 83.16 ± 2.59 (n=4) | 74.75 ± 6.36 (n=5) | 74.78 ± 0.87 (n=5) | 73.53 ± 1.65 (n=3) | 71.90 ± 4.35 (n=3) |
| gcnii+gate | 57.07 ± 2.01 (n=3) | 54.40 ± 25.41 (n=2) | 50.98 ± 2.60 (n=4) | 71.78 ± 0.67 (n=4) | 66.75 ± 3.86 (n=4) | 61.78 ± 2.21 (n=5) | 84.13 ± 3.34 (n=3) | 79.50 ± 2.57 (n=4) | 74.14 ± 4.21 (n=5) | 72.86 ± 0.90 (n=5) | 71.45 ± 0.92 (n=4) | 67.90 ± 5.31 (n=3) |
| sgc | 61.30 ± 1.27 (n=2) | 54.33 ± 4.41 (n=4) | 46.55 ± 2.92 (n=4) | 70.05 ± 3.73 (n=4) | 66.56 ± 2.16 (n=5) | 55.43 ± 2.04 (n=4) | 57.96 ± 10.48 (n=4) | 51.54 ± 5.71 (n=5) | 48.36 ± 5.07 (n=4) | 71.78 ± 2.09 (n=5) | 66.57 ± 6.78 (n=3) | 62.65 ± 1.91 (n=2) |
| sgc+cosine | 62.70 ± 0.25 (n=3) | 59.17 ± 3.30 (n=4) | 54.70 ± 1.64 (n=5) | 72.20 ± 1.55 (n=5) | 69.30 ± 0.47 (n=4) | 64.53 ± 3.66 (n=3) | 65.58 ± 10.09 (n=4) | 58.22 ± 7.74 (n=5) | 51.47 ± 55.68 (n=2) | 72.47 ± 3.53 (n=3) | 71.37 ± 0.63 (n=3) | 67.38 ± 2.06 (n=4) |
| sgc+gate | 63.35 ± 31.13 (n=2) | 57.55 ± 2.31 (n=4) | 52.44 ± 0.87 (n=5) | 70.52 ± 0.86 (n=4) | 66.78 ± 2.10 (n=5) | 58.60 ± 2.17 (n=3) | 65.78 ± 6.90 (n=4) | 59.96 ± 8.21 (n=5) | 52.08 ± 19.66 (n=3) | 70.58 ± 1.89 (n=4) | 69.33 ± 1.65 (n=3) | 64.23 ± 2.91 (n=3) |

## test_macro_f1 (macro-F1 in %)

**test_macro_f1**

| tag | citeseer+noise=0.2 | citeseer+noise=0.4 | citeseer+noise=0.6 | cora+noise=0.2 | cora+noise=0.4 | cora+noise=0.6 | photo+noise=0.2 | photo+noise=0.4 | photo+noise=0.6 | pubmed+noise=0.2 | pubmed+noise=0.4 | pubmed+noise=0.6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| appnp | 60.54 ± 1.14 (n=4) | 55.38 ± 2.24 (n=4) | 50.11 ± 1.77 (n=5) | 75.72 ± 1.23 (n=5) | 72.06 ± 1.07 (n=3) | 67.00 ± 1.93 (n=3) | 86.52 ± 0.96 (n=5) | 83.54 ± 2.04 (n=4) | 81.95 ± 13.09 (n=2) | 74.38 ± 6.48 (n=2) | 72.24 ± 3.14 (n=3) | 70.17 ± 2.20 (n=4) |
| appnp+cosine | 62.43 ± 1.99 (n=4) | 59.85 ± 1.76 (n=5) | 56.26 ± 3.17 (n=3) | 76.07 ± 0.73 (n=4) | 73.56 ± 2.29 (n=2) | 70.52 ± 0.52 (n=4) | 87.17 ± 1.63 (n=4) | 85.35 ± 2.38 (n=3) | 81.91 ± 7.09 (n=3) | 74.88 ± 8.41 (n=2) | 74.72 ± 1.99 (n=4) | 73.78 ± 0.99 (n=5) |
| appnp+gate | 61.61 ± 0.49 (n=4) | 57.74 ± 1.61 (n=5) | 54.17 ± 0.87 (n=4) | 74.03 ± 0.75 (n=5) | 71.82 ± 1.03 (n=2) | 66.80 ± 2.97 (n=3) | 86.84 ± 1.34 (n=5) | 84.59 ± 4.17 (n=3) | 81.26 ± 31.26 (n=2) | 72.84 ± 0.53 (n=2) | 71.59 ± 1.78 (n=4) | 71.23 ± 1.45 (n=4) |
| gcn | 60.53 ± 1.72 (n=5) | 54.39 ± 3.39 (n=4) | 47.95 ± 5.88 (n=3) | 74.97 ± 6.84 (n=3) | 69.87 ± 0.79 (n=2) | 62.97 ± 1.97 (n=4) | 80.84 ± 7.72 (n=3) | 77.56 ± 1.81 (n=3) | 70.02 ± 1.19 (n=4) | 73.38 ± 2.06 (n=3) | 69.52 ± 2.07 (n=4) | 66.02 ± 1.80 (n=5) |
| gcn+cosine | 61.99 ± 0.83 (n=5) | 59.06 ± 5.23 (n=2) | 54.00 ± 4.30 (n=3) | 75.79 ± 1.33 (n=3) | 73.08 ± 1.49 (n=4) | 67.54 ± 4.73 (n=4) | 86.03 ± 4.39 (n=2) | 82.06 ± 1.79 (n=4) | 77.39 ± 3.36 (n=4) | 75.15 ± 1.37 (n=4) | 73.29 ± 1.07 (n=5) | 71.09 ± 1.58 (n=4) |
| gcn+gate | 61.79 ± 2.00 (n=5) | 58.13 ± 2.59 (n=3) | 51.83 ± 2.13 (n=3) | 74.59 ± 2.36 (n=3) | 71.59 ± 2.14 (n=3) | 65.08 ± 3.60 (n=4) | 85.15 ± 4.04 (n=2) | 80.30 ± 3.97 (n=3) | 75.05 ± 2.64 (n=4) | 72.86 ± 1.36 (n=4) | 70.87 ± 0.86 (n=4) | 67.54 ± 1.34 (n=5) |
| gcnii | 53.78 ± 0.90 (n=4) | 47.46 ± 18.80 (n=2) | 42.17 ± 2.41 (n=4) | 70.48 ± 4.52 (n=3) | 63.89 ± 1.85 (n=4) | 55.33 ± 2.84 (n=5) | 80.18 ± 8.23 (n=2) | 73.59 ± 2.86 (n=4) | 65.69 ± 1.52 (n=5) | 72.92 ± 1.16 (n=4) | 69.55 ± 1.17 (n=5) | 68.00 ± 4.18 (n=3) |
| gcnii+cosine | 56.43 ± 0.92 (n=3) | 52.26 ± 5.26 (n=3) | 49.27 ± 7.41 (n=4) | 71.14 ± 3.13 (n=4) | 68.10 ± 2.30 (n=5) | 62.83 ± 1.60 (n=4) | 84.74 ± 1.41 (n=4) | 81.70 ± 2.18 (n=4) | 74.00 ± 5.62 (n=5) | 75.13 ± 0.83 (n=5) | 73.76 ± 1.30 (n=3) | 72.22 ± 4.03 (n=3) |
| gcnii+gate | 54.85 ± 2.69 (n=3) | 52.08 ± 14.64 (n=2) | 48.23 ± 2.29 (n=4) | 70.61 ± 1.49 (n=4) | 65.21 ± 2.89 (n=4) | 60.04 ± 1.99 (n=5) | 82.81 ± 3.59 (n=3) | 78.15 ± 2.37 (n=4) | 73.01 ± 4.16 (n=5) | 73.00 ± 1.11 (n=5) | 71.56 ± 0.66 (n=4) | 68.37 ± 3.59 (n=3) |
| sgc | 56.66 ± 15.09 (n=2) | 51.00 ± 6.15 (n=4) | 42.77 ± 2.91 (n=4) | 69.51 ± 3.14 (n=4) | 65.35 ± 2.70 (n=5) | 54.02 ± 1.59 (n=4) | 59.79 ± 7.54 (n=4) | 52.49 ± 6.54 (n=5) | 48.09 ± 5.49 (n=4) | 71.39 ± 1.72 (n=5) | 66.50 ± 6.49 (n=3) | 62.68 ± 0.24 (n=2) |
| sgc+cosine | 59.43 ± 1.19 (n=3) | 55.67 ± 4.25 (n=4) | 51.78 ± 1.72 (n=5) | 71.02 ± 1.98 (n=5) | 68.27 ± 0.40 (n=4) | 62.74 ± 5.30 (n=3) | 67.73 ± 7.06 (n=4) | 60.69 ± 6.08 (n=5) | 53.85 ± 26.91 (n=2) | 72.51 ± 3.01 (n=3) | 71.43 ± 0.44 (n=3) | 67.81 ± 1.68 (n=4) |
| sgc+gate | 58.85 ± 11.80 (n=2) | 54.63 ± 2.12 (n=4) | 49.65 ± 0.91 (n=5) | 69.21 ± 2.08 (n=4) | 65.38 ± 2.35 (n=5) | 57.38 ± 6.49 (n=3) | 66.72 ± 6.30 (n=4) | 61.27 ± 6.97 (n=5) | 52.86 ± 19.87 (n=3) | 70.62 ± 1.81 (n=4) | 69.24 ± 2.44 (n=3) | 64.50 ± 2.36 (n=3) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 235a5d45290e | cora+noise=0.2 | sgc | sgc+gate | 2 | 1 |
| 72f61f5cbce5 | cora+noise=0.2 | gcn | gcn | 2 | 1 |
| 9c06376d44ee | cora+noise=0.2 | gcn | gcn+gate | 2 | 1 |
| 782e907f5252 | cora+noise=0.2 | gcn | gcn+cosine | 2 | 1 |
| 8f97aeb65c9c | cora+noise=0.2 | gcnii | gcnii | 2 | 1 |
| 751e1df579b9 | cora+noise=0.2 | gcnii | gcnii+gate | 2 | 1 |
| 24c2e6569e0e | cora+noise=0.2 | sgc | sgc | 2 | 3 |
| 8d3a54a4f248 | cora+noise=0.2 | appnp | appnp+cosine | 2 | 3 |
| 5a8f8bcb9df4 | cora+noise=0.2 | gcn | gcn | 2 | 3 |
| 3d4a42fb7fe0 | cora+noise=0.2 | gcn | gcn+gate | 2 | 3 |
| fbb3ce3356e9 | cora+noise=0.2 | gcn | gcn+cosine | 2 | 3 |
| bcc68b6e720c | cora+noise=0.2 | gcnii | gcnii | 2 | 3 |
| 0d17ec35d4ee | cora+noise=0.2 | gcnii | gcnii+cosine | 2 | 4 |
| 63f461545fa8 | cora+noise=0.4 | appnp | appnp+gate | 2 | 0 |
| 60ffca18567b | cora+noise=0.4 | appnp | appnp+cosine | 2 | 0 |
| 6fe8b42483bc | cora+noise=0.4 | gcn | gcn | 2 | 0 |
| 4e0dd481d353 | cora+noise=0.4 | gcn | gcn+gate | 2 | 0 |
| 363ce22beb85 | cora+noise=0.4 | gcn | gcn+cosine | 2 | 0 |
| a2feddf38827 | cora+noise=0.4 | gcnii | gcnii+gate | 2 | 1 |
| caa72d9a73b8 | cora+noise=0.4 | appnp | appnp | 2 | 2 |
| 80fff58f1e54 | cora+noise=0.4 | appnp | appnp+gate | 2 | 2 |
| f8b67d95053d | cora+noise=0.4 | appnp | appnp+cosine | 2 | 2 |
| 68058da49be2 | cora+noise=0.4 | gcn | gcn | 2 | 2 |
| 5ba7a38106d5 | cora+noise=0.4 | gcn | gcn+gate | 2 | 2 |
| 85f26b234dd7 | cora+noise=0.4 | gcnii | gcnii | 2 | 3 |
| 3814316c3f06 | cora+noise=0.4 | sgc | sgc+cosine | 2 | 4 |
| 195886dd5db3 | cora+noise=0.4 | appnp | appnp | 2 | 4 |
| 2ccd9ac391bd | cora+noise=0.4 | appnp | appnp+gate | 2 | 4 |
| 3607c96ca5f4 | cora+noise=0.4 | appnp | appnp+cosine | 2 | 4 |
| e88525289264 | cora+noise=0.4 | gcn | gcn | 2 | 4 |
| 7dafa8c1a5b6 | cora+noise=0.6 | gcn | gcn+cosine | 2 | 0 |
| f5008c94dd4d | cora+noise=0.6 | sgc | sgc+gate | 2 | 1 |
| 6072c080abfd | cora+noise=0.6 | sgc | sgc+cosine | 2 | 1 |
| df87505be529 | cora+noise=0.6 | appnp | appnp | 2 | 1 |
| 4dfce809d55e | cora+noise=0.6 | appnp | appnp+gate | 2 | 1 |
| 97cdbe677715 | cora+noise=0.6 | appnp | appnp+cosine | 2 | 1 |
| 84c623e6534f | cora+noise=0.6 | gcn | gcn+gate | 2 | 2 |
| f9c2cc4e26e1 | cora+noise=0.6 | sgc | sgc | 2 | 3 |
| afe9933641d0 | cora+noise=0.6 | sgc | sgc+gate | 2 | 3 |
| 3c5638f52f9f | cora+noise=0.6 | sgc | sgc+cosine | 2 | 3 |
| 02ef84baed25 | cora+noise=0.6 | appnp | appnp | 2 | 3 |
| a552aa4dc849 | cora+noise=0.6 | appnp | appnp+gate | 2 | 3 |
| f56af77091fd | cora+noise=0.6 | gcn | gcn | 2 | 4 |
| 696640b15ce7 | cora+noise=0.6 | gcnii | gcnii+cosine | 2 | 4 |
| 9693e7e9ec1c | citeseer+noise=0.2 | sgc | sgc | 2 | 0 |
| ae05c728881e | citeseer+noise=0.2 | sgc | sgc+gate | 2 | 0 |
| 03ea731bee4d | citeseer+noise=0.2 | sgc | sgc+cosine | 2 | 0 |
| 379731945abc | citeseer+noise=0.2 | appnp | appnp | 2 | 0 |
| 813ac985a158 | citeseer+noise=0.2 | appnp | appnp+cosine | 2 | 1 |
| a3ca4b0c925f | citeseer+noise=0.2 | gcnii | gcnii+gate | 2 | 1 |
| a958ed56c711 | citeseer+noise=0.2 | gcnii | gcnii+cosine | 2 | 1 |
| b3a0a0a4f8da | citeseer+noise=0.2 | sgc | sgc | 2 | 2 |
| fac9b5f0c680 | citeseer+noise=0.2 | sgc | sgc+gate | 2 | 2 |
| 9136d1d5dd74 | citeseer+noise=0.2 | sgc | sgc+cosine | 2 | 2 |
| 61b764d76e9f | citeseer+noise=0.2 | appnp | appnp+gate | 2 | 3 |
| d36afa549ca3 | citeseer+noise=0.2 | gcnii | gcnii | 2 | 3 |
| b70c8bbf1d4a | citeseer+noise=0.2 | gcnii | gcnii+gate | 2 | 3 |
| 1b7a889ec9d7 | citeseer+noise=0.2 | gcnii | gcnii+cosine | 2 | 3 |
| 91b6ee7af9d1 | citeseer+noise=0.2 | sgc | sgc | 2 | 4 |
| 334d02ca3ddd | citeseer+noise=0.2 | sgc | sgc+gate | 2 | 4 |
| a51c3b8e8af3 | citeseer+noise=0.4 | appnp | appnp | 2 | 0 |
| ecb7401ce51c | citeseer+noise=0.4 | gcn | gcn+cosine | 2 | 0 |
| 796f5383ee48 | citeseer+noise=0.4 | gcnii | gcnii | 2 | 0 |
| 0354f71b43da | citeseer+noise=0.4 | gcnii | gcnii+gate | 2 | 0 |
| b48efb84c171 | citeseer+noise=0.4 | gcnii | gcnii+cosine | 2 | 0 |
| 8328a15d465a | citeseer+noise=0.4 | sgc | sgc | 2 | 1 |
| 3406b35caafb | citeseer+noise=0.4 | sgc | sgc+cosine | 2 | 2 |
| 51fe13551578 | citeseer+noise=0.4 | gcn | gcn+gate | 2 | 2 |
| 6c7610adcc6b | citeseer+noise=0.4 | gcn | gcn+cosine | 2 | 2 |
| d02d44011d37 | citeseer+noise=0.4 | gcnii | gcnii | 2 | 2 |
| 781f4315f7e2 | citeseer+noise=0.4 | gcnii | gcnii+gate | 2 | 2 |
| 1910edc0c557 | citeseer+noise=0.4 | gcnii | gcnii+cosine | 2 | 2 |
| 4d365de60ca8 | citeseer+noise=0.4 | sgc | sgc+gate | 2 | 4 |
| a6503e699355 | citeseer+noise=0.4 | gcn | gcn | 2 | 4 |
| 126b285dfe2d | citeseer+noise=0.4 | gcn | gcn+gate | 2 | 4 |
| 9b1fffa71b9d | citeseer+noise=0.4 | gcn | gcn+cosine | 2 | 4 |
| 881ae48c71a6 | citeseer+noise=0.4 | gcnii | gcnii | 2 | 4 |
| 72578d327fcd | citeseer+noise=0.4 | gcnii | gcnii+gate | 2 | 4 |
| 2a4876fcec86 | citeseer+noise=0.6 | sgc | sgc | 2 | 1 |
| 7e7ad3d421d6 | citeseer+noise=0.6 | appnp | appnp+cosine | 2 | 1 |
| 34aa2d98b32b | citeseer+noise=0.6 | gcn | gcn | 2 | 1 |
| f669386494ef | citeseer+noise=0.6 | gcn | gcn+gate | 2 | 1 |
| f937557a8dbb | citeseer+noise=0.6 | gcn | gcn+cosine | 2 | 1 |
| 49e90303f726 | citeseer+noise=0.6 | gcnii | gcnii | 2 | 1 |
| 9ef19858da85 | citeseer+noise=0.6 | gcnii | gcnii+cosine | 2 | 2 |
| b3fd36b27195 | citeseer+noise=0.6 | appnp | appnp+gate | 2 | 3 |
| 7d66e92208b7 | citeseer+noise=0.6 | appnp | appnp+cosine | 2 | 3 |
| 648c042e4298 | citeseer+noise=0.6 | gcn | gcn | 2 | 3 |
| c861b9ea71b7 | citeseer+noise=0.6 | gcn | gcn+gate | 2 | 3 |
| abde652fb501 | citeseer+noise=0.6 | gcn | gcn+cosine | 2 | 3 |
| 99831a85df0a | citeseer+noise=0.6 | gcnii | gcnii+gate | 2 | 4 |
| 1cd8e26298f3 | pubmed+noise=0.2 | appnp | appnp | 2 | 0 |
| 6fba2492cf95 | pubmed+noise=0.2 | appnp | appnp+gate | 2 | 0 |
| 2105d5b88658 | pubmed+noise=0.2 | appnp | appnp+cosine | 2 | 0 |
| 3e808b26435a | pubmed+noise=0.2 | gcn | gcn | 2 | 0 |
| 5375eab53126 | pubmed+noise=0.2 | gcn | gcn+gate | 2 | 0 |
| 85685f54eb9d | pubmed+noise=0.2 | gcnii | gcnii | 2 | 1 |
| 5f997634dec1 | pubmed+noise=0.2 | sgc | sgc+cosine | 2 | 2 |
| 3f3198a9cc05 | pubmed+noise=0.2 | appnp | appnp | 2 | 2 |
| d4042eb99db0 | pubmed+noise=0.2 | appnp | appnp+gate | 2 | 2 |
| bb803f8a5341 | pubmed+noise=0.2 | appnp | appnp+cosine | 2 | 2 |
| fc54fdcf5b36 | pubmed+noise=0.2 | gcn | gcn | 2 | 2 |
| af6940a54cf5 | pubmed+noise=0.2 | gcn | gcn+cosine | 2 | 3 |
| 538de6655064 | pubmed+noise=0.2 | sgc | sgc+gate | 2 | 4 |
| 0a293a1428c4 | pubmed+noise=0.2 | sgc | sgc+cosine | 2 | 4 |
| e4e309108244 | pubmed+noise=0.2 | appnp | appnp | 2 | 4 |
| bfdb5f2448bd | pubmed+noise=0.2 | appnp | appnp+gate | 2 | 4 |
| cefa6427ddd5 | pubmed+noise=0.2 | appnp | appnp+cosine | 2 | 4 |
| fd97fba97213 | pubmed+noise=0.4 | gcn | gcn+gate | 2 | 0 |
| 49924786993f | pubmed+noise=0.4 | sgc | sgc | 2 | 1 |
| 659a4e1585eb | pubmed+noise=0.4 | sgc | sgc+gate | 2 | 1 |
| 3351a0d822b6 | pubmed+noise=0.4 | sgc | sgc+cosine | 2 | 1 |
| f989c6895a08 | pubmed+noise=0.4 | appnp | appnp | 2 | 1 |
| e574061d48d3 | pubmed+noise=0.4 | appnp | appnp+gate | 2 | 1 |
| 6b68f9c51743 | pubmed+noise=0.4 | gcn | gcn | 2 | 2 |
| 47498caf2527 | pubmed+noise=0.4 | gcnii | gcnii+cosine | 2 | 2 |
| 702358172dd3 | pubmed+noise=0.4 | sgc | sgc | 2 | 3 |
| 7e3601218ff6 | pubmed+noise=0.4 | sgc | sgc+gate | 2 | 3 |
| f53fa8286cdd | pubmed+noise=0.4 | sgc | sgc+cosine | 2 | 3 |
| 48c79d773c90 | pubmed+noise=0.4 | appnp | appnp | 2 | 3 |
| 764b38adb782 | pubmed+noise=0.4 | appnp | appnp+cosine | 2 | 4 |
| 214cea41c233 | pubmed+noise=0.4 | gcnii | gcnii+gate | 2 | 4 |
| 330d833a291b | pubmed+noise=0.4 | gcnii | gcnii+cosine | 2 | 4 |
| 054de6986726 | pubmed+noise=0.6 | sgc | sgc | 2 | 0 |
| 5cdf3483796c | pubmed+noise=0.6 | sgc | sgc+gate | 2 | 0 |
| 3fadaeef7254 | pubmed+noise=0.6 | sgc | sgc+cosine | 2 | 0 |
| fa77341fd157 | pubmed+noise=0.6 | appnp | appnp+gate | 2 | 1 |
| 72f29e8578a3 | pubmed+noise=0.6 | gcnii | gcnii | 2 | 1 |
| 080d331a1718 | pubmed+noise=0.6 | gcnii | gcnii+gate | 2 | 1 |
| d61bb178f9aa | pubmed+noise=0.6 | gcnii | gcnii+cosine | 2 | 1 |
| de8d0825860a | pubmed+noise=0.6 | sgc | sgc | 2 | 2 |
| 79f3ca4f7e6b | pubmed+noise=0.6 | sgc | sgc+gate | 2 | 2 |
| bba765ca3fe5 | pubmed+noise=0.6 | appnp | appnp | 2 | 3 |
| 667325943731 | pubmed+noise=0.6 | gcn | gcn+cosine | 2 | 3 |
| cd2b8da611f9 | pubmed+noise=0.6 | gcnii | gcnii | 2 | 3 |
| dfa6f26279c0 | pubmed+noise=0.6 | gcnii | gcnii+gate | 2 | 3 |
| f0ec9cf35902 | pubmed+noise=0.6 | gcnii | gcnii+cosine | 2 | 3 |
| 017e9e20fa21 | pubmed+noise=0.6 | sgc | sgc | 2 | 4 |
| 52902b620de4 | photo+noise=0.2 | sgc | sgc+cosine | 2 | 0 |
| ac28fcca0b71 | photo+noise=0.2 | gcn | gcn+gate | 2 | 0 |
| 64774b68f013 | photo+noise=0.2 | gcn | gcn+cosine | 2 | 0 |
| d7133494fac1 | photo+noise=0.2 | gcnii | gcnii | 2 | 0 |
| f4740c36135b | photo+noise=0.2 | gcnii | gcnii+gate | 2 | 0 |
| c937006c7c7a | photo+noise=0.2 | gcnii | gcnii+cosine | 2 | 0 |
| b8209188bce3 | photo+noise=0.2 | sgc | sgc+gate | 2 | 2 |
| ec30505858e6 | photo+noise=0.2 | gcn | gcn | 2 | 2 |
| c82e6380a587 | photo+noise=0.2 | gcn | gcn+gate | 2 | 2 |
| ab852e9e6191 | photo+noise=0.2 | gcn | gcn+cosine | 2 | 2 |
| e224882a7220 | photo+noise=0.2 | gcnii | gcnii | 2 | 2 |
| c2f97b3b109a | photo+noise=0.2 | gcnii | gcnii+gate | 2 | 2 |
| f383d3ca4f1e | photo+noise=0.2 | sgc | sgc | 2 | 4 |
| dd73d1ad251c | photo+noise=0.2 | appnp | appnp+cosine | 2 | 4 |
| 96fd00b5dc18 | photo+noise=0.2 | gcn | gcn | 2 | 4 |
| 9a1e66e33c73 | photo+noise=0.2 | gcn | gcn+gate | 2 | 4 |
| 6d517a6191a3 | photo+noise=0.2 | gcn | gcn+cosine | 2 | 4 |
| 3b7913747e49 | photo+noise=0.2 | gcnii | gcnii | 2 | 4 |
| 4c69b65eb760 | photo+noise=0.4 | gcnii | gcnii+cosine | 2 | 0 |
| b48eb05f3498 | photo+noise=0.4 | appnp | appnp+gate | 2 | 1 |
| 58cef2049228 | photo+noise=0.4 | appnp | appnp+cosine | 2 | 1 |
| 3b64700e5ae4 | photo+noise=0.4 | gcn | gcn | 2 | 1 |
| 7d3ab0b68e97 | photo+noise=0.4 | gcn | gcn+gate | 2 | 1 |
| ebd2e82943ef | photo+noise=0.4 | gcn | gcn+cosine | 2 | 1 |
| 2a3c59ba7205 | photo+noise=0.4 | gcnii | gcnii+gate | 2 | 2 |
| d66a9c10623f | photo+noise=0.4 | appnp | appnp | 2 | 3 |
| b3a6c54b91ec | photo+noise=0.4 | appnp | appnp+gate | 2 | 3 |
| c3c8555b011a | photo+noise=0.4 | appnp | appnp+cosine | 2 | 3 |
| e523a7b19f3d | photo+noise=0.4 | gcn | gcn | 2 | 3 |
| 185252d2b254 | photo+noise=0.4 | gcn | gcn+gate | 2 | 3 |
| 93a126c7d068 | photo+noise=0.4 | gcnii | gcnii | 2 | 4 |
| e8aabaf8cf1f | photo+noise=0.6 | sgc | sgc+cosine | 2 | 0 |
| b2b43251bdd4 | photo+noise=0.6 | appnp | appnp | 2 | 0 |
| 6ecf6be05900 | photo+noise=0.6 | appnp | appnp+gate | 2 | 0 |
| 48fb239801b9 | photo+noise=0.6 | appnp | appnp+cosine | 2 | 0 |
| b551c351277c | photo+noise=0.6 | gcn | gcn | 2 | 0 |
| aba2c6b95d05 | photo+noise=0.6 | gcn | gcn+cosine | 2 | 1 |
| 9a5c92b26a5e | photo+noise=0.6 | sgc | sgc+gate | 2 | 2 |
| 0366b8001c1f | photo+noise=0.6 | sgc | sgc+cosine | 2 | 2 |
| 7f4ebc696052 | photo+noise=0.6 | appnp | appnp | 2 | 2 |
| 39f70990192b | photo+noise=0.6 | appnp | appnp+gate | 2 | 2 |
| 0315be7fddbd | photo+noise=0.6 | appnp | appnp+cosine | 2 | 2 |
| 1e244203ed14 | photo+noise=0.6 | gcn | gcn+gate | 2 | 3 |
| bd1da516c4eb | photo+noise=0.6 | sgc | sgc | 2 | 4 |
| d9eb44e8be90 | photo+noise=0.6 | sgc | sgc+gate | 2 | 4 |
| 769109e764bd | photo+noise=0.6 | sgc | sgc+cosine | 2 | 4 |
| 18794ee411f3 | photo+noise=0.6 | appnp | appnp | 2 | 4 |
| c706f0fc7d18 | photo+noise=0.6 | appnp | appnp+gate | 2 | 4 |
