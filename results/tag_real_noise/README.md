# tag_real_noise

Sweep `configs/tag_real_noise.toml`: 720 runs expected, 565 completed, 0 failed, 155 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: c4bcf353559642c3745a092f3bb9ccd325887982

## test (accuracy in %)

**test**

| tag | citeseer+noise=0.2 | citeseer+noise=0.4 | citeseer+noise=0.6 | cora+noise=0.2 | cora+noise=0.4 | cora+noise=0.6 | photo+noise=0.2 | photo+noise=0.4 | photo+noise=0.6 | pubmed+noise=0.2 | pubmed+noise=0.4 | pubmed+noise=0.6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| appnp | 63.25 ± 2.05 (n=4) | 58.48 ± 2.90 (n=5) | 52.12 ± 2.19 (n=5) | 76.82 ± 1.16 (n=5) | 73.07 ± 1.17 (n=3) | 68.37 ± 1.60 (n=3) | 87.68 ± 1.45 (n=5) | 84.58 ± 1.94 (n=4) | 83.03 ± 12.88 (n=2) | 74.50 ± 7.62 (n=2) | 72.27 ± 2.79 (n=3) | 70.06 ± 1.67 (n=5) |
| appnp+cosine | 65.18 ± 1.51 (n=5) | 62.14 ± 1.77 (n=5) | 58.57 ± 4.93 (n=3) | 77.38 ± 0.53 (n=4) | 74.90 ± 0.00 (n=2) | 72.15 ± 0.64 (n=4) | 88.21 ± 2.46 (n=4) | 86.13 ± 1.33 (n=3) | 82.89 ± 7.10 (n=3) | 74.70 ± 10.16 (n=2) | 74.30 ± 1.66 (n=5) | 73.66 ± 1.26 (n=5) |
| appnp+gate | 64.80 ± 1.42 (n=5) | 60.06 ± 1.74 (n=5) | 56.47 ± 1.48 (n=4) | 75.32 ± 0.98 (n=5) | 73.35 ± 1.91 (n=2) | 68.23 ± 2.31 (n=3) | 87.95 ± 1.43 (n=5) | 85.61 ± 2.86 (n=3) | 82.67 ± 30.75 (n=2) | 73.00 ± 3.81 (n=2) | 71.45 ± 1.78 (n=4) | 70.62 ± 1.44 (n=5) |
| gcn | 63.52 ± 3.01 (n=5) | 56.67 ± 3.85 (n=4) | 50.17 ± 5.59 (n=3) | 75.83 ± 7.82 (n=3) | 70.45 ± 0.64 (n=2) | 63.78 ± 0.90 (n=5) | 82.41 ± 8.29 (n=3) | 78.83 ± 2.02 (n=3) | 71.76 ± 0.60 (n=4) | 73.87 ± 1.65 (n=3) | 69.90 ± 1.58 (n=5) | 66.30 ± 1.98 (n=5) |
| gcn+cosine | 64.86 ± 1.70 (n=5) | 61.45 ± 13.34 (n=2) | 57.07 ± 1.80 (n=3) | 77.23 ± 1.03 (n=3) | 74.67 ± 1.17 (n=4) | 69.22 ± 2.61 (n=5) | 87.48 ± 4.57 (n=2) | 83.36 ± 2.06 (n=4) | 78.65 ± 2.65 (n=5) | 75.06 ± 0.97 (n=5) | 73.18 ± 1.31 (n=5) | 71.08 ± 1.82 (n=4) |
| gcn+gate | 64.76 ± 3.12 (n=5) | 60.60 ± 1.97 (n=3) | 54.67 ± 2.31 (n=3) | 75.97 ± 2.01 (n=3) | 72.87 ± 1.03 (n=3) | 65.84 ± 2.88 (n=5) | 86.66 ± 4.16 (n=2) | 81.69 ± 3.42 (n=3) | 76.89 ± 2.60 (n=5) | 72.97 ± 1.40 (n=4) | 71.04 ± 0.87 (n=5) | 67.52 ± 1.42 (n=5) |
| gcnii | 55.97 ± 1.31 (n=4) | 49.25 ± 29.86 (n=2) | 45.25 ± 3.69 (n=4) | 71.77 ± 1.00 (n=3) | 65.50 ± 1.83 (n=5) | 58.04 ± 2.22 (n=5) | 81.43 ± 12.47 (n=2) | 73.98 ± 2.41 (n=5) | 66.34 ± 2.13 (n=5) | 73.04 ± 0.69 (n=5) | 69.60 ± 1.10 (n=5) | 68.23 ± 4.36 (n=3) |
| gcnii+cosine | 59.17 ± 2.79 (n=3) | 54.33 ± 7.54 (n=3) | 52.42 ± 5.18 (n=5) | 72.34 ± 1.35 (n=5) | 69.36 ± 2.20 (n=5) | 63.90 ± 1.87 (n=4) | 86.05 ± 1.67 (n=4) | 82.20 ± 3.19 (n=5) | 74.75 ± 6.36 (n=5) | 74.78 ± 0.87 (n=5) | 73.53 ± 1.65 (n=3) | 71.90 ± 4.35 (n=3) |
| gcnii+gate | 57.07 ± 2.01 (n=3) | 54.40 ± 25.41 (n=2) | 49.14 ± 5.39 (n=5) | 71.78 ± 0.67 (n=4) | 67.52 ± 3.37 (n=5) | 61.78 ± 2.21 (n=5) | 84.13 ± 3.34 (n=3) | 79.29 ± 1.83 (n=5) | 74.14 ± 4.21 (n=5) | 72.86 ± 0.90 (n=5) | 71.45 ± 0.92 (n=4) | 67.90 ± 5.31 (n=3) |
| sgc | 61.30 ± 1.27 (n=2) | 54.33 ± 4.41 (n=4) | 47.04 ± 2.40 (n=5) | 70.58 ± 2.92 (n=5) | 66.56 ± 2.16 (n=5) | 55.43 ± 2.04 (n=4) | 58.36 ± 7.17 (n=5) | 51.54 ± 5.71 (n=5) | 48.36 ± 5.07 (n=4) | 71.78 ± 2.09 (n=5) | 66.57 ± 6.78 (n=3) | 62.65 ± 1.91 (n=2) |
| sgc+cosine | 62.70 ± 0.25 (n=3) | 59.34 ± 2.27 (n=5) | 54.70 ± 1.64 (n=5) | 72.20 ± 1.55 (n=5) | 69.30 ± 0.47 (n=4) | 64.53 ± 3.66 (n=3) | 64.20 ± 7.83 (n=5) | 58.22 ± 7.74 (n=5) | 51.47 ± 55.68 (n=2) | 72.47 ± 3.53 (n=3) | 71.37 ± 0.63 (n=3) | 67.38 ± 2.06 (n=4) |
| sgc+gate | 63.35 ± 31.13 (n=2) | 57.84 ± 1.76 (n=5) | 52.44 ± 0.87 (n=5) | 70.44 ± 0.62 (n=5) | 66.78 ± 2.10 (n=5) | 58.60 ± 2.17 (n=3) | 64.80 ± 5.40 (n=5) | 59.96 ± 8.21 (n=5) | 52.08 ± 19.66 (n=3) | 70.58 ± 1.89 (n=4) | 69.33 ± 1.65 (n=3) | 64.23 ± 2.91 (n=3) |

## test_macro_f1 (macro-F1 in %)

**test_macro_f1**

| tag | citeseer+noise=0.2 | citeseer+noise=0.4 | citeseer+noise=0.6 | cora+noise=0.2 | cora+noise=0.4 | cora+noise=0.6 | photo+noise=0.2 | photo+noise=0.4 | photo+noise=0.6 | pubmed+noise=0.2 | pubmed+noise=0.4 | pubmed+noise=0.6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| appnp | 60.54 ± 1.14 (n=4) | 56.18 ± 2.68 (n=5) | 50.11 ± 1.77 (n=5) | 75.72 ± 1.23 (n=5) | 72.06 ± 1.07 (n=3) | 67.00 ± 1.93 (n=3) | 86.52 ± 0.96 (n=5) | 83.54 ± 2.04 (n=4) | 81.95 ± 13.09 (n=2) | 74.38 ± 6.48 (n=2) | 72.24 ± 3.14 (n=3) | 70.06 ± 1.52 (n=5) |
| appnp+cosine | 62.43 ± 1.34 (n=5) | 59.85 ± 1.76 (n=5) | 56.26 ± 3.17 (n=3) | 76.07 ± 0.73 (n=4) | 73.56 ± 2.29 (n=2) | 70.52 ± 0.52 (n=4) | 87.17 ± 1.63 (n=4) | 85.35 ± 2.38 (n=3) | 81.91 ± 7.09 (n=3) | 74.88 ± 8.41 (n=2) | 74.47 ± 1.52 (n=5) | 73.78 ± 0.99 (n=5) |
| appnp+gate | 61.91 ± 0.88 (n=5) | 57.74 ± 1.61 (n=5) | 54.17 ± 0.87 (n=4) | 74.03 ± 0.75 (n=5) | 71.82 ± 1.03 (n=2) | 66.80 ± 2.97 (n=3) | 86.84 ± 1.34 (n=5) | 84.59 ± 4.17 (n=3) | 81.26 ± 31.26 (n=2) | 72.84 ± 0.53 (n=2) | 71.59 ± 1.78 (n=4) | 70.88 ± 1.37 (n=5) |
| gcn | 60.53 ± 1.72 (n=5) | 54.39 ± 3.39 (n=4) | 47.95 ± 5.88 (n=3) | 74.97 ± 6.84 (n=3) | 69.87 ± 0.79 (n=2) | 62.95 ± 1.33 (n=5) | 80.84 ± 7.72 (n=3) | 77.56 ± 1.81 (n=3) | 70.02 ± 1.19 (n=4) | 73.38 ± 2.06 (n=3) | 69.50 ± 1.40 (n=5) | 66.02 ± 1.80 (n=5) |
| gcn+cosine | 61.99 ± 0.83 (n=5) | 59.06 ± 5.23 (n=2) | 54.00 ± 4.30 (n=3) | 75.79 ± 1.33 (n=3) | 73.08 ± 1.49 (n=4) | 68.02 ± 3.46 (n=5) | 86.03 ± 4.39 (n=2) | 82.06 ± 1.79 (n=4) | 77.33 ± 2.28 (n=5) | 75.14 ± 0.93 (n=5) | 73.29 ± 1.07 (n=5) | 71.09 ± 1.58 (n=4) |
| gcn+gate | 61.79 ± 2.00 (n=5) | 58.13 ± 2.59 (n=3) | 51.83 ± 2.13 (n=3) | 74.59 ± 2.36 (n=3) | 71.59 ± 2.14 (n=3) | 64.79 ± 2.57 (n=5) | 85.15 ± 4.04 (n=2) | 80.30 ± 3.97 (n=3) | 75.53 ± 2.23 (n=5) | 72.86 ± 1.36 (n=4) | 71.10 ± 0.88 (n=5) | 67.54 ± 1.34 (n=5) |
| gcnii | 53.78 ± 0.90 (n=4) | 47.46 ± 18.80 (n=2) | 42.17 ± 2.41 (n=4) | 70.48 ± 4.52 (n=3) | 64.30 ± 1.69 (n=5) | 55.33 ± 2.84 (n=5) | 80.18 ± 8.23 (n=2) | 73.26 ± 2.13 (n=5) | 65.69 ± 1.52 (n=5) | 72.80 ± 0.85 (n=5) | 69.55 ± 1.17 (n=5) | 68.00 ± 4.18 (n=3) |
| gcnii+cosine | 56.43 ± 0.92 (n=3) | 52.26 ± 5.26 (n=3) | 49.66 ± 5.13 (n=5) | 70.98 ± 2.16 (n=5) | 68.10 ± 2.30 (n=5) | 62.83 ± 1.60 (n=4) | 84.74 ± 1.41 (n=4) | 80.93 ± 2.60 (n=5) | 74.00 ± 5.62 (n=5) | 75.13 ± 0.83 (n=5) | 73.76 ± 1.30 (n=3) | 72.22 ± 4.03 (n=3) |
| gcnii+gate | 54.85 ± 2.69 (n=3) | 52.08 ± 14.64 (n=2) | 46.46 ± 5.15 (n=5) | 70.61 ± 1.49 (n=4) | 65.82 ± 2.58 (n=5) | 60.04 ± 1.99 (n=5) | 82.81 ± 3.59 (n=3) | 77.96 ± 1.69 (n=5) | 73.01 ± 4.16 (n=5) | 73.00 ± 1.11 (n=5) | 71.56 ± 0.66 (n=4) | 68.37 ± 3.59 (n=3) |
| sgc | 56.66 ± 15.09 (n=2) | 51.00 ± 6.15 (n=4) | 43.43 ± 2.69 (n=5) | 69.90 ± 2.38 (n=5) | 65.35 ± 2.70 (n=5) | 54.02 ± 1.59 (n=4) | 60.05 ± 5.15 (n=5) | 52.49 ± 6.54 (n=5) | 48.09 ± 5.49 (n=4) | 71.39 ± 1.72 (n=5) | 66.50 ± 6.49 (n=3) | 62.68 ± 0.24 (n=2) |
| sgc+cosine | 59.43 ± 1.19 (n=3) | 55.87 ± 2.92 (n=5) | 51.78 ± 1.72 (n=5) | 71.02 ± 1.98 (n=5) | 68.27 ± 0.40 (n=4) | 62.74 ± 5.30 (n=3) | 66.34 ± 6.13 (n=5) | 60.69 ± 6.08 (n=5) | 53.85 ± 26.91 (n=2) | 72.51 ± 3.01 (n=3) | 71.43 ± 0.44 (n=3) | 67.81 ± 1.68 (n=4) |
| sgc+gate | 58.85 ± 11.80 (n=2) | 54.84 ± 1.56 (n=5) | 49.65 ± 0.91 (n=5) | 69.29 ± 1.42 (n=5) | 65.38 ± 2.35 (n=5) | 57.38 ± 6.49 (n=3) | 66.00 ± 4.71 (n=5) | 61.27 ± 6.97 (n=5) | 52.86 ± 19.87 (n=3) | 70.62 ± 1.81 (n=4) | 69.24 ± 2.44 (n=3) | 64.50 ± 2.36 (n=3) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 72f61f5cbce5 | cora+noise=0.2 | gcn | gcn | 2 | 1 |
| 9c06376d44ee | cora+noise=0.2 | gcn | gcn+gate | 2 | 1 |
| 782e907f5252 | cora+noise=0.2 | gcn | gcn+cosine | 2 | 1 |
| 8f97aeb65c9c | cora+noise=0.2 | gcnii | gcnii | 2 | 1 |
| 751e1df579b9 | cora+noise=0.2 | gcnii | gcnii+gate | 2 | 1 |
| 8d3a54a4f248 | cora+noise=0.2 | appnp | appnp+cosine | 2 | 3 |
| 5a8f8bcb9df4 | cora+noise=0.2 | gcn | gcn | 2 | 3 |
| 3d4a42fb7fe0 | cora+noise=0.2 | gcn | gcn+gate | 2 | 3 |
| fbb3ce3356e9 | cora+noise=0.2 | gcn | gcn+cosine | 2 | 3 |
| bcc68b6e720c | cora+noise=0.2 | gcnii | gcnii | 2 | 3 |
| 63f461545fa8 | cora+noise=0.4 | appnp | appnp+gate | 2 | 0 |
| 60ffca18567b | cora+noise=0.4 | appnp | appnp+cosine | 2 | 0 |
| 6fe8b42483bc | cora+noise=0.4 | gcn | gcn | 2 | 0 |
| 4e0dd481d353 | cora+noise=0.4 | gcn | gcn+gate | 2 | 0 |
| 363ce22beb85 | cora+noise=0.4 | gcn | gcn+cosine | 2 | 0 |
| caa72d9a73b8 | cora+noise=0.4 | appnp | appnp | 2 | 2 |
| 80fff58f1e54 | cora+noise=0.4 | appnp | appnp+gate | 2 | 2 |
| f8b67d95053d | cora+noise=0.4 | appnp | appnp+cosine | 2 | 2 |
| 68058da49be2 | cora+noise=0.4 | gcn | gcn | 2 | 2 |
| 5ba7a38106d5 | cora+noise=0.4 | gcn | gcn+gate | 2 | 2 |
| 3814316c3f06 | cora+noise=0.4 | sgc | sgc+cosine | 2 | 4 |
| 195886dd5db3 | cora+noise=0.4 | appnp | appnp | 2 | 4 |
| 2ccd9ac391bd | cora+noise=0.4 | appnp | appnp+gate | 2 | 4 |
| 3607c96ca5f4 | cora+noise=0.4 | appnp | appnp+cosine | 2 | 4 |
| e88525289264 | cora+noise=0.4 | gcn | gcn | 2 | 4 |
| f5008c94dd4d | cora+noise=0.6 | sgc | sgc+gate | 2 | 1 |
| 6072c080abfd | cora+noise=0.6 | sgc | sgc+cosine | 2 | 1 |
| df87505be529 | cora+noise=0.6 | appnp | appnp | 2 | 1 |
| 4dfce809d55e | cora+noise=0.6 | appnp | appnp+gate | 2 | 1 |
| 97cdbe677715 | cora+noise=0.6 | appnp | appnp+cosine | 2 | 1 |
| f9c2cc4e26e1 | cora+noise=0.6 | sgc | sgc | 2 | 3 |
| afe9933641d0 | cora+noise=0.6 | sgc | sgc+gate | 2 | 3 |
| 3c5638f52f9f | cora+noise=0.6 | sgc | sgc+cosine | 2 | 3 |
| 02ef84baed25 | cora+noise=0.6 | appnp | appnp | 2 | 3 |
| a552aa4dc849 | cora+noise=0.6 | appnp | appnp+gate | 2 | 3 |
| 696640b15ce7 | cora+noise=0.6 | gcnii | gcnii+cosine | 2 | 4 |
| 9693e7e9ec1c | citeseer+noise=0.2 | sgc | sgc | 2 | 0 |
| ae05c728881e | citeseer+noise=0.2 | sgc | sgc+gate | 2 | 0 |
| 03ea731bee4d | citeseer+noise=0.2 | sgc | sgc+cosine | 2 | 0 |
| 379731945abc | citeseer+noise=0.2 | appnp | appnp | 2 | 0 |
| a3ca4b0c925f | citeseer+noise=0.2 | gcnii | gcnii+gate | 2 | 1 |
| a958ed56c711 | citeseer+noise=0.2 | gcnii | gcnii+cosine | 2 | 1 |
| b3a0a0a4f8da | citeseer+noise=0.2 | sgc | sgc | 2 | 2 |
| fac9b5f0c680 | citeseer+noise=0.2 | sgc | sgc+gate | 2 | 2 |
| 9136d1d5dd74 | citeseer+noise=0.2 | sgc | sgc+cosine | 2 | 2 |
| d36afa549ca3 | citeseer+noise=0.2 | gcnii | gcnii | 2 | 3 |
| b70c8bbf1d4a | citeseer+noise=0.2 | gcnii | gcnii+gate | 2 | 3 |
| 1b7a889ec9d7 | citeseer+noise=0.2 | gcnii | gcnii+cosine | 2 | 3 |
| 91b6ee7af9d1 | citeseer+noise=0.2 | sgc | sgc | 2 | 4 |
| 334d02ca3ddd | citeseer+noise=0.2 | sgc | sgc+gate | 2 | 4 |
| ecb7401ce51c | citeseer+noise=0.4 | gcn | gcn+cosine | 2 | 0 |
| 796f5383ee48 | citeseer+noise=0.4 | gcnii | gcnii | 2 | 0 |
| 0354f71b43da | citeseer+noise=0.4 | gcnii | gcnii+gate | 2 | 0 |
| b48efb84c171 | citeseer+noise=0.4 | gcnii | gcnii+cosine | 2 | 0 |
| 8328a15d465a | citeseer+noise=0.4 | sgc | sgc | 2 | 1 |
| 51fe13551578 | citeseer+noise=0.4 | gcn | gcn+gate | 2 | 2 |
| 6c7610adcc6b | citeseer+noise=0.4 | gcn | gcn+cosine | 2 | 2 |
| d02d44011d37 | citeseer+noise=0.4 | gcnii | gcnii | 2 | 2 |
| 781f4315f7e2 | citeseer+noise=0.4 | gcnii | gcnii+gate | 2 | 2 |
| 1910edc0c557 | citeseer+noise=0.4 | gcnii | gcnii+cosine | 2 | 2 |
| a6503e699355 | citeseer+noise=0.4 | gcn | gcn | 2 | 4 |
| 126b285dfe2d | citeseer+noise=0.4 | gcn | gcn+gate | 2 | 4 |
| 9b1fffa71b9d | citeseer+noise=0.4 | gcn | gcn+cosine | 2 | 4 |
| 881ae48c71a6 | citeseer+noise=0.4 | gcnii | gcnii | 2 | 4 |
| 72578d327fcd | citeseer+noise=0.4 | gcnii | gcnii+gate | 2 | 4 |
| 7e7ad3d421d6 | citeseer+noise=0.6 | appnp | appnp+cosine | 2 | 1 |
| 34aa2d98b32b | citeseer+noise=0.6 | gcn | gcn | 2 | 1 |
| f669386494ef | citeseer+noise=0.6 | gcn | gcn+gate | 2 | 1 |
| f937557a8dbb | citeseer+noise=0.6 | gcn | gcn+cosine | 2 | 1 |
| 49e90303f726 | citeseer+noise=0.6 | gcnii | gcnii | 2 | 1 |
| b3fd36b27195 | citeseer+noise=0.6 | appnp | appnp+gate | 2 | 3 |
| 7d66e92208b7 | citeseer+noise=0.6 | appnp | appnp+cosine | 2 | 3 |
| 648c042e4298 | citeseer+noise=0.6 | gcn | gcn | 2 | 3 |
| c861b9ea71b7 | citeseer+noise=0.6 | gcn | gcn+gate | 2 | 3 |
| abde652fb501 | citeseer+noise=0.6 | gcn | gcn+cosine | 2 | 3 |
| 1cd8e26298f3 | pubmed+noise=0.2 | appnp | appnp | 2 | 0 |
| 6fba2492cf95 | pubmed+noise=0.2 | appnp | appnp+gate | 2 | 0 |
| 2105d5b88658 | pubmed+noise=0.2 | appnp | appnp+cosine | 2 | 0 |
| 3e808b26435a | pubmed+noise=0.2 | gcn | gcn | 2 | 0 |
| 5375eab53126 | pubmed+noise=0.2 | gcn | gcn+gate | 2 | 0 |
| 5f997634dec1 | pubmed+noise=0.2 | sgc | sgc+cosine | 2 | 2 |
| 3f3198a9cc05 | pubmed+noise=0.2 | appnp | appnp | 2 | 2 |
| d4042eb99db0 | pubmed+noise=0.2 | appnp | appnp+gate | 2 | 2 |
| bb803f8a5341 | pubmed+noise=0.2 | appnp | appnp+cosine | 2 | 2 |
| fc54fdcf5b36 | pubmed+noise=0.2 | gcn | gcn | 2 | 2 |
| 538de6655064 | pubmed+noise=0.2 | sgc | sgc+gate | 2 | 4 |
| 0a293a1428c4 | pubmed+noise=0.2 | sgc | sgc+cosine | 2 | 4 |
| e4e309108244 | pubmed+noise=0.2 | appnp | appnp | 2 | 4 |
| bfdb5f2448bd | pubmed+noise=0.2 | appnp | appnp+gate | 2 | 4 |
| cefa6427ddd5 | pubmed+noise=0.2 | appnp | appnp+cosine | 2 | 4 |
| 49924786993f | pubmed+noise=0.4 | sgc | sgc | 2 | 1 |
| 659a4e1585eb | pubmed+noise=0.4 | sgc | sgc+gate | 2 | 1 |
| 3351a0d822b6 | pubmed+noise=0.4 | sgc | sgc+cosine | 2 | 1 |
| f989c6895a08 | pubmed+noise=0.4 | appnp | appnp | 2 | 1 |
| e574061d48d3 | pubmed+noise=0.4 | appnp | appnp+gate | 2 | 1 |
| 47498caf2527 | pubmed+noise=0.4 | gcnii | gcnii+cosine | 2 | 2 |
| 702358172dd3 | pubmed+noise=0.4 | sgc | sgc | 2 | 3 |
| 7e3601218ff6 | pubmed+noise=0.4 | sgc | sgc+gate | 2 | 3 |
| f53fa8286cdd | pubmed+noise=0.4 | sgc | sgc+cosine | 2 | 3 |
| 48c79d773c90 | pubmed+noise=0.4 | appnp | appnp | 2 | 3 |
| 214cea41c233 | pubmed+noise=0.4 | gcnii | gcnii+gate | 2 | 4 |
| 330d833a291b | pubmed+noise=0.4 | gcnii | gcnii+cosine | 2 | 4 |
| 054de6986726 | pubmed+noise=0.6 | sgc | sgc | 2 | 0 |
| 5cdf3483796c | pubmed+noise=0.6 | sgc | sgc+gate | 2 | 0 |
| 3fadaeef7254 | pubmed+noise=0.6 | sgc | sgc+cosine | 2 | 0 |
| 72f29e8578a3 | pubmed+noise=0.6 | gcnii | gcnii | 2 | 1 |
| 080d331a1718 | pubmed+noise=0.6 | gcnii | gcnii+gate | 2 | 1 |
| d61bb178f9aa | pubmed+noise=0.6 | gcnii | gcnii+cosine | 2 | 1 |
| de8d0825860a | pubmed+noise=0.6 | sgc | sgc | 2 | 2 |
| 79f3ca4f7e6b | pubmed+noise=0.6 | sgc | sgc+gate | 2 | 2 |
| 667325943731 | pubmed+noise=0.6 | gcn | gcn+cosine | 2 | 3 |
| cd2b8da611f9 | pubmed+noise=0.6 | gcnii | gcnii | 2 | 3 |
| dfa6f26279c0 | pubmed+noise=0.6 | gcnii | gcnii+gate | 2 | 3 |
| f0ec9cf35902 | pubmed+noise=0.6 | gcnii | gcnii+cosine | 2 | 3 |
| 017e9e20fa21 | pubmed+noise=0.6 | sgc | sgc | 2 | 4 |
| ac28fcca0b71 | photo+noise=0.2 | gcn | gcn+gate | 2 | 0 |
| 64774b68f013 | photo+noise=0.2 | gcn | gcn+cosine | 2 | 0 |
| d7133494fac1 | photo+noise=0.2 | gcnii | gcnii | 2 | 0 |
| f4740c36135b | photo+noise=0.2 | gcnii | gcnii+gate | 2 | 0 |
| c937006c7c7a | photo+noise=0.2 | gcnii | gcnii+cosine | 2 | 0 |
| ec30505858e6 | photo+noise=0.2 | gcn | gcn | 2 | 2 |
| c82e6380a587 | photo+noise=0.2 | gcn | gcn+gate | 2 | 2 |
| ab852e9e6191 | photo+noise=0.2 | gcn | gcn+cosine | 2 | 2 |
| e224882a7220 | photo+noise=0.2 | gcnii | gcnii | 2 | 2 |
| c2f97b3b109a | photo+noise=0.2 | gcnii | gcnii+gate | 2 | 2 |
| dd73d1ad251c | photo+noise=0.2 | appnp | appnp+cosine | 2 | 4 |
| 96fd00b5dc18 | photo+noise=0.2 | gcn | gcn | 2 | 4 |
| 9a1e66e33c73 | photo+noise=0.2 | gcn | gcn+gate | 2 | 4 |
| 6d517a6191a3 | photo+noise=0.2 | gcn | gcn+cosine | 2 | 4 |
| 3b7913747e49 | photo+noise=0.2 | gcnii | gcnii | 2 | 4 |
| b48eb05f3498 | photo+noise=0.4 | appnp | appnp+gate | 2 | 1 |
| 58cef2049228 | photo+noise=0.4 | appnp | appnp+cosine | 2 | 1 |
| 3b64700e5ae4 | photo+noise=0.4 | gcn | gcn | 2 | 1 |
| 7d3ab0b68e97 | photo+noise=0.4 | gcn | gcn+gate | 2 | 1 |
| ebd2e82943ef | photo+noise=0.4 | gcn | gcn+cosine | 2 | 1 |
| d66a9c10623f | photo+noise=0.4 | appnp | appnp | 2 | 3 |
| b3a6c54b91ec | photo+noise=0.4 | appnp | appnp+gate | 2 | 3 |
| c3c8555b011a | photo+noise=0.4 | appnp | appnp+cosine | 2 | 3 |
| e523a7b19f3d | photo+noise=0.4 | gcn | gcn | 2 | 3 |
| 185252d2b254 | photo+noise=0.4 | gcn | gcn+gate | 2 | 3 |
| e8aabaf8cf1f | photo+noise=0.6 | sgc | sgc+cosine | 2 | 0 |
| b2b43251bdd4 | photo+noise=0.6 | appnp | appnp | 2 | 0 |
| 6ecf6be05900 | photo+noise=0.6 | appnp | appnp+gate | 2 | 0 |
| 48fb239801b9 | photo+noise=0.6 | appnp | appnp+cosine | 2 | 0 |
| b551c351277c | photo+noise=0.6 | gcn | gcn | 2 | 0 |
| 9a5c92b26a5e | photo+noise=0.6 | sgc | sgc+gate | 2 | 2 |
| 0366b8001c1f | photo+noise=0.6 | sgc | sgc+cosine | 2 | 2 |
| 7f4ebc696052 | photo+noise=0.6 | appnp | appnp | 2 | 2 |
| 39f70990192b | photo+noise=0.6 | appnp | appnp+gate | 2 | 2 |
| 0315be7fddbd | photo+noise=0.6 | appnp | appnp+cosine | 2 | 2 |
| bd1da516c4eb | photo+noise=0.6 | sgc | sgc | 2 | 4 |
| d9eb44e8be90 | photo+noise=0.6 | sgc | sgc+gate | 2 | 4 |
| 769109e764bd | photo+noise=0.6 | sgc | sgc+cosine | 2 | 4 |
| 18794ee411f3 | photo+noise=0.6 | appnp | appnp | 2 | 4 |
| c706f0fc7d18 | photo+noise=0.6 | appnp | appnp+gate | 2 | 4 |
