# tag_real_noise

Sweep `configs/tag_real_noise.toml`: 720 runs expected, 627 completed, 0 failed, 93 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: c4bcf353559642c3745a092f3bb9ccd325887982

## test (accuracy in %)

**test**

| tag | citeseer+noise=0.2 | citeseer+noise=0.4 | citeseer+noise=0.6 | cora+noise=0.2 | cora+noise=0.4 | cora+noise=0.6 | photo+noise=0.2 | photo+noise=0.4 | photo+noise=0.6 | pubmed+noise=0.2 | pubmed+noise=0.4 | pubmed+noise=0.6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| appnp | 63.25 ± 2.05 (n=4) | 58.48 ± 2.90 (n=5) | 52.12 ± 2.19 (n=5) | 76.82 ± 1.16 (n=5) | 73.28 ± 0.56 (n=5) | 68.37 ± 1.60 (n=3) | 87.68 ± 1.45 (n=5) | 85.10 ± 1.95 (n=5) | 83.85 ± 4.33 (n=3) | 74.30 ± 0.87 (n=4) | 72.27 ± 2.79 (n=3) | 70.06 ± 1.67 (n=5) |
| appnp+cosine | 65.18 ± 1.51 (n=5) | 62.14 ± 1.77 (n=5) | 58.84 ± 1.95 (n=5) | 77.20 ± 0.60 (n=5) | 74.43 ± 2.01 (n=3) | 72.15 ± 0.64 (n=4) | 88.38 ± 1.73 (n=5) | 86.18 ± 0.71 (n=4) | 82.89 ± 7.10 (n=3) | 74.70 ± 10.16 (n=2) | 74.30 ± 1.66 (n=5) | 73.66 ± 1.26 (n=5) |
| appnp+gate | 64.80 ± 1.42 (n=5) | 60.06 ± 1.74 (n=5) | 57.26 ± 2.40 (n=5) | 75.32 ± 0.98 (n=5) | 72.85 ± 1.99 (n=4) | 68.23 ± 2.31 (n=3) | 87.95 ± 1.43 (n=5) | 86.15 ± 1.57 (n=5) | 82.67 ± 30.75 (n=2) | 73.37 ± 1.74 (n=3) | 71.45 ± 1.78 (n=4) | 70.62 ± 1.44 (n=5) |
| gcn | 63.52 ± 3.01 (n=5) | 56.42 ± 2.70 (n=5) | 49.88 ± 3.07 (n=4) | 76.08 ± 2.80 (n=5) | 70.45 ± 0.64 (n=2) | 63.78 ± 0.90 (n=5) | 83.22 ± 3.34 (n=5) | 78.83 ± 2.02 (n=3) | 71.76 ± 0.60 (n=4) | 73.87 ± 1.65 (n=3) | 69.90 ± 1.58 (n=5) | 66.30 ± 1.98 (n=5) |
| gcn+cosine | 64.86 ± 1.70 (n=5) | 61.88 ± 2.40 (n=4) | 57.07 ± 1.80 (n=3) | 77.23 ± 1.03 (n=3) | 74.67 ± 1.17 (n=4) | 69.22 ± 2.61 (n=5) | 86.37 ± 4.82 (n=3) | 83.36 ± 2.06 (n=4) | 78.65 ± 2.65 (n=5) | 75.06 ± 0.97 (n=5) | 73.18 ± 1.31 (n=5) | 70.80 ± 1.45 (n=5) |
| gcn+gate | 64.76 ± 3.12 (n=5) | 60.72 ± 1.14 (n=5) | 54.67 ± 2.31 (n=3) | 76.02 ± 1.07 (n=4) | 72.87 ± 1.03 (n=3) | 65.84 ± 2.88 (n=5) | 85.76 ± 2.16 (n=4) | 81.69 ± 3.42 (n=3) | 76.89 ± 2.60 (n=5) | 72.97 ± 1.40 (n=4) | 71.04 ± 0.87 (n=5) | 67.52 ± 1.42 (n=5) |
| gcnii | 57.02 ± 3.03 (n=5) | 51.20 ± 10.22 (n=3) | 45.25 ± 3.69 (n=4) | 71.77 ± 1.00 (n=3) | 65.50 ± 1.83 (n=5) | 58.04 ± 2.22 (n=5) | 81.43 ± 12.47 (n=2) | 73.98 ± 2.41 (n=5) | 66.34 ± 2.13 (n=5) | 73.04 ± 0.69 (n=5) | 69.60 ± 1.10 (n=5) | 67.92 ± 1.63 (n=5) |
| gcnii+cosine | 58.77 ± 1.92 (n=4) | 54.33 ± 7.54 (n=3) | 52.42 ± 5.18 (n=5) | 72.34 ± 1.35 (n=5) | 69.36 ± 2.20 (n=5) | 64.22 ± 1.54 (n=5) | 86.05 ± 1.67 (n=4) | 82.20 ± 3.19 (n=5) | 74.75 ± 6.36 (n=5) | 74.78 ± 0.87 (n=5) | 73.50 ± 0.60 (n=5) | 71.90 ± 4.35 (n=3) |
| gcnii+gate | 57.94 ± 2.08 (n=5) | 54.40 ± 25.41 (n=2) | 49.14 ± 5.39 (n=5) | 71.78 ± 0.67 (n=4) | 67.52 ± 3.37 (n=5) | 61.78 ± 2.21 (n=5) | 84.13 ± 3.34 (n=3) | 79.29 ± 1.83 (n=5) | 74.14 ± 4.21 (n=5) | 72.86 ± 0.90 (n=5) | 71.18 ± 0.98 (n=5) | 67.85 ± 2.78 (n=4) |
| sgc | 62.27 ± 4.17 (n=3) | 54.33 ± 4.41 (n=4) | 47.04 ± 2.40 (n=5) | 70.58 ± 2.92 (n=5) | 66.56 ± 2.16 (n=5) | 55.98 ± 2.07 (n=5) | 58.36 ± 7.17 (n=5) | 51.54 ± 5.71 (n=5) | 48.75 ± 3.59 (n=5) | 71.78 ± 2.09 (n=5) | 67.00 ± 2.94 (n=5) | 62.65 ± 1.91 (n=2) |
| sgc+cosine | 62.70 ± 0.25 (n=3) | 59.34 ± 2.27 (n=5) | 54.70 ± 1.64 (n=5) | 72.20 ± 1.55 (n=5) | 69.16 ± 0.50 (n=5) | 64.20 ± 2.19 (n=4) | 64.20 ± 7.83 (n=5) | 58.22 ± 7.74 (n=5) | 49.26 ± 7.10 (n=4) | 72.68 ± 1.40 (n=5) | 71.37 ± 0.63 (n=3) | 67.38 ± 2.06 (n=4) |
| sgc+gate | 63.35 ± 31.13 (n=2) | 57.84 ± 1.76 (n=5) | 52.44 ± 0.87 (n=5) | 70.44 ± 0.62 (n=5) | 66.78 ± 2.10 (n=5) | 59.82 ± 2.31 (n=5) | 64.80 ± 5.40 (n=5) | 59.96 ± 8.21 (n=5) | 52.58 ± 9.04 (n=5) | 70.84 ± 1.48 (n=5) | 69.22 ± 0.93 (n=4) | 64.23 ± 2.91 (n=3) |

## test_macro_f1 (macro-F1 in %)

**test_macro_f1**

| tag | citeseer+noise=0.2 | citeseer+noise=0.4 | citeseer+noise=0.6 | cora+noise=0.2 | cora+noise=0.4 | cora+noise=0.6 | photo+noise=0.2 | photo+noise=0.4 | photo+noise=0.6 | pubmed+noise=0.2 | pubmed+noise=0.4 | pubmed+noise=0.6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| appnp | 60.54 ± 1.14 (n=4) | 56.18 ± 2.68 (n=5) | 50.11 ± 1.77 (n=5) | 75.72 ± 1.23 (n=5) | 72.20 ± 0.56 (n=5) | 67.00 ± 1.93 (n=3) | 86.52 ± 0.96 (n=5) | 84.00 ± 1.89 (n=5) | 82.88 ± 4.75 (n=3) | 74.16 ± 0.96 (n=4) | 72.24 ± 3.14 (n=3) | 70.06 ± 1.52 (n=5) |
| appnp+cosine | 62.43 ± 1.34 (n=5) | 59.85 ± 1.76 (n=5) | 56.39 ± 1.29 (n=5) | 75.79 ± 0.91 (n=5) | 73.08 ± 2.10 (n=3) | 70.52 ± 0.52 (n=4) | 87.34 ± 1.19 (n=5) | 85.36 ± 1.24 (n=4) | 81.91 ± 7.09 (n=3) | 74.88 ± 8.41 (n=2) | 74.47 ± 1.52 (n=5) | 73.78 ± 0.99 (n=5) |
| appnp+gate | 61.91 ± 0.88 (n=5) | 57.74 ± 1.61 (n=5) | 54.81 ± 1.89 (n=5) | 74.03 ± 0.75 (n=5) | 71.39 ± 1.93 (n=4) | 66.80 ± 2.97 (n=3) | 86.84 ± 1.34 (n=5) | 84.95 ± 1.76 (n=5) | 81.26 ± 31.26 (n=2) | 73.51 ± 2.89 (n=3) | 71.59 ± 1.78 (n=4) | 70.88 ± 1.37 (n=5) |
| gcn | 60.53 ± 1.72 (n=5) | 54.07 ± 2.45 (n=5) | 47.75 ± 3.14 (n=4) | 75.08 ± 2.44 (n=5) | 69.87 ± 0.79 (n=2) | 62.95 ± 1.33 (n=5) | 81.75 ± 3.23 (n=5) | 77.56 ± 1.81 (n=3) | 70.02 ± 1.19 (n=4) | 73.38 ± 2.06 (n=3) | 69.50 ± 1.40 (n=5) | 66.02 ± 1.80 (n=5) |
| gcn+cosine | 61.99 ± 0.83 (n=5) | 59.52 ± 1.64 (n=4) | 54.00 ± 4.30 (n=3) | 75.79 ± 1.33 (n=3) | 73.08 ± 1.49 (n=4) | 68.02 ± 3.46 (n=5) | 85.29 ± 3.31 (n=3) | 82.06 ± 1.79 (n=4) | 77.33 ± 2.28 (n=5) | 75.14 ± 0.93 (n=5) | 73.29 ± 1.07 (n=5) | 70.98 ± 1.11 (n=5) |
| gcn+gate | 61.79 ± 2.00 (n=5) | 58.02 ± 0.94 (n=5) | 51.83 ± 2.13 (n=3) | 74.72 ± 1.30 (n=4) | 71.59 ± 2.14 (n=3) | 64.79 ± 2.57 (n=5) | 84.42 ± 1.69 (n=4) | 80.30 ± 3.97 (n=3) | 75.53 ± 2.23 (n=5) | 72.86 ± 1.36 (n=4) | 71.10 ± 0.88 (n=5) | 67.54 ± 1.34 (n=5) |
| gcnii | 54.51 ± 2.11 (n=5) | 49.01 ± 7.61 (n=3) | 42.17 ± 2.41 (n=4) | 70.48 ± 4.52 (n=3) | 64.30 ± 1.69 (n=5) | 55.33 ± 2.84 (n=5) | 80.18 ± 8.23 (n=2) | 73.26 ± 2.13 (n=5) | 65.69 ± 1.52 (n=5) | 72.80 ± 0.85 (n=5) | 69.55 ± 1.17 (n=5) | 67.72 ± 1.59 (n=5) |
| gcnii+cosine | 56.28 ± 0.68 (n=4) | 52.26 ± 5.26 (n=3) | 49.66 ± 5.13 (n=5) | 70.98 ± 2.16 (n=5) | 68.10 ± 2.30 (n=5) | 63.02 ± 1.21 (n=5) | 84.74 ± 1.41 (n=4) | 80.93 ± 2.60 (n=5) | 74.00 ± 5.62 (n=5) | 75.13 ± 0.83 (n=5) | 73.77 ± 0.51 (n=5) | 72.22 ± 4.03 (n=3) |
| gcnii+gate | 55.53 ± 1.61 (n=5) | 52.08 ± 14.64 (n=2) | 46.46 ± 5.15 (n=5) | 70.61 ± 1.49 (n=4) | 65.82 ± 2.58 (n=5) | 60.04 ± 1.99 (n=5) | 82.81 ± 3.59 (n=3) | 77.96 ± 1.69 (n=5) | 73.01 ± 4.16 (n=5) | 73.00 ± 1.11 (n=5) | 71.24 ± 0.99 (n=5) | 68.34 ± 1.88 (n=4) |
| sgc | 58.07 ± 6.74 (n=3) | 51.00 ± 6.15 (n=4) | 43.43 ± 2.69 (n=5) | 69.90 ± 2.38 (n=5) | 65.35 ± 2.70 (n=5) | 54.70 ± 2.18 (n=5) | 60.05 ± 5.15 (n=5) | 52.49 ± 6.54 (n=5) | 48.94 ± 4.39 (n=5) | 71.39 ± 1.72 (n=5) | 66.98 ± 2.67 (n=5) | 62.68 ± 0.24 (n=2) |
| sgc+cosine | 59.43 ± 1.19 (n=3) | 55.87 ± 2.92 (n=5) | 51.78 ± 1.72 (n=5) | 71.02 ± 1.98 (n=5) | 68.11 ± 0.51 (n=5) | 62.70 ± 2.77 (n=4) | 66.34 ± 6.13 (n=5) | 60.69 ± 6.08 (n=5) | 51.14 ± 5.90 (n=4) | 72.75 ± 1.33 (n=5) | 71.43 ± 0.44 (n=3) | 67.81 ± 1.68 (n=4) |
| sgc+gate | 58.85 ± 11.80 (n=2) | 54.84 ± 1.56 (n=5) | 49.65 ± 0.91 (n=5) | 69.29 ± 1.42 (n=5) | 65.38 ± 2.35 (n=5) | 58.78 ± 3.33 (n=5) | 66.00 ± 4.71 (n=5) | 61.27 ± 6.97 (n=5) | 53.71 ± 9.63 (n=5) | 70.86 ± 1.39 (n=5) | 69.16 ± 1.30 (n=4) | 64.50 ± 2.36 (n=3) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 782e907f5252 | cora+noise=0.2 | gcn | gcn+cosine | 2 | 1 |
| 8f97aeb65c9c | cora+noise=0.2 | gcnii | gcnii | 2 | 1 |
| 751e1df579b9 | cora+noise=0.2 | gcnii | gcnii+gate | 2 | 1 |
| 3d4a42fb7fe0 | cora+noise=0.2 | gcn | gcn+gate | 2 | 3 |
| fbb3ce3356e9 | cora+noise=0.2 | gcn | gcn+cosine | 2 | 3 |
| bcc68b6e720c | cora+noise=0.2 | gcnii | gcnii | 2 | 3 |
| 6fe8b42483bc | cora+noise=0.4 | gcn | gcn | 2 | 0 |
| 4e0dd481d353 | cora+noise=0.4 | gcn | gcn+gate | 2 | 0 |
| 363ce22beb85 | cora+noise=0.4 | gcn | gcn+cosine | 2 | 0 |
| f8b67d95053d | cora+noise=0.4 | appnp | appnp+cosine | 2 | 2 |
| 68058da49be2 | cora+noise=0.4 | gcn | gcn | 2 | 2 |
| 5ba7a38106d5 | cora+noise=0.4 | gcn | gcn+gate | 2 | 2 |
| 2ccd9ac391bd | cora+noise=0.4 | appnp | appnp+gate | 2 | 4 |
| 3607c96ca5f4 | cora+noise=0.4 | appnp | appnp+cosine | 2 | 4 |
| e88525289264 | cora+noise=0.4 | gcn | gcn | 2 | 4 |
| df87505be529 | cora+noise=0.6 | appnp | appnp | 2 | 1 |
| 4dfce809d55e | cora+noise=0.6 | appnp | appnp+gate | 2 | 1 |
| 97cdbe677715 | cora+noise=0.6 | appnp | appnp+cosine | 2 | 1 |
| 3c5638f52f9f | cora+noise=0.6 | sgc | sgc+cosine | 2 | 3 |
| 02ef84baed25 | cora+noise=0.6 | appnp | appnp | 2 | 3 |
| a552aa4dc849 | cora+noise=0.6 | appnp | appnp+gate | 2 | 3 |
| ae05c728881e | citeseer+noise=0.2 | sgc | sgc+gate | 2 | 0 |
| 03ea731bee4d | citeseer+noise=0.2 | sgc | sgc+cosine | 2 | 0 |
| 379731945abc | citeseer+noise=0.2 | appnp | appnp | 2 | 0 |
| b3a0a0a4f8da | citeseer+noise=0.2 | sgc | sgc | 2 | 2 |
| fac9b5f0c680 | citeseer+noise=0.2 | sgc | sgc+gate | 2 | 2 |
| 9136d1d5dd74 | citeseer+noise=0.2 | sgc | sgc+cosine | 2 | 2 |
| 1b7a889ec9d7 | citeseer+noise=0.2 | gcnii | gcnii+cosine | 2 | 3 |
| 91b6ee7af9d1 | citeseer+noise=0.2 | sgc | sgc | 2 | 4 |
| 334d02ca3ddd | citeseer+noise=0.2 | sgc | sgc+gate | 2 | 4 |
| 0354f71b43da | citeseer+noise=0.4 | gcnii | gcnii+gate | 2 | 0 |
| b48efb84c171 | citeseer+noise=0.4 | gcnii | gcnii+cosine | 2 | 0 |
| 8328a15d465a | citeseer+noise=0.4 | sgc | sgc | 2 | 1 |
| d02d44011d37 | citeseer+noise=0.4 | gcnii | gcnii | 2 | 2 |
| 781f4315f7e2 | citeseer+noise=0.4 | gcnii | gcnii+gate | 2 | 2 |
| 1910edc0c557 | citeseer+noise=0.4 | gcnii | gcnii+cosine | 2 | 2 |
| 9b1fffa71b9d | citeseer+noise=0.4 | gcn | gcn+cosine | 2 | 4 |
| 881ae48c71a6 | citeseer+noise=0.4 | gcnii | gcnii | 2 | 4 |
| 72578d327fcd | citeseer+noise=0.4 | gcnii | gcnii+gate | 2 | 4 |
| f669386494ef | citeseer+noise=0.6 | gcn | gcn+gate | 2 | 1 |
| f937557a8dbb | citeseer+noise=0.6 | gcn | gcn+cosine | 2 | 1 |
| 49e90303f726 | citeseer+noise=0.6 | gcnii | gcnii | 2 | 1 |
| 648c042e4298 | citeseer+noise=0.6 | gcn | gcn | 2 | 3 |
| c861b9ea71b7 | citeseer+noise=0.6 | gcn | gcn+gate | 2 | 3 |
| abde652fb501 | citeseer+noise=0.6 | gcn | gcn+cosine | 2 | 3 |
| 2105d5b88658 | pubmed+noise=0.2 | appnp | appnp+cosine | 2 | 0 |
| 3e808b26435a | pubmed+noise=0.2 | gcn | gcn | 2 | 0 |
| 5375eab53126 | pubmed+noise=0.2 | gcn | gcn+gate | 2 | 0 |
| d4042eb99db0 | pubmed+noise=0.2 | appnp | appnp+gate | 2 | 2 |
| bb803f8a5341 | pubmed+noise=0.2 | appnp | appnp+cosine | 2 | 2 |
| fc54fdcf5b36 | pubmed+noise=0.2 | gcn | gcn | 2 | 2 |
| e4e309108244 | pubmed+noise=0.2 | appnp | appnp | 2 | 4 |
| bfdb5f2448bd | pubmed+noise=0.2 | appnp | appnp+gate | 2 | 4 |
| cefa6427ddd5 | pubmed+noise=0.2 | appnp | appnp+cosine | 2 | 4 |
| 3351a0d822b6 | pubmed+noise=0.4 | sgc | sgc+cosine | 2 | 1 |
| f989c6895a08 | pubmed+noise=0.4 | appnp | appnp | 2 | 1 |
| e574061d48d3 | pubmed+noise=0.4 | appnp | appnp+gate | 2 | 1 |
| 7e3601218ff6 | pubmed+noise=0.4 | sgc | sgc+gate | 2 | 3 |
| f53fa8286cdd | pubmed+noise=0.4 | sgc | sgc+cosine | 2 | 3 |
| 48c79d773c90 | pubmed+noise=0.4 | appnp | appnp | 2 | 3 |
| 054de6986726 | pubmed+noise=0.6 | sgc | sgc | 2 | 0 |
| 5cdf3483796c | pubmed+noise=0.6 | sgc | sgc+gate | 2 | 0 |
| 3fadaeef7254 | pubmed+noise=0.6 | sgc | sgc+cosine | 2 | 0 |
| d61bb178f9aa | pubmed+noise=0.6 | gcnii | gcnii+cosine | 2 | 1 |
| de8d0825860a | pubmed+noise=0.6 | sgc | sgc | 2 | 2 |
| 79f3ca4f7e6b | pubmed+noise=0.6 | sgc | sgc+gate | 2 | 2 |
| dfa6f26279c0 | pubmed+noise=0.6 | gcnii | gcnii+gate | 2 | 3 |
| f0ec9cf35902 | pubmed+noise=0.6 | gcnii | gcnii+cosine | 2 | 3 |
| 017e9e20fa21 | pubmed+noise=0.6 | sgc | sgc | 2 | 4 |
| d7133494fac1 | photo+noise=0.2 | gcnii | gcnii | 2 | 0 |
| f4740c36135b | photo+noise=0.2 | gcnii | gcnii+gate | 2 | 0 |
| c937006c7c7a | photo+noise=0.2 | gcnii | gcnii+cosine | 2 | 0 |
| ab852e9e6191 | photo+noise=0.2 | gcn | gcn+cosine | 2 | 2 |
| e224882a7220 | photo+noise=0.2 | gcnii | gcnii | 2 | 2 |
| c2f97b3b109a | photo+noise=0.2 | gcnii | gcnii+gate | 2 | 2 |
| 9a1e66e33c73 | photo+noise=0.2 | gcn | gcn+gate | 2 | 4 |
| 6d517a6191a3 | photo+noise=0.2 | gcn | gcn+cosine | 2 | 4 |
| 3b7913747e49 | photo+noise=0.2 | gcnii | gcnii | 2 | 4 |
| 3b64700e5ae4 | photo+noise=0.4 | gcn | gcn | 2 | 1 |
| 7d3ab0b68e97 | photo+noise=0.4 | gcn | gcn+gate | 2 | 1 |
| ebd2e82943ef | photo+noise=0.4 | gcn | gcn+cosine | 2 | 1 |
| c3c8555b011a | photo+noise=0.4 | appnp | appnp+cosine | 2 | 3 |
| e523a7b19f3d | photo+noise=0.4 | gcn | gcn | 2 | 3 |
| 185252d2b254 | photo+noise=0.4 | gcn | gcn+gate | 2 | 3 |
| 6ecf6be05900 | photo+noise=0.6 | appnp | appnp+gate | 2 | 0 |
| 48fb239801b9 | photo+noise=0.6 | appnp | appnp+cosine | 2 | 0 |
| b551c351277c | photo+noise=0.6 | gcn | gcn | 2 | 0 |
| 7f4ebc696052 | photo+noise=0.6 | appnp | appnp | 2 | 2 |
| 39f70990192b | photo+noise=0.6 | appnp | appnp+gate | 2 | 2 |
| 0315be7fddbd | photo+noise=0.6 | appnp | appnp+cosine | 2 | 2 |
| 769109e764bd | photo+noise=0.6 | sgc | sgc+cosine | 2 | 4 |
| 18794ee411f3 | photo+noise=0.6 | appnp | appnp | 2 | 4 |
| c706f0fc7d18 | photo+noise=0.6 | appnp | appnp+gate | 2 | 4 |
