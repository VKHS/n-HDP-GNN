# tag_noise

Sweep `configs/tag_noise.toml`: 800 runs expected, 288 completed, 0 failed, 512 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 68acb45d589a218180030d51492e29e40e43f8c8

## test (accuracy in %)

**test**

| tag | tag+noise=0 | tag+noise=0.2 | tag+noise=0.4 | tag+noise=0.6 | tag+noise=0.8 |
|---|---|---|---|---|---|
| appnp | 85.67 ± 0.95 (n=4) | 82.36 ± 1.82 (n=4) | 71.69 ± 2.42 (n=3) | 63.56 ± 1.59 (n=4) | 54.53 ± 4.09 (n=3) |
| appnp+cosine | 86.12 ± 3.23 (n=4) | 83.80 ± 0.96 (n=4) | 77.54 ± 4.15 (n=3) | 66.64 ± 3.06 (n=4) | 57.39 ± 4.06 (n=3) |
| appnp+gate | 88.97 ± 0.92 (n=3) | 84.56 ± 1.30 (n=4) | 77.47 ± 1.72 (n=4) | 66.07 ± 9.88 (n=3) | 55.46 ± 2.16 (n=4) |
| gat | 83.24 ± 1.98 (n=4) | 79.89 ± 1.77 (n=3) | 68.83 ± 2.95 (n=4) | 50.62 ± 5.88 (n=4) | 37.74 ± 8.27 (n=3) |
| gcn | 83.09 ± 1.50 (n=4) | 78.28 ± 4.77 (n=3) | 69.31 ± 3.35 (n=4) | 56.58 ± 2.80 (n=3) | 41.49 ± 4.08 (n=4) |
| gcn+cosine | 84.95 ± 3.77 (n=4) | 81.90 ± 2.03 (n=4) | 75.68 ± 5.99 (n=3) | 65.80 ± 2.43 (n=4) | 53.69 ± 2.71 (n=3) |
| gcn+gate | 84.63 ± 1.53 (n=3) | 82.39 ± 1.21 (n=4) | 74.53 ± 5.12 (n=3) | 62.79 ± 3.94 (n=4) | 50.90 ± 2.83 (n=4) |
| gcnii | 81.97 ± 2.05 (n=4) | 79.60 ± 0.80 (n=3) | 69.11 ± 3.56 (n=4) | 60.79 ± 0.75 (n=4) | 54.88 ± 2.73 (n=3) |
| gcnii+cosine | 83.62 ± 5.06 (n=3) | 77.97 ± 1.83 (n=4) | 70.29 ± 3.25 (n=3) | 63.09 ± 1.15 (n=4) | 56.33 ± 2.39 (n=4) |
| gcnii+gate | 84.54 ± 3.45 (n=4) | 79.03 ± 3.04 (n=4) | 70.68 ± 1.65 (n=3) | 62.95 ± 3.02 (n=4) | 56.45 ± 4.02 (n=3) |
| mlp | 56.54 ± 2.76 (n=4) | 54.97 ± 1.36 (n=3) | 56.84 ± 2.41 (n=4) | 55.79 ± 1.96 (n=4) | 56.84 ± 4.10 (n=3) |
| nhdp | 81.66 ± 3.56 (n=3) | 74.84 ± 4.56 (n=4) | 69.20 ± 0.74 (n=3) | 55.23 ± 7.11 (n=4) | 45.53 ± 2.02 (n=4) |
| nhdp-published | 78.50 ± 5.03 (n=3) | 72.12 ± 3.76 (n=4) | 65.25 ± 2.54 (n=4) | 52.56 ± 7.14 (n=3) | 45.05 ± 2.56 (n=4) |
| sgc | 78.15 ± 1.14 (n=4) | 72.01 ± 3.62 (n=4) | 59.65 ± 7.93 (n=3) | 43.45 ± 3.03 (n=4) | 30.65 ± 4.49 (n=3) |
| sgc+cosine | 79.93 ± 2.90 (n=4) | 75.16 ± 2.75 (n=3) | 65.47 ± 5.46 (n=4) | 51.87 ± 4.44 (n=4) | 38.11 ± 0.61 (n=3) |
| sgc+gate | 83.66 ± 8.88 (n=3) | 78.26 ± 2.74 (n=4) | 68.95 ± 3.83 (n=3) | 50.03 ± 3.66 (n=4) | 36.29 ± 2.54 (n=4) |

## test_macro_f1 (macro-F1 in %)

**test_macro_f1**

| tag | tag+noise=0 | tag+noise=0.2 | tag+noise=0.4 | tag+noise=0.6 | tag+noise=0.8 |
|---|---|---|---|---|---|
| appnp | 84.86 ± 1.90 (n=4) | 81.46 ± 2.18 (n=4) | 70.45 ± 3.50 (n=3) | 62.10 ± 1.46 (n=4) | 53.32 ± 4.54 (n=3) |
| appnp+cosine | 85.18 ± 3.49 (n=4) | 83.22 ± 1.23 (n=4) | 76.40 ± 3.71 (n=3) | 65.42 ± 3.24 (n=4) | 56.20 ± 2.39 (n=3) |
| appnp+gate | 88.28 ± 0.32 (n=3) | 83.61 ± 1.35 (n=4) | 76.64 ± 2.05 (n=4) | 64.52 ± 9.12 (n=3) | 54.34 ± 2.01 (n=4) |
| gat | 82.38 ± 2.45 (n=4) | 78.96 ± 2.51 (n=3) | 67.47 ± 2.93 (n=4) | 49.19 ± 6.51 (n=4) | 36.09 ± 4.69 (n=3) |
| gcn | 82.06 ± 2.78 (n=4) | 77.37 ± 5.61 (n=3) | 68.32 ± 4.26 (n=4) | 55.37 ± 2.85 (n=3) | 39.84 ± 3.47 (n=4) |
| gcn+cosine | 84.05 ± 3.82 (n=4) | 81.08 ± 2.42 (n=4) | 74.47 ± 5.96 (n=3) | 64.74 ± 2.69 (n=4) | 52.47 ± 0.78 (n=3) |
| gcn+gate | 83.54 ± 2.07 (n=3) | 81.38 ± 1.33 (n=4) | 73.16 ± 6.38 (n=3) | 61.66 ± 4.04 (n=4) | 49.60 ± 3.23 (n=4) |
| gcnii | 80.87 ± 3.35 (n=4) | 78.81 ± 0.96 (n=3) | 67.59 ± 4.45 (n=4) | 59.83 ± 1.08 (n=4) | 53.37 ± 2.05 (n=3) |
| gcnii+cosine | 82.17 ± 5.69 (n=3) | 77.05 ± 2.30 (n=4) | 69.24 ± 1.98 (n=3) | 61.92 ± 1.20 (n=4) | 55.43 ± 1.98 (n=4) |
| gcnii+gate | 83.48 ± 3.84 (n=4) | 78.09 ± 3.96 (n=4) | 69.59 ± 1.94 (n=3) | 61.80 ± 3.07 (n=4) | 55.52 ± 3.66 (n=3) |
| mlp | 55.35 ± 2.56 (n=4) | 53.93 ± 1.32 (n=3) | 55.62 ± 2.70 (n=4) | 54.72 ± 1.81 (n=4) | 55.68 ± 4.25 (n=3) |
| nhdp | 80.38 ± 3.10 (n=3) | 73.92 ± 5.59 (n=4) | 67.92 ± 1.78 (n=3) | 53.84 ± 6.81 (n=4) | 44.07 ± 1.50 (n=4) |
| nhdp-published | 77.39 ± 6.62 (n=3) | 71.48 ± 4.27 (n=4) | 63.97 ± 2.70 (n=4) | 51.25 ± 4.96 (n=3) | 43.96 ± 2.62 (n=4) |
| sgc | 76.87 ± 1.17 (n=4) | 70.83 ± 3.88 (n=4) | 57.71 ± 8.33 (n=3) | 42.20 ± 3.27 (n=4) | 29.83 ± 2.89 (n=3) |
| sgc+cosine | 78.90 ± 3.76 (n=4) | 74.07 ± 2.35 (n=3) | 63.91 ± 5.71 (n=4) | 50.38 ± 4.76 (n=4) | 37.22 ± 2.27 (n=3) |
| sgc+gate | 82.70 ± 8.61 (n=3) | 77.22 ± 2.82 (n=4) | 67.66 ± 3.28 (n=3) | 48.52 ± 3.34 (n=4) | 35.33 ± 2.09 (n=4) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| df0f60ec00ce | tag+noise=0 | nhdp | nhdp-published | 2 | 0 |
| 08866b1848ca | tag+noise=0 | nhdp | nhdp | 2 | 0 |
| 36cccddea43a | tag+noise=0 | appnp | appnp+gate | 8 | 0 |
| 6265e16f33c0 | tag+noise=0 | sgc | sgc+gate | 4 | 0 |
| c463fd5ca043 | tag+noise=0 | gcn | gcn+gate | 2 | 0 |
| d02506c74981 | tag+noise=0 | gcnii | gcnii+cosine | 16 | 0 |
| d4af30ef5d1c | tag+noise=0 | sgc | sgc | 2 | 0 |
| c7d536911e8d | tag+noise=0 | mlp | mlp | 2 | 0 |
| bfcd61eb3301 | tag+noise=0 | nhdp | nhdp | 2 | 1 |
| 5d1ab5c80eac | tag+noise=0 | appnp | appnp+gate | 8 | 1 |
| a813bd65ecd7 | tag+noise=0 | gcnii | gcnii+gate | 16 | 1 |
| c9990fcaeee6 | tag+noise=0 | sgc | sgc+gate | 4 | 1 |
| a8726ef4eb23 | tag+noise=0 | gcn | gcn+gate | 2 | 1 |
| 9bc5a77f4b4c | tag+noise=0 | appnp | appnp+cosine | 8 | 1 |
| 480eeaf68ac1 | tag+noise=0 | gcnii | gcnii+cosine | 16 | 1 |
| 1017cf49de5c | tag+noise=0 | sgc | sgc+cosine | 4 | 1 |
| d20c62afb832 | tag+noise=0 | gcn | gcn+cosine | 2 | 1 |
| 50b66e2a37a2 | tag+noise=0 | appnp | appnp | 8 | 1 |
| 1fc8677b8cf8 | tag+noise=0 | gcnii | gcnii | 8 | 1 |
| 73407eb9de16 | tag+noise=0 | gcn | gcn | 2 | 1 |
| f29664c5860b | tag+noise=0 | gat | gat | 2 | 1 |
| 4a0cb8775b06 | tag+noise=0 | nhdp | nhdp-published | 2 | 2 |
| 857de735c4da | tag+noise=0 | gcn | gcn+gate | 2 | 2 |
| 502a6dfffbb6 | tag+noise=0 | sgc | sgc+cosine | 4 | 2 |
| a65da86197de | tag+noise=0 | appnp | appnp | 8 | 2 |
| cfbc730d130a | tag+noise=0 | gcnii | gcnii | 8 | 2 |
| 4625d0d0ce15 | tag+noise=0 | sgc | sgc | 2 | 2 |
| 894136c558be | tag+noise=0 | gcn | gcn | 2 | 2 |
| d89c07c96766 | tag+noise=0 | gat | gat | 2 | 2 |
| 3572f8cb97eb | tag+noise=0 | mlp | mlp | 2 | 2 |
| 8c49d4d9e710 | tag+noise=0 | nhdp | nhdp-published | 2 | 3 |
| e1591552d85d | tag+noise=0 | nhdp | nhdp | 2 | 3 |
| 2c92cf65eb78 | tag+noise=0 | appnp | appnp+gate | 8 | 3 |
| 5209ae546540 | tag+noise=0 | gcnii | gcnii+gate | 16 | 3 |
| acbbaeab705d | tag+noise=0 | sgc | sgc+gate | 4 | 3 |
| 89e9c626330e | tag+noise=0 | appnp | appnp+cosine | 8 | 3 |
| 9ca1d7c3490a | tag+noise=0 | gcnii | gcnii+cosine | 16 | 3 |
| d7dada724a2c | tag+noise=0 | gcn | gcn+cosine | 2 | 3 |
| ee906fd43116 | tag+noise=0 | gat | gat | 2 | 3 |
| a8bb831b9c52 | tag+noise=0 | nhdp | nhdp | 2 | 4 |
| 4c89a7502d13 | tag+noise=0 | gcnii | gcnii+gate | 16 | 4 |
| 0e5e4613fe50 | tag+noise=0 | sgc | sgc+gate | 4 | 4 |
| cfcf29d6cd48 | tag+noise=0 | gcn | gcn+gate | 2 | 4 |
| d13e7107066f | tag+noise=0 | appnp | appnp+cosine | 8 | 4 |
| 625c1530e2bb | tag+noise=0 | gcnii | gcnii+cosine | 16 | 4 |
| f7ffbe1e4193 | tag+noise=0 | sgc | sgc+cosine | 4 | 4 |
| 20e1711d7a27 | tag+noise=0 | gcn | gcn+cosine | 2 | 4 |
| 820fb6cfc06a | tag+noise=0 | appnp | appnp | 8 | 4 |
| 446172d62c62 | tag+noise=0 | gcnii | gcnii | 8 | 4 |
| 9d52402bd22c | tag+noise=0 | sgc | sgc | 2 | 4 |
| b13e4c44d850 | tag+noise=0 | gcn | gcn | 2 | 4 |
| 548e4f671599 | tag+noise=0 | mlp | mlp | 2 | 4 |
| b46d68cea926 | tag+noise=0 | nhdp | nhdp-published | 2 | 5 |
| 9d75571a0734 | tag+noise=0 | appnp | appnp+gate | 8 | 5 |
| 3936783676e3 | tag+noise=0 | gcnii | gcnii+cosine | 16 | 5 |
| 5c825e0fd149 | tag+noise=0 | appnp | appnp | 8 | 5 |
| 66e9f9357b2d | tag+noise=0 | sgc | sgc | 2 | 5 |
| 99330b3e2768 | tag+noise=0 | gcn | gcn | 2 | 5 |
| cf736cfcf6ef | tag+noise=0 | gat | gat | 2 | 5 |
| d96989467887 | tag+noise=0 | mlp | mlp | 2 | 5 |
| 593b483cdc5e | tag+noise=0 | nhdp | nhdp-published | 2 | 6 |
| 1a843da114db | tag+noise=0 | nhdp | nhdp | 2 | 6 |
| bc01079234d0 | tag+noise=0 | appnp | appnp+gate | 8 | 6 |
| 2f63e68c2675 | tag+noise=0 | gcnii | gcnii+gate | 16 | 6 |
| f2c081e1c0c3 | tag+noise=0 | sgc | sgc+gate | 4 | 6 |
| e283f1b0b58b | tag+noise=0 | gcn | gcn+gate | 2 | 6 |
| 1bc60dfa8aed | tag+noise=0 | appnp | appnp+cosine | 8 | 6 |
| 5eb987440665 | tag+noise=0 | sgc | sgc+cosine | 4 | 6 |
| f0a4e1051bd7 | tag+noise=0 | gcn | gcn+cosine | 2 | 6 |
| c798241ef344 | tag+noise=0 | gcnii | gcnii | 8 | 6 |
| 45ed38fd9be7 | tag+noise=0 | nhdp | nhdp-published | 2 | 7 |
| 1d0093944d25 | tag+noise=0 | gcnii | gcnii+gate | 16 | 7 |
| c74cca582477 | tag+noise=0 | gcn | gcn+gate | 2 | 7 |
| f88d85030d0e | tag+noise=0 | appnp | appnp+cosine | 8 | 7 |
| fb7827d832f1 | tag+noise=0 | gcnii | gcnii+cosine | 16 | 7 |
| d99b1b64505e | tag+noise=0 | sgc | sgc+cosine | 4 | 7 |
| 52532fddcdcb | tag+noise=0 | gcn | gcn+cosine | 2 | 7 |
| 44610ae31fb8 | tag+noise=0 | appnp | appnp | 8 | 7 |
| 62c91ddd4f6b | tag+noise=0 | gcnii | gcnii | 8 | 7 |
| 5e978c886e72 | tag+noise=0 | sgc | sgc | 2 | 7 |
| 7455303f72b9 | tag+noise=0 | gcn | gcn | 2 | 7 |
| 3d8d93d61242 | tag+noise=0 | gat | gat | 2 | 7 |
| 468cd706aeeb | tag+noise=0 | mlp | mlp | 2 | 7 |
| b278446c172d | tag+noise=0 | nhdp | nhdp | 2 | 8 |
| 7d229376fa68 | tag+noise=0 | appnp | appnp+gate | 8 | 8 |
| 254c0cb27399 | tag+noise=0 | sgc | sgc+gate | 4 | 8 |
| 912cefa7d69f | tag+noise=0 | gcn | gcn+cosine | 2 | 8 |
| a4a0094187f4 | tag+noise=0 | sgc | sgc | 2 | 8 |
| a110a49f4fbe | tag+noise=0 | gat | gat | 2 | 8 |
| a2d93780d69a | tag+noise=0 | mlp | mlp | 2 | 8 |
| 4c882a906f14 | tag+noise=0 | nhdp | nhdp-published | 2 | 9 |
| 972c82748f26 | tag+noise=0 | nhdp | nhdp | 2 | 9 |
| 75f88b93d2f7 | tag+noise=0 | appnp | appnp+gate | 8 | 9 |
| e9e49edec095 | tag+noise=0 | gcnii | gcnii+gate | 16 | 9 |
| a018deae76e8 | tag+noise=0 | sgc | sgc+gate | 4 | 9 |
| d762319823d8 | tag+noise=0 | gcn | gcn+gate | 2 | 9 |
| 7d2fdb4c907c | tag+noise=0 | appnp | appnp+cosine | 8 | 9 |
| b920175a04ff | tag+noise=0 | gcnii | gcnii+cosine | 16 | 9 |
| 7fc6e4c23d8b | tag+noise=0 | sgc | sgc+cosine | 4 | 9 |
| 818ee91335ac | tag+noise=0 | appnp | appnp | 8 | 9 |
| 22e2ee8f595f | tag+noise=0 | gcnii | gcnii | 8 | 9 |
| 07ff706aeec3 | tag+noise=0 | gcn | gcn | 2 | 9 |
| 77ec299057f1 | tag+noise=0.2 | appnp | appnp+gate | 8 | 0 |
| 63fb1f52a525 | tag+noise=0.2 | gcn | gcn+gate | 2 | 0 |
| ecb51b9ed2c6 | tag+noise=0.2 | gcnii | gcnii+cosine | 16 | 0 |
| 0a12faba4c25 | tag+noise=0.2 | sgc | sgc+cosine | 4 | 0 |
| 3833a6ce3ed5 | tag+noise=0.2 | gcn | gcn+cosine | 2 | 0 |
| 6b17ca370f8e | tag+noise=0.2 | appnp | appnp | 8 | 0 |
| 0baed9a14b86 | tag+noise=0.2 | gcnii | gcnii | 8 | 0 |
| 903bf70ece24 | tag+noise=0.2 | sgc | sgc | 2 | 0 |
| 99b78c0698d1 | tag+noise=0.2 | gcn | gcn | 2 | 0 |
| 3eb2a7cc85ef | tag+noise=0.2 | gat | gat | 2 | 0 |
| f900aad79791 | tag+noise=0.2 | mlp | mlp | 2 | 0 |
| cfe671460434 | tag+noise=0.2 | nhdp | nhdp-published | 2 | 1 |
| 1912d2af42aa | tag+noise=0.2 | nhdp | nhdp | 2 | 1 |
| aafa2c776367 | tag+noise=0.2 | gcnii | gcnii+gate | 16 | 1 |
| 96f99e5fcbc5 | tag+noise=0.2 | sgc | sgc+gate | 4 | 1 |
| 3ae251ca625f | tag+noise=0.2 | appnp | appnp+cosine | 8 | 1 |
| 8ed137c0b676 | tag+noise=0.2 | gcnii | gcnii | 8 | 1 |
| 46e77ada1264 | tag+noise=0.2 | gat | gat | 2 | 1 |
| 1c4eccef0475 | tag+noise=0.2 | nhdp | nhdp-published | 2 | 2 |
| e565a5558895 | tag+noise=0.2 | nhdp | nhdp | 2 | 2 |
| 4e961916bf7d | tag+noise=0.2 | appnp | appnp+gate | 8 | 2 |
| bc33a997dd4b | tag+noise=0.2 | gcnii | gcnii+gate | 16 | 2 |
| 41d6b1ecb677 | tag+noise=0.2 | sgc | sgc+gate | 4 | 2 |
| 903a6b53c9be | tag+noise=0.2 | gcn | gcn+gate | 2 | 2 |
| f20e98da2734 | tag+noise=0.2 | appnp | appnp+cosine | 8 | 2 |
| 515c79eee6f7 | tag+noise=0.2 | gcnii | gcnii+cosine | 16 | 2 |
| 2982e0ae99f8 | tag+noise=0.2 | sgc | sgc+cosine | 4 | 2 |
| 658a1aadd8ce | tag+noise=0.2 | gcn | gcn+cosine | 2 | 2 |
| 7863fd25f08c | tag+noise=0.2 | appnp | appnp | 8 | 2 |
| 5ec816e1831b | tag+noise=0.2 | sgc | sgc | 2 | 2 |
| 068e221d9021 | tag+noise=0.2 | gcn | gcn | 2 | 2 |
| aa83ea05cece | tag+noise=0.2 | mlp | mlp | 2 | 2 |
| da72dffd7cbc | tag+noise=0.2 | sgc | sgc+gate | 4 | 3 |
| af4940ec73a3 | tag+noise=0.2 | gcnii | gcnii+cosine | 16 | 3 |
| b2bcfc173cdc | tag+noise=0.2 | gcn | gcn+cosine | 2 | 3 |
| fdbb0add058e | tag+noise=0.2 | appnp | appnp | 8 | 3 |
| ded16be23439 | tag+noise=0.2 | gcnii | gcnii | 8 | 3 |
| 3b6efda068be | tag+noise=0.2 | sgc | sgc | 2 | 3 |
| bb810fa730ff | tag+noise=0.2 | gcn | gcn | 2 | 3 |
| c408e90a9958 | tag+noise=0.2 | gat | gat | 2 | 3 |
| c0eca5a7ffa1 | tag+noise=0.2 | mlp | mlp | 2 | 3 |
| 0b175e61c512 | tag+noise=0.2 | nhdp | nhdp-published | 2 | 4 |
| 399deb83423b | tag+noise=0.2 | nhdp | nhdp | 2 | 4 |
| be1aff1d5b59 | tag+noise=0.2 | appnp | appnp+gate | 8 | 4 |
| cf8abb0e262b | tag+noise=0.2 | gcnii | gcnii+gate | 16 | 4 |
| a5909394a339 | tag+noise=0.2 | gcn | gcn+gate | 2 | 4 |
| 62f1afce87fc | tag+noise=0.2 | appnp | appnp+cosine | 8 | 4 |
| f01f38650969 | tag+noise=0.2 | sgc | sgc+cosine | 4 | 4 |
| 4a1fc4315088 | tag+noise=0.2 | gcn | gcn | 2 | 4 |
| 8566890ae5da | tag+noise=0.2 | nhdp | nhdp-published | 2 | 5 |
| 029f9fa32c3b | tag+noise=0.2 | appnp | appnp+gate | 8 | 5 |
| 4046229bdd3f | tag+noise=0.2 | gcnii | gcnii+gate | 16 | 5 |
| 7e77b6757d09 | tag+noise=0.2 | sgc | sgc+gate | 4 | 5 |
| 7986303c0830 | tag+noise=0.2 | gcn | gcn+gate | 2 | 5 |
| dd70815ea0df | tag+noise=0.2 | appnp | appnp+cosine | 8 | 5 |
| 9e3a59fd8191 | tag+noise=0.2 | gcnii | gcnii+cosine | 16 | 5 |
| e9cb463c1764 | tag+noise=0.2 | sgc | sgc+cosine | 4 | 5 |
| e50e8dde1095 | tag+noise=0.2 | gcn | gcn+cosine | 2 | 5 |
| 4c85ad682413 | tag+noise=0.2 | appnp | appnp | 8 | 5 |
| 04a622c90a16 | tag+noise=0.2 | gcnii | gcnii | 8 | 5 |
| 27af4dccc168 | tag+noise=0.2 | sgc | sgc | 2 | 5 |
| 06d15fdc710c | tag+noise=0.2 | gat | gat | 2 | 5 |
| 78d643a448dc | tag+noise=0.2 | mlp | mlp | 2 | 5 |
| 625d0c04b590 | tag+noise=0.2 | nhdp | nhdp | 2 | 6 |
| b165568dcbb3 | tag+noise=0.2 | appnp | appnp+cosine | 8 | 6 |
| 4669bc068329 | tag+noise=0.2 | gcn | gcn+cosine | 2 | 6 |
| 7a7f474cd329 | tag+noise=0.2 | gcnii | gcnii | 8 | 6 |
| f423a4e2ebc9 | tag+noise=0.2 | sgc | sgc | 2 | 6 |
| 18a14cf8f58c | tag+noise=0.2 | gcn | gcn | 2 | 6 |
| 15978f738bd7 | tag+noise=0.2 | gat | gat | 2 | 6 |
| 50afcc116134 | tag+noise=0.2 | mlp | mlp | 2 | 6 |
| 000b2aa998d4 | tag+noise=0.2 | nhdp | nhdp-published | 2 | 7 |
| 6d030ff2590e | tag+noise=0.2 | nhdp | nhdp | 2 | 7 |
| 6b2d7638c08a | tag+noise=0.2 | appnp | appnp+gate | 8 | 7 |
| 95addea63fea | tag+noise=0.2 | gcnii | gcnii+gate | 16 | 7 |
| 49e573ce8a08 | tag+noise=0.2 | sgc | sgc+gate | 4 | 7 |
| 73743e42134f | tag+noise=0.2 | gcn | gcn+gate | 2 | 7 |
| 85acc40d08ec | tag+noise=0.2 | gcnii | gcnii+cosine | 16 | 7 |
| 8660cd2c884c | tag+noise=0.2 | sgc | sgc+cosine | 4 | 7 |
| 28807a19fd40 | tag+noise=0.2 | appnp | appnp | 8 | 7 |
| 96e3585e2b60 | tag+noise=0.2 | mlp | mlp | 2 | 7 |
| dcae54daf5a4 | tag+noise=0.2 | appnp | appnp+gate | 8 | 8 |
| 0b230e830dc4 | tag+noise=0.2 | sgc | sgc+gate | 4 | 8 |
| 8c190cdec408 | tag+noise=0.2 | gcn | gcn+gate | 2 | 8 |
| a6cfd8f98e25 | tag+noise=0.2 | appnp | appnp+cosine | 8 | 8 |
| 71ef7b37d734 | tag+noise=0.2 | gcnii | gcnii+cosine | 16 | 8 |
| 61a87f0baf14 | tag+noise=0.2 | sgc | sgc+cosine | 4 | 8 |
| 821303b7c299 | tag+noise=0.2 | gcn | gcn+cosine | 2 | 8 |
| cafb3a95bc7b | tag+noise=0.2 | appnp | appnp | 8 | 8 |
| 277f40bc638f | tag+noise=0.2 | gcnii | gcnii | 8 | 8 |
| 823656953b90 | tag+noise=0.2 | sgc | sgc | 2 | 8 |
| 76bdc2dd60bf | tag+noise=0.2 | gcn | gcn | 2 | 8 |
| 01886b2ebb08 | tag+noise=0.2 | gat | gat | 2 | 8 |
| e1ad24fb3264 | tag+noise=0.2 | nhdp | nhdp-published | 2 | 9 |
| a02dd1feab43 | tag+noise=0.2 | nhdp | nhdp | 2 | 9 |
| 81ae4c1bdc9f | tag+noise=0.2 | gcnii | gcnii+gate | 16 | 9 |
| 0662200f22e2 | tag+noise=0.2 | sgc | sgc+cosine | 4 | 9 |
| daff1e65f243 | tag+noise=0.2 | gcnii | gcnii | 8 | 9 |
| 5a3e322c9251 | tag+noise=0.2 | gcn | gcn | 2 | 9 |
| 67d4e8093291 | tag+noise=0.2 | gat | gat | 2 | 9 |
| cee58417a6b3 | tag+noise=0.2 | mlp | mlp | 2 | 9 |
| f0681411ec1d | tag+noise=0.4 | nhdp | nhdp-published | 2 | 0 |
| b78fded47b53 | tag+noise=0.4 | nhdp | nhdp | 2 | 0 |
| d4a9636fe87c | tag+noise=0.4 | appnp | appnp+gate | 8 | 0 |
| 958595944d81 | tag+noise=0.4 | gcnii | gcnii+gate | 16 | 0 |
| c00981b3eda9 | tag+noise=0.4 | sgc | sgc+gate | 4 | 0 |
| a0b7ad9fa60c | tag+noise=0.4 | gcn | gcn+gate | 2 | 0 |
| 5634fd9591a4 | tag+noise=0.4 | appnp | appnp+cosine | 8 | 0 |
| 164a81eda0ee | tag+noise=0.4 | gcnii | gcnii+cosine | 16 | 0 |
| 8677435e3955 | tag+noise=0.4 | gcn | gcn+cosine | 2 | 0 |
| 57c58bd4d791 | tag+noise=0.4 | appnp | appnp | 8 | 0 |
| 6326f4d1c86f | tag+noise=0.4 | sgc | sgc | 2 | 0 |
| 44037489ee42 | tag+noise=0.4 | nhdp | nhdp | 2 | 1 |
| f4f93fba4ff7 | tag+noise=0.4 | sgc | sgc+gate | 4 | 1 |
| fb280a894c77 | tag+noise=0.4 | appnp | appnp+cosine | 8 | 1 |
| e9f4142d8a27 | tag+noise=0.4 | gcnii | gcnii+cosine | 16 | 1 |
| 1d4a4f96d9f6 | tag+noise=0.4 | sgc | sgc+cosine | 4 | 1 |
| 0fa1c18471bc | tag+noise=0.4 | gcn | gcn+cosine | 2 | 1 |
| 002619d58112 | tag+noise=0.4 | appnp | appnp | 8 | 1 |
| 34a2e1a07ba0 | tag+noise=0.4 | gcnii | gcnii | 8 | 1 |
| 5851efdfa853 | tag+noise=0.4 | sgc | sgc | 2 | 1 |
| b1e0d4b6da03 | tag+noise=0.4 | gcn | gcn | 2 | 1 |
| baa47e9e0a28 | tag+noise=0.4 | gat | gat | 2 | 1 |
| f0bf7ecb915f | tag+noise=0.4 | mlp | mlp | 2 | 1 |
| 82a7f09e0b0f | tag+noise=0.4 | nhdp | nhdp-published | 2 | 2 |
| 928f6ff8b009 | tag+noise=0.4 | appnp | appnp+gate | 8 | 2 |
| 8085b1b51f5b | tag+noise=0.4 | gcnii | gcnii+gate | 16 | 2 |
| 5bf89110c7df | tag+noise=0.4 | gcn | gcn+gate | 2 | 2 |
| 21ab371a56c3 | tag+noise=0.4 | appnp | appnp | 8 | 2 |
| 16b7f8122b75 | tag+noise=0.4 | gcn | gcn | 2 | 2 |
| 850278072028 | tag+noise=0.4 | mlp | mlp | 2 | 2 |
| 9432bf1d465c | tag+noise=0.4 | nhdp | nhdp-published | 2 | 3 |
| a0bab3591ea1 | tag+noise=0.4 | nhdp | nhdp | 2 | 3 |
| d4badede68dc | tag+noise=0.4 | appnp | appnp+gate | 8 | 3 |
| 64b22db2e5ec | tag+noise=0.4 | gcnii | gcnii+gate | 16 | 3 |
| 76488074e46d | tag+noise=0.4 | sgc | sgc+gate | 4 | 3 |
| b3d6891bc467 | tag+noise=0.4 | gcn | gcn+gate | 2 | 3 |
| 838c30b1a63e | tag+noise=0.4 | appnp | appnp+cosine | 8 | 3 |
| fb888e2540a8 | tag+noise=0.4 | gcnii | gcnii+cosine | 16 | 3 |
| 54c931f94166 | tag+noise=0.4 | sgc | sgc+cosine | 4 | 3 |
| 78a9d518c0e2 | tag+noise=0.4 | gcn | gcn+cosine | 2 | 3 |
| df5c4ce3745b | tag+noise=0.4 | gcnii | gcnii | 8 | 3 |
| 16753d8aa50e | tag+noise=0.4 | sgc | sgc | 2 | 3 |
| d4d6f7e70f32 | tag+noise=0.4 | gat | gat | 2 | 3 |
| c5f2cc3dc7f8 | tag+noise=0.4 | gcnii | gcnii+gate | 16 | 4 |
| 2241d3e2edda | tag+noise=0.4 | appnp | appnp+cosine | 8 | 4 |
| 72651ef9b9b6 | tag+noise=0.4 | sgc | sgc+cosine | 4 | 4 |
| 111199d0cfc0 | tag+noise=0.4 | gcn | gcn+cosine | 2 | 4 |
| 5e6571ab505e | tag+noise=0.4 | appnp | appnp | 8 | 4 |
| 5cb90dbe063f | tag+noise=0.4 | gcnii | gcnii | 8 | 4 |
| 26aede3b3961 | tag+noise=0.4 | sgc | sgc | 2 | 4 |
| 85becac035e8 | tag+noise=0.4 | gcn | gcn | 2 | 4 |
| 3aca2b562470 | tag+noise=0.4 | gat | gat | 2 | 4 |
| 61bfb0b01506 | tag+noise=0.4 | mlp | mlp | 2 | 4 |
| e140e050d569 | tag+noise=0.4 | nhdp | nhdp-published | 2 | 5 |
| d186f839b560 | tag+noise=0.4 | nhdp | nhdp | 2 | 5 |
| c10939244bec | tag+noise=0.4 | appnp | appnp+gate | 8 | 5 |
| f5b5552d4f91 | tag+noise=0.4 | sgc | sgc+gate | 4 | 5 |
| b0c940eb14b2 | tag+noise=0.4 | gcn | gcn+gate | 2 | 5 |
| f3fda937e562 | tag+noise=0.4 | gcnii | gcnii+cosine | 16 | 5 |
| 791979fd0899 | tag+noise=0.4 | sgc | sgc | 2 | 5 |
| 2279f893b61c | tag+noise=0.4 | mlp | mlp | 2 | 5 |
| 3818ffb2b8fe | tag+noise=0.4 | nhdp | nhdp | 2 | 6 |
| af549ff99d67 | tag+noise=0.4 | appnp | appnp+gate | 8 | 6 |
| f6d6d1013b2d | tag+noise=0.4 | gcnii | gcnii+gate | 16 | 6 |
| b702dad5f151 | tag+noise=0.4 | sgc | sgc+gate | 4 | 6 |
| 94cf254a7419 | tag+noise=0.4 | gcn | gcn+gate | 2 | 6 |
| aa7299c11b2f | tag+noise=0.4 | appnp | appnp+cosine | 8 | 6 |
| 2b6d8c24b97e | tag+noise=0.4 | gcnii | gcnii+cosine | 16 | 6 |
| 3f13c260d56d | tag+noise=0.4 | sgc | sgc+cosine | 4 | 6 |
| 727b394d53c7 | tag+noise=0.4 | gcn | gcn+cosine | 2 | 6 |
| 3bea38aef9dc | tag+noise=0.4 | appnp | appnp | 8 | 6 |
| f0ef94a7832d | tag+noise=0.4 | gcnii | gcnii | 8 | 6 |
| 0fc4fb99bd0b | tag+noise=0.4 | gcn | gcn | 2 | 6 |
| d1a99f0c102d | tag+noise=0.4 | gat | gat | 2 | 6 |
| e883b916d6f0 | tag+noise=0.4 | nhdp | nhdp-published | 2 | 7 |
| 9e07aa358069 | tag+noise=0.4 | gcn | gcn+gate | 2 | 7 |
| a94ac7d15724 | tag+noise=0.4 | sgc | sgc+cosine | 4 | 7 |
| 183b85e425c5 | tag+noise=0.4 | appnp | appnp | 8 | 7 |
| 969a45bce11d | tag+noise=0.4 | gcnii | gcnii | 8 | 7 |
| d85ec761d84b | tag+noise=0.4 | sgc | sgc | 2 | 7 |
| 5717981ed9de | tag+noise=0.4 | gcn | gcn | 2 | 7 |
| 9bca75b3e5d4 | tag+noise=0.4 | gat | gat | 2 | 7 |
| fbabff8667fe | tag+noise=0.4 | mlp | mlp | 2 | 7 |
| 80b3fe3adbc7 | tag+noise=0.4 | nhdp | nhdp-published | 2 | 8 |
| 886f18d1b7fe | tag+noise=0.4 | nhdp | nhdp | 2 | 8 |
| 3452f5b622bc | tag+noise=0.4 | appnp | appnp+gate | 8 | 8 |
| 7633f4306256 | tag+noise=0.4 | gcnii | gcnii+gate | 16 | 8 |
| ed8b6ddba11a | tag+noise=0.4 | sgc | sgc+gate | 4 | 8 |
| 3b4cf663f3d9 | tag+noise=0.4 | appnp | appnp+cosine | 8 | 8 |
| 82bf9b326724 | tag+noise=0.4 | gcnii | gcnii+cosine | 16 | 8 |
| fa628027b641 | tag+noise=0.4 | gcn | gcn+cosine | 2 | 8 |
| 475b8b6f2159 | tag+noise=0.4 | gat | gat | 2 | 8 |
| d12c0a4ccfca | tag+noise=0.4 | nhdp | nhdp | 2 | 9 |
| 6d569430c9fd | tag+noise=0.4 | gcnii | gcnii+gate | 16 | 9 |
| 83cabfacba2e | tag+noise=0.4 | sgc | sgc+gate | 4 | 9 |
| c8ff7e32c271 | tag+noise=0.4 | gcn | gcn+gate | 2 | 9 |
| b17ddf0f8fe5 | tag+noise=0.4 | appnp | appnp+cosine | 8 | 9 |
| 1bf4174e9bdd | tag+noise=0.4 | gcnii | gcnii+cosine | 16 | 9 |
| dd08e3e86117 | tag+noise=0.4 | sgc | sgc+cosine | 4 | 9 |
| a0a8a8c2b001 | tag+noise=0.4 | gcn | gcn+cosine | 2 | 9 |
| 40bd77c34a1d | tag+noise=0.4 | appnp | appnp | 8 | 9 |
| 5c75266fc9d4 | tag+noise=0.4 | gcnii | gcnii | 8 | 9 |
| b235bb03072d | tag+noise=0.4 | sgc | sgc | 2 | 9 |
| ae61db3ed23f | tag+noise=0.4 | gcn | gcn | 2 | 9 |
| 54e0be2ee9ab | tag+noise=0.4 | mlp | mlp | 2 | 9 |
| 870c339ca68f | tag+noise=0.6 | nhdp | nhdp-published | 2 | 0 |
| e8a13d51baf3 | tag+noise=0.6 | appnp | appnp+gate | 8 | 0 |
| ec29a6bfca6a | tag+noise=0.6 | gcnii | gcnii+cosine | 16 | 0 |
| 8d2fcc685f9f | tag+noise=0.6 | appnp | appnp | 8 | 0 |
| 0bc1f56b79f4 | tag+noise=0.6 | sgc | sgc | 2 | 0 |
| 00819627525d | tag+noise=0.6 | gcn | gcn | 2 | 0 |
| ebab2a4449e5 | tag+noise=0.6 | gat | gat | 2 | 0 |
| 9d8b7f0016e9 | tag+noise=0.6 | mlp | mlp | 2 | 0 |
| 60506164d0cb | tag+noise=0.6 | nhdp | nhdp-published | 2 | 1 |
| 318ccfa5c56a | tag+noise=0.6 | nhdp | nhdp | 2 | 1 |
| aaa469cdcf57 | tag+noise=0.6 | appnp | appnp+gate | 8 | 1 |
| 46c26b5efb1f | tag+noise=0.6 | gcnii | gcnii+gate | 16 | 1 |
| e8c07a293c88 | tag+noise=0.6 | sgc | sgc+gate | 4 | 1 |
| 46faff191cbc | tag+noise=0.6 | gcn | gcn+gate | 2 | 1 |
| c3fd7afb674c | tag+noise=0.6 | appnp | appnp+cosine | 8 | 1 |
| 698f68f1ce28 | tag+noise=0.6 | sgc | sgc+cosine | 4 | 1 |
| fda6844dd389 | tag+noise=0.6 | gcn | gcn+cosine | 2 | 1 |
| 6fc52885fb01 | tag+noise=0.6 | gcnii | gcnii | 8 | 1 |
| f0850beff548 | tag+noise=0.6 | nhdp | nhdp-published | 2 | 2 |
| 2b39326a5c9f | tag+noise=0.6 | gcnii | gcnii+gate | 16 | 2 |
| 2550b8a2f29d | tag+noise=0.6 | gcn | gcn+gate | 2 | 2 |
| 6098b0bc4a71 | tag+noise=0.6 | appnp | appnp+cosine | 8 | 2 |
| 2d0f65774e14 | tag+noise=0.6 | gcnii | gcnii+cosine | 16 | 2 |
| 21baa3ba677b | tag+noise=0.6 | sgc | sgc+cosine | 4 | 2 |
| 982c716db966 | tag+noise=0.6 | gcn | gcn+cosine | 2 | 2 |
| 747dd9f79b87 | tag+noise=0.6 | appnp | appnp | 8 | 2 |
| 348d2b0d72bb | tag+noise=0.6 | gcnii | gcnii | 8 | 2 |
| 856d25101032 | tag+noise=0.6 | sgc | sgc | 2 | 2 |
| 460d7ae92d14 | tag+noise=0.6 | gcn | gcn | 2 | 2 |
| 3e70fd8c2839 | tag+noise=0.6 | gat | gat | 2 | 2 |
| 152b25bd6fa6 | tag+noise=0.6 | mlp | mlp | 2 | 2 |
| 172eb21880fb | tag+noise=0.6 | nhdp | nhdp | 2 | 3 |
| 29f5ea187fbc | tag+noise=0.6 | appnp | appnp+gate | 8 | 3 |
| 3b19a9ab28c3 | tag+noise=0.6 | sgc | sgc+gate | 4 | 3 |
| a288c76104bb | tag+noise=0.6 | gcn | gcn+cosine | 2 | 3 |
| 260f5c6e9ed4 | tag+noise=0.6 | sgc | sgc | 2 | 3 |
| a5ee897762b4 | tag+noise=0.6 | gat | gat | 2 | 3 |
| 4f0369f5afc5 | tag+noise=0.6 | mlp | mlp | 2 | 3 |
| 64c3d15a1752 | tag+noise=0.6 | nhdp | nhdp-published | 2 | 4 |
| ac192414dfd2 | tag+noise=0.6 | nhdp | nhdp | 2 | 4 |
| 92be86047aa9 | tag+noise=0.6 | appnp | appnp+gate | 8 | 4 |
| 916dde476a2b | tag+noise=0.6 | gcnii | gcnii+gate | 16 | 4 |
| 545faad9d1b1 | tag+noise=0.6 | sgc | sgc+gate | 4 | 4 |
| fef63679cec7 | tag+noise=0.6 | gcn | gcn+gate | 2 | 4 |
| 43a5827042b2 | tag+noise=0.6 | appnp | appnp+cosine | 8 | 4 |
| 9c9b8a1d201b | tag+noise=0.6 | gcnii | gcnii+cosine | 16 | 4 |
| 5bb0e0cb4341 | tag+noise=0.6 | sgc | sgc+cosine | 4 | 4 |
| 44c0ff095e3d | tag+noise=0.6 | appnp | appnp | 8 | 4 |
| b730a6282e56 | tag+noise=0.6 | gcnii | gcnii | 8 | 4 |
| e832462dba08 | tag+noise=0.6 | gcn | gcn | 2 | 4 |
| c76df2bb0784 | tag+noise=0.6 | appnp | appnp+gate | 8 | 5 |
| 9fb55c596f21 | tag+noise=0.6 | gcn | gcn+gate | 2 | 5 |
| e3330730ea0c | tag+noise=0.6 | gcnii | gcnii+cosine | 16 | 5 |
| 46ed40a8638c | tag+noise=0.6 | sgc | sgc+cosine | 4 | 5 |
| 95ec29422e3a | tag+noise=0.6 | gcn | gcn+cosine | 2 | 5 |
| 2abcfbd0b4f7 | tag+noise=0.6 | appnp | appnp | 8 | 5 |
| 9b582ff12607 | tag+noise=0.6 | gcnii | gcnii | 8 | 5 |
| fa9ee5f7158d | tag+noise=0.6 | sgc | sgc | 2 | 5 |
| 12acafc53c27 | tag+noise=0.6 | gcn | gcn | 2 | 5 |
| 4f32b0b865c0 | tag+noise=0.6 | gat | gat | 2 | 5 |
| 475bedadf04c | tag+noise=0.6 | mlp | mlp | 2 | 5 |
| cd92277b425f | tag+noise=0.6 | nhdp | nhdp-published | 2 | 6 |
| f078a4fa79aa | tag+noise=0.6 | nhdp | nhdp | 2 | 6 |
| 3d7b24b0117c | tag+noise=0.6 | gcnii | gcnii+gate | 16 | 6 |
| e309576c9a4e | tag+noise=0.6 | sgc | sgc+gate | 4 | 6 |
| e7509e5fe676 | tag+noise=0.6 | appnp | appnp+cosine | 8 | 6 |
| 79e136a36ffc | tag+noise=0.6 | gcnii | gcnii | 8 | 6 |
| 951c2c754925 | tag+noise=0.6 | gat | gat | 2 | 6 |
| 3958bbe84543 | tag+noise=0.6 | nhdp | nhdp-published | 2 | 7 |
| 35c9505933d0 | tag+noise=0.6 | nhdp | nhdp | 2 | 7 |
| c1e8fa08ad93 | tag+noise=0.6 | appnp | appnp+gate | 8 | 7 |
| 2bafd3a185b9 | tag+noise=0.6 | gcnii | gcnii+gate | 16 | 7 |
| 2f5a1569e816 | tag+noise=0.6 | sgc | sgc+gate | 4 | 7 |
| 3523bef77480 | tag+noise=0.6 | gcn | gcn+gate | 2 | 7 |
| fafda1d60a69 | tag+noise=0.6 | appnp | appnp+cosine | 8 | 7 |
| 0ed6bfd6996e | tag+noise=0.6 | gcnii | gcnii+cosine | 16 | 7 |
| 151341967730 | tag+noise=0.6 | sgc | sgc+cosine | 4 | 7 |
| 72799f771b71 | tag+noise=0.6 | gcn | gcn+cosine | 2 | 7 |
| 63fa8e7a9a36 | tag+noise=0.6 | appnp | appnp | 8 | 7 |
| 8305b35e94b8 | tag+noise=0.6 | sgc | sgc | 2 | 7 |
| 61997fab48e6 | tag+noise=0.6 | gcn | gcn | 2 | 7 |
| 582981fe500e | tag+noise=0.6 | mlp | mlp | 2 | 7 |
| 6a8115367d1f | tag+noise=0.6 | sgc | sgc+gate | 4 | 8 |
| a5cc2cf298f7 | tag+noise=0.6 | gcnii | gcnii+cosine | 16 | 8 |
| 88c682cd4d85 | tag+noise=0.6 | gcn | gcn+cosine | 2 | 8 |
| 977d94da082a | tag+noise=0.6 | appnp | appnp | 8 | 8 |
| 4c72f3ebe49a | tag+noise=0.6 | gcnii | gcnii | 8 | 8 |
| 73734e068d31 | tag+noise=0.6 | sgc | sgc | 2 | 8 |
| 997372be30dd | tag+noise=0.6 | gcn | gcn | 2 | 8 |
| 2ff3df3fffe2 | tag+noise=0.6 | gat | gat | 2 | 8 |
| 41f271c6d736 | tag+noise=0.6 | mlp | mlp | 2 | 8 |
| ecc6dbfd89cd | tag+noise=0.6 | nhdp | nhdp-published | 2 | 9 |
| ba4bb20f9326 | tag+noise=0.6 | nhdp | nhdp | 2 | 9 |
| 200547c729d5 | tag+noise=0.6 | appnp | appnp+gate | 8 | 9 |
| 77f1292eb8ad | tag+noise=0.6 | gcnii | gcnii+gate | 16 | 9 |
| f1d1b57f8e03 | tag+noise=0.6 | gcn | gcn+gate | 2 | 9 |
| 56c21021976b | tag+noise=0.6 | appnp | appnp+cosine | 8 | 9 |
| c214cab67ad8 | tag+noise=0.6 | sgc | sgc+cosine | 4 | 9 |
| ac3ed7d0e3f2 | tag+noise=0.6 | gcn | gcn | 2 | 9 |
| 714deb3c23a4 | tag+noise=0.8 | nhdp | nhdp-published | 2 | 0 |
| 820c59a7fb40 | tag+noise=0.8 | appnp | appnp+gate | 8 | 0 |
| 4350522f8077 | tag+noise=0.8 | gcnii | gcnii+gate | 16 | 0 |
| 8504a1cba1df | tag+noise=0.8 | sgc | sgc+gate | 4 | 0 |
| 370dd61d51b5 | tag+noise=0.8 | gcn | gcn+gate | 2 | 0 |
| 92f684736cf1 | tag+noise=0.8 | appnp | appnp+cosine | 8 | 0 |
| 083cb1e8daf4 | tag+noise=0.8 | gcnii | gcnii+cosine | 16 | 0 |
| 364f14f5e163 | tag+noise=0.8 | sgc | sgc+cosine | 4 | 0 |
| 93a0849698df | tag+noise=0.8 | gcn | gcn+cosine | 2 | 0 |
| 960f7d0b2e19 | tag+noise=0.8 | appnp | appnp | 8 | 0 |
| 797bdda28143 | tag+noise=0.8 | gcnii | gcnii | 8 | 0 |
| 2e444b421186 | tag+noise=0.8 | sgc | sgc | 2 | 0 |
| a97670ac7dd0 | tag+noise=0.8 | gat | gat | 2 | 0 |
| 6d4b46c922f3 | tag+noise=0.8 | mlp | mlp | 2 | 0 |
| 4868d65e307c | tag+noise=0.8 | nhdp | nhdp | 2 | 1 |
| d049002d8de2 | tag+noise=0.8 | appnp | appnp+cosine | 8 | 1 |
| 7fdca9d781a1 | tag+noise=0.8 | gcn | gcn+cosine | 2 | 1 |
| 88c23a94ff0b | tag+noise=0.8 | gcnii | gcnii | 8 | 1 |
| 616d609d8c31 | tag+noise=0.8 | sgc | sgc | 2 | 1 |
| aa3e1cfb2e95 | tag+noise=0.8 | gcn | gcn | 2 | 1 |
| 9dd35a61e10d | tag+noise=0.8 | gat | gat | 2 | 1 |
| 253c2d25b3e9 | tag+noise=0.8 | mlp | mlp | 2 | 1 |
| 70ac46f5767e | tag+noise=0.8 | nhdp | nhdp-published | 2 | 2 |
| d0434f5cf480 | tag+noise=0.8 | nhdp | nhdp | 2 | 2 |
| 5b922779a073 | tag+noise=0.8 | appnp | appnp+gate | 8 | 2 |
| 70bb645daa7d | tag+noise=0.8 | gcnii | gcnii+gate | 16 | 2 |
| 4379b9554825 | tag+noise=0.8 | sgc | sgc+gate | 4 | 2 |
| 49e111010d91 | tag+noise=0.8 | gcn | gcn+gate | 2 | 2 |
| a37205e74b92 | tag+noise=0.8 | gcnii | gcnii+cosine | 16 | 2 |
| 172f0e06cce7 | tag+noise=0.8 | sgc | sgc+cosine | 4 | 2 |
| ba9af74508b2 | tag+noise=0.8 | appnp | appnp | 8 | 2 |
| f80fb04985a2 | tag+noise=0.8 | mlp | mlp | 2 | 2 |
| 966396148438 | tag+noise=0.8 | appnp | appnp+gate | 8 | 3 |
| e9891cd132e7 | tag+noise=0.8 | sgc | sgc+gate | 4 | 3 |
| 452657e12305 | tag+noise=0.8 | gcn | gcn+gate | 2 | 3 |
| d0c64e2dd158 | tag+noise=0.8 | appnp | appnp+cosine | 8 | 3 |
| 318d29a7b951 | tag+noise=0.8 | gcnii | gcnii+cosine | 16 | 3 |
| a088c45e57ce | tag+noise=0.8 | sgc | sgc+cosine | 4 | 3 |
| 5d447c401a2a | tag+noise=0.8 | gcn | gcn+cosine | 2 | 3 |
| 894d8fdeeaf8 | tag+noise=0.8 | appnp | appnp | 8 | 3 |
| 0b4cf71b41d7 | tag+noise=0.8 | gcnii | gcnii | 8 | 3 |
| 9be3427cee44 | tag+noise=0.8 | sgc | sgc | 2 | 3 |
| 5b84cdc166dd | tag+noise=0.8 | gcn | gcn | 2 | 3 |
| a11f873fc428 | tag+noise=0.8 | gat | gat | 2 | 3 |
| ad133541b8db | tag+noise=0.8 | nhdp | nhdp-published | 2 | 4 |
| 6d5a6bb9b1e3 | tag+noise=0.8 | nhdp | nhdp | 2 | 4 |
| 3a12c5b35954 | tag+noise=0.8 | gcnii | gcnii+gate | 16 | 4 |
| a02248f3fadc | tag+noise=0.8 | sgc | sgc+cosine | 4 | 4 |
| 7d2d6ede0ed0 | tag+noise=0.8 | gcnii | gcnii | 8 | 4 |
| 9d2fa06884f6 | tag+noise=0.8 | gcn | gcn | 2 | 4 |
| 3f21d5537455 | tag+noise=0.8 | gat | gat | 2 | 4 |
| 034b11d8df9d | tag+noise=0.8 | mlp | mlp | 2 | 4 |
| 7a73428fecaa | tag+noise=0.8 | nhdp | nhdp-published | 2 | 5 |
| ccc75a09bb75 | tag+noise=0.8 | nhdp | nhdp | 2 | 5 |
| 9cfbc823cf96 | tag+noise=0.8 | appnp | appnp+gate | 8 | 5 |
| f6dc61c337c4 | tag+noise=0.8 | gcnii | gcnii+gate | 16 | 5 |
| cdc0e5dc5db8 | tag+noise=0.8 | sgc | sgc+gate | 4 | 5 |
| 80412cf4e0e3 | tag+noise=0.8 | gcn | gcn+gate | 2 | 5 |
| 145be5b76f20 | tag+noise=0.8 | appnp | appnp+cosine | 8 | 5 |
| 6aaad519aadb | tag+noise=0.8 | gcnii | gcnii+cosine | 16 | 5 |
| 53d3e14b6fdd | tag+noise=0.8 | gcn | gcn+cosine | 2 | 5 |
| f88fa305113d | tag+noise=0.8 | appnp | appnp | 8 | 5 |
| bfd20682a168 | tag+noise=0.8 | sgc | sgc | 2 | 5 |
| 1ce3f6fa159d | tag+noise=0.8 | nhdp | nhdp | 2 | 6 |
| 3896e09c9fcb | tag+noise=0.8 | sgc | sgc+gate | 4 | 6 |
| 5367f440bfa6 | tag+noise=0.8 | appnp | appnp+cosine | 8 | 6 |
| eaa132236ff0 | tag+noise=0.8 | gcnii | gcnii+cosine | 16 | 6 |
| f1c181e72bb4 | tag+noise=0.8 | sgc | sgc+cosine | 4 | 6 |
| 88075ff19c45 | tag+noise=0.8 | gcn | gcn+cosine | 2 | 6 |
| af7526ea6a74 | tag+noise=0.8 | appnp | appnp | 8 | 6 |
| 550d6560183b | tag+noise=0.8 | gcnii | gcnii | 8 | 6 |
| 90d295da46cb | tag+noise=0.8 | sgc | sgc | 2 | 6 |
| 544d9f70510c | tag+noise=0.8 | gcn | gcn | 2 | 6 |
| 9390399c0e25 | tag+noise=0.8 | gat | gat | 2 | 6 |
| 5f0a088d4785 | tag+noise=0.8 | mlp | mlp | 2 | 6 |
| c97e0f0af77b | tag+noise=0.8 | nhdp | nhdp-published | 2 | 7 |
| ac83f3dfc872 | tag+noise=0.8 | appnp | appnp+gate | 8 | 7 |
| cb79ff8205bc | tag+noise=0.8 | gcnii | gcnii+gate | 16 | 7 |
| e23cef2cb8e8 | tag+noise=0.8 | gcn | gcn+gate | 2 | 7 |
| e3fd7d37e429 | tag+noise=0.8 | appnp | appnp | 8 | 7 |
| 927dc8b71c31 | tag+noise=0.8 | gcn | gcn | 2 | 7 |
| 41e2286d67c2 | tag+noise=0.8 | mlp | mlp | 2 | 7 |
| 02378da00a1b | tag+noise=0.8 | nhdp | nhdp-published | 2 | 8 |
| 7d9a44743f52 | tag+noise=0.8 | nhdp | nhdp | 2 | 8 |
| e23cbeba2712 | tag+noise=0.8 | appnp | appnp+gate | 8 | 8 |
| 3e28c6e92bc2 | tag+noise=0.8 | gcnii | gcnii+gate | 16 | 8 |
| 002baa31dece | tag+noise=0.8 | sgc | sgc+gate | 4 | 8 |
| c2039039ff6a | tag+noise=0.8 | gcn | gcn+gate | 2 | 8 |
| f04df5a8d413 | tag+noise=0.8 | appnp | appnp+cosine | 8 | 8 |
| 50650253037b | tag+noise=0.8 | gcnii | gcnii+cosine | 16 | 8 |
| 64c3eacdda7e | tag+noise=0.8 | sgc | sgc+cosine | 4 | 8 |
| 7e3906a697ac | tag+noise=0.8 | gcn | gcn+cosine | 2 | 8 |
| 8428874f8a39 | tag+noise=0.8 | gcnii | gcnii | 8 | 8 |
| bd0b9652d506 | tag+noise=0.8 | sgc | sgc | 2 | 8 |
| ddc9575f2527 | tag+noise=0.8 | gat | gat | 2 | 8 |
| 1f2ef0efe289 | tag+noise=0.8 | gcnii | gcnii+gate | 16 | 9 |
| 80a7408db205 | tag+noise=0.8 | appnp | appnp+cosine | 8 | 9 |
| 14e077bd9bd8 | tag+noise=0.8 | sgc | sgc+cosine | 4 | 9 |
| 3fcd27064205 | tag+noise=0.8 | gcn | gcn+cosine | 2 | 9 |
| a1f7a46c08ba | tag+noise=0.8 | appnp | appnp | 8 | 9 |
| 1a5103c924d0 | tag+noise=0.8 | gcnii | gcnii | 8 | 9 |
| 11e4ba7b2406 | tag+noise=0.8 | sgc | sgc | 2 | 9 |
| bc1fbcfe1550 | tag+noise=0.8 | gcn | gcn | 2 | 9 |
| 199bb6ae99f5 | tag+noise=0.8 | gat | gat | 2 | 9 |
| 9bb92c191661 | tag+noise=0.8 | mlp | mlp | 2 | 9 |
