# tag_scale

Sweep `configs/tag_scale.toml`: 102 runs expected, 12 completed, 0 failed, 90 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 08528dcac7cd2615ffc73e2087b84b7cc06d1adc

## test (accuracy in %)

**test**

| tag | tag+nodes=50000 | tag+nodes=100000 |
|---|---|---|
| appnp |  | 88.78 (n=1) |
| appnp+cosine |  | 89.59 (n=1) |
| appnp+gate |  | 91.16 (n=1) |
| gat | 84.49 (n=1) |  |
| gcn |  | 86.36 (n=1) |
| gcn+cosine | 85.63 (n=1) |  |
| gcn+gate | 87.10 (n=1) |  |
| gcnii+gate | 85.10 (n=1) |  |
| mlp |  | 54.41 (n=1) |
| nhdp | 83.63 (n=1) |  |
| sgc | 79.09 (n=1) |  |
| sgc+gate |  | 86.41 (n=1) |

## timings.epoch_s_mean (seconds per training epoch (one thread))

**timings.epoch_s_mean**

| tag | tag+nodes=50000 | tag+nodes=100000 |
|---|---|---|
| appnp |  | 1.14 (n=1) |
| appnp+cosine |  | 1.04 (n=1) |
| appnp+gate |  | 0.99 (n=1) |
| gat | 0.74 (n=1) |  |
| gcn |  | 1.60 (n=1) |
| gcn+cosine | 0.56 (n=1) |  |
| gcn+gate | 0.57 (n=1) |  |
| gcnii+gate | 4.94 (n=1) |  |
| mlp |  | 0.76 (n=1) |
| nhdp | 1.39 (n=1) |  |
| sgc | 0.05 (n=1) |  |
| sgc+gate |  | 0.09 (n=1) |

## peak_rss_mb (peak resident memory of the run's process in MB)

**peak_rss_mb**

| tag | tag+nodes=50000 | tag+nodes=100000 |
|---|---|---|
| appnp |  | 1521.53 (n=1) |
| appnp+cosine |  | 1561.69 (n=1) |
| appnp+gate |  | 1621.39 (n=1) |
| gat | 1468.90 (n=1) |  |
| gcn |  | 1693.70 (n=1) |
| gcn+cosine | 1145.10 (n=1) |  |
| gcn+gate | 1190.17 (n=1) |  |
| gcnii+gate | 2286.58 (n=1) |  |
| mlp |  | 1372.10 (n=1) |
| nhdp | 1740.74 (n=1) |  |
| sgc | 2286.69 (n=1) |  |
| sgc+gate |  | 4163.20 (n=1) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 97417bda213e | tag+nodes=50000 | nhdp | nhdp-published | 2 | 0 |
| 0f691d27bf63 | tag+nodes=50000 | nhdp | nhdp | 2 | 0 |
| 86d483c3f32f | tag+nodes=50000 | appnp | appnp+gate | 8 | 0 |
| 4468fbdc0225 | tag+nodes=50000 | sgc | sgc+gate | 4 | 0 |
| 0d949c99dc96 | tag+nodes=50000 | appnp | appnp+cosine | 8 | 0 |
| e80b9c087470 | tag+nodes=50000 | gcnii | gcnii+cosine | 16 | 0 |
| 616526a0154b | tag+nodes=50000 | sgc | sgc+cosine | 4 | 0 |
| a8ac74b1aefd | tag+nodes=50000 | appnp | appnp | 8 | 0 |
| c842e824e59c | tag+nodes=50000 | gcnii | gcnii | 8 | 0 |
| f9769352bf38 | tag+nodes=50000 | sgc | sgc | 2 | 0 |
| 4b1487642d24 | tag+nodes=50000 | gcn | gcn | 2 | 0 |
| 9649f3105737 | tag+nodes=50000 | gat | gat | 2 | 0 |
| 51995fa57c04 | tag+nodes=50000 | mlp | mlp | 2 | 0 |
| d7121935d86d | tag+nodes=50000 | nhdp | nhdp-published 8 parts | 2 | 0 |
| 0aca6f198a17 | tag+nodes=50000 | nhdp | nhdp-published | 2 | 1 |
| c628a8d73854 | tag+nodes=50000 | nhdp | nhdp | 2 | 1 |
| f7bda7f559b0 | tag+nodes=50000 | appnp | appnp+gate | 8 | 1 |
| 1951d15adc00 | tag+nodes=50000 | gcnii | gcnii+gate | 16 | 1 |
| 8d54304732f8 | tag+nodes=50000 | sgc | sgc+gate | 4 | 1 |
| 61fff8b71b18 | tag+nodes=50000 | gcn | gcn+gate | 2 | 1 |
| aed8c58ac3b8 | tag+nodes=50000 | appnp | appnp+cosine | 8 | 1 |
| e68f5b113455 | tag+nodes=50000 | gcnii | gcnii+cosine | 16 | 1 |
| c2b2a7010703 | tag+nodes=50000 | sgc | sgc+cosine | 4 | 1 |
| 5be8663204f2 | tag+nodes=50000 | gcn | gcn+cosine | 2 | 1 |
| 6f013c443136 | tag+nodes=50000 | appnp | appnp | 8 | 1 |
| 15c775758da7 | tag+nodes=50000 | gcnii | gcnii | 8 | 1 |
| 513e802921ba | tag+nodes=50000 | gcn | gcn | 2 | 1 |
| 39814f46f446 | tag+nodes=50000 | mlp | mlp | 2 | 1 |
| 084d39247661 | tag+nodes=50000 | nhdp | nhdp-published 8 parts | 2 | 1 |
| 0d9c5319e3d5 | tag+nodes=50000 | nhdp | nhdp-published | 2 | 2 |
| eb8a63bc3c7a | tag+nodes=50000 | appnp | appnp+gate | 8 | 2 |
| 9aedcbfbba99 | tag+nodes=50000 | gcnii | gcnii+gate | 16 | 2 |
| 4d6004d0002f | tag+nodes=50000 | sgc | sgc+gate | 4 | 2 |
| ec63661c13c6 | tag+nodes=50000 | gcn | gcn+gate | 2 | 2 |
| 163ad98a8b4b | tag+nodes=50000 | appnp | appnp+cosine | 8 | 2 |
| ef28e36bbc92 | tag+nodes=50000 | gcnii | gcnii+cosine | 16 | 2 |
| 54a3e9dcbbe7 | tag+nodes=50000 | sgc | sgc+cosine | 4 | 2 |
| 4bbe03ca31b4 | tag+nodes=50000 | gcn | gcn+cosine | 2 | 2 |
| 9536d3d61b5e | tag+nodes=50000 | appnp | appnp | 8 | 2 |
| c20d57bf61d1 | tag+nodes=50000 | gcnii | gcnii | 8 | 2 |
| d6fecfb5be21 | tag+nodes=50000 | sgc | sgc | 2 | 2 |
| 2fd7d7225f29 | tag+nodes=50000 | gcn | gcn | 2 | 2 |
| 29601844cf24 | tag+nodes=50000 | gat | gat | 2 | 2 |
| 96c53cde2ea4 | tag+nodes=50000 | mlp | mlp | 2 | 2 |
| 8e00b5b2c69e | tag+nodes=50000 | nhdp | nhdp-published 8 parts | 2 | 2 |
| 7ca8a96f707b | tag+nodes=100000 | nhdp | nhdp-published | 2 | 0 |
| 568841d31bbd | tag+nodes=100000 | nhdp | nhdp | 2 | 0 |
| ee3a5452da7b | tag+nodes=100000 | appnp | appnp+gate | 8 | 0 |
| b6f56ce57512 | tag+nodes=100000 | gcnii | gcnii+gate | 16 | 0 |
| 2693426169d6 | tag+nodes=100000 | gcn | gcn+gate | 2 | 0 |
| 1431ec17a3b8 | tag+nodes=100000 | gcnii | gcnii+cosine | 16 | 0 |
| 2fdc2ba07474 | tag+nodes=100000 | sgc | sgc+cosine | 4 | 0 |
| 0bb0c6bfccd9 | tag+nodes=100000 | gcn | gcn+cosine | 2 | 0 |
| 9eab808c67cf | tag+nodes=100000 | gcnii | gcnii | 8 | 0 |
| 945102b44c56 | tag+nodes=100000 | sgc | sgc | 2 | 0 |
| 364827e489ca | tag+nodes=100000 | gcn | gcn | 2 | 0 |
| 171d41520386 | tag+nodes=100000 | gat | gat | 2 | 0 |
| e5422026e942 | tag+nodes=100000 | mlp | mlp | 2 | 0 |
| 0f768518fab8 | tag+nodes=100000 | nhdp | nhdp-published 8 parts | 2 | 0 |
| b00d28b54aa9 | tag+nodes=100000 | nhdp | nhdp-published | 2 | 1 |
| 99182b568fa5 | tag+nodes=100000 | nhdp | nhdp | 2 | 1 |
| 8ed4e34811aa | tag+nodes=100000 | appnp | appnp+gate | 8 | 1 |
| b46efe2a49b2 | tag+nodes=100000 | gcnii | gcnii+gate | 16 | 1 |
| 43d226aacf10 | tag+nodes=100000 | sgc | sgc+gate | 4 | 1 |
| 27712180fa5a | tag+nodes=100000 | gcn | gcn+gate | 2 | 1 |
| c8398899df24 | tag+nodes=100000 | appnp | appnp+cosine | 8 | 1 |
| f94db61a7f8b | tag+nodes=100000 | gcnii | gcnii+cosine | 16 | 1 |
| 62d0b19fd02c | tag+nodes=100000 | sgc | sgc+cosine | 4 | 1 |
| 3b044719764b | tag+nodes=100000 | gcn | gcn+cosine | 2 | 1 |
| 311607f58080 | tag+nodes=100000 | appnp | appnp | 8 | 1 |
| 40a5a4c20ec0 | tag+nodes=100000 | gcnii | gcnii | 8 | 1 |
| 85677cca996d | tag+nodes=100000 | sgc | sgc | 2 | 1 |
| cceffc3da190 | tag+nodes=100000 | gat | gat | 2 | 1 |
| 94b3827aeb76 | tag+nodes=100000 | nhdp | nhdp-published 8 parts | 2 | 1 |
| b9f7d69a0459 | tag+nodes=100000 | nhdp | nhdp-published | 2 | 2 |
| fda6731790b0 | tag+nodes=100000 | nhdp | nhdp | 2 | 2 |
| 369b3023dc09 | tag+nodes=100000 | gcnii | gcnii+gate | 16 | 2 |
| 98521dfa6ba1 | tag+nodes=100000 | sgc | sgc+gate | 4 | 2 |
| b9ace8c6b2a0 | tag+nodes=100000 | gcn | gcn+gate | 2 | 2 |
| 49e5716c2c1c | tag+nodes=100000 | appnp | appnp+cosine | 8 | 2 |
| 58d2688b70cb | tag+nodes=100000 | gcnii | gcnii+cosine | 16 | 2 |
| 2302e7b67c2f | tag+nodes=100000 | sgc | sgc+cosine | 4 | 2 |
| ac1a29f76b46 | tag+nodes=100000 | gcn | gcn+cosine | 2 | 2 |
| 57934ed06bcb | tag+nodes=100000 | appnp | appnp | 8 | 2 |
| ddf901d5d1cc | tag+nodes=100000 | gcnii | gcnii | 8 | 2 |
| ed5ffd8a566f | tag+nodes=100000 | sgc | sgc | 2 | 2 |
| 90343a515f03 | tag+nodes=100000 | gcn | gcn | 2 | 2 |
| 8f8115929052 | tag+nodes=100000 | gat | gat | 2 | 2 |
| 761ccda5f65c | tag+nodes=100000 | mlp | mlp | 2 | 2 |
| fd6e309cdf0c | tag+nodes=100000 | nhdp | nhdp-published 8 parts | 2 | 2 |
