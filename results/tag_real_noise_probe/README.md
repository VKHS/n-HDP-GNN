# tag_real_noise_probe

Sweep `configs/tag_real_noise_probe.toml`: 360 runs expected, 30 completed, 0 failed, 330 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: ae9b3a03cb12851fbb4bb3c6c22ca743aa467e55

## test (accuracy in %)

**test**

| tag | citeseer+noise=0.2 | citeseer+noise=0.4 | citeseer+noise=0.6 | cora+noise=0.2 | cora+noise=0.4 | cora+noise=0.6 | photo+noise=0.2 | photo+noise=0.4 | photo+noise=0.6 | pubmed+noise=0.2 | pubmed+noise=0.4 | pubmed+noise=0.6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cosine | 71.05 ± 6.99 (n=2) | 69.20 ± 1.79 (n=3) | 67.35 ± 19.69 (n=2) | 77.53 ± 2.23 (n=3) | 76.00 ± 15.25 (n=2) | 70.10 ± 7.75 (n=3) | 89.44 ± 4.57 (n=2) | 88.64 ± 3.57 (n=3) | 87.18 ± 2.49 (n=2) | 78.60 ± 2.40 (n=3) | 77.20 ± 7.62 (n=2) | 74.07 ± 3.74 (n=3) |

## probe.plain.test (accuracy in %: the same probe without a gate)

**probe.plain.test**

| tag | citeseer+noise=0.2 | citeseer+noise=0.4 | citeseer+noise=0.6 | cora+noise=0.2 | cora+noise=0.4 | cora+noise=0.6 | photo+noise=0.2 | photo+noise=0.4 | photo+noise=0.6 | pubmed+noise=0.2 | pubmed+noise=0.4 | pubmed+noise=0.6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cosine | 70.10 ± 5.08 (n=2) | 65.47 ± 3.37 (n=3) | 59.00 ± 3.81 (n=2) | 76.57 ± 1.88 (n=3) | 73.00 ± 0.00 (n=2) | 63.83 ± 0.80 (n=3) | 86.79 ± 6.65 (n=2) | 86.35 ± 2.80 (n=3) | 84.21 ± 0.42 (n=2) | 75.73 ± 1.23 (n=3) | 72.60 ± 12.71 (n=2) | 66.47 ± 6.56 (n=3) |

## by_class.gate_auc (chance that an edge inside a class has a larger gate than an edge between classes)

**by_class.gate_auc**

| tag | citeseer+noise=0.2 | citeseer+noise=0.4 | citeseer+noise=0.6 | cora+noise=0.2 | cora+noise=0.4 | cora+noise=0.6 | photo+noise=0.2 | photo+noise=0.4 | photo+noise=0.6 | pubmed+noise=0.2 | pubmed+noise=0.4 | pubmed+noise=0.6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cosine | 0.68 ± 0.04 (n=2) | 0.72 ± 0.01 (n=3) | 0.73 ± 0.02 (n=2) | 0.68 ± 0.00 (n=3) | 0.71 ± 0.03 (n=2) | 0.71 ± 0.00 (n=3) | 0.70 ± 0.01 (n=2) | 0.74 ± 0.00 (n=3) | 0.75 ± 0.01 (n=2) | 0.67 ± 0.00 (n=3) | 0.71 ± 0.01 (n=2) | 0.70 ± 0.00 (n=3) |

## by_class.homophily_gated (share of the gated edge weight that stays inside a class)

**by_class.homophily_gated**

| tag | citeseer+noise=0.2 | citeseer+noise=0.4 | citeseer+noise=0.6 | cora+noise=0.2 | cora+noise=0.4 | cora+noise=0.6 | photo+noise=0.2 | photo+noise=0.4 | photo+noise=0.6 | pubmed+noise=0.2 | pubmed+noise=0.4 | pubmed+noise=0.6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cosine | 0.75 ± 0.01 (n=2) | 0.71 ± 0.00 (n=3) | 0.64 ± 0.02 (n=2) | 0.82 ± 0.01 (n=3) | 0.76 ± 0.01 (n=2) | 0.68 ± 0.01 (n=3) | 0.81 ± 0.01 (n=2) | 0.76 ± 0.00 (n=3) | 0.69 ± 0.01 (n=2) | 0.81 ± 0.00 (n=3) | 0.79 ± 0.02 (n=2) | 0.76 ± 0.00 (n=3) |

## by_class.gate_same_class (mean gate of the edges inside a class)

**by_class.gate_same_class**

| tag | citeseer+noise=0.2 | citeseer+noise=0.4 | citeseer+noise=0.6 | cora+noise=0.2 | cora+noise=0.4 | cora+noise=0.6 | photo+noise=0.2 | photo+noise=0.4 | photo+noise=0.6 | pubmed+noise=0.2 | pubmed+noise=0.4 | pubmed+noise=0.6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cosine | 0.29 ± 0.01 (n=2) | 0.28 ± 0.00 (n=3) | 0.25 ± 0.02 (n=2) | 0.26 ± 0.01 (n=3) | 0.25 ± 0.01 (n=2) | 0.23 ± 0.01 (n=3) | 0.35 ± 0.00 (n=2) | 0.34 ± 0.00 (n=3) | 0.32 ± 0.00 (n=2) | 0.40 ± 0.00 (n=3) | 0.36 ± 0.01 (n=2) | 0.30 ± 0.00 (n=3) |

## by_class.gate_cross_class (mean gate of the edges between classes)

**by_class.gate_cross_class**

| tag | citeseer+noise=0.2 | citeseer+noise=0.4 | citeseer+noise=0.6 | cora+noise=0.2 | cora+noise=0.4 | cora+noise=0.6 | photo+noise=0.2 | photo+noise=0.4 | photo+noise=0.6 | pubmed+noise=0.2 | pubmed+noise=0.4 | pubmed+noise=0.6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cosine | 0.16 ± 0.01 (n=2) | 0.12 ± 0.00 (n=3) | 0.10 ± 0.01 (n=2) | 0.13 ± 0.01 (n=3) | 0.10 ± 0.00 (n=2) | 0.08 ± 0.00 (n=3) | 0.18 ± 0.01 (n=2) | 0.13 ± 0.00 (n=3) | 0.11 ± 0.00 (n=2) | 0.23 ± 0.00 (n=3) | 0.16 ± 0.01 (n=2) | 0.11 ± 0.00 (n=3) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 21be11ea4af0 | cora+noise=0.2 | probe | n-HDP | 2 | 0 |
| 072a5d92f3d7 | cora+noise=0.2 | probe | cosine | 2 | 0 |
| 894d2af0885b | cora+noise=0.2 | probe | Louvain | 2 | 0 |
| 1b5d6a9eb3ae | cora+noise=0.2 | probe | n-HDP | 2 | 1 |
| 8b37c5b7d684 | cora+noise=0.2 | probe | Louvain | 2 | 1 |
| b41194fcf7b9 | cora+noise=0.2 | probe | n-HDP | 2 | 2 |
| 2035e8d5a663 | cora+noise=0.2 | probe | cosine | 2 | 2 |
| a16c5babc11f | cora+noise=0.2 | probe | Louvain | 2 | 2 |
| 7569e59580f4 | cora+noise=0.2 | probe | n-HDP | 2 | 3 |
| 44c4103d600a | cora+noise=0.2 | probe | cosine | 2 | 3 |
| 01d2da612f3e | cora+noise=0.2 | probe | Louvain | 2 | 3 |
| 0e802baef8ab | cora+noise=0.2 | probe | n-HDP | 2 | 4 |
| c068fa215cc5 | cora+noise=0.2 | probe | cosine | 2 | 4 |
| f7c46d95d7f2 | cora+noise=0.2 | probe | Louvain | 2 | 4 |
| b51d10253b3e | cora+noise=0.2 | probe | n-HDP | 2 | 5 |
| c69d9591c219 | cora+noise=0.2 | probe | Louvain | 2 | 5 |
| 2c6ce7d863c5 | cora+noise=0.2 | probe | n-HDP | 2 | 6 |
| d365e9be33c2 | cora+noise=0.2 | probe | cosine | 2 | 6 |
| 0d43dc4058d5 | cora+noise=0.2 | probe | Louvain | 2 | 6 |
| daed267ef668 | cora+noise=0.2 | probe | n-HDP | 2 | 7 |
| fc3d9acf2e59 | cora+noise=0.2 | probe | cosine | 2 | 7 |
| 5506a55d39d2 | cora+noise=0.2 | probe | Louvain | 2 | 7 |
| 9f4f6f246644 | cora+noise=0.2 | probe | n-HDP | 2 | 8 |
| 204dc993ad1b | cora+noise=0.2 | probe | cosine | 2 | 8 |
| 9bd79f0a0c7b | cora+noise=0.2 | probe | Louvain | 2 | 8 |
| 0e641431239c | cora+noise=0.2 | probe | n-HDP | 2 | 9 |
| ca2128bf992f | cora+noise=0.2 | probe | Louvain | 2 | 9 |
| 45c83b605aac | cora+noise=0.4 | probe | n-HDP | 2 | 0 |
| 8ee6b79c41b2 | cora+noise=0.4 | probe | cosine | 2 | 0 |
| 8a5af12a02cb | cora+noise=0.4 | probe | Louvain | 2 | 0 |
| b37b44ae0687 | cora+noise=0.4 | probe | n-HDP | 2 | 1 |
| 275209647774 | cora+noise=0.4 | probe | cosine | 2 | 1 |
| fe27bd15c17f | cora+noise=0.4 | probe | Louvain | 2 | 1 |
| b255abfe48cc | cora+noise=0.4 | probe | n-HDP | 2 | 2 |
| ecb195df4985 | cora+noise=0.4 | probe | cosine | 2 | 2 |
| f9003a5da557 | cora+noise=0.4 | probe | Louvain | 2 | 2 |
| 9c673c13c152 | cora+noise=0.4 | probe | n-HDP | 2 | 3 |
| 24d01c916d35 | cora+noise=0.4 | probe | Louvain | 2 | 3 |
| 7bb4482902d2 | cora+noise=0.4 | probe | n-HDP | 2 | 4 |
| 9a74abf75851 | cora+noise=0.4 | probe | cosine | 2 | 4 |
| 90dcfa0fa3ea | cora+noise=0.4 | probe | Louvain | 2 | 4 |
| f7d5e4495ff2 | cora+noise=0.4 | probe | n-HDP | 2 | 5 |
| 69c0ca8bd3b6 | cora+noise=0.4 | probe | cosine | 2 | 5 |
| 81041c5d9724 | cora+noise=0.4 | probe | Louvain | 2 | 5 |
| 54e881767e96 | cora+noise=0.4 | probe | n-HDP | 2 | 6 |
| 6787ec84602b | cora+noise=0.4 | probe | cosine | 2 | 6 |
| 2fc953926cb8 | cora+noise=0.4 | probe | Louvain | 2 | 6 |
| 8da0126ba680 | cora+noise=0.4 | probe | n-HDP | 2 | 7 |
| eaedd3b30538 | cora+noise=0.4 | probe | Louvain | 2 | 7 |
| 38497993d5dc | cora+noise=0.4 | probe | n-HDP | 2 | 8 |
| e0f4d20fc06f | cora+noise=0.4 | probe | cosine | 2 | 8 |
| b8fa8e0c83b8 | cora+noise=0.4 | probe | Louvain | 2 | 8 |
| ad306553e178 | cora+noise=0.4 | probe | n-HDP | 2 | 9 |
| 592ba8317edc | cora+noise=0.4 | probe | cosine | 2 | 9 |
| 7d49decd7bc6 | cora+noise=0.4 | probe | Louvain | 2 | 9 |
| aa68a273bf4b | cora+noise=0.6 | probe | n-HDP | 2 | 0 |
| 1109b23406fe | cora+noise=0.6 | probe | cosine | 2 | 0 |
| 53436736143d | cora+noise=0.6 | probe | Louvain | 2 | 0 |
| b3dd8ad73737 | cora+noise=0.6 | probe | n-HDP | 2 | 1 |
| b77f3c031bf3 | cora+noise=0.6 | probe | Louvain | 2 | 1 |
| 9685fdd5846c | cora+noise=0.6 | probe | n-HDP | 2 | 2 |
| 10ec386953b3 | cora+noise=0.6 | probe | cosine | 2 | 2 |
| 4f86d6e87f7f | cora+noise=0.6 | probe | Louvain | 2 | 2 |
| d156aa2e03c5 | cora+noise=0.6 | probe | n-HDP | 2 | 3 |
| 6edd0985064f | cora+noise=0.6 | probe | cosine | 2 | 3 |
| 68a27a06dcde | cora+noise=0.6 | probe | Louvain | 2 | 3 |
| 054cf9ad852f | cora+noise=0.6 | probe | n-HDP | 2 | 4 |
| de7952880712 | cora+noise=0.6 | probe | cosine | 2 | 4 |
| bedb70a56650 | cora+noise=0.6 | probe | Louvain | 2 | 4 |
| 96e4e8c942f1 | cora+noise=0.6 | probe | n-HDP | 2 | 5 |
| ec4cd9151089 | cora+noise=0.6 | probe | Louvain | 2 | 5 |
| d933fc3bbc03 | cora+noise=0.6 | probe | n-HDP | 2 | 6 |
| 4d55f848537a | cora+noise=0.6 | probe | cosine | 2 | 6 |
| e2f44b9871d8 | cora+noise=0.6 | probe | Louvain | 2 | 6 |
| 9d253160b094 | cora+noise=0.6 | probe | n-HDP | 2 | 7 |
| 0867638c6cd0 | cora+noise=0.6 | probe | cosine | 2 | 7 |
| 0b88111b2b4a | cora+noise=0.6 | probe | Louvain | 2 | 7 |
| 3e34ea378a69 | cora+noise=0.6 | probe | n-HDP | 2 | 8 |
| b26156cedd3b | cora+noise=0.6 | probe | cosine | 2 | 8 |
| b3e70014dd72 | cora+noise=0.6 | probe | Louvain | 2 | 8 |
| ef37f0801f4b | cora+noise=0.6 | probe | n-HDP | 2 | 9 |
| f3f30e5059b3 | cora+noise=0.6 | probe | Louvain | 2 | 9 |
| 9074626c58b9 | citeseer+noise=0.2 | probe | n-HDP | 2 | 0 |
| d4f048f15bd0 | citeseer+noise=0.2 | probe | cosine | 2 | 0 |
| 65e7b4ccbc4d | citeseer+noise=0.2 | probe | Louvain | 2 | 0 |
| 3d11147bb1f3 | citeseer+noise=0.2 | probe | n-HDP | 2 | 1 |
| 80ae1856522f | citeseer+noise=0.2 | probe | cosine | 2 | 1 |
| efb878854c9f | citeseer+noise=0.2 | probe | Louvain | 2 | 1 |
| b6d3cfa6f54e | citeseer+noise=0.2 | probe | n-HDP | 2 | 2 |
| 63032e463192 | citeseer+noise=0.2 | probe | cosine | 2 | 2 |
| 38ed0307e402 | citeseer+noise=0.2 | probe | Louvain | 2 | 2 |
| 54e4640dde23 | citeseer+noise=0.2 | probe | n-HDP | 2 | 3 |
| 2cb965f3eff3 | citeseer+noise=0.2 | probe | Louvain | 2 | 3 |
| 34fed5dd80ee | citeseer+noise=0.2 | probe | n-HDP | 2 | 4 |
| d3f35190ab47 | citeseer+noise=0.2 | probe | cosine | 2 | 4 |
| b6325212442d | citeseer+noise=0.2 | probe | Louvain | 2 | 4 |
| b8c9972ec918 | citeseer+noise=0.2 | probe | n-HDP | 2 | 5 |
| 33877db9317d | citeseer+noise=0.2 | probe | cosine | 2 | 5 |
| 990340d28aae | citeseer+noise=0.2 | probe | Louvain | 2 | 5 |
| 2c8d49cd6ed4 | citeseer+noise=0.2 | probe | n-HDP | 2 | 6 |
| 3d1e4236babc | citeseer+noise=0.2 | probe | cosine | 2 | 6 |
| c07f0ab115a5 | citeseer+noise=0.2 | probe | Louvain | 2 | 6 |
| a1cbafcf55ad | citeseer+noise=0.2 | probe | n-HDP | 2 | 7 |
| d780dd3e6ef3 | citeseer+noise=0.2 | probe | Louvain | 2 | 7 |
| 9f10526a46d8 | citeseer+noise=0.2 | probe | n-HDP | 2 | 8 |
| e11dab8e9046 | citeseer+noise=0.2 | probe | cosine | 2 | 8 |
| b4344a0149a9 | citeseer+noise=0.2 | probe | Louvain | 2 | 8 |
| d7e9216d5824 | citeseer+noise=0.2 | probe | n-HDP | 2 | 9 |
| 97c153fa3f22 | citeseer+noise=0.2 | probe | cosine | 2 | 9 |
| f5444c969e1b | citeseer+noise=0.2 | probe | Louvain | 2 | 9 |
| 841210753d4e | citeseer+noise=0.4 | probe | n-HDP | 2 | 0 |
| 255216078404 | citeseer+noise=0.4 | probe | cosine | 2 | 0 |
| 67e98f6e5e19 | citeseer+noise=0.4 | probe | Louvain | 2 | 0 |
| fd5db994439f | citeseer+noise=0.4 | probe | n-HDP | 2 | 1 |
| ed70e5bef8f2 | citeseer+noise=0.4 | probe | Louvain | 2 | 1 |
| 14cd38ecd6cc | citeseer+noise=0.4 | probe | n-HDP | 2 | 2 |
| 6a208376347f | citeseer+noise=0.4 | probe | cosine | 2 | 2 |
| 4180b8270a10 | citeseer+noise=0.4 | probe | Louvain | 2 | 2 |
| 6c0171034a86 | citeseer+noise=0.4 | probe | n-HDP | 2 | 3 |
| accfcfca93e2 | citeseer+noise=0.4 | probe | cosine | 2 | 3 |
| 9654b40a54e8 | citeseer+noise=0.4 | probe | Louvain | 2 | 3 |
| 03289a2ca4aa | citeseer+noise=0.4 | probe | n-HDP | 2 | 4 |
| 7f820a0e16e5 | citeseer+noise=0.4 | probe | cosine | 2 | 4 |
| 015bd69cd468 | citeseer+noise=0.4 | probe | Louvain | 2 | 4 |
| 5a46891e5e81 | citeseer+noise=0.4 | probe | n-HDP | 2 | 5 |
| 563cc8a2737e | citeseer+noise=0.4 | probe | Louvain | 2 | 5 |
| 220af85e33fa | citeseer+noise=0.4 | probe | n-HDP | 2 | 6 |
| 47c5a6b1f52c | citeseer+noise=0.4 | probe | cosine | 2 | 6 |
| 330b337e260d | citeseer+noise=0.4 | probe | Louvain | 2 | 6 |
| 3e7831cbbf61 | citeseer+noise=0.4 | probe | n-HDP | 2 | 7 |
| c8db9d836414 | citeseer+noise=0.4 | probe | cosine | 2 | 7 |
| 17edd24f148e | citeseer+noise=0.4 | probe | Louvain | 2 | 7 |
| d4e7c7aae44d | citeseer+noise=0.4 | probe | n-HDP | 2 | 8 |
| d3a2a3c01bef | citeseer+noise=0.4 | probe | cosine | 2 | 8 |
| 39c8c7f2e0d1 | citeseer+noise=0.4 | probe | Louvain | 2 | 8 |
| 1cf281fee6ce | citeseer+noise=0.4 | probe | n-HDP | 2 | 9 |
| 80af4b660373 | citeseer+noise=0.4 | probe | Louvain | 2 | 9 |
| 9d1ca6fbf589 | citeseer+noise=0.6 | probe | n-HDP | 2 | 0 |
| a2c43cedbaf3 | citeseer+noise=0.6 | probe | cosine | 2 | 0 |
| e5a838e77b11 | citeseer+noise=0.6 | probe | Louvain | 2 | 0 |
| 24cbddcb7a3f | citeseer+noise=0.6 | probe | n-HDP | 2 | 1 |
| ee4e89b3878f | citeseer+noise=0.6 | probe | cosine | 2 | 1 |
| 6b054dfa2f85 | citeseer+noise=0.6 | probe | Louvain | 2 | 1 |
| 0385d3c81a81 | citeseer+noise=0.6 | probe | n-HDP | 2 | 2 |
| ae464f04fd01 | citeseer+noise=0.6 | probe | cosine | 2 | 2 |
| 3c5844e79e5e | citeseer+noise=0.6 | probe | Louvain | 2 | 2 |
| d0c32bb0621a | citeseer+noise=0.6 | probe | n-HDP | 2 | 3 |
| 9856c95473ea | citeseer+noise=0.6 | probe | Louvain | 2 | 3 |
| 8ebb585f5546 | citeseer+noise=0.6 | probe | n-HDP | 2 | 4 |
| 5a92e61aa974 | citeseer+noise=0.6 | probe | cosine | 2 | 4 |
| fb5acccb5f70 | citeseer+noise=0.6 | probe | Louvain | 2 | 4 |
| 0a7a14ea598d | citeseer+noise=0.6 | probe | n-HDP | 2 | 5 |
| c48e057d9caa | citeseer+noise=0.6 | probe | cosine | 2 | 5 |
| e423c550f763 | citeseer+noise=0.6 | probe | Louvain | 2 | 5 |
| bda06249ada2 | citeseer+noise=0.6 | probe | n-HDP | 2 | 6 |
| a147be4483ab | citeseer+noise=0.6 | probe | cosine | 2 | 6 |
| 8b3f4f53b313 | citeseer+noise=0.6 | probe | Louvain | 2 | 6 |
| d62202ba21fb | citeseer+noise=0.6 | probe | n-HDP | 2 | 7 |
| a04e32cac1e4 | citeseer+noise=0.6 | probe | Louvain | 2 | 7 |
| cb87722c43e1 | citeseer+noise=0.6 | probe | n-HDP | 2 | 8 |
| ef356424479b | citeseer+noise=0.6 | probe | cosine | 2 | 8 |
| afe3a6aeba30 | citeseer+noise=0.6 | probe | Louvain | 2 | 8 |
| 81671e84749e | citeseer+noise=0.6 | probe | n-HDP | 2 | 9 |
| 92328772816f | citeseer+noise=0.6 | probe | cosine | 2 | 9 |
| c58b60ecc883 | citeseer+noise=0.6 | probe | Louvain | 2 | 9 |
| f36e1a02bcb8 | pubmed+noise=0.2 | probe | n-HDP | 2 | 0 |
| 959035befaa7 | pubmed+noise=0.2 | probe | cosine | 2 | 0 |
| 0660e345891d | pubmed+noise=0.2 | probe | Louvain | 2 | 0 |
| 9350ebad1fdb | pubmed+noise=0.2 | probe | n-HDP | 2 | 1 |
| 114bc0fcc029 | pubmed+noise=0.2 | probe | Louvain | 2 | 1 |
| 4ff7cc3a6aa3 | pubmed+noise=0.2 | probe | n-HDP | 2 | 2 |
| cbf0ec205ff6 | pubmed+noise=0.2 | probe | cosine | 2 | 2 |
| 492aba7c67c5 | pubmed+noise=0.2 | probe | Louvain | 2 | 2 |
| 08ef411b58cb | pubmed+noise=0.2 | probe | n-HDP | 2 | 3 |
| e624c0bf2197 | pubmed+noise=0.2 | probe | cosine | 2 | 3 |
| 91cbc96a9ddc | pubmed+noise=0.2 | probe | Louvain | 2 | 3 |
| 34eceeb37d57 | pubmed+noise=0.2 | probe | n-HDP | 2 | 4 |
| 8d539dca0d24 | pubmed+noise=0.2 | probe | cosine | 2 | 4 |
| 7b2d5af6a663 | pubmed+noise=0.2 | probe | Louvain | 2 | 4 |
| e1ff937da714 | pubmed+noise=0.2 | probe | n-HDP | 2 | 5 |
| ed737cad34df | pubmed+noise=0.2 | probe | Louvain | 2 | 5 |
| d2ad3a467249 | pubmed+noise=0.2 | probe | n-HDP | 2 | 6 |
| 22c13329fe68 | pubmed+noise=0.2 | probe | cosine | 2 | 6 |
| dfb26f1a8208 | pubmed+noise=0.2 | probe | Louvain | 2 | 6 |
| 49d9716f0cff | pubmed+noise=0.2 | probe | n-HDP | 2 | 7 |
| 4867b6d9e122 | pubmed+noise=0.2 | probe | cosine | 2 | 7 |
| b17537433f2a | pubmed+noise=0.2 | probe | Louvain | 2 | 7 |
| 98c320e7792b | pubmed+noise=0.2 | probe | n-HDP | 2 | 8 |
| ad5ff07459dd | pubmed+noise=0.2 | probe | cosine | 2 | 8 |
| faf4fae47100 | pubmed+noise=0.2 | probe | Louvain | 2 | 8 |
| 072410f7fbd5 | pubmed+noise=0.2 | probe | n-HDP | 2 | 9 |
| ea21dba56a1d | pubmed+noise=0.2 | probe | Louvain | 2 | 9 |
| 885de5e31673 | pubmed+noise=0.4 | probe | n-HDP | 2 | 0 |
| 58a814119402 | pubmed+noise=0.4 | probe | cosine | 2 | 0 |
| a74d0d43b63a | pubmed+noise=0.4 | probe | Louvain | 2 | 0 |
| 3ae721f1f4cb | pubmed+noise=0.4 | probe | n-HDP | 2 | 1 |
| 52b9ba1b2d3e | pubmed+noise=0.4 | probe | cosine | 2 | 1 |
| c0135a138ab2 | pubmed+noise=0.4 | probe | Louvain | 2 | 1 |
| 2fadd6c081e2 | pubmed+noise=0.4 | probe | n-HDP | 2 | 2 |
| 3b736386452e | pubmed+noise=0.4 | probe | cosine | 2 | 2 |
| 09f5a860cf3a | pubmed+noise=0.4 | probe | Louvain | 2 | 2 |
| 61d980317d1e | pubmed+noise=0.4 | probe | n-HDP | 2 | 3 |
| 67070f8f2e87 | pubmed+noise=0.4 | probe | Louvain | 2 | 3 |
| 6fac92e7fb7a | pubmed+noise=0.4 | probe | n-HDP | 2 | 4 |
| 0eb9c54abb16 | pubmed+noise=0.4 | probe | cosine | 2 | 4 |
| 0cf64d57805d | pubmed+noise=0.4 | probe | Louvain | 2 | 4 |
| f167290f47f2 | pubmed+noise=0.4 | probe | n-HDP | 2 | 5 |
| b9ddcb610624 | pubmed+noise=0.4 | probe | cosine | 2 | 5 |
| 3dba790dd3ea | pubmed+noise=0.4 | probe | Louvain | 2 | 5 |
| 735454f2370d | pubmed+noise=0.4 | probe | n-HDP | 2 | 6 |
| 7745b8408c70 | pubmed+noise=0.4 | probe | cosine | 2 | 6 |
| 831ba9a499ec | pubmed+noise=0.4 | probe | Louvain | 2 | 6 |
| 1101ba29927a | pubmed+noise=0.4 | probe | n-HDP | 2 | 7 |
| 70b31c78da90 | pubmed+noise=0.4 | probe | Louvain | 2 | 7 |
| b221dd62df72 | pubmed+noise=0.4 | probe | n-HDP | 2 | 8 |
| e8790a68c1f0 | pubmed+noise=0.4 | probe | cosine | 2 | 8 |
| 788a49897448 | pubmed+noise=0.4 | probe | Louvain | 2 | 8 |
| b53bfcf2008c | pubmed+noise=0.4 | probe | n-HDP | 2 | 9 |
| 1065391659b3 | pubmed+noise=0.4 | probe | cosine | 2 | 9 |
| 8dba6f1b490a | pubmed+noise=0.4 | probe | Louvain | 2 | 9 |
| 4b1d1ec01a8d | pubmed+noise=0.6 | probe | n-HDP | 2 | 0 |
| 34d116ed2dde | pubmed+noise=0.6 | probe | cosine | 2 | 0 |
| 8f29d6c736e8 | pubmed+noise=0.6 | probe | Louvain | 2 | 0 |
| 58d784fb4a0d | pubmed+noise=0.6 | probe | n-HDP | 2 | 1 |
| 27e8a6258c8c | pubmed+noise=0.6 | probe | Louvain | 2 | 1 |
| 6fab7deba078 | pubmed+noise=0.6 | probe | n-HDP | 2 | 2 |
| ac438edffbb2 | pubmed+noise=0.6 | probe | cosine | 2 | 2 |
| f56e88ec11ed | pubmed+noise=0.6 | probe | Louvain | 2 | 2 |
| f7155436328f | pubmed+noise=0.6 | probe | n-HDP | 2 | 3 |
| 41f0b0dac967 | pubmed+noise=0.6 | probe | cosine | 2 | 3 |
| 23fcd039cd42 | pubmed+noise=0.6 | probe | Louvain | 2 | 3 |
| fdc1764ef413 | pubmed+noise=0.6 | probe | n-HDP | 2 | 4 |
| 523dc42456d6 | pubmed+noise=0.6 | probe | cosine | 2 | 4 |
| 658d0f434e92 | pubmed+noise=0.6 | probe | Louvain | 2 | 4 |
| 5b84e5014c86 | pubmed+noise=0.6 | probe | n-HDP | 2 | 5 |
| 63eb1d24e5b1 | pubmed+noise=0.6 | probe | Louvain | 2 | 5 |
| 80cef1da0e01 | pubmed+noise=0.6 | probe | n-HDP | 2 | 6 |
| 0aea8791ffc7 | pubmed+noise=0.6 | probe | cosine | 2 | 6 |
| 949624e8ac57 | pubmed+noise=0.6 | probe | Louvain | 2 | 6 |
| 1911b2ec78ed | pubmed+noise=0.6 | probe | n-HDP | 2 | 7 |
| 7b37510a7c3b | pubmed+noise=0.6 | probe | cosine | 2 | 7 |
| b56c4c68cd7a | pubmed+noise=0.6 | probe | Louvain | 2 | 7 |
| 0560d5f176dd | pubmed+noise=0.6 | probe | n-HDP | 2 | 8 |
| 17c10e3dd036 | pubmed+noise=0.6 | probe | cosine | 2 | 8 |
| 82d72100d8d7 | pubmed+noise=0.6 | probe | Louvain | 2 | 8 |
| 4abded7c3ee6 | pubmed+noise=0.6 | probe | n-HDP | 2 | 9 |
| 5f44d81a630b | pubmed+noise=0.6 | probe | Louvain | 2 | 9 |
| 40dbe007ca11 | photo+noise=0.2 | probe | n-HDP | 2 | 0 |
| 2dd085053c42 | photo+noise=0.2 | probe | cosine | 2 | 0 |
| eb07ee8e6294 | photo+noise=0.2 | probe | Louvain | 2 | 0 |
| d9961498acf3 | photo+noise=0.2 | probe | n-HDP | 2 | 1 |
| b89a04a4134e | photo+noise=0.2 | probe | cosine | 2 | 1 |
| 1aa69c3d0994 | photo+noise=0.2 | probe | Louvain | 2 | 1 |
| 3436aa7496ec | photo+noise=0.2 | probe | n-HDP | 2 | 2 |
| e3f12543bfd3 | photo+noise=0.2 | probe | cosine | 2 | 2 |
| dd518e4193e6 | photo+noise=0.2 | probe | Louvain | 2 | 2 |
| c4574108f9cd | photo+noise=0.2 | probe | n-HDP | 2 | 3 |
| 018f9fa98101 | photo+noise=0.2 | probe | Louvain | 2 | 3 |
| e880e954f2cb | photo+noise=0.2 | probe | n-HDP | 2 | 4 |
| 0b85c4ff73fa | photo+noise=0.2 | probe | cosine | 2 | 4 |
| a721fed9122a | photo+noise=0.2 | probe | Louvain | 2 | 4 |
| 7fcbe0b22370 | photo+noise=0.2 | probe | n-HDP | 2 | 5 |
| 1a6346abe656 | photo+noise=0.2 | probe | cosine | 2 | 5 |
| 61554ce87af0 | photo+noise=0.2 | probe | Louvain | 2 | 5 |
| 9b7960f57451 | photo+noise=0.2 | probe | n-HDP | 2 | 6 |
| 4d934744f4e8 | photo+noise=0.2 | probe | cosine | 2 | 6 |
| d2a161a2aa44 | photo+noise=0.2 | probe | Louvain | 2 | 6 |
| f0540725017a | photo+noise=0.2 | probe | n-HDP | 2 | 7 |
| 78d6343f0f05 | photo+noise=0.2 | probe | Louvain | 2 | 7 |
| 82b64e208752 | photo+noise=0.2 | probe | n-HDP | 2 | 8 |
| 4dc442a8a928 | photo+noise=0.2 | probe | cosine | 2 | 8 |
| daaa91a6b7eb | photo+noise=0.2 | probe | Louvain | 2 | 8 |
| ed36a5a0220f | photo+noise=0.2 | probe | n-HDP | 2 | 9 |
| 7c20daf98bdf | photo+noise=0.2 | probe | cosine | 2 | 9 |
| e6868e7fd693 | photo+noise=0.2 | probe | Louvain | 2 | 9 |
| e59504384b79 | photo+noise=0.4 | probe | n-HDP | 2 | 0 |
| b143a04850ca | photo+noise=0.4 | probe | cosine | 2 | 0 |
| 97decc1cbd1e | photo+noise=0.4 | probe | Louvain | 2 | 0 |
| 8bee07b942e5 | photo+noise=0.4 | probe | n-HDP | 2 | 1 |
| ea885aacbdd7 | photo+noise=0.4 | probe | Louvain | 2 | 1 |
| e5d3bea50495 | photo+noise=0.4 | probe | n-HDP | 2 | 2 |
| 43300bf4fe29 | photo+noise=0.4 | probe | cosine | 2 | 2 |
| cc858a2a922e | photo+noise=0.4 | probe | Louvain | 2 | 2 |
| b4a8e20d4acb | photo+noise=0.4 | probe | n-HDP | 2 | 3 |
| 3901b9f71eb8 | photo+noise=0.4 | probe | cosine | 2 | 3 |
| af1c85d4aa76 | photo+noise=0.4 | probe | Louvain | 2 | 3 |
| 5f9788239364 | photo+noise=0.4 | probe | n-HDP | 2 | 4 |
| 47f2f85842bd | photo+noise=0.4 | probe | cosine | 2 | 4 |
| f5f80c40931b | photo+noise=0.4 | probe | Louvain | 2 | 4 |
| 4558e6d051ff | photo+noise=0.4 | probe | n-HDP | 2 | 5 |
| 7e2417c793f5 | photo+noise=0.4 | probe | Louvain | 2 | 5 |
| 61a6c22ed630 | photo+noise=0.4 | probe | n-HDP | 2 | 6 |
| 2a413ec7be15 | photo+noise=0.4 | probe | cosine | 2 | 6 |
| f623420967a6 | photo+noise=0.4 | probe | Louvain | 2 | 6 |
| c91746c0a94d | photo+noise=0.4 | probe | n-HDP | 2 | 7 |
| 95015ff0557f | photo+noise=0.4 | probe | cosine | 2 | 7 |
| a81dda152231 | photo+noise=0.4 | probe | Louvain | 2 | 7 |
| eba9f73d97c7 | photo+noise=0.4 | probe | n-HDP | 2 | 8 |
| 2575e5f1162d | photo+noise=0.4 | probe | cosine | 2 | 8 |
| 220dbea01c4a | photo+noise=0.4 | probe | Louvain | 2 | 8 |
| a52a62655532 | photo+noise=0.4 | probe | n-HDP | 2 | 9 |
| a52eeeb62d4e | photo+noise=0.4 | probe | Louvain | 2 | 9 |
| 2d3cf628706a | photo+noise=0.6 | probe | n-HDP | 2 | 0 |
| 51fb3354984e | photo+noise=0.6 | probe | cosine | 2 | 0 |
| b63348653194 | photo+noise=0.6 | probe | Louvain | 2 | 0 |
| 8b2dc6db25f9 | photo+noise=0.6 | probe | n-HDP | 2 | 1 |
| 474fdde0649f | photo+noise=0.6 | probe | cosine | 2 | 1 |
| 7b6b1eca2601 | photo+noise=0.6 | probe | Louvain | 2 | 1 |
| e957b592eaa5 | photo+noise=0.6 | probe | n-HDP | 2 | 2 |
| 0162c4c639b4 | photo+noise=0.6 | probe | cosine | 2 | 2 |
| f40ae9f5339a | photo+noise=0.6 | probe | Louvain | 2 | 2 |
| 51739db0e97b | photo+noise=0.6 | probe | n-HDP | 2 | 3 |
| 13774d08b94f | photo+noise=0.6 | probe | Louvain | 2 | 3 |
| 9ef31fe82a99 | photo+noise=0.6 | probe | n-HDP | 2 | 4 |
| b6be5120e0a6 | photo+noise=0.6 | probe | cosine | 2 | 4 |
| 904dc9c2a2a6 | photo+noise=0.6 | probe | Louvain | 2 | 4 |
| edaf69b5c15c | photo+noise=0.6 | probe | n-HDP | 2 | 5 |
| 95f28cbc3805 | photo+noise=0.6 | probe | cosine | 2 | 5 |
| 061a0ac172c6 | photo+noise=0.6 | probe | Louvain | 2 | 5 |
| 0e5e6bd81c68 | photo+noise=0.6 | probe | n-HDP | 2 | 6 |
| b87d1ec27d24 | photo+noise=0.6 | probe | cosine | 2 | 6 |
| 35276cc4ae99 | photo+noise=0.6 | probe | Louvain | 2 | 6 |
| f1696017e862 | photo+noise=0.6 | probe | n-HDP | 2 | 7 |
| 205a798e87d4 | photo+noise=0.6 | probe | Louvain | 2 | 7 |
| e399ee702756 | photo+noise=0.6 | probe | n-HDP | 2 | 8 |
| 11adfd0c0f51 | photo+noise=0.6 | probe | cosine | 2 | 8 |
| 5957d10564f8 | photo+noise=0.6 | probe | Louvain | 2 | 8 |
| b81f368539d2 | photo+noise=0.6 | probe | n-HDP | 2 | 9 |
| 08d1ff49f3ee | photo+noise=0.6 | probe | cosine | 2 | 9 |
| a11fd2eab078 | photo+noise=0.6 | probe | Louvain | 2 | 9 |
