# tag_real

Sweep `configs/tag_real.toml`: 720 runs expected, 31 completed, 0 failed, 689 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 74cc7b0404bfee46976a9299d7e9f8ee44577f97

## test (accuracy in %)

**citeseer** -- test

| tag | 2 | 10 | 30 |
|---|---|---|---|
| appnp+gate 0.9 |  |  | 69.90 (n=1) |
| appnp+gate 1 |  |  | 65.60 (n=1) |
| gcn |  |  | 37.10 (n=1) |
| gcn+gate 0.9 |  | 51.70 (n=1) |  |
| gcn+gate 1 |  | 30.70 (n=1) |  |
| gcnii | 61.80 (n=1) |  |  |
| gcnii+gate 0.9 | 61.00 (n=1) |  |  |
| gcnii+gate 1 | 56.90 (n=1) |  |  |

**cora** -- test

| tag | 2 | 10 | 30 |
|---|---|---|---|
| appnp |  | 82.10 (n=1) |  |
| appnp+gate 0.9 |  | 77.80 (n=1) |  |
| appnp+gate 1 | 66.30 (n=1) |  |  |
| gcn | 82.00 (n=1) |  |  |
| gcn+gate 0.9 | 76.40 (n=1) |  |  |
| sgc |  |  | 70.10 (n=1) |
| sgc+gate 0.9 |  |  | 78.50 (n=1) |
| sgc+gate 1 |  |  | 64.90 (n=1) |

**photo** -- test

| tag | 2 | 10 | 30 |
|---|---|---|---|
| appnp |  | 90.58 (n=1) |  |
| appnp+gate 0.9 |  | 88.88 (n=1) |  |
| appnp+gate 1 |  | 85.68 (n=1) |  |
| gcn | 88.69 (n=1) |  |  |
| gcn+gate 0.9 | 89.40 (n=1) |  |  |
| sgc+gate 0.9 |  |  | 47.09 (n=1) |
| sgc+gate 1 |  |  | 70.44 (n=1) |

**pubmed** -- test

| tag | 2 | 10 | 30 |
|---|---|---|---|
| appnp | 76.60 (n=1) |  |  |
| gcn+gate 1 |  |  | 56.40 (n=1) |
| gcnii |  |  | 78.70 (n=1) |
| gcnii+gate 0.9 |  |  | 77.40 (n=1) |
| gcnii+gate 1 |  | 73.90 (n=1) |  |
| sgc |  | 69.00 (n=1) |  |
| sgc+gate 0.9 |  | 70.30 (n=1) |  |
| sgc+gate 1 | 68.90 (n=1) |  |  |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 39a38cc778fc | cora | sgc | sgc | 2 | 0 |
| 1213c85e3e4b | cora | sgc | sgc+gate 0.9 | 2 | 0 |
| 58be03fd1587 | cora | sgc | sgc+gate 1 | 2 | 0 |
| a6761d9f383d | cora | appnp | appnp | 2 | 0 |
| ae557a6b498a | cora | appnp | appnp+gate 0.9 | 2 | 0 |
| 602110aae0bf | cora | appnp | appnp+gate 1 | 2 | 0 |
| d57fb206ebf0 | cora | gcn | gcn | 2 | 0 |
| 611a64ce318e | cora | gcn | gcn+gate 1 | 2 | 0 |
| 66a43129842b | cora | gcnii | gcnii | 2 | 0 |
| ab589f1b0924 | cora | gcnii | gcnii+gate 0.9 | 2 | 0 |
| 569b92e9943d | cora | gcnii | gcnii+gate 1 | 2 | 0 |
| 9c1df509125f | cora | sgc | sgc | 2 | 1 |
| 6de21d348da3 | cora | sgc | sgc+gate 0.9 | 2 | 1 |
| df4255c49d49 | cora | sgc | sgc+gate 1 | 2 | 1 |
| 9ded2a198255 | cora | appnp | appnp | 2 | 1 |
| 19c875ceea3c | cora | appnp | appnp+gate 0.9 | 2 | 1 |
| ce73cbbe62c2 | cora | appnp | appnp+gate 1 | 2 | 1 |
| a2c3e7592920 | cora | gcn | gcn | 2 | 1 |
| a9837d238c24 | cora | gcn | gcn+gate 0.9 | 2 | 1 |
| 8b1c8382eb12 | cora | gcn | gcn+gate 1 | 2 | 1 |
| 0d6f03e08c56 | cora | gcnii | gcnii | 2 | 1 |
| 4143748ccd73 | cora | gcnii | gcnii+gate 0.9 | 2 | 1 |
| f9bd997d1719 | cora | gcnii | gcnii+gate 1 | 2 | 1 |
| 010c65311377 | cora | sgc | sgc | 2 | 2 |
| 38f69ae60b6c | cora | sgc | sgc+gate 0.9 | 2 | 2 |
| 7f2357b0059f | cora | sgc | sgc+gate 1 | 2 | 2 |
| d25d29c06e99 | cora | appnp | appnp | 2 | 2 |
| ed3d25bc3b5f | cora | appnp | appnp+gate 0.9 | 2 | 2 |
| 401b476a2473 | cora | appnp | appnp+gate 1 | 2 | 2 |
| 5347d2a9f1b4 | cora | gcn | gcn+gate 0.9 | 2 | 2 |
| d3435ca9f57d | cora | gcn | gcn+gate 1 | 2 | 2 |
| 59e9598be662 | cora | gcnii | gcnii | 2 | 2 |
| 4ea77b357746 | cora | gcnii | gcnii+gate 0.9 | 2 | 2 |
| 64572c10327b | cora | gcnii | gcnii+gate 1 | 2 | 2 |
| 2af240b5786d | cora | sgc | sgc | 2 | 3 |
| 026db8ce96ac | cora | sgc | sgc+gate 0.9 | 2 | 3 |
| 25557fe46396 | cora | sgc | sgc+gate 1 | 2 | 3 |
| 32a029f5f6ee | cora | appnp | appnp | 2 | 3 |
| ad7f0f26b42d | cora | appnp | appnp+gate 0.9 | 2 | 3 |
| d2942182c315 | cora | appnp | appnp+gate 1 | 2 | 3 |
| 29033a2b6b6c | cora | gcn | gcn | 2 | 3 |
| 91c311fda949 | cora | gcn | gcn+gate 0.9 | 2 | 3 |
| 23ff1620aa18 | cora | gcn | gcn+gate 1 | 2 | 3 |
| 6f975b75e7ab | cora | gcnii | gcnii | 2 | 3 |
| ddc4c5f0770d | cora | gcnii | gcnii+gate 0.9 | 2 | 3 |
| 47d200bfe37d | cora | gcnii | gcnii+gate 1 | 2 | 3 |
| e34a89918318 | cora | sgc | sgc | 2 | 4 |
| ba48f3c4bc9b | cora | sgc | sgc+gate 0.9 | 2 | 4 |
| 36eb7a67ce44 | cora | sgc | sgc+gate 1 | 2 | 4 |
| 5419e0ed8b0d | cora | appnp | appnp | 2 | 4 |
| 73d46592140e | cora | appnp | appnp+gate 0.9 | 2 | 4 |
| 0b126b0d2a41 | cora | gcn | gcn | 2 | 4 |
| a7dd7f3b0e2a | cora | gcn | gcn+gate 0.9 | 2 | 4 |
| 8f70935afa25 | cora | gcn | gcn+gate 1 | 2 | 4 |
| d96cb650b423 | cora | gcnii | gcnii | 2 | 4 |
| ee2b894546d2 | cora | gcnii | gcnii+gate 0.9 | 2 | 4 |
| 2bb65b4bf3eb | cora | gcnii | gcnii+gate 1 | 2 | 4 |
| f59bdc0f104f | cora | sgc | sgc | 10 | 0 |
| cd7a335f47c4 | cora | sgc | sgc+gate 0.9 | 10 | 0 |
| 8d72d431f9a3 | cora | sgc | sgc+gate 1 | 10 | 0 |
| 7e4735b989a5 | cora | appnp | appnp | 10 | 0 |
| cbe6bc10e829 | cora | appnp | appnp+gate 0.9 | 10 | 0 |
| b3c7da905622 | cora | appnp | appnp+gate 1 | 10 | 0 |
| ad703ed8c2dc | cora | gcn | gcn | 10 | 0 |
| c6175890e013 | cora | gcn | gcn+gate 0.9 | 10 | 0 |
| d60f688e4d58 | cora | gcn | gcn+gate 1 | 10 | 0 |
| d841f2ed3c00 | cora | gcnii | gcnii | 10 | 0 |
| 1149db4c9bac | cora | gcnii | gcnii+gate 0.9 | 10 | 0 |
| 8da8e14b3ab5 | cora | gcnii | gcnii+gate 1 | 10 | 0 |
| dec835159180 | cora | sgc | sgc | 10 | 1 |
| 8fc9aa46a54d | cora | sgc | sgc+gate 0.9 | 10 | 1 |
| d036b23d09e9 | cora | sgc | sgc+gate 1 | 10 | 1 |
| a44d8efb685d | cora | appnp | appnp | 10 | 1 |
| 5c020b0dd24a | cora | appnp | appnp+gate 1 | 10 | 1 |
| 181545267a88 | cora | gcn | gcn | 10 | 1 |
| d1eff1bf910e | cora | gcn | gcn+gate 0.9 | 10 | 1 |
| 8e9efc6877d8 | cora | gcn | gcn+gate 1 | 10 | 1 |
| 2f71ef880066 | cora | gcnii | gcnii | 10 | 1 |
| 02d09d34c27e | cora | gcnii | gcnii+gate 0.9 | 10 | 1 |
| acfd335c7c94 | cora | gcnii | gcnii+gate 1 | 10 | 1 |
| 3ec3e5ee9795 | cora | sgc | sgc | 10 | 2 |
| e717c66c46c2 | cora | sgc | sgc+gate 0.9 | 10 | 2 |
| 471c55374b67 | cora | sgc | sgc+gate 1 | 10 | 2 |
| bdfb48a78627 | cora | appnp | appnp | 10 | 2 |
| ec79dd3c744d | cora | appnp | appnp+gate 0.9 | 10 | 2 |
| c422a4e9d130 | cora | appnp | appnp+gate 1 | 10 | 2 |
| ece3e074d746 | cora | gcn | gcn | 10 | 2 |
| e40e77173c32 | cora | gcn | gcn+gate 0.9 | 10 | 2 |
| 720a3346198c | cora | gcn | gcn+gate 1 | 10 | 2 |
| 90e4c60a4ce7 | cora | gcnii | gcnii | 10 | 2 |
| c1aff76fec7f | cora | gcnii | gcnii+gate 0.9 | 10 | 2 |
| 046f83ab5a2b | cora | gcnii | gcnii+gate 1 | 10 | 2 |
| 8db1a35a73ee | cora | sgc | sgc | 10 | 3 |
| 42ee854ee205 | cora | sgc | sgc+gate 0.9 | 10 | 3 |
| 1e7a71aa3afb | cora | sgc | sgc+gate 1 | 10 | 3 |
| 192d3c884ef6 | cora | appnp | appnp+gate 0.9 | 10 | 3 |
| 9571db8fbe16 | cora | appnp | appnp+gate 1 | 10 | 3 |
| c84bed0bdee4 | cora | gcn | gcn | 10 | 3 |
| 160239770735 | cora | gcn | gcn+gate 0.9 | 10 | 3 |
| f216ae2161b0 | cora | gcn | gcn+gate 1 | 10 | 3 |
| 4bf60a9aea82 | cora | gcnii | gcnii | 10 | 3 |
| 0f04a046c71b | cora | gcnii | gcnii+gate 0.9 | 10 | 3 |
| 19a25a4adf14 | cora | gcnii | gcnii+gate 1 | 10 | 3 |
| c1bb5464f5e2 | cora | sgc | sgc | 10 | 4 |
| 7c9512e6a006 | cora | sgc | sgc+gate 0.9 | 10 | 4 |
| 8dc618911a9f | cora | sgc | sgc+gate 1 | 10 | 4 |
| d33d3250b7c6 | cora | appnp | appnp | 10 | 4 |
| 99f9fe723c0e | cora | appnp | appnp+gate 0.9 | 10 | 4 |
| e9e1183571dd | cora | appnp | appnp+gate 1 | 10 | 4 |
| 215e2cb77c7a | cora | gcn | gcn | 10 | 4 |
| 0e54c9d7a4be | cora | gcn | gcn+gate 0.9 | 10 | 4 |
| b9445d7fedea | cora | gcn | gcn+gate 1 | 10 | 4 |
| f1fc193ba6e6 | cora | gcnii | gcnii | 10 | 4 |
| d1ba955886c4 | cora | gcnii | gcnii+gate 0.9 | 10 | 4 |
| 266a021a7b9b | cora | gcnii | gcnii+gate 1 | 10 | 4 |
| 7dfeffc5d201 | cora | sgc | sgc | 30 | 0 |
| 52615b441d1f | cora | sgc | sgc+gate 0.9 | 30 | 0 |
| b6e9b39b8bb8 | cora | appnp | appnp | 30 | 0 |
| 9f37cc9f5741 | cora | appnp | appnp+gate 0.9 | 30 | 0 |
| 081e438c0098 | cora | appnp | appnp+gate 1 | 30 | 0 |
| 5fa29d55df3e | cora | gcn | gcn | 30 | 0 |
| 41c17c38b695 | cora | gcn | gcn+gate 0.9 | 30 | 0 |
| 6d46a255f111 | cora | gcn | gcn+gate 1 | 30 | 0 |
| 80dfacd64494 | cora | gcnii | gcnii | 30 | 0 |
| 89b9bdc1e535 | cora | gcnii | gcnii+gate 0.9 | 30 | 0 |
| 78d9de9f30fb | cora | gcnii | gcnii+gate 1 | 30 | 0 |
| 1901e1ec2f4f | cora | sgc | sgc | 30 | 1 |
| a08a885aeab6 | cora | sgc | sgc+gate 0.9 | 30 | 1 |
| 76e73e7c331a | cora | sgc | sgc+gate 1 | 30 | 1 |
| df9c97a853e2 | cora | appnp | appnp | 30 | 1 |
| ee133e16d00b | cora | appnp | appnp+gate 0.9 | 30 | 1 |
| fd83f70b29c0 | cora | appnp | appnp+gate 1 | 30 | 1 |
| 4f181bd584e8 | cora | gcn | gcn | 30 | 1 |
| 0441edc42cb8 | cora | gcn | gcn+gate 0.9 | 30 | 1 |
| b6f2c8ebbbd1 | cora | gcn | gcn+gate 1 | 30 | 1 |
| 8e93d12a04e1 | cora | gcnii | gcnii | 30 | 1 |
| 5b9a598be29f | cora | gcnii | gcnii+gate 0.9 | 30 | 1 |
| bf45251ffdbc | cora | gcnii | gcnii+gate 1 | 30 | 1 |
| df5ee2132979 | cora | sgc | sgc | 30 | 2 |
| b4e8ef302c06 | cora | sgc | sgc+gate 1 | 30 | 2 |
| edd3fbbe5eda | cora | appnp | appnp | 30 | 2 |
| f54b800b31a9 | cora | appnp | appnp+gate 0.9 | 30 | 2 |
| a438b2cfc09a | cora | appnp | appnp+gate 1 | 30 | 2 |
| e5668e586e53 | cora | gcn | gcn | 30 | 2 |
| 3ceb37d93fb0 | cora | gcn | gcn+gate 0.9 | 30 | 2 |
| 07b51f2f866a | cora | gcn | gcn+gate 1 | 30 | 2 |
| b7a6acbda454 | cora | gcnii | gcnii | 30 | 2 |
| 7b6ec5aca0da | cora | gcnii | gcnii+gate 0.9 | 30 | 2 |
| 6da1df93f5ea | cora | gcnii | gcnii+gate 1 | 30 | 2 |
| cc97d30ab53f | cora | sgc | sgc | 30 | 3 |
| b7bcca910655 | cora | sgc | sgc+gate 0.9 | 30 | 3 |
| c0e7d81430eb | cora | sgc | sgc+gate 1 | 30 | 3 |
| 579c3c8901c9 | cora | appnp | appnp | 30 | 3 |
| d4b3cd3b39c7 | cora | appnp | appnp+gate 0.9 | 30 | 3 |
| e153693d8100 | cora | appnp | appnp+gate 1 | 30 | 3 |
| d88b28e81155 | cora | gcn | gcn | 30 | 3 |
| f44bef962061 | cora | gcn | gcn+gate 0.9 | 30 | 3 |
| e073dd7bf0d9 | cora | gcn | gcn+gate 1 | 30 | 3 |
| ebf56b9ee3fe | cora | gcnii | gcnii | 30 | 3 |
| 7a0c15b264d5 | cora | gcnii | gcnii+gate 0.9 | 30 | 3 |
| 9be3b04de748 | cora | gcnii | gcnii+gate 1 | 30 | 3 |
| 89e842bb5043 | cora | sgc | sgc+gate 0.9 | 30 | 4 |
| 203e53e3490f | cora | sgc | sgc+gate 1 | 30 | 4 |
| 0de2ae4e04dc | cora | appnp | appnp | 30 | 4 |
| dcb2a8013aa9 | cora | appnp | appnp+gate 0.9 | 30 | 4 |
| 425104217e32 | cora | appnp | appnp+gate 1 | 30 | 4 |
| 999aa64acc52 | cora | gcn | gcn | 30 | 4 |
| 3a1465926734 | cora | gcn | gcn+gate 0.9 | 30 | 4 |
| c7bff2446061 | cora | gcn | gcn+gate 1 | 30 | 4 |
| 7d0205ae17b6 | cora | gcnii | gcnii | 30 | 4 |
| 560fa0e379a6 | cora | gcnii | gcnii+gate 0.9 | 30 | 4 |
| b8255b3d74f8 | cora | gcnii | gcnii+gate 1 | 30 | 4 |
| 3980eb98b156 | citeseer | sgc | sgc | 2 | 0 |
| 0a6cb48331a8 | citeseer | sgc | sgc+gate 0.9 | 2 | 0 |
| 6544711eb7e6 | citeseer | sgc | sgc+gate 1 | 2 | 0 |
| 1e1d4e2a2c15 | citeseer | appnp | appnp | 2 | 0 |
| 0bd6dfe1dac6 | citeseer | appnp | appnp+gate 0.9 | 2 | 0 |
| 68d61dae5dd7 | citeseer | appnp | appnp+gate 1 | 2 | 0 |
| ddf31fa93c85 | citeseer | gcn | gcn | 2 | 0 |
| 813b12ac7fb7 | citeseer | gcn | gcn+gate 0.9 | 2 | 0 |
| c03b557fc103 | citeseer | gcn | gcn+gate 1 | 2 | 0 |
| 1e448cef8459 | citeseer | gcnii | gcnii | 2 | 0 |
| 57a6c4dab392 | citeseer | gcnii | gcnii+gate 0.9 | 2 | 0 |
| 21541c0f8114 | citeseer | sgc | sgc | 2 | 1 |
| 3cc2baca0d33 | citeseer | sgc | sgc+gate 0.9 | 2 | 1 |
| 7268ae602eaa | citeseer | sgc | sgc+gate 1 | 2 | 1 |
| 251dc07ae2fc | citeseer | appnp | appnp | 2 | 1 |
| 4b4e97e5fbe2 | citeseer | appnp | appnp+gate 0.9 | 2 | 1 |
| 2eb29bb1d666 | citeseer | appnp | appnp+gate 1 | 2 | 1 |
| a413983e97f1 | citeseer | gcn | gcn | 2 | 1 |
| 3d55086caf40 | citeseer | gcn | gcn+gate 0.9 | 2 | 1 |
| 1408aab9f9d6 | citeseer | gcn | gcn+gate 1 | 2 | 1 |
| fa2a3b0908b4 | citeseer | gcnii | gcnii | 2 | 1 |
| d406c85c681c | citeseer | gcnii | gcnii+gate 0.9 | 2 | 1 |
| 58248735bee6 | citeseer | gcnii | gcnii+gate 1 | 2 | 1 |
| 610b47e519df | citeseer | sgc | sgc | 2 | 2 |
| c735805aa046 | citeseer | sgc | sgc+gate 0.9 | 2 | 2 |
| 8d82d3b46f6f | citeseer | sgc | sgc+gate 1 | 2 | 2 |
| 3c8209f2a58e | citeseer | appnp | appnp | 2 | 2 |
| 41b90dc9bc1a | citeseer | appnp | appnp+gate 0.9 | 2 | 2 |
| faf1bba4f34d | citeseer | appnp | appnp+gate 1 | 2 | 2 |
| be63d0e52ca7 | citeseer | gcn | gcn | 2 | 2 |
| ee31d33803df | citeseer | gcn | gcn+gate 0.9 | 2 | 2 |
| 6a81ee9de32e | citeseer | gcn | gcn+gate 1 | 2 | 2 |
| 26d75c4bf53c | citeseer | gcnii | gcnii | 2 | 2 |
| 311e12f92245 | citeseer | gcnii | gcnii+gate 1 | 2 | 2 |
| 2c45c25d6069 | citeseer | sgc | sgc | 2 | 3 |
| 437428f4e86f | citeseer | sgc | sgc+gate 0.9 | 2 | 3 |
| 774982d86c59 | citeseer | sgc | sgc+gate 1 | 2 | 3 |
| 00cff23b6d30 | citeseer | appnp | appnp | 2 | 3 |
| 6d777df77cdd | citeseer | appnp | appnp+gate 0.9 | 2 | 3 |
| df3d6bbd167c | citeseer | appnp | appnp+gate 1 | 2 | 3 |
| 9b0d2a2fc31f | citeseer | gcn | gcn | 2 | 3 |
| 765130ec3f95 | citeseer | gcn | gcn+gate 0.9 | 2 | 3 |
| 401ce3257517 | citeseer | gcn | gcn+gate 1 | 2 | 3 |
| b5d8c55a67c2 | citeseer | gcnii | gcnii | 2 | 3 |
| 924c8d81548d | citeseer | gcnii | gcnii+gate 0.9 | 2 | 3 |
| 79f6f1beb184 | citeseer | gcnii | gcnii+gate 1 | 2 | 3 |
| b9a1aaf32879 | citeseer | sgc | sgc | 2 | 4 |
| 9e69f66e307d | citeseer | sgc | sgc+gate 0.9 | 2 | 4 |
| 4870f671a5aa | citeseer | sgc | sgc+gate 1 | 2 | 4 |
| e7ad3c7bbde3 | citeseer | appnp | appnp | 2 | 4 |
| d1f538d09d34 | citeseer | appnp | appnp+gate 0.9 | 2 | 4 |
| f0dc28f22977 | citeseer | appnp | appnp+gate 1 | 2 | 4 |
| 9afce4357720 | citeseer | gcn | gcn | 2 | 4 |
| ed424de25e91 | citeseer | gcn | gcn+gate 0.9 | 2 | 4 |
| a5d8a4190222 | citeseer | gcn | gcn+gate 1 | 2 | 4 |
| 1ee5e8f805eb | citeseer | gcnii | gcnii+gate 0.9 | 2 | 4 |
| 063b01a39813 | citeseer | gcnii | gcnii+gate 1 | 2 | 4 |
| 81e59d10f2e5 | citeseer | sgc | sgc | 10 | 0 |
| e8c0719d192b | citeseer | sgc | sgc+gate 0.9 | 10 | 0 |
| e6c78ae6d05e | citeseer | sgc | sgc+gate 1 | 10 | 0 |
| 204ee90af1e2 | citeseer | appnp | appnp | 10 | 0 |
| 8d49083b9560 | citeseer | appnp | appnp+gate 0.9 | 10 | 0 |
| 779b8b347045 | citeseer | appnp | appnp+gate 1 | 10 | 0 |
| 304e971f3df0 | citeseer | gcn | gcn | 10 | 0 |
| cce8c10d2e3b | citeseer | gcn | gcn+gate 0.9 | 10 | 0 |
| 57362c7bd23a | citeseer | gcn | gcn+gate 1 | 10 | 0 |
| 8810d9a8d2c6 | citeseer | gcnii | gcnii | 10 | 0 |
| b90fdc6feb90 | citeseer | gcnii | gcnii+gate 0.9 | 10 | 0 |
| 6f3e29a704b3 | citeseer | gcnii | gcnii+gate 1 | 10 | 0 |
| be67ac117071 | citeseer | sgc | sgc | 10 | 1 |
| a8d6e16bab8a | citeseer | sgc | sgc+gate 0.9 | 10 | 1 |
| 59514e2be94f | citeseer | sgc | sgc+gate 1 | 10 | 1 |
| 7651986de596 | citeseer | appnp | appnp | 10 | 1 |
| 1a21d94035c9 | citeseer | appnp | appnp+gate 0.9 | 10 | 1 |
| 4aa4d2eca0c0 | citeseer | appnp | appnp+gate 1 | 10 | 1 |
| fb2863eaec31 | citeseer | gcn | gcn | 10 | 1 |
| 074e4fb70f60 | citeseer | gcn | gcn+gate 0.9 | 10 | 1 |
| d44ecbc9c3f0 | citeseer | gcnii | gcnii | 10 | 1 |
| 7ee5720bcde2 | citeseer | gcnii | gcnii+gate 0.9 | 10 | 1 |
| 746a46574bd9 | citeseer | gcnii | gcnii+gate 1 | 10 | 1 |
| c1ca3e285bf7 | citeseer | sgc | sgc | 10 | 2 |
| 892805cf080f | citeseer | sgc | sgc+gate 0.9 | 10 | 2 |
| e211bb36c719 | citeseer | sgc | sgc+gate 1 | 10 | 2 |
| ed7483cf7c1f | citeseer | appnp | appnp | 10 | 2 |
| 934da0a45e83 | citeseer | appnp | appnp+gate 0.9 | 10 | 2 |
| 9a3e60b9e16b | citeseer | appnp | appnp+gate 1 | 10 | 2 |
| c7bd83b73ffa | citeseer | gcn | gcn | 10 | 2 |
| 6b65f02641de | citeseer | gcn | gcn+gate 0.9 | 10 | 2 |
| f8031065d6a7 | citeseer | gcn | gcn+gate 1 | 10 | 2 |
| c1398fbea2a3 | citeseer | gcnii | gcnii | 10 | 2 |
| 2280dc8b09b1 | citeseer | gcnii | gcnii+gate 0.9 | 10 | 2 |
| 4fdcad54918c | citeseer | gcnii | gcnii+gate 1 | 10 | 2 |
| c7f490bdafb3 | citeseer | sgc | sgc | 10 | 3 |
| c71b9f3f365c | citeseer | sgc | sgc+gate 0.9 | 10 | 3 |
| b8f7eee05cad | citeseer | sgc | sgc+gate 1 | 10 | 3 |
| a5df53b7bf72 | citeseer | appnp | appnp | 10 | 3 |
| c4e73d864fe1 | citeseer | appnp | appnp+gate 0.9 | 10 | 3 |
| 9de074b8f714 | citeseer | appnp | appnp+gate 1 | 10 | 3 |
| fc9d3df7b044 | citeseer | gcn | gcn | 10 | 3 |
| 626c3215ca5e | citeseer | gcn | gcn+gate 1 | 10 | 3 |
| c21e2cd25d19 | citeseer | gcnii | gcnii | 10 | 3 |
| 3662d7ddcada | citeseer | gcnii | gcnii+gate 0.9 | 10 | 3 |
| 5e1e8ecea086 | citeseer | gcnii | gcnii+gate 1 | 10 | 3 |
| 054c0a66a65c | citeseer | sgc | sgc | 10 | 4 |
| f319332792bd | citeseer | sgc | sgc+gate 0.9 | 10 | 4 |
| a6691263187b | citeseer | sgc | sgc+gate 1 | 10 | 4 |
| 37bf92156ef1 | citeseer | appnp | appnp | 10 | 4 |
| 04aa65f3d646 | citeseer | appnp | appnp+gate 0.9 | 10 | 4 |
| fac5977a51aa | citeseer | appnp | appnp+gate 1 | 10 | 4 |
| 30e40134aaa0 | citeseer | gcn | gcn | 10 | 4 |
| 439155bc05fd | citeseer | gcn | gcn+gate 0.9 | 10 | 4 |
| a352409dbf71 | citeseer | gcn | gcn+gate 1 | 10 | 4 |
| d3600f916794 | citeseer | gcnii | gcnii | 10 | 4 |
| 16f8708582d9 | citeseer | gcnii | gcnii+gate 0.9 | 10 | 4 |
| 191c55bd0725 | citeseer | gcnii | gcnii+gate 1 | 10 | 4 |
| d07924a4b9e0 | citeseer | sgc | sgc | 30 | 0 |
| 8e18f5d5ca15 | citeseer | sgc | sgc+gate 0.9 | 30 | 0 |
| 91c0d276c696 | citeseer | sgc | sgc+gate 1 | 30 | 0 |
| bc95c812a5dc | citeseer | appnp | appnp | 30 | 0 |
| b220aed27b71 | citeseer | appnp | appnp+gate 0.9 | 30 | 0 |
| bd97b8796ade | citeseer | appnp | appnp+gate 1 | 30 | 0 |
| 8e12068c1a69 | citeseer | gcn | gcn+gate 0.9 | 30 | 0 |
| a28adf27ef80 | citeseer | gcn | gcn+gate 1 | 30 | 0 |
| 138ff0c1cdb6 | citeseer | gcnii | gcnii | 30 | 0 |
| 74b4fc2ab3b4 | citeseer | gcnii | gcnii+gate 0.9 | 30 | 0 |
| 47860cf25c75 | citeseer | gcnii | gcnii+gate 1 | 30 | 0 |
| 4a8a5ac75d34 | citeseer | sgc | sgc | 30 | 1 |
| 67c2e65a1fb9 | citeseer | sgc | sgc+gate 0.9 | 30 | 1 |
| 33f11afd35d4 | citeseer | sgc | sgc+gate 1 | 30 | 1 |
| 0703d57345d9 | citeseer | appnp | appnp | 30 | 1 |
| 8c848fe7beaf | citeseer | appnp | appnp+gate 0.9 | 30 | 1 |
| ae829eaca6a1 | citeseer | appnp | appnp+gate 1 | 30 | 1 |
| b4ab2cc3f759 | citeseer | gcn | gcn | 30 | 1 |
| e7ab20cc521c | citeseer | gcn | gcn+gate 0.9 | 30 | 1 |
| 57f3e731c345 | citeseer | gcn | gcn+gate 1 | 30 | 1 |
| e109a3c8de41 | citeseer | gcnii | gcnii | 30 | 1 |
| 7d7130688641 | citeseer | gcnii | gcnii+gate 0.9 | 30 | 1 |
| a9c26b302479 | citeseer | gcnii | gcnii+gate 1 | 30 | 1 |
| 40ef710c8239 | citeseer | sgc | sgc | 30 | 2 |
| e4961d1fb314 | citeseer | sgc | sgc+gate 0.9 | 30 | 2 |
| 4d82c7cbbf8f | citeseer | sgc | sgc+gate 1 | 30 | 2 |
| 7ba5e7a827de | citeseer | appnp | appnp | 30 | 2 |
| 4b6790f9d3a1 | citeseer | appnp | appnp+gate 0.9 | 30 | 2 |
| ba50e60f3e3c | citeseer | gcn | gcn | 30 | 2 |
| e600da19031e | citeseer | gcn | gcn+gate 0.9 | 30 | 2 |
| c4551541c31e | citeseer | gcn | gcn+gate 1 | 30 | 2 |
| 456fb1e4b04c | citeseer | gcnii | gcnii | 30 | 2 |
| f8b2d67f22d8 | citeseer | gcnii | gcnii+gate 0.9 | 30 | 2 |
| a5ab228b396f | citeseer | gcnii | gcnii+gate 1 | 30 | 2 |
| 74cc6b15fd02 | citeseer | sgc | sgc | 30 | 3 |
| 21b4d603881b | citeseer | sgc | sgc+gate 0.9 | 30 | 3 |
| 7ba0ab4da2a1 | citeseer | sgc | sgc+gate 1 | 30 | 3 |
| 07ca8c697c72 | citeseer | appnp | appnp | 30 | 3 |
| 58bd820722c8 | citeseer | appnp | appnp+gate 0.9 | 30 | 3 |
| 39b6aa8ff271 | citeseer | appnp | appnp+gate 1 | 30 | 3 |
| ceecd308e75e | citeseer | gcn | gcn | 30 | 3 |
| 3141d4679e9d | citeseer | gcn | gcn+gate 0.9 | 30 | 3 |
| e9892981b2ba | citeseer | gcn | gcn+gate 1 | 30 | 3 |
| f174e7346b40 | citeseer | gcnii | gcnii | 30 | 3 |
| 549d7e3f5245 | citeseer | gcnii | gcnii+gate 0.9 | 30 | 3 |
| cd5ed7fdc793 | citeseer | gcnii | gcnii+gate 1 | 30 | 3 |
| 71cddd248f44 | citeseer | sgc | sgc | 30 | 4 |
| 13a901f2d64e | citeseer | sgc | sgc+gate 0.9 | 30 | 4 |
| fa0b71d35d44 | citeseer | sgc | sgc+gate 1 | 30 | 4 |
| 7330eee42ab8 | citeseer | appnp | appnp | 30 | 4 |
| d84504b3d90b | citeseer | appnp | appnp+gate 1 | 30 | 4 |
| a7f3963a1ebf | citeseer | gcn | gcn | 30 | 4 |
| 801f3c9fd0fa | citeseer | gcn | gcn+gate 0.9 | 30 | 4 |
| 0cd58e7f8e1c | citeseer | gcn | gcn+gate 1 | 30 | 4 |
| f9e542d0447e | citeseer | gcnii | gcnii | 30 | 4 |
| 1ad5cf61acc7 | citeseer | gcnii | gcnii+gate 0.9 | 30 | 4 |
| c6a59982f387 | citeseer | gcnii | gcnii+gate 1 | 30 | 4 |
| 8cc4b10446e2 | pubmed | sgc | sgc | 2 | 0 |
| c7998d06ad79 | pubmed | sgc | sgc+gate 0.9 | 2 | 0 |
| 705f7eb4b9b4 | pubmed | sgc | sgc+gate 1 | 2 | 0 |
| b5b52b5a3edd | pubmed | appnp | appnp | 2 | 0 |
| 7e777bfb4ac8 | pubmed | appnp | appnp+gate 0.9 | 2 | 0 |
| 418d11e811cd | pubmed | appnp | appnp+gate 1 | 2 | 0 |
| b579d627a870 | pubmed | gcn | gcn | 2 | 0 |
| 44f8fdf20466 | pubmed | gcn | gcn+gate 0.9 | 2 | 0 |
| e1edfef335a1 | pubmed | gcn | gcn+gate 1 | 2 | 0 |
| 335adeecab8d | pubmed | gcnii | gcnii | 2 | 0 |
| 74dff8534edd | pubmed | gcnii | gcnii+gate 0.9 | 2 | 0 |
| b16b4c904e19 | pubmed | gcnii | gcnii+gate 1 | 2 | 0 |
| 56e24079694b | pubmed | sgc | sgc | 2 | 1 |
| c81b21f1983d | pubmed | sgc | sgc+gate 0.9 | 2 | 1 |
| 96a5a5e24c79 | pubmed | sgc | sgc+gate 1 | 2 | 1 |
| 7e8b08323ef1 | pubmed | appnp | appnp+gate 0.9 | 2 | 1 |
| 1e58bc570271 | pubmed | appnp | appnp+gate 1 | 2 | 1 |
| d64cc3e78116 | pubmed | gcn | gcn | 2 | 1 |
| 777060d26e19 | pubmed | gcn | gcn+gate 0.9 | 2 | 1 |
| c8f2d6a02f13 | pubmed | gcn | gcn+gate 1 | 2 | 1 |
| e77f164926f0 | pubmed | gcnii | gcnii | 2 | 1 |
| 5d3ba20c793c | pubmed | gcnii | gcnii+gate 0.9 | 2 | 1 |
| eeaa215bfed2 | pubmed | gcnii | gcnii+gate 1 | 2 | 1 |
| 734e28b1d353 | pubmed | sgc | sgc | 2 | 2 |
| a270c7b86930 | pubmed | sgc | sgc+gate 0.9 | 2 | 2 |
| 0c1c8d1a7a4a | pubmed | sgc | sgc+gate 1 | 2 | 2 |
| 33b883f86f0e | pubmed | appnp | appnp | 2 | 2 |
| 0e91c2f3b529 | pubmed | appnp | appnp+gate 0.9 | 2 | 2 |
| 59f7273330e8 | pubmed | appnp | appnp+gate 1 | 2 | 2 |
| 22ac7c0b5c2b | pubmed | gcn | gcn | 2 | 2 |
| a3955c729afb | pubmed | gcn | gcn+gate 0.9 | 2 | 2 |
| 0bf82bba7ed6 | pubmed | gcn | gcn+gate 1 | 2 | 2 |
| 9d6e480d6446 | pubmed | gcnii | gcnii | 2 | 2 |
| a7a52e40c3e0 | pubmed | gcnii | gcnii+gate 0.9 | 2 | 2 |
| 68d5435a13d6 | pubmed | gcnii | gcnii+gate 1 | 2 | 2 |
| 0f7e900c7fba | pubmed | sgc | sgc | 2 | 3 |
| f5610c798d66 | pubmed | sgc | sgc+gate 0.9 | 2 | 3 |
| 7e181241f09e | pubmed | appnp | appnp | 2 | 3 |
| 3c10ba78d5df | pubmed | appnp | appnp+gate 0.9 | 2 | 3 |
| ca1269b40816 | pubmed | appnp | appnp+gate 1 | 2 | 3 |
| faa12f81d261 | pubmed | gcn | gcn | 2 | 3 |
| 4f0767da771f | pubmed | gcn | gcn+gate 0.9 | 2 | 3 |
| 1d0aed763830 | pubmed | gcn | gcn+gate 1 | 2 | 3 |
| b532ec85cc67 | pubmed | gcnii | gcnii | 2 | 3 |
| 33033bbe18ab | pubmed | gcnii | gcnii+gate 0.9 | 2 | 3 |
| 5a61a00e68bf | pubmed | gcnii | gcnii+gate 1 | 2 | 3 |
| 18e32ca1c8b3 | pubmed | sgc | sgc | 2 | 4 |
| aeb5d44a7a90 | pubmed | sgc | sgc+gate 0.9 | 2 | 4 |
| e62f3041f47b | pubmed | sgc | sgc+gate 1 | 2 | 4 |
| e57fa7d99cb3 | pubmed | appnp | appnp | 2 | 4 |
| 99847f9a2b77 | pubmed | appnp | appnp+gate 0.9 | 2 | 4 |
| 2de1468e1561 | pubmed | appnp | appnp+gate 1 | 2 | 4 |
| 9b791018e9cb | pubmed | gcn | gcn | 2 | 4 |
| 8f392437e8bd | pubmed | gcn | gcn+gate 0.9 | 2 | 4 |
| 7a26930225b8 | pubmed | gcn | gcn+gate 1 | 2 | 4 |
| 7e68aa64ff0a | pubmed | gcnii | gcnii | 2 | 4 |
| b765b36271ac | pubmed | gcnii | gcnii+gate 0.9 | 2 | 4 |
| a54a3766c410 | pubmed | gcnii | gcnii+gate 1 | 2 | 4 |
| e817f43769bf | pubmed | sgc | sgc | 10 | 0 |
| c24d029ba3e6 | pubmed | sgc | sgc+gate 1 | 10 | 0 |
| 5b1be383668d | pubmed | appnp | appnp | 10 | 0 |
| 97d20d607fb3 | pubmed | appnp | appnp+gate 0.9 | 10 | 0 |
| 244e67a4078c | pubmed | appnp | appnp+gate 1 | 10 | 0 |
| 1baaddafba51 | pubmed | gcn | gcn | 10 | 0 |
| e9ce3dfb6aca | pubmed | gcn | gcn+gate 0.9 | 10 | 0 |
| 30a47d1f4852 | pubmed | gcn | gcn+gate 1 | 10 | 0 |
| 85299b5ab968 | pubmed | gcnii | gcnii | 10 | 0 |
| a13f495a74d3 | pubmed | gcnii | gcnii+gate 0.9 | 10 | 0 |
| 171dabe29a85 | pubmed | gcnii | gcnii+gate 1 | 10 | 0 |
| 52eea41f9e9e | pubmed | sgc | sgc | 10 | 1 |
| 0a6759d6ec80 | pubmed | sgc | sgc+gate 0.9 | 10 | 1 |
| 57b9feed3d5c | pubmed | sgc | sgc+gate 1 | 10 | 1 |
| 73ce91094750 | pubmed | appnp | appnp | 10 | 1 |
| c531e1dc087c | pubmed | appnp | appnp+gate 0.9 | 10 | 1 |
| 6884332c85b4 | pubmed | appnp | appnp+gate 1 | 10 | 1 |
| 045d9438fbe1 | pubmed | gcn | gcn | 10 | 1 |
| 3634a1d05fa8 | pubmed | gcn | gcn+gate 0.9 | 10 | 1 |
| 1f5a7b9a9d90 | pubmed | gcn | gcn+gate 1 | 10 | 1 |
| aac0c276d3c6 | pubmed | gcnii | gcnii | 10 | 1 |
| 94f783f40fe6 | pubmed | gcnii | gcnii+gate 0.9 | 10 | 1 |
| 84d1c7bc264a | pubmed | gcnii | gcnii+gate 1 | 10 | 1 |
| fafa4f4941f3 | pubmed | sgc | sgc+gate 0.9 | 10 | 2 |
| a9b590f6233d | pubmed | sgc | sgc+gate 1 | 10 | 2 |
| 6d7416cc2e4c | pubmed | appnp | appnp | 10 | 2 |
| 8d7329609b1c | pubmed | appnp | appnp+gate 0.9 | 10 | 2 |
| 57bae89f7947 | pubmed | appnp | appnp+gate 1 | 10 | 2 |
| 0d9a5276f6fa | pubmed | gcn | gcn | 10 | 2 |
| 3b2990bd8ce4 | pubmed | gcn | gcn+gate 0.9 | 10 | 2 |
| bf5cfc6d39d9 | pubmed | gcn | gcn+gate 1 | 10 | 2 |
| 748df4ad0c79 | pubmed | gcnii | gcnii | 10 | 2 |
| 1fca83a0ae0d | pubmed | gcnii | gcnii+gate 0.9 | 10 | 2 |
| 673a03222b1c | pubmed | gcnii | gcnii+gate 1 | 10 | 2 |
| a26e765c4460 | pubmed | sgc | sgc | 10 | 3 |
| 8c55cec98184 | pubmed | sgc | sgc+gate 0.9 | 10 | 3 |
| 563c6ca8497b | pubmed | sgc | sgc+gate 1 | 10 | 3 |
| b41252ff852f | pubmed | appnp | appnp | 10 | 3 |
| 4b68c7750875 | pubmed | appnp | appnp+gate 0.9 | 10 | 3 |
| 2fb6d4b48011 | pubmed | appnp | appnp+gate 1 | 10 | 3 |
| 65792ae9e083 | pubmed | gcn | gcn | 10 | 3 |
| 2a85de67a00f | pubmed | gcn | gcn+gate 0.9 | 10 | 3 |
| 9e7652f96fbd | pubmed | gcn | gcn+gate 1 | 10 | 3 |
| dc04b4220698 | pubmed | gcnii | gcnii | 10 | 3 |
| 73ffe698e36d | pubmed | gcnii | gcnii+gate 0.9 | 10 | 3 |
| 4d22117a2359 | pubmed | sgc | sgc | 10 | 4 |
| 191cac69566e | pubmed | sgc | sgc+gate 0.9 | 10 | 4 |
| bb7682bef4c2 | pubmed | sgc | sgc+gate 1 | 10 | 4 |
| 5b4948e795f1 | pubmed | appnp | appnp | 10 | 4 |
| 5fe4f43efd38 | pubmed | appnp | appnp+gate 0.9 | 10 | 4 |
| 7a9c514b4420 | pubmed | appnp | appnp+gate 1 | 10 | 4 |
| 3675d5f2d3c7 | pubmed | gcn | gcn | 10 | 4 |
| cf587ee28b7a | pubmed | gcn | gcn+gate 0.9 | 10 | 4 |
| 398498b5dba3 | pubmed | gcn | gcn+gate 1 | 10 | 4 |
| 7a56c927863c | pubmed | gcnii | gcnii | 10 | 4 |
| 5342adf94299 | pubmed | gcnii | gcnii+gate 0.9 | 10 | 4 |
| 1adafb635068 | pubmed | gcnii | gcnii+gate 1 | 10 | 4 |
| e18cbba44409 | pubmed | sgc | sgc | 30 | 0 |
| e3595b45afb2 | pubmed | sgc | sgc+gate 0.9 | 30 | 0 |
| b5c46199d039 | pubmed | sgc | sgc+gate 1 | 30 | 0 |
| 2b45f6ac83d6 | pubmed | appnp | appnp | 30 | 0 |
| d70044505c8f | pubmed | appnp | appnp+gate 0.9 | 30 | 0 |
| 5971e596f873 | pubmed | appnp | appnp+gate 1 | 30 | 0 |
| 36e2db9b4fc9 | pubmed | gcn | gcn | 30 | 0 |
| 7f65c630fc11 | pubmed | gcn | gcn+gate 0.9 | 30 | 0 |
| 1e49edbc276f | pubmed | gcn | gcn+gate 1 | 30 | 0 |
| 4b2177424dc1 | pubmed | gcnii | gcnii | 30 | 0 |
| b5bc6a6483aa | pubmed | gcnii | gcnii+gate 1 | 30 | 0 |
| 162360875eda | pubmed | sgc | sgc | 30 | 1 |
| 90170f9a9212 | pubmed | sgc | sgc+gate 0.9 | 30 | 1 |
| 4ccce912fa68 | pubmed | sgc | sgc+gate 1 | 30 | 1 |
| 89d6265903d9 | pubmed | appnp | appnp | 30 | 1 |
| 41042c339d03 | pubmed | appnp | appnp+gate 0.9 | 30 | 1 |
| 471ed7297a3e | pubmed | appnp | appnp+gate 1 | 30 | 1 |
| fcfd3c94adb2 | pubmed | gcn | gcn | 30 | 1 |
| c1b0ee2ce2ca | pubmed | gcn | gcn+gate 0.9 | 30 | 1 |
| 32e58799ecac | pubmed | gcn | gcn+gate 1 | 30 | 1 |
| dd95caf600c0 | pubmed | gcnii | gcnii | 30 | 1 |
| 712ec7994d11 | pubmed | gcnii | gcnii+gate 0.9 | 30 | 1 |
| cfd5decfed9b | pubmed | gcnii | gcnii+gate 1 | 30 | 1 |
| 5537c97f8985 | pubmed | sgc | sgc | 30 | 2 |
| f1651588cc97 | pubmed | sgc | sgc+gate 0.9 | 30 | 2 |
| 451e25b24e03 | pubmed | sgc | sgc+gate 1 | 30 | 2 |
| fb907335523e | pubmed | appnp | appnp | 30 | 2 |
| 311b499e5274 | pubmed | appnp | appnp+gate 0.9 | 30 | 2 |
| c6b40c2f212a | pubmed | appnp | appnp+gate 1 | 30 | 2 |
| e82e540a8b3c | pubmed | gcn | gcn | 30 | 2 |
| 1176b3e455d9 | pubmed | gcn | gcn+gate 0.9 | 30 | 2 |
| e50a7d54060e | pubmed | gcn | gcn+gate 1 | 30 | 2 |
| 1bfc6ca8874a | pubmed | gcnii | gcnii+gate 0.9 | 30 | 2 |
| e56a371bc164 | pubmed | gcnii | gcnii+gate 1 | 30 | 2 |
| 6e9b6651bd9b | pubmed | sgc | sgc | 30 | 3 |
| 740d862f493e | pubmed | sgc | sgc+gate 0.9 | 30 | 3 |
| 95fbac06233d | pubmed | sgc | sgc+gate 1 | 30 | 3 |
| f229c5d2849b | pubmed | appnp | appnp | 30 | 3 |
| 8535f8614ae5 | pubmed | appnp | appnp+gate 0.9 | 30 | 3 |
| 029b47cc46ed | pubmed | appnp | appnp+gate 1 | 30 | 3 |
| 8be00eb059fa | pubmed | gcn | gcn | 30 | 3 |
| dd60eedadcaa | pubmed | gcn | gcn+gate 0.9 | 30 | 3 |
| 9439d77c1d14 | pubmed | gcn | gcn+gate 1 | 30 | 3 |
| b88c3dc5f86a | pubmed | gcnii | gcnii | 30 | 3 |
| ab61c06c7504 | pubmed | gcnii | gcnii+gate 0.9 | 30 | 3 |
| cacb22482c31 | pubmed | gcnii | gcnii+gate 1 | 30 | 3 |
| d70ce0c72c0a | pubmed | sgc | sgc | 30 | 4 |
| 4d1a7ad4ed25 | pubmed | sgc | sgc+gate 0.9 | 30 | 4 |
| c0ab98645191 | pubmed | sgc | sgc+gate 1 | 30 | 4 |
| f4bd93542e5f | pubmed | appnp | appnp | 30 | 4 |
| f8effe9527d4 | pubmed | appnp | appnp+gate 0.9 | 30 | 4 |
| 69073547bd2c | pubmed | appnp | appnp+gate 1 | 30 | 4 |
| ad9e7e25d765 | pubmed | gcn | gcn | 30 | 4 |
| 64b60597bcca | pubmed | gcn | gcn+gate 0.9 | 30 | 4 |
| e53ef55776fd | pubmed | gcnii | gcnii | 30 | 4 |
| ff03859cfd9a | pubmed | gcnii | gcnii+gate 0.9 | 30 | 4 |
| b68f4c00a18f | pubmed | gcnii | gcnii+gate 1 | 30 | 4 |
| 24db08bff44e | photo | sgc | sgc | 2 | 0 |
| 281ed581ece5 | photo | sgc | sgc+gate 0.9 | 2 | 0 |
| 908fc11793cf | photo | sgc | sgc+gate 1 | 2 | 0 |
| 03632589340f | photo | appnp | appnp | 2 | 0 |
| 1baeffcbcb93 | photo | appnp | appnp+gate 0.9 | 2 | 0 |
| 45a0b81c4b2b | photo | appnp | appnp+gate 1 | 2 | 0 |
| 5efd6a891787 | photo | gcn | gcn | 2 | 0 |
| 0740534551cf | photo | gcn | gcn+gate 0.9 | 2 | 0 |
| 845352b87f72 | photo | gcn | gcn+gate 1 | 2 | 0 |
| cb0ce8ed00f7 | photo | gcnii | gcnii | 2 | 0 |
| e5c463b0dc4f | photo | gcnii | gcnii+gate 0.9 | 2 | 0 |
| 2154488897b7 | photo | gcnii | gcnii+gate 1 | 2 | 0 |
| f3d540c1dfd4 | photo | sgc | sgc | 2 | 1 |
| e060b1134993 | photo | sgc | sgc+gate 0.9 | 2 | 1 |
| 92c41d55b4cf | photo | sgc | sgc+gate 1 | 2 | 1 |
| 261dc27c0a1a | photo | appnp | appnp | 2 | 1 |
| f638368345ba | photo | appnp | appnp+gate 0.9 | 2 | 1 |
| b5c134734c8a | photo | appnp | appnp+gate 1 | 2 | 1 |
| d4a5525c7be8 | photo | gcn | gcn | 2 | 1 |
| 19f0fce2e8ed | photo | gcn | gcn+gate 1 | 2 | 1 |
| aa5af8eee44d | photo | gcnii | gcnii | 2 | 1 |
| bbdd37c97f48 | photo | gcnii | gcnii+gate 0.9 | 2 | 1 |
| 400771ee9502 | photo | gcnii | gcnii+gate 1 | 2 | 1 |
| 3567f0437124 | photo | sgc | sgc | 2 | 2 |
| 4d4eb3be4af3 | photo | sgc | sgc+gate 0.9 | 2 | 2 |
| 9c436d4def29 | photo | sgc | sgc+gate 1 | 2 | 2 |
| f31a7b5481c4 | photo | appnp | appnp | 2 | 2 |
| a6885ed2a4a8 | photo | appnp | appnp+gate 0.9 | 2 | 2 |
| 6153826e9730 | photo | appnp | appnp+gate 1 | 2 | 2 |
| f2261b01dfa2 | photo | gcn | gcn | 2 | 2 |
| fb491da79b2a | photo | gcn | gcn+gate 0.9 | 2 | 2 |
| e79b2924ca8a | photo | gcn | gcn+gate 1 | 2 | 2 |
| 797d24d4d7e2 | photo | gcnii | gcnii | 2 | 2 |
| 0f7837188378 | photo | gcnii | gcnii+gate 0.9 | 2 | 2 |
| ebf8d30cbd96 | photo | gcnii | gcnii+gate 1 | 2 | 2 |
| c7e15090e836 | photo | sgc | sgc | 2 | 3 |
| b83223d6bb44 | photo | sgc | sgc+gate 0.9 | 2 | 3 |
| 1f39a15f9c0c | photo | sgc | sgc+gate 1 | 2 | 3 |
| 29ddbca2ad6a | photo | appnp | appnp | 2 | 3 |
| a66845f28832 | photo | appnp | appnp+gate 0.9 | 2 | 3 |
| 1e011312e365 | photo | appnp | appnp+gate 1 | 2 | 3 |
| 2590c6fcad20 | photo | gcn | gcn+gate 0.9 | 2 | 3 |
| 2f9c50fa7869 | photo | gcn | gcn+gate 1 | 2 | 3 |
| ddaa1217f890 | photo | gcnii | gcnii | 2 | 3 |
| 7e6d0674e5fe | photo | gcnii | gcnii+gate 0.9 | 2 | 3 |
| 6d7d8f7fa552 | photo | gcnii | gcnii+gate 1 | 2 | 3 |
| 8bff1e54fa68 | photo | sgc | sgc | 2 | 4 |
| 8febb0b54a20 | photo | sgc | sgc+gate 0.9 | 2 | 4 |
| e75d6a1acd99 | photo | sgc | sgc+gate 1 | 2 | 4 |
| 1051eb322d92 | photo | appnp | appnp | 2 | 4 |
| 48a9a905c476 | photo | appnp | appnp+gate 0.9 | 2 | 4 |
| 78d8e8debf7e | photo | appnp | appnp+gate 1 | 2 | 4 |
| 99b2561fcbef | photo | gcn | gcn | 2 | 4 |
| 67f83f6b0411 | photo | gcn | gcn+gate 0.9 | 2 | 4 |
| 86095f946e76 | photo | gcn | gcn+gate 1 | 2 | 4 |
| 2cb542a7460e | photo | gcnii | gcnii | 2 | 4 |
| 167e0c4f81af | photo | gcnii | gcnii+gate 0.9 | 2 | 4 |
| 3ab6bbdfcccf | photo | gcnii | gcnii+gate 1 | 2 | 4 |
| 56abd63a84d9 | photo | sgc | sgc | 10 | 0 |
| 3fa9753e6ccd | photo | sgc | sgc+gate 0.9 | 10 | 0 |
| 16734c016c5a | photo | sgc | sgc+gate 1 | 10 | 0 |
| ffeef4e57889 | photo | appnp | appnp | 10 | 0 |
| b53701d375e5 | photo | appnp | appnp+gate 0.9 | 10 | 0 |
| 9d25c1d8eae5 | photo | gcn | gcn | 10 | 0 |
| 1931289c556f | photo | gcn | gcn+gate 0.9 | 10 | 0 |
| c460f222eed5 | photo | gcn | gcn+gate 1 | 10 | 0 |
| 783064bc517e | photo | gcnii | gcnii | 10 | 0 |
| a21cb54f6276 | photo | gcnii | gcnii+gate 0.9 | 10 | 0 |
| f1e7e05c9d37 | photo | gcnii | gcnii+gate 1 | 10 | 0 |
| bcde978dc97d | photo | sgc | sgc | 10 | 1 |
| aa4b7dd1aaeb | photo | sgc | sgc+gate 0.9 | 10 | 1 |
| 17673ac1bf29 | photo | sgc | sgc+gate 1 | 10 | 1 |
| c82158167f40 | photo | appnp | appnp | 10 | 1 |
| c7f941ff3825 | photo | appnp | appnp+gate 0.9 | 10 | 1 |
| 59a3b7006e94 | photo | appnp | appnp+gate 1 | 10 | 1 |
| c846fa707284 | photo | gcn | gcn | 10 | 1 |
| ec2e73c9baf3 | photo | gcn | gcn+gate 0.9 | 10 | 1 |
| 1470b16bef10 | photo | gcn | gcn+gate 1 | 10 | 1 |
| 2651dd324060 | photo | gcnii | gcnii | 10 | 1 |
| dd3f48a44839 | photo | gcnii | gcnii+gate 0.9 | 10 | 1 |
| b6d2569804a1 | photo | gcnii | gcnii+gate 1 | 10 | 1 |
| e469c7fa2322 | photo | sgc | sgc | 10 | 2 |
| b69a9e45bccf | photo | sgc | sgc+gate 0.9 | 10 | 2 |
| efcada874e59 | photo | sgc | sgc+gate 1 | 10 | 2 |
| 6d4cad7fef02 | photo | appnp | appnp | 10 | 2 |
| c7f70a40596f | photo | appnp | appnp+gate 1 | 10 | 2 |
| 25aa9e70f888 | photo | gcn | gcn | 10 | 2 |
| 34b8c8f14126 | photo | gcn | gcn+gate 0.9 | 10 | 2 |
| 140a671aec96 | photo | gcn | gcn+gate 1 | 10 | 2 |
| a193c6ebb2e4 | photo | gcnii | gcnii | 10 | 2 |
| fd5166cff268 | photo | gcnii | gcnii+gate 0.9 | 10 | 2 |
| bb1951a61649 | photo | gcnii | gcnii+gate 1 | 10 | 2 |
| 91772d42e7b1 | photo | sgc | sgc | 10 | 3 |
| bfd329cf4c08 | photo | sgc | sgc+gate 0.9 | 10 | 3 |
| 99e6652a2171 | photo | sgc | sgc+gate 1 | 10 | 3 |
| 1ccf403b704b | photo | appnp | appnp | 10 | 3 |
| 3317e14249f6 | photo | appnp | appnp+gate 0.9 | 10 | 3 |
| 0570ad1d1dcf | photo | appnp | appnp+gate 1 | 10 | 3 |
| 381245291626 | photo | gcn | gcn | 10 | 3 |
| cf363ef4d6df | photo | gcn | gcn+gate 0.9 | 10 | 3 |
| 5d6848975126 | photo | gcn | gcn+gate 1 | 10 | 3 |
| 3fa042bb7637 | photo | gcnii | gcnii | 10 | 3 |
| fcf933966617 | photo | gcnii | gcnii+gate 0.9 | 10 | 3 |
| 5bc3481bedb9 | photo | gcnii | gcnii+gate 1 | 10 | 3 |
| 0d3a3c47623f | photo | sgc | sgc | 10 | 4 |
| 24dee4651f6d | photo | sgc | sgc+gate 0.9 | 10 | 4 |
| 35a62264443c | photo | sgc | sgc+gate 1 | 10 | 4 |
| 96d4cc1bb7a0 | photo | appnp | appnp+gate 0.9 | 10 | 4 |
| d09230e68165 | photo | appnp | appnp+gate 1 | 10 | 4 |
| 6a204450aa15 | photo | gcn | gcn | 10 | 4 |
| d19eb3f35ea4 | photo | gcn | gcn+gate 0.9 | 10 | 4 |
| b43a69c52baa | photo | gcn | gcn+gate 1 | 10 | 4 |
| babb64d2a868 | photo | gcnii | gcnii | 10 | 4 |
| c4f3857609b4 | photo | gcnii | gcnii+gate 0.9 | 10 | 4 |
| b6874687e71c | photo | gcnii | gcnii+gate 1 | 10 | 4 |
| 4cfaba0b6740 | photo | sgc | sgc | 30 | 0 |
| 24335cd17f22 | photo | sgc | sgc+gate 0.9 | 30 | 0 |
| 1907f9a0ad57 | photo | sgc | sgc+gate 1 | 30 | 0 |
| 06a46ddbb3ae | photo | appnp | appnp | 30 | 0 |
| da75ee016333 | photo | appnp | appnp+gate 0.9 | 30 | 0 |
| 57b3253b9bb3 | photo | appnp | appnp+gate 1 | 30 | 0 |
| a10a6b86029d | photo | gcn | gcn | 30 | 0 |
| d31fa067add2 | photo | gcn | gcn+gate 0.9 | 30 | 0 |
| 52d7435f1742 | photo | gcn | gcn+gate 1 | 30 | 0 |
| 7fcec3676bc9 | photo | gcnii | gcnii | 30 | 0 |
| a5e50cdf48a8 | photo | gcnii | gcnii+gate 0.9 | 30 | 0 |
| 1046a4f81faf | photo | gcnii | gcnii+gate 1 | 30 | 0 |
| 6db2083871f6 | photo | sgc | sgc | 30 | 1 |
| 8bab12ef5a6c | photo | sgc | sgc+gate 0.9 | 30 | 1 |
| 2a3491384af0 | photo | appnp | appnp | 30 | 1 |
| 04be7807b409 | photo | appnp | appnp+gate 0.9 | 30 | 1 |
| da2ddc15eede | photo | appnp | appnp+gate 1 | 30 | 1 |
| 019ae1e134b8 | photo | gcn | gcn | 30 | 1 |
| 1b7f0d94ca89 | photo | gcn | gcn+gate 0.9 | 30 | 1 |
| f8ecec2af6b9 | photo | gcn | gcn+gate 1 | 30 | 1 |
| b8b128a9c1f0 | photo | gcnii | gcnii | 30 | 1 |
| a50ca5461bf7 | photo | gcnii | gcnii+gate 0.9 | 30 | 1 |
| 1747167b9354 | photo | gcnii | gcnii+gate 1 | 30 | 1 |
| 88ab88101b4c | photo | sgc | sgc | 30 | 2 |
| d56810ff3fd4 | photo | sgc | sgc+gate 0.9 | 30 | 2 |
| a704786a740a | photo | sgc | sgc+gate 1 | 30 | 2 |
| 3a0051b84e10 | photo | appnp | appnp | 30 | 2 |
| 832ebec57b35 | photo | appnp | appnp+gate 0.9 | 30 | 2 |
| 961adccab0ea | photo | appnp | appnp+gate 1 | 30 | 2 |
| 87e8169ad72d | photo | gcn | gcn | 30 | 2 |
| ec32bb874fd5 | photo | gcn | gcn+gate 0.9 | 30 | 2 |
| aec53edd086a | photo | gcn | gcn+gate 1 | 30 | 2 |
| 1a812456515e | photo | gcnii | gcnii | 30 | 2 |
| d3a0f0a7fb83 | photo | gcnii | gcnii+gate 0.9 | 30 | 2 |
| b633595cf97d | photo | gcnii | gcnii+gate 1 | 30 | 2 |
| 1cd05090d873 | photo | sgc | sgc | 30 | 3 |
| 6e2070d28a58 | photo | sgc | sgc+gate 1 | 30 | 3 |
| fcc91e5e5f44 | photo | appnp | appnp | 30 | 3 |
| d4c336653436 | photo | appnp | appnp+gate 0.9 | 30 | 3 |
| 0d74876b6682 | photo | appnp | appnp+gate 1 | 30 | 3 |
| 85e1660be72d | photo | gcn | gcn | 30 | 3 |
| 09d73ec109d4 | photo | gcn | gcn+gate 0.9 | 30 | 3 |
| 374194f4a417 | photo | gcn | gcn+gate 1 | 30 | 3 |
| ee646dc542c2 | photo | gcnii | gcnii | 30 | 3 |
| a03ca2b0256e | photo | gcnii | gcnii+gate 0.9 | 30 | 3 |
| 8790262549cd | photo | gcnii | gcnii+gate 1 | 30 | 3 |
| 320377439850 | photo | sgc | sgc | 30 | 4 |
| f6753fa2ca42 | photo | sgc | sgc+gate 0.9 | 30 | 4 |
| 522a82f1535d | photo | sgc | sgc+gate 1 | 30 | 4 |
| 887c5bc9acf2 | photo | appnp | appnp | 30 | 4 |
| 99632e0bc6d6 | photo | appnp | appnp+gate 0.9 | 30 | 4 |
| 29ad8a865b5c | photo | appnp | appnp+gate 1 | 30 | 4 |
| 3e77d9da9f52 | photo | gcn | gcn | 30 | 4 |
| e0b07168d7e0 | photo | gcn | gcn+gate 0.9 | 30 | 4 |
| 245f6e90e697 | photo | gcn | gcn+gate 1 | 30 | 4 |
| 0637d666dec2 | photo | gcnii | gcnii | 30 | 4 |
| 4b9d749001fd | photo | gcnii | gcnii+gate 0.9 | 30 | 4 |
| 2914a2a23935 | photo | gcnii | gcnii+gate 1 | 30 | 4 |
