# tag_machines

Sweep `configs/tag_machines.toml`: 180 runs expected, 24 completed, 0 failed, 156 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: c4bcf353559642c3745a092f3bb9ccd325887982

## test (accuracy in %)

**community** -- test

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| appnp drop | 84.58 (n=1) | 85.13 (n=1) | 84.90 (n=1) | 85.30 (n=1) |
| appnp+gate drop | 88.42 (n=1) | 88.15 (n=1) | 88.07 (n=1) | 88.07 (n=1) |
| gcn drop | 81.78 (n=1) | 81.98 (n=1) | 82.08 (n=1) | 82.18 (n=1) |
| gcn+gate drop | 87.07 (n=1) | 86.65 (n=1) | 86.65 (n=1) | 86.62 (n=1) |
| gcnii halo | 81.17 (n=1) | 81.14 (n=1) | 80.37 (n=1) | 81.64 (n=1) |
| nhdp-published drop | 76.44 (n=1) | 76.69 (n=1) | 77.16 (n=1) | 77.71 (n=1) |

## systems.bytes_per_step_sent_per_rank (KiB that a rank sends per training step: the gradient all-reduce (ring estimate) plus, for the halo arms, the halo exchange)

**community** -- systems.bytes_per_step_sent_per_rank

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| appnp drop | 127.79 (n=1) | 191.68 (n=1) | 223.63 (n=1) | 237.32 (n=1) |
| appnp+gate drop | 127.79 (n=1) | 191.68 (n=1) | 223.63 (n=1) | 237.32 (n=1) |
| gcn drop | 127.79 (n=1) | 191.68 (n=1) | 223.63 (n=1) | 237.32 (n=1) |
| gcn+gate drop | 127.79 (n=1) | 191.68 (n=1) | 223.63 (n=1) | 237.32 (n=1) |
| gcnii halo | 9254.29 (n=1) | 7865.81 (n=1) | 5048.38 (n=1) | 3330.54 (n=1) |
| nhdp-published drop | 228.79 (n=1) | 343.18 (n=1) | 400.38 (n=1) | 424.89 (n=1) |

## systems.rho (share of the edges that the partition cuts)

**community** -- systems.rho

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| appnp drop | 0.06 (n=1) | 0.08 (n=1) | 0.10 (n=1) | 0.10 (n=1) |
| appnp+gate drop | 0.06 (n=1) | 0.08 (n=1) | 0.10 (n=1) | 0.10 (n=1) |
| gcn drop | 0.06 (n=1) | 0.08 (n=1) | 0.10 (n=1) | 0.10 (n=1) |
| gcn+gate drop | 0.06 (n=1) | 0.08 (n=1) | 0.10 (n=1) | 0.10 (n=1) |
| gcnii halo | 0.06 (n=1) | 0.08 (n=1) | 0.10 (n=1) | 0.10 (n=1) |
| nhdp-published drop | 0.06 (n=1) | 0.08 (n=1) | 0.09 (n=1) | 0.10 (n=1) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 8442356eb52e | tag | nhdp | nhdp-published drop | 2 | 0 |
| 10609d04182d | tag | appnp | appnp+gate drop | 8 | 0 |
| 530d6ff48543 | tag | gcnii | gcnii+gate drop | 16 | 0 |
| 6fe919d92ed3 | tag | gcn | gcn+gate drop | 2 | 0 |
| e896b88b86e5 | tag | gcnii | gcnii drop | 8 | 0 |
| 96ee80c07e8c | tag | gcnii | gcnii halo | 8 | 0 |
| 4ca1544375d1 | tag | gcn | gcn halo | 2 | 0 |
| 532ceb53054e | tag | nhdp | nhdp-published drop | 2 | 1 |
| cdad334c922d | tag | appnp | appnp+gate drop | 8 | 1 |
| 3ca0f2812b11 | tag | gcnii | gcnii+gate drop | 16 | 1 |
| a397d607475d | tag | gcn | gcn+gate drop | 2 | 1 |
| 16163d775db7 | tag | appnp | appnp drop | 8 | 1 |
| 30f10a487942 | tag | gcnii | gcnii drop | 8 | 1 |
| 12d8a126cac1 | tag | gcn | gcn drop | 2 | 1 |
| d80ba0458ae3 | tag | gcnii | gcnii halo | 8 | 1 |
| 5254f9dd66b4 | tag | gcn | gcn halo | 2 | 1 |
| 46b7b38e3b9c | tag | nhdp | nhdp-published drop | 2 | 2 |
| dc3271b6ee04 | tag | gcnii | gcnii+gate drop | 16 | 2 |
| 50dd1400a3ee | tag | appnp | appnp drop | 8 | 2 |
| 65d49beca04f | tag | gcnii | gcnii drop | 8 | 2 |
| 63f987b5aaf8 | tag | gcn | gcn drop | 2 | 2 |
| aa9e30cd7d1b | tag | gcnii | gcnii halo | 8 | 2 |
| 3fa3a50adac4 | tag | gcn | gcn halo | 2 | 2 |
| 5521ba5b8006 | tag | nhdp | nhdp-published drop | 2 | 3 |
| fc8833ee6b70 | tag | appnp | appnp+gate drop | 8 | 3 |
| 730e5fa3cfca | tag | gcnii | gcnii+gate drop | 16 | 3 |
| cbf716af5e02 | tag | gcn | gcn+gate drop | 2 | 3 |
| 7f5671d12f6b | tag | appnp | appnp drop | 8 | 3 |
| 6cb837f5efdd | tag | gcnii | gcnii drop | 8 | 3 |
| 0b5e7c027ba5 | tag | gcn | gcn drop | 2 | 3 |
| d259fe94fad8 | tag | gcn | gcn halo | 2 | 3 |
| ffd737f7c8c1 | tag | appnp | appnp+gate drop | 8 | 4 |
| 6a6ae253568f | tag | gcnii | gcnii+gate drop | 16 | 4 |
| 729b612ff701 | tag | gcn | gcn+gate drop | 2 | 4 |
| 739aba9d54f1 | tag | appnp | appnp drop | 8 | 4 |
| 076b506e8388 | tag | gcnii | gcnii drop | 8 | 4 |
| d8d06f83eb06 | tag | gcn | gcn drop | 2 | 4 |
| fdb97744c6e8 | tag | gcnii | gcnii halo | 8 | 4 |
| e029c764a0e4 | tag | gcn | gcn halo | 2 | 4 |
| 83be98f4430a | tag | nhdp | nhdp-published drop | 2 | 0 |
| b9e1b2c4a45f | tag | appnp | appnp+gate drop | 8 | 0 |
| bcd717fc75a3 | tag | gcnii | gcnii+gate drop | 16 | 0 |
| 08dc64e1ad3c | tag | gcn | gcn+gate drop | 2 | 0 |
| 1846b15822f5 | tag | gcnii | gcnii drop | 8 | 0 |
| 6d59c28a74a0 | tag | gcnii | gcnii halo | 8 | 0 |
| 014c5f61cbfa | tag | gcn | gcn halo | 2 | 0 |
| d1c79bcc3128 | tag | nhdp | nhdp-published drop | 2 | 1 |
| 62f71ad54483 | tag | appnp | appnp+gate drop | 8 | 1 |
| f192dc98f4a3 | tag | gcnii | gcnii+gate drop | 16 | 1 |
| 1582b89caa9f | tag | gcn | gcn+gate drop | 2 | 1 |
| 7617f1febc88 | tag | appnp | appnp drop | 8 | 1 |
| 08eaedc28957 | tag | gcnii | gcnii drop | 8 | 1 |
| 4d995e9f32cc | tag | gcn | gcn drop | 2 | 1 |
| 3c03dfaf00a0 | tag | gcnii | gcnii halo | 8 | 1 |
| 6c00f1bb433f | tag | gcn | gcn halo | 2 | 1 |
| ec229a1b93da | tag | nhdp | nhdp-published drop | 2 | 2 |
| 20445b46d54c | tag | gcnii | gcnii+gate drop | 16 | 2 |
| a908b5821276 | tag | appnp | appnp drop | 8 | 2 |
| 27ee7e0bdd44 | tag | gcnii | gcnii drop | 8 | 2 |
| dfc35cd8aa49 | tag | gcn | gcn drop | 2 | 2 |
| 279ffcd50346 | tag | gcnii | gcnii halo | 8 | 2 |
| 8f334b572505 | tag | gcn | gcn halo | 2 | 2 |
| 166befa6b4d6 | tag | nhdp | nhdp-published drop | 2 | 3 |
| 57b79b2a0ae6 | tag | appnp | appnp+gate drop | 8 | 3 |
| c39192a51b15 | tag | gcnii | gcnii+gate drop | 16 | 3 |
| cb8ebbd45ca2 | tag | gcn | gcn+gate drop | 2 | 3 |
| 385f3ed38669 | tag | appnp | appnp drop | 8 | 3 |
| 16e4c1527f05 | tag | gcnii | gcnii drop | 8 | 3 |
| 9ffa760e34e1 | tag | gcn | gcn drop | 2 | 3 |
| 61d25c37ae3a | tag | gcn | gcn halo | 2 | 3 |
| d393b30431b4 | tag | appnp | appnp+gate drop | 8 | 4 |
| 1ad6039268eb | tag | gcnii | gcnii+gate drop | 16 | 4 |
| 4fc1d297da9f | tag | gcn | gcn+gate drop | 2 | 4 |
| 2add783ccd49 | tag | appnp | appnp drop | 8 | 4 |
| d48e662c1e0c | tag | gcnii | gcnii drop | 8 | 4 |
| 2e1e1ff3fe99 | tag | gcn | gcn drop | 2 | 4 |
| 480b0423d324 | tag | gcnii | gcnii halo | 8 | 4 |
| 584355f7728c | tag | gcn | gcn halo | 2 | 4 |
| f89a4cdff8e9 | tag | nhdp | nhdp-published drop | 2 | 0 |
| 768335eb88d5 | tag | appnp | appnp+gate drop | 8 | 0 |
| 4e0dd96fd458 | tag | gcnii | gcnii+gate drop | 16 | 0 |
| 7488940ff9de | tag | gcn | gcn+gate drop | 2 | 0 |
| ec02bb22bced | tag | gcnii | gcnii drop | 8 | 0 |
| 871d0b20fef3 | tag | gcnii | gcnii halo | 8 | 0 |
| a46d609b9802 | tag | gcn | gcn halo | 2 | 0 |
| 9be28be24213 | tag | nhdp | nhdp-published drop | 2 | 1 |
| e261dc7cec45 | tag | appnp | appnp+gate drop | 8 | 1 |
| cfe4ca27fcff | tag | gcnii | gcnii+gate drop | 16 | 1 |
| 84bf97044515 | tag | gcn | gcn+gate drop | 2 | 1 |
| aeb99e8eaf89 | tag | appnp | appnp drop | 8 | 1 |
| 54e535bfeb4e | tag | gcnii | gcnii drop | 8 | 1 |
| 43e18259d31a | tag | gcn | gcn drop | 2 | 1 |
| 2533b0f0b380 | tag | gcnii | gcnii halo | 8 | 1 |
| cf796d645ca2 | tag | gcn | gcn halo | 2 | 1 |
| fb7672caed2c | tag | nhdp | nhdp-published drop | 2 | 2 |
| 5c4574e67fc0 | tag | gcnii | gcnii+gate drop | 16 | 2 |
| 951c0294b0c0 | tag | appnp | appnp drop | 8 | 2 |
| 9afad788827e | tag | gcnii | gcnii drop | 8 | 2 |
| 431c1e0c0501 | tag | gcn | gcn drop | 2 | 2 |
| 4ab57589df9f | tag | gcnii | gcnii halo | 8 | 2 |
| 1c2931dd4298 | tag | gcn | gcn halo | 2 | 2 |
| 34230df97845 | tag | nhdp | nhdp-published drop | 2 | 3 |
| 55da36ed26d3 | tag | appnp | appnp+gate drop | 8 | 3 |
| e7c830b74db0 | tag | gcnii | gcnii+gate drop | 16 | 3 |
| 33b594b7c800 | tag | gcn | gcn+gate drop | 2 | 3 |
| 17405ebbdc9b | tag | appnp | appnp drop | 8 | 3 |
| 5c29518cd5e3 | tag | gcnii | gcnii drop | 8 | 3 |
| 45a8fc97aa66 | tag | gcn | gcn drop | 2 | 3 |
| c1fd6ab28e78 | tag | gcn | gcn halo | 2 | 3 |
| 8592445bd904 | tag | appnp | appnp+gate drop | 8 | 4 |
| 01dc8e79185b | tag | gcnii | gcnii+gate drop | 16 | 4 |
| b0df0cb6f835 | tag | gcn | gcn+gate drop | 2 | 4 |
| b12aaa1a83bb | tag | appnp | appnp drop | 8 | 4 |
| 2b06f03e523a | tag | gcnii | gcnii drop | 8 | 4 |
| e31ca5b010fc | tag | gcn | gcn drop | 2 | 4 |
| 305acde4fb95 | tag | gcnii | gcnii halo | 8 | 4 |
| a90226f27362 | tag | gcn | gcn halo | 2 | 4 |
| 935a5e784e00 | tag | nhdp | nhdp-published drop | 2 | 0 |
| 1a5efdf27e6f | tag | appnp | appnp+gate drop | 8 | 0 |
| 4a11a2b404f7 | tag | gcnii | gcnii+gate drop | 16 | 0 |
| 6cd0a3dfcabd | tag | gcn | gcn+gate drop | 2 | 0 |
| e115fc5be068 | tag | gcnii | gcnii drop | 8 | 0 |
| feb6fcfbeda0 | tag | gcnii | gcnii halo | 8 | 0 |
| 7bd62263f31f | tag | gcn | gcn halo | 2 | 0 |
| 4ff64f086012 | tag | nhdp | nhdp-published drop | 2 | 1 |
| 83faca9e8b15 | tag | appnp | appnp+gate drop | 8 | 1 |
| 1b803a93ee24 | tag | gcnii | gcnii+gate drop | 16 | 1 |
| 4138c3776ce5 | tag | gcn | gcn+gate drop | 2 | 1 |
| 231a4703bf81 | tag | appnp | appnp drop | 8 | 1 |
| 0c42a9172382 | tag | gcnii | gcnii drop | 8 | 1 |
| 32e59df375e6 | tag | gcn | gcn drop | 2 | 1 |
| cf4f600f5a49 | tag | gcnii | gcnii halo | 8 | 1 |
| 2939b89cdf12 | tag | gcn | gcn halo | 2 | 1 |
| 1ad7b9c511da | tag | nhdp | nhdp-published drop | 2 | 2 |
| 900b1b4fe91a | tag | gcnii | gcnii+gate drop | 16 | 2 |
| c7f7705e6886 | tag | appnp | appnp drop | 8 | 2 |
| 9a257a0a7b57 | tag | gcnii | gcnii drop | 8 | 2 |
| 7d6a271d3813 | tag | gcn | gcn drop | 2 | 2 |
| 9bb0d4a00239 | tag | gcnii | gcnii halo | 8 | 2 |
| 42073c5eebc2 | tag | gcn | gcn halo | 2 | 2 |
| 7387a2334f9b | tag | nhdp | nhdp-published drop | 2 | 3 |
| 53ed30011abc | tag | appnp | appnp+gate drop | 8 | 3 |
| d68daa14994d | tag | gcnii | gcnii+gate drop | 16 | 3 |
| b4f85b31279a | tag | gcn | gcn+gate drop | 2 | 3 |
| db501f6ab301 | tag | appnp | appnp drop | 8 | 3 |
| 4fd16085ff20 | tag | gcnii | gcnii drop | 8 | 3 |
| cb3dc71a1fd1 | tag | gcn | gcn drop | 2 | 3 |
| e5d5d256e3ed | tag | gcn | gcn halo | 2 | 3 |
| bee781768e8e | tag | appnp | appnp+gate drop | 8 | 4 |
| cd60dfb2f785 | tag | gcnii | gcnii+gate drop | 16 | 4 |
| f93100b29177 | tag | gcn | gcn+gate drop | 2 | 4 |
| bf0f9f99be85 | tag | appnp | appnp drop | 8 | 4 |
| ff67c9a053c2 | tag | gcnii | gcnii drop | 8 | 4 |
| 634ab685ce2f | tag | gcn | gcn drop | 2 | 4 |
| 735d76a7db1b | tag | gcnii | gcnii halo | 8 | 4 |
| 84d7ec136170 | tag | gcn | gcn halo | 2 | 4 |
