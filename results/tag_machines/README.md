# tag_machines

Sweep `configs/tag_machines.toml`: 180 runs expected, 60 completed, 0 failed, 120 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: c4bcf353559642c3745a092f3bb9ccd325887982

## test (accuracy in %)

**community** -- test

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| appnp drop | 85.03 ± 3.15 (n=3) | 84.88 ± 2.01 (n=3) | 85.10 ± 3.12 (n=3) | 85.16 ± 4.19 (n=3) |
| appnp+gate drop | 86.33 ± 4.50 (n=3) | 86.26 ± 4.10 (n=3) | 85.86 ± 4.78 (n=3) | 85.98 ± 4.52 (n=3) |
| gcn drop | 81.78 (n=1) | 81.98 (n=1) | 82.08 (n=1) | 82.18 (n=1) |
| gcn halo | 81.02 (n=1) | 80.82 (n=1) | 80.97 (n=1) | 80.89 (n=1) |
| gcn+gate drop | 87.07 (n=1) | 86.65 (n=1) | 86.65 (n=1) | 86.62 (n=1) |
| gcnii drop | 81.93 (n=1) | 82.15 (n=1) | 82.08 (n=1) | 82.50 (n=1) |
| gcnii halo | 83.23 ± 4.85 (n=3) | 82.71 ± 3.57 (n=3) | 83.08 ± 5.84 (n=3) | 83.12 ± 3.18 (n=3) |
| gcnii+gate drop | 84.60 (n=1) | 84.87 (n=1) | 85.22 (n=1) | 84.92 (n=1) |
| nhdp-published drop | 76.44 (n=1) | 76.69 (n=1) | 77.16 (n=1) | 77.71 (n=1) |

## systems.bytes_per_step_sent_per_rank (KiB that a rank sends per training step: the gradient all-reduce (ring estimate) plus, for the halo arms, the halo exchange)

**community** -- systems.bytes_per_step_sent_per_rank

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| appnp drop | 127.79 ± 0.00 (n=3) | 191.68 ± 0.00 (n=3) | 223.63 ± 0.00 (n=3) | 237.32 ± 0.00 (n=3) |
| appnp+gate drop | 127.79 ± 0.00 (n=3) | 191.68 ± 0.00 (n=3) | 223.63 ± 0.00 (n=3) | 237.32 ± 0.00 (n=3) |
| gcn drop | 127.79 (n=1) | 191.68 (n=1) | 223.63 (n=1) | 237.32 (n=1) |
| gcn halo | 1413.29 (n=1) | 1260.56 (n=1) | 880.88 (n=1) | 645.25 (n=1) |
| gcn+gate drop | 127.79 (n=1) | 191.68 (n=1) | 223.63 (n=1) | 237.32 (n=1) |
| gcnii drop | 255.79 (n=1) | 383.68 (n=1) | 447.63 (n=1) | 475.04 (n=1) |
| gcnii halo | 9231.54 ± 76.42 (n=3) | 7815.35 ± 243.93 (n=3) | 5034.96 ± 116.66 (n=3) | 3325.45 ± 69.49 (n=3) |
| gcnii+gate drop | 383.79 (n=1) | 575.68 (n=1) | 671.63 (n=1) | 712.75 (n=1) |
| nhdp-published drop | 228.79 (n=1) | 343.18 (n=1) | 400.38 (n=1) | 424.89 (n=1) |

## systems.rho (share of the edges that the partition cuts)

**community** -- systems.rho

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| appnp drop | 0.06 ± 0.00 (n=3) | 0.08 ± 0.00 (n=3) | 0.10 ± 0.00 (n=3) | 0.10 ± 0.00 (n=3) |
| appnp+gate drop | 0.06 ± 0.00 (n=3) | 0.08 ± 0.00 (n=3) | 0.10 ± 0.00 (n=3) | 0.10 ± 0.00 (n=3) |
| gcn drop | 0.06 (n=1) | 0.08 (n=1) | 0.10 (n=1) | 0.10 (n=1) |
| gcn halo | 0.06 (n=1) | 0.08 (n=1) | 0.10 (n=1) | 0.10 (n=1) |
| gcn+gate drop | 0.06 (n=1) | 0.08 (n=1) | 0.10 (n=1) | 0.10 (n=1) |
| gcnii drop | 0.06 (n=1) | 0.08 (n=1) | 0.10 (n=1) | 0.10 (n=1) |
| gcnii halo | 0.06 ± 0.00 (n=3) | 0.08 ± 0.00 (n=3) | 0.10 ± 0.00 (n=3) | 0.10 ± 0.00 (n=3) |
| gcnii+gate drop | 0.06 (n=1) | 0.08 (n=1) | 0.10 (n=1) | 0.10 (n=1) |
| nhdp-published drop | 0.06 (n=1) | 0.08 (n=1) | 0.09 (n=1) | 0.10 (n=1) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 8442356eb52e | tag | nhdp | nhdp-published drop | 2 | 0 |
| 10609d04182d | tag | appnp | appnp+gate drop | 8 | 0 |
| 530d6ff48543 | tag | gcnii | gcnii+gate drop | 16 | 0 |
| 6fe919d92ed3 | tag | gcn | gcn+gate drop | 2 | 0 |
| 96ee80c07e8c | tag | gcnii | gcnii halo | 8 | 0 |
| 4ca1544375d1 | tag | gcn | gcn halo | 2 | 0 |
| 532ceb53054e | tag | nhdp | nhdp-published drop | 2 | 1 |
| 3ca0f2812b11 | tag | gcnii | gcnii+gate drop | 16 | 1 |
| a397d607475d | tag | gcn | gcn+gate drop | 2 | 1 |
| 30f10a487942 | tag | gcnii | gcnii drop | 8 | 1 |
| 12d8a126cac1 | tag | gcn | gcn drop | 2 | 1 |
| d80ba0458ae3 | tag | gcnii | gcnii halo | 8 | 1 |
| 5254f9dd66b4 | tag | gcn | gcn halo | 2 | 1 |
| 46b7b38e3b9c | tag | nhdp | nhdp-published drop | 2 | 2 |
| 50dd1400a3ee | tag | appnp | appnp drop | 8 | 2 |
| 65d49beca04f | tag | gcnii | gcnii drop | 8 | 2 |
| 63f987b5aaf8 | tag | gcn | gcn drop | 2 | 2 |
| 3fa3a50adac4 | tag | gcn | gcn halo | 2 | 2 |
| 5521ba5b8006 | tag | nhdp | nhdp-published drop | 2 | 3 |
| 730e5fa3cfca | tag | gcnii | gcnii+gate drop | 16 | 3 |
| cbf716af5e02 | tag | gcn | gcn+gate drop | 2 | 3 |
| 7f5671d12f6b | tag | appnp | appnp drop | 8 | 3 |
| 6cb837f5efdd | tag | gcnii | gcnii drop | 8 | 3 |
| 0b5e7c027ba5 | tag | gcn | gcn drop | 2 | 3 |
| ffd737f7c8c1 | tag | appnp | appnp+gate drop | 8 | 4 |
| 6a6ae253568f | tag | gcnii | gcnii+gate drop | 16 | 4 |
| 729b612ff701 | tag | gcn | gcn+gate drop | 2 | 4 |
| 076b506e8388 | tag | gcnii | gcnii drop | 8 | 4 |
| d8d06f83eb06 | tag | gcn | gcn drop | 2 | 4 |
| e029c764a0e4 | tag | gcn | gcn halo | 2 | 4 |
| 83be98f4430a | tag | nhdp | nhdp-published drop | 2 | 0 |
| b9e1b2c4a45f | tag | appnp | appnp+gate drop | 8 | 0 |
| bcd717fc75a3 | tag | gcnii | gcnii+gate drop | 16 | 0 |
| 08dc64e1ad3c | tag | gcn | gcn+gate drop | 2 | 0 |
| 6d59c28a74a0 | tag | gcnii | gcnii halo | 8 | 0 |
| 014c5f61cbfa | tag | gcn | gcn halo | 2 | 0 |
| d1c79bcc3128 | tag | nhdp | nhdp-published drop | 2 | 1 |
| f192dc98f4a3 | tag | gcnii | gcnii+gate drop | 16 | 1 |
| 1582b89caa9f | tag | gcn | gcn+gate drop | 2 | 1 |
| 08eaedc28957 | tag | gcnii | gcnii drop | 8 | 1 |
| 4d995e9f32cc | tag | gcn | gcn drop | 2 | 1 |
| 3c03dfaf00a0 | tag | gcnii | gcnii halo | 8 | 1 |
| 6c00f1bb433f | tag | gcn | gcn halo | 2 | 1 |
| ec229a1b93da | tag | nhdp | nhdp-published drop | 2 | 2 |
| a908b5821276 | tag | appnp | appnp drop | 8 | 2 |
| 27ee7e0bdd44 | tag | gcnii | gcnii drop | 8 | 2 |
| dfc35cd8aa49 | tag | gcn | gcn drop | 2 | 2 |
| 8f334b572505 | tag | gcn | gcn halo | 2 | 2 |
| 166befa6b4d6 | tag | nhdp | nhdp-published drop | 2 | 3 |
| c39192a51b15 | tag | gcnii | gcnii+gate drop | 16 | 3 |
| cb8ebbd45ca2 | tag | gcn | gcn+gate drop | 2 | 3 |
| 385f3ed38669 | tag | appnp | appnp drop | 8 | 3 |
| 16e4c1527f05 | tag | gcnii | gcnii drop | 8 | 3 |
| 9ffa760e34e1 | tag | gcn | gcn drop | 2 | 3 |
| d393b30431b4 | tag | appnp | appnp+gate drop | 8 | 4 |
| 1ad6039268eb | tag | gcnii | gcnii+gate drop | 16 | 4 |
| 4fc1d297da9f | tag | gcn | gcn+gate drop | 2 | 4 |
| d48e662c1e0c | tag | gcnii | gcnii drop | 8 | 4 |
| 2e1e1ff3fe99 | tag | gcn | gcn drop | 2 | 4 |
| 584355f7728c | tag | gcn | gcn halo | 2 | 4 |
| f89a4cdff8e9 | tag | nhdp | nhdp-published drop | 2 | 0 |
| 768335eb88d5 | tag | appnp | appnp+gate drop | 8 | 0 |
| 4e0dd96fd458 | tag | gcnii | gcnii+gate drop | 16 | 0 |
| 7488940ff9de | tag | gcn | gcn+gate drop | 2 | 0 |
| 871d0b20fef3 | tag | gcnii | gcnii halo | 8 | 0 |
| a46d609b9802 | tag | gcn | gcn halo | 2 | 0 |
| 9be28be24213 | tag | nhdp | nhdp-published drop | 2 | 1 |
| cfe4ca27fcff | tag | gcnii | gcnii+gate drop | 16 | 1 |
| 84bf97044515 | tag | gcn | gcn+gate drop | 2 | 1 |
| 54e535bfeb4e | tag | gcnii | gcnii drop | 8 | 1 |
| 43e18259d31a | tag | gcn | gcn drop | 2 | 1 |
| 2533b0f0b380 | tag | gcnii | gcnii halo | 8 | 1 |
| cf796d645ca2 | tag | gcn | gcn halo | 2 | 1 |
| fb7672caed2c | tag | nhdp | nhdp-published drop | 2 | 2 |
| 951c0294b0c0 | tag | appnp | appnp drop | 8 | 2 |
| 9afad788827e | tag | gcnii | gcnii drop | 8 | 2 |
| 431c1e0c0501 | tag | gcn | gcn drop | 2 | 2 |
| 1c2931dd4298 | tag | gcn | gcn halo | 2 | 2 |
| 34230df97845 | tag | nhdp | nhdp-published drop | 2 | 3 |
| e7c830b74db0 | tag | gcnii | gcnii+gate drop | 16 | 3 |
| 33b594b7c800 | tag | gcn | gcn+gate drop | 2 | 3 |
| 17405ebbdc9b | tag | appnp | appnp drop | 8 | 3 |
| 5c29518cd5e3 | tag | gcnii | gcnii drop | 8 | 3 |
| 45a8fc97aa66 | tag | gcn | gcn drop | 2 | 3 |
| 8592445bd904 | tag | appnp | appnp+gate drop | 8 | 4 |
| 01dc8e79185b | tag | gcnii | gcnii+gate drop | 16 | 4 |
| b0df0cb6f835 | tag | gcn | gcn+gate drop | 2 | 4 |
| 2b06f03e523a | tag | gcnii | gcnii drop | 8 | 4 |
| e31ca5b010fc | tag | gcn | gcn drop | 2 | 4 |
| a90226f27362 | tag | gcn | gcn halo | 2 | 4 |
| 935a5e784e00 | tag | nhdp | nhdp-published drop | 2 | 0 |
| 1a5efdf27e6f | tag | appnp | appnp+gate drop | 8 | 0 |
| 4a11a2b404f7 | tag | gcnii | gcnii+gate drop | 16 | 0 |
| 6cd0a3dfcabd | tag | gcn | gcn+gate drop | 2 | 0 |
| feb6fcfbeda0 | tag | gcnii | gcnii halo | 8 | 0 |
| 7bd62263f31f | tag | gcn | gcn halo | 2 | 0 |
| 4ff64f086012 | tag | nhdp | nhdp-published drop | 2 | 1 |
| 1b803a93ee24 | tag | gcnii | gcnii+gate drop | 16 | 1 |
| 4138c3776ce5 | tag | gcn | gcn+gate drop | 2 | 1 |
| 0c42a9172382 | tag | gcnii | gcnii drop | 8 | 1 |
| 32e59df375e6 | tag | gcn | gcn drop | 2 | 1 |
| cf4f600f5a49 | tag | gcnii | gcnii halo | 8 | 1 |
| 2939b89cdf12 | tag | gcn | gcn halo | 2 | 1 |
| 1ad7b9c511da | tag | nhdp | nhdp-published drop | 2 | 2 |
| c7f7705e6886 | tag | appnp | appnp drop | 8 | 2 |
| 9a257a0a7b57 | tag | gcnii | gcnii drop | 8 | 2 |
| 7d6a271d3813 | tag | gcn | gcn drop | 2 | 2 |
| 42073c5eebc2 | tag | gcn | gcn halo | 2 | 2 |
| 7387a2334f9b | tag | nhdp | nhdp-published drop | 2 | 3 |
| d68daa14994d | tag | gcnii | gcnii+gate drop | 16 | 3 |
| b4f85b31279a | tag | gcn | gcn+gate drop | 2 | 3 |
| db501f6ab301 | tag | appnp | appnp drop | 8 | 3 |
| 4fd16085ff20 | tag | gcnii | gcnii drop | 8 | 3 |
| cb3dc71a1fd1 | tag | gcn | gcn drop | 2 | 3 |
| bee781768e8e | tag | appnp | appnp+gate drop | 8 | 4 |
| cd60dfb2f785 | tag | gcnii | gcnii+gate drop | 16 | 4 |
| f93100b29177 | tag | gcn | gcn+gate drop | 2 | 4 |
| ff67c9a053c2 | tag | gcnii | gcnii drop | 8 | 4 |
| 634ab685ce2f | tag | gcn | gcn drop | 2 | 4 |
| 84d7ec136170 | tag | gcn | gcn halo | 2 | 4 |
