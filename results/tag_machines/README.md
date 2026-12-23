# tag_machines

Sweep `configs/tag_machines.toml`: 180 runs expected, 84 completed, 0 failed, 96 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: c4bcf353559642c3745a092f3bb9ccd325887982

## test (accuracy in %)

**community** -- test

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| appnp drop | 85.59 ± 2.43 (n=4) | 85.32 ± 1.75 (n=4) | 85.43 ± 1.94 (n=4) | 85.61 ± 2.62 (n=4) |
| appnp+gate drop | 86.63 ± 2.54 (n=4) | 86.55 ± 2.33 (n=4) | 86.35 ± 2.95 (n=4) | 86.33 ± 2.62 (n=4) |
| gcn drop | 82.94 ± 14.69 (n=2) | 83.11 ± 14.37 (n=2) | 83.21 ± 14.38 (n=2) | 83.27 ± 13.90 (n=2) |
| gcn halo | 81.02 (n=1) | 80.82 (n=1) | 80.97 (n=1) | 80.89 (n=1) |
| gcn+gate drop | 85.71 ± 17.27 (n=2) | 85.10 ± 19.65 (n=2) | 85.28 ± 17.42 (n=2) | 85.11 ± 19.17 (n=2) |
| gcnii drop | 81.93 (n=1) | 82.15 (n=1) | 82.08 (n=1) | 82.50 (n=1) |
| gcnii halo | 83.15 ± 2.55 (n=4) | 82.37 ± 2.16 (n=4) | 82.58 ± 3.43 (n=4) | 83.05 ± 1.68 (n=4) |
| gcnii+gate drop | 84.60 (n=1) | 84.87 (n=1) | 85.22 (n=1) | 84.92 (n=1) |
| nhdp-published drop | 76.08 ± 4.61 (n=2) | 76.05 ± 8.10 (n=2) | 76.15 ± 12.87 (n=2) | 76.45 ± 16.05 (n=2) |

## systems.bytes_per_step_sent_per_rank (KiB that a rank sends per training step: the gradient all-reduce (ring estimate) plus, for the halo arms, the halo exchange)

**community** -- systems.bytes_per_step_sent_per_rank

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| appnp drop | 127.79 ± 0.00 (n=4) | 191.68 ± 0.00 (n=4) | 223.63 ± 0.00 (n=4) | 237.32 ± 0.00 (n=4) |
| appnp+gate drop | 127.79 ± 0.00 (n=4) | 191.68 ± 0.00 (n=4) | 223.63 ± 0.00 (n=4) | 237.32 ± 0.00 (n=4) |
| gcn drop | 127.79 ± 0.00 (n=2) | 191.68 ± 0.00 (n=2) | 223.63 ± 0.00 (n=2) | 237.32 ± 0.00 (n=2) |
| gcn halo | 1413.29 (n=1) | 1260.56 (n=1) | 880.88 (n=1) | 645.25 (n=1) |
| gcn+gate drop | 127.79 ± 0.00 (n=2) | 191.68 ± 0.00 (n=2) | 223.63 ± 0.00 (n=2) | 237.32 ± 0.00 (n=2) |
| gcnii drop | 255.79 (n=1) | 383.68 (n=1) | 447.63 (n=1) | 475.04 (n=1) |
| gcnii halo | 9268.73 ± 124.91 (n=4) | 7842.84 ± 154.69 (n=4) | 5052.54 ± 82.77 (n=4) | 3333.35 ± 44.18 (n=4) |
| gcnii+gate drop | 383.79 (n=1) | 575.68 (n=1) | 671.63 (n=1) | 712.75 (n=1) |
| nhdp-published drop | 228.79 ± 0.00 (n=2) | 343.18 ± 0.00 (n=2) | 400.38 ± 0.00 (n=2) | 424.89 ± 0.00 (n=2) |

## systems.rho (share of the edges that the partition cuts)

**community** -- systems.rho

| tag | 2 | 4 | 8 | 14 |
|---|---|---|---|---|
| appnp drop | 0.06 ± 0.00 (n=4) | 0.08 ± 0.00 (n=4) | 0.10 ± 0.00 (n=4) | 0.10 ± 0.00 (n=4) |
| appnp+gate drop | 0.06 ± 0.00 (n=4) | 0.08 ± 0.00 (n=4) | 0.10 ± 0.00 (n=4) | 0.10 ± 0.00 (n=4) |
| gcn drop | 0.06 ± 0.01 (n=2) | 0.08 ± 0.01 (n=2) | 0.10 ± 0.01 (n=2) | 0.10 ± 0.01 (n=2) |
| gcn halo | 0.06 (n=1) | 0.08 (n=1) | 0.10 (n=1) | 0.10 (n=1) |
| gcn+gate drop | 0.06 ± 0.01 (n=2) | 0.08 ± 0.00 (n=2) | 0.10 ± 0.01 (n=2) | 0.10 ± 0.01 (n=2) |
| gcnii drop | 0.06 (n=1) | 0.08 (n=1) | 0.10 (n=1) | 0.10 (n=1) |
| gcnii halo | 0.06 ± 0.00 (n=4) | 0.08 ± 0.00 (n=4) | 0.10 ± 0.00 (n=4) | 0.10 ± 0.00 (n=4) |
| gcnii+gate drop | 0.06 (n=1) | 0.08 (n=1) | 0.10 (n=1) | 0.10 (n=1) |
| nhdp-published drop | 0.06 ± 0.00 (n=2) | 0.08 ± 0.01 (n=2) | 0.10 ± 0.01 (n=2) | 0.10 ± 0.01 (n=2) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 8442356eb52e | tag | nhdp | nhdp-published drop | 2 | 0 |
| 10609d04182d | tag | appnp | appnp+gate drop | 8 | 0 |
| 530d6ff48543 | tag | gcnii | gcnii+gate drop | 16 | 0 |
| 6fe919d92ed3 | tag | gcn | gcn+gate drop | 2 | 0 |
| 4ca1544375d1 | tag | gcn | gcn halo | 2 | 0 |
| 532ceb53054e | tag | nhdp | nhdp-published drop | 2 | 1 |
| 3ca0f2812b11 | tag | gcnii | gcnii+gate drop | 16 | 1 |
| 30f10a487942 | tag | gcnii | gcnii drop | 8 | 1 |
| 12d8a126cac1 | tag | gcn | gcn drop | 2 | 1 |
| d80ba0458ae3 | tag | gcnii | gcnii halo | 8 | 1 |
| 5254f9dd66b4 | tag | gcn | gcn halo | 2 | 1 |
| 46b7b38e3b9c | tag | nhdp | nhdp-published drop | 2 | 2 |
| 65d49beca04f | tag | gcnii | gcnii drop | 8 | 2 |
| 63f987b5aaf8 | tag | gcn | gcn drop | 2 | 2 |
| 3fa3a50adac4 | tag | gcn | gcn halo | 2 | 2 |
| 730e5fa3cfca | tag | gcnii | gcnii+gate drop | 16 | 3 |
| cbf716af5e02 | tag | gcn | gcn+gate drop | 2 | 3 |
| 7f5671d12f6b | tag | appnp | appnp drop | 8 | 3 |
| 6cb837f5efdd | tag | gcnii | gcnii drop | 8 | 3 |
| 0b5e7c027ba5 | tag | gcn | gcn drop | 2 | 3 |
| 6a6ae253568f | tag | gcnii | gcnii+gate drop | 16 | 4 |
| 729b612ff701 | tag | gcn | gcn+gate drop | 2 | 4 |
| 076b506e8388 | tag | gcnii | gcnii drop | 8 | 4 |
| e029c764a0e4 | tag | gcn | gcn halo | 2 | 4 |
| 83be98f4430a | tag | nhdp | nhdp-published drop | 2 | 0 |
| b9e1b2c4a45f | tag | appnp | appnp+gate drop | 8 | 0 |
| bcd717fc75a3 | tag | gcnii | gcnii+gate drop | 16 | 0 |
| 08dc64e1ad3c | tag | gcn | gcn+gate drop | 2 | 0 |
| 014c5f61cbfa | tag | gcn | gcn halo | 2 | 0 |
| d1c79bcc3128 | tag | nhdp | nhdp-published drop | 2 | 1 |
| f192dc98f4a3 | tag | gcnii | gcnii+gate drop | 16 | 1 |
| 08eaedc28957 | tag | gcnii | gcnii drop | 8 | 1 |
| 4d995e9f32cc | tag | gcn | gcn drop | 2 | 1 |
| 3c03dfaf00a0 | tag | gcnii | gcnii halo | 8 | 1 |
| 6c00f1bb433f | tag | gcn | gcn halo | 2 | 1 |
| ec229a1b93da | tag | nhdp | nhdp-published drop | 2 | 2 |
| 27ee7e0bdd44 | tag | gcnii | gcnii drop | 8 | 2 |
| dfc35cd8aa49 | tag | gcn | gcn drop | 2 | 2 |
| 8f334b572505 | tag | gcn | gcn halo | 2 | 2 |
| c39192a51b15 | tag | gcnii | gcnii+gate drop | 16 | 3 |
| cb8ebbd45ca2 | tag | gcn | gcn+gate drop | 2 | 3 |
| 385f3ed38669 | tag | appnp | appnp drop | 8 | 3 |
| 16e4c1527f05 | tag | gcnii | gcnii drop | 8 | 3 |
| 9ffa760e34e1 | tag | gcn | gcn drop | 2 | 3 |
| 1ad6039268eb | tag | gcnii | gcnii+gate drop | 16 | 4 |
| 4fc1d297da9f | tag | gcn | gcn+gate drop | 2 | 4 |
| d48e662c1e0c | tag | gcnii | gcnii drop | 8 | 4 |
| 584355f7728c | tag | gcn | gcn halo | 2 | 4 |
| f89a4cdff8e9 | tag | nhdp | nhdp-published drop | 2 | 0 |
| 768335eb88d5 | tag | appnp | appnp+gate drop | 8 | 0 |
| 4e0dd96fd458 | tag | gcnii | gcnii+gate drop | 16 | 0 |
| 7488940ff9de | tag | gcn | gcn+gate drop | 2 | 0 |
| a46d609b9802 | tag | gcn | gcn halo | 2 | 0 |
| 9be28be24213 | tag | nhdp | nhdp-published drop | 2 | 1 |
| cfe4ca27fcff | tag | gcnii | gcnii+gate drop | 16 | 1 |
| 54e535bfeb4e | tag | gcnii | gcnii drop | 8 | 1 |
| 43e18259d31a | tag | gcn | gcn drop | 2 | 1 |
| 2533b0f0b380 | tag | gcnii | gcnii halo | 8 | 1 |
| cf796d645ca2 | tag | gcn | gcn halo | 2 | 1 |
| fb7672caed2c | tag | nhdp | nhdp-published drop | 2 | 2 |
| 9afad788827e | tag | gcnii | gcnii drop | 8 | 2 |
| 431c1e0c0501 | tag | gcn | gcn drop | 2 | 2 |
| 1c2931dd4298 | tag | gcn | gcn halo | 2 | 2 |
| e7c830b74db0 | tag | gcnii | gcnii+gate drop | 16 | 3 |
| 33b594b7c800 | tag | gcn | gcn+gate drop | 2 | 3 |
| 17405ebbdc9b | tag | appnp | appnp drop | 8 | 3 |
| 5c29518cd5e3 | tag | gcnii | gcnii drop | 8 | 3 |
| 45a8fc97aa66 | tag | gcn | gcn drop | 2 | 3 |
| 01dc8e79185b | tag | gcnii | gcnii+gate drop | 16 | 4 |
| b0df0cb6f835 | tag | gcn | gcn+gate drop | 2 | 4 |
| 2b06f03e523a | tag | gcnii | gcnii drop | 8 | 4 |
| a90226f27362 | tag | gcn | gcn halo | 2 | 4 |
| 935a5e784e00 | tag | nhdp | nhdp-published drop | 2 | 0 |
| 1a5efdf27e6f | tag | appnp | appnp+gate drop | 8 | 0 |
| 4a11a2b404f7 | tag | gcnii | gcnii+gate drop | 16 | 0 |
| 6cd0a3dfcabd | tag | gcn | gcn+gate drop | 2 | 0 |
| 7bd62263f31f | tag | gcn | gcn halo | 2 | 0 |
| 4ff64f086012 | tag | nhdp | nhdp-published drop | 2 | 1 |
| 1b803a93ee24 | tag | gcnii | gcnii+gate drop | 16 | 1 |
| 0c42a9172382 | tag | gcnii | gcnii drop | 8 | 1 |
| 32e59df375e6 | tag | gcn | gcn drop | 2 | 1 |
| cf4f600f5a49 | tag | gcnii | gcnii halo | 8 | 1 |
| 2939b89cdf12 | tag | gcn | gcn halo | 2 | 1 |
| 1ad7b9c511da | tag | nhdp | nhdp-published drop | 2 | 2 |
| 9a257a0a7b57 | tag | gcnii | gcnii drop | 8 | 2 |
| 7d6a271d3813 | tag | gcn | gcn drop | 2 | 2 |
| 42073c5eebc2 | tag | gcn | gcn halo | 2 | 2 |
| d68daa14994d | tag | gcnii | gcnii+gate drop | 16 | 3 |
| b4f85b31279a | tag | gcn | gcn+gate drop | 2 | 3 |
| db501f6ab301 | tag | appnp | appnp drop | 8 | 3 |
| 4fd16085ff20 | tag | gcnii | gcnii drop | 8 | 3 |
| cb3dc71a1fd1 | tag | gcn | gcn drop | 2 | 3 |
| cd60dfb2f785 | tag | gcnii | gcnii+gate drop | 16 | 4 |
| f93100b29177 | tag | gcn | gcn+gate drop | 2 | 4 |
| ff67c9a053c2 | tag | gcnii | gcnii drop | 8 | 4 |
| 84d7ec136170 | tag | gcn | gcn halo | 2 | 4 |
