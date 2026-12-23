# tag_labels

Sweep `configs/tag_labels.toml`: 640 runs expected, 352 completed, 0 failed, 288 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 68acb45d589a218180030d51492e29e40e43f8c8

## test (accuracy in %)

**test**

| tag | 1 | 5 | 100 | 500 |
|---|---|---|---|---|
| appnp | 43.25 ± 5.24 (n=6) | 75.93 ± 3.87 (n=6) | 87.97 ± 1.46 (n=6) | 88.95 ± 1.47 (n=6) |
| appnp+cosine | 43.51 ± 3.13 (n=6) | 76.75 ± 2.60 (n=6) | 87.10 ± 1.04 (n=6) | 87.79 ± 1.13 (n=6) |
| appnp+gate | 48.61 ± 10.12 (n=6) | 79.75 ± 2.18 (n=6) | 87.35 ± 1.14 (n=6) | 87.81 ± 1.15 (n=6) |
| gat | 32.25 ± 7.70 (n=6) | 71.15 ± 4.89 (n=6) | 82.43 ± 1.62 (n=6) | 82.71 ± 1.79 (n=6) |
| gcn | 36.97 ± 4.77 (n=8) | 73.60 ± 3.43 (n=8) | 83.57 ± 1.43 (n=8) | 83.96 ± 1.36 (n=8) |
| gcn+cosine | 37.84 ± 2.71 (n=8) | 73.51 ± 3.16 (n=8) | 86.69 ± 1.32 (n=8) | 87.47 ± 1.28 (n=8) |
| gcn+gate | 40.13 ± 4.36 (n=8) | 74.34 ± 0.92 (n=8) | 86.80 ± 1.09 (n=8) | 87.41 ± 0.99 (n=8) |
| nhdp | 24.20 ± 2.90 (n=8) | 65.68 ± 5.07 (n=8) | 85.39 ± 1.37 (n=8) | 87.94 ± 1.32 (n=8) |
| nhdp-published | 36.62 ± 5.85 (n=8) | 65.59 ± 2.05 (n=8) | 82.04 ± 1.06 (n=8) | 85.09 ± 0.93 (n=8) |
| sgc | 30.66 ± 3.96 (n=8) | 61.72 ± 3.66 (n=8) | 81.63 ± 1.75 (n=8) | 82.84 ± 1.83 (n=8) |
| sgc+cosine | 32.87 ± 4.36 (n=8) | 66.77 ± 4.07 (n=8) | 83.46 ± 1.30 (n=8) | 84.55 ± 1.45 (n=8) |
| sgc+gate | 34.55 ± 5.37 (n=8) | 70.32 ± 3.60 (n=8) | 84.37 ± 1.45 (n=8) | 85.23 ± 1.47 (n=8) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| 9ff6d80b6303 | tag | gcnii | gcnii+gate | 16 | 0 |
| 7609e365c733 | tag | gcnii | gcnii+cosine | 16 | 0 |
| 56b0b1e8ab5d | tag | sgc | sgc+cosine | 4 | 0 |
| 0b589efa2768 | tag | gcnii | gcnii | 8 | 0 |
| ad363baaf822 | tag | gat | gat | 2 | 0 |
| bb514c5cef8a | tag | mlp | mlp | 2 | 0 |
| 78fed85368c9 | tag | nhdp | nhdp | 2 | 1 |
| 1d9d4534675b | tag | appnp | appnp+gate | 8 | 1 |
| 344590f90ea7 | tag | gcnii | gcnii+gate | 16 | 1 |
| 966867d4462d | tag | gcnii | gcnii+cosine | 16 | 1 |
| efc9e796cfd3 | tag | gcnii | gcnii | 8 | 1 |
| 07fa1614c344 | tag | sgc | sgc | 2 | 1 |
| 997b4abfdea5 | tag | mlp | mlp | 2 | 1 |
| e3f91fb148de | tag | appnp | appnp+gate | 8 | 2 |
| 32bbe2fdf8f6 | tag | gcnii | gcnii+gate | 16 | 2 |
| 09d4cb58798f | tag | gcn | gcn+gate | 2 | 2 |
| 331bae1932a9 | tag | appnp | appnp+cosine | 8 | 2 |
| 94010e8966d0 | tag | gcnii | gcnii+cosine | 16 | 2 |
| 4ef4bf539b50 | tag | gcnii | gcnii | 8 | 2 |
| a2d5f4e5ce1d | tag | mlp | mlp | 2 | 2 |
| 20c6304c4c5f | tag | nhdp | nhdp-published | 2 | 3 |
| 005c5afb9cc8 | tag | gcnii | gcnii+gate | 16 | 3 |
| 86fe21c78f07 | tag | appnp | appnp+cosine | 8 | 3 |
| 1eb0c5fe39b1 | tag | gcnii | gcnii+cosine | 16 | 3 |
| c7b45a19d436 | tag | gcn | gcn+cosine | 2 | 3 |
| 176ff1970bca | tag | appnp | appnp | 8 | 3 |
| df8cdebc21dd | tag | gcnii | gcnii | 8 | 3 |
| 4cd41f2990f6 | tag | mlp | mlp | 2 | 3 |
| 117a9a92aabd | tag | gcnii | gcnii+gate | 16 | 4 |
| 4779081dcab4 | tag | sgc | sgc+gate | 4 | 4 |
| ffa7ad267703 | tag | gcnii | gcnii+cosine | 16 | 4 |
| cec07bf71537 | tag | appnp | appnp | 8 | 4 |
| c79ea97d151f | tag | gcnii | gcnii | 8 | 4 |
| ac6c7b748272 | tag | gcn | gcn | 2 | 4 |
| 833a4638b3c1 | tag | gat | gat | 2 | 4 |
| 85025fa46480 | tag | mlp | mlp | 2 | 4 |
| 08e9460125a7 | tag | gcnii | gcnii+gate | 16 | 5 |
| 0953128fd9ee | tag | gcnii | gcnii+cosine | 16 | 5 |
| 4537f84d35cb | tag | sgc | sgc+cosine | 4 | 5 |
| 99c882586c54 | tag | gcnii | gcnii | 8 | 5 |
| cf3454090389 | tag | gat | gat | 2 | 5 |
| 80bbd79a4c19 | tag | mlp | mlp | 2 | 5 |
| ed17f19c6e99 | tag | nhdp | nhdp | 2 | 6 |
| b8f4fddaf767 | tag | appnp | appnp+gate | 8 | 6 |
| af6372f3b0f9 | tag | gcnii | gcnii+gate | 16 | 6 |
| 8eb9e00b76bc | tag | gcnii | gcnii+cosine | 16 | 6 |
| d096b7c7a33a | tag | gcnii | gcnii | 8 | 6 |
| 2a8b3bfc5604 | tag | sgc | sgc | 2 | 6 |
| 770be1242270 | tag | mlp | mlp | 2 | 6 |
| 855121959d22 | tag | appnp | appnp+gate | 8 | 7 |
| cfc71b760381 | tag | gcnii | gcnii+gate | 16 | 7 |
| 4fc4d5f4bb48 | tag | gcn | gcn+gate | 2 | 7 |
| 3c4ca36086d9 | tag | appnp | appnp+cosine | 8 | 7 |
| dea987fdb86b | tag | gcnii | gcnii+cosine | 16 | 7 |
| 47c553374f24 | tag | gcnii | gcnii | 8 | 7 |
| cc033e3e8af2 | tag | mlp | mlp | 2 | 7 |
| aa17e318393d | tag | nhdp | nhdp-published | 2 | 8 |
| 3573c0a731e9 | tag | gcnii | gcnii+gate | 16 | 8 |
| c58109de4327 | tag | appnp | appnp+cosine | 8 | 8 |
| 2c2fbfe235af | tag | gcnii | gcnii+cosine | 16 | 8 |
| 68e40daad8e9 | tag | gcn | gcn+cosine | 2 | 8 |
| d02dc15769ac | tag | appnp | appnp | 8 | 8 |
| 91f93c4a7498 | tag | gcnii | gcnii | 8 | 8 |
| 9622b2ab9f05 | tag | mlp | mlp | 2 | 8 |
| 444657956706 | tag | gcnii | gcnii+gate | 16 | 9 |
| dae13b8ff17f | tag | sgc | sgc+gate | 4 | 9 |
| 34fa4acad37f | tag | gcnii | gcnii+cosine | 16 | 9 |
| a2fda90ef982 | tag | appnp | appnp | 8 | 9 |
| c8c4aa343a10 | tag | gcnii | gcnii | 8 | 9 |
| deb9423afc93 | tag | gcn | gcn | 2 | 9 |
| 0965943cd52a | tag | gat | gat | 2 | 9 |
| de03e9887acb | tag | mlp | mlp | 2 | 9 |
| c4e6c864fc01 | tag | gcnii | gcnii+gate | 16 | 0 |
| 687e56ecffb6 | tag | gcnii | gcnii+cosine | 16 | 0 |
| 26f3763e5f24 | tag | sgc | sgc+cosine | 4 | 0 |
| af4c4c79d0b4 | tag | gcnii | gcnii | 8 | 0 |
| 10eba06fda25 | tag | gat | gat | 2 | 0 |
| 209463dd0317 | tag | mlp | mlp | 2 | 0 |
| 575a0789afaf | tag | nhdp | nhdp | 2 | 1 |
| bcf7c26533cf | tag | appnp | appnp+gate | 8 | 1 |
| 38928195b430 | tag | gcnii | gcnii+gate | 16 | 1 |
| 1e9c9127c873 | tag | gcnii | gcnii+cosine | 16 | 1 |
| df600da829a0 | tag | gcnii | gcnii | 8 | 1 |
| 94d8eabdf403 | tag | sgc | sgc | 2 | 1 |
| d1abe763bb1c | tag | mlp | mlp | 2 | 1 |
| 22a538463a0a | tag | appnp | appnp+gate | 8 | 2 |
| 4666a226cc03 | tag | gcnii | gcnii+gate | 16 | 2 |
| 51c48d631fa4 | tag | gcn | gcn+gate | 2 | 2 |
| 56637a3dc797 | tag | appnp | appnp+cosine | 8 | 2 |
| 71cdd5643101 | tag | gcnii | gcnii+cosine | 16 | 2 |
| 1b683229ed1d | tag | gcnii | gcnii | 8 | 2 |
| e7a95c6a7514 | tag | mlp | mlp | 2 | 2 |
| 2ff91c11e9f2 | tag | nhdp | nhdp-published | 2 | 3 |
| 08a8f3c67e26 | tag | gcnii | gcnii+gate | 16 | 3 |
| a64975639a7c | tag | appnp | appnp+cosine | 8 | 3 |
| a535fa81c7e3 | tag | gcnii | gcnii+cosine | 16 | 3 |
| f35b90a38449 | tag | gcn | gcn+cosine | 2 | 3 |
| 4df06c8d4332 | tag | appnp | appnp | 8 | 3 |
| d3bcd4e4a13c | tag | gcnii | gcnii | 8 | 3 |
| 37d20d4fe7de | tag | mlp | mlp | 2 | 3 |
| 51a2184d92f2 | tag | gcnii | gcnii+gate | 16 | 4 |
| e5431192b461 | tag | sgc | sgc+gate | 4 | 4 |
| 4b5ad3aad524 | tag | gcnii | gcnii+cosine | 16 | 4 |
| ebb2356a1112 | tag | appnp | appnp | 8 | 4 |
| 35a3e108f375 | tag | gcnii | gcnii | 8 | 4 |
| 226db75a5e78 | tag | gcn | gcn | 2 | 4 |
| e632cc37ebde | tag | gat | gat | 2 | 4 |
| 980b1671caae | tag | mlp | mlp | 2 | 4 |
| 88b19d47f53f | tag | gcnii | gcnii+gate | 16 | 5 |
| 2cc9492f8b80 | tag | gcnii | gcnii+cosine | 16 | 5 |
| 63acf895f7e9 | tag | sgc | sgc+cosine | 4 | 5 |
| 77d331966966 | tag | gcnii | gcnii | 8 | 5 |
| cbfaf08199af | tag | gat | gat | 2 | 5 |
| 3d4b38b35548 | tag | mlp | mlp | 2 | 5 |
| b95d02d66c50 | tag | nhdp | nhdp | 2 | 6 |
| aab0726212b5 | tag | appnp | appnp+gate | 8 | 6 |
| fe428a9414ba | tag | gcnii | gcnii+gate | 16 | 6 |
| 05e343459040 | tag | gcnii | gcnii+cosine | 16 | 6 |
| 893afdc38b11 | tag | gcnii | gcnii | 8 | 6 |
| bbce864d53a5 | tag | sgc | sgc | 2 | 6 |
| 910b51d539a7 | tag | mlp | mlp | 2 | 6 |
| 1a771af2200d | tag | appnp | appnp+gate | 8 | 7 |
| ae82c388e7e5 | tag | gcnii | gcnii+gate | 16 | 7 |
| 187b07a47882 | tag | gcn | gcn+gate | 2 | 7 |
| bbd16328cd51 | tag | appnp | appnp+cosine | 8 | 7 |
| 93755d8842be | tag | gcnii | gcnii+cosine | 16 | 7 |
| c75ea60b6ce4 | tag | gcnii | gcnii | 8 | 7 |
| 96f25827e59c | tag | mlp | mlp | 2 | 7 |
| 2b000036b4da | tag | nhdp | nhdp-published | 2 | 8 |
| 31bfdc40d5a6 | tag | gcnii | gcnii+gate | 16 | 8 |
| aeb7dfd1ae01 | tag | appnp | appnp+cosine | 8 | 8 |
| b9ddfe75e3dc | tag | gcnii | gcnii+cosine | 16 | 8 |
| c2076f1d39f7 | tag | gcn | gcn+cosine | 2 | 8 |
| bee1b04e4284 | tag | appnp | appnp | 8 | 8 |
| caee8f40b528 | tag | gcnii | gcnii | 8 | 8 |
| f1e41d5877d4 | tag | mlp | mlp | 2 | 8 |
| 7dd7a0ffc951 | tag | gcnii | gcnii+gate | 16 | 9 |
| f280b78e88fd | tag | sgc | sgc+gate | 4 | 9 |
| a6e1dae83f56 | tag | gcnii | gcnii+cosine | 16 | 9 |
| ad2e5b9f18dd | tag | appnp | appnp | 8 | 9 |
| c40298ce01d5 | tag | gcnii | gcnii | 8 | 9 |
| 71a689b6ac14 | tag | gcn | gcn | 2 | 9 |
| d7c1a3705845 | tag | gat | gat | 2 | 9 |
| e6430c98b836 | tag | mlp | mlp | 2 | 9 |
| fe68362a0932 | tag | gcnii | gcnii+gate | 16 | 0 |
| 7b763b420ee0 | tag | gcnii | gcnii+cosine | 16 | 0 |
| 200647a0f3ed | tag | sgc | sgc+cosine | 4 | 0 |
| 0f427e931107 | tag | gcnii | gcnii | 8 | 0 |
| 934e14c0e817 | tag | gat | gat | 2 | 0 |
| 5caf99f8f612 | tag | mlp | mlp | 2 | 0 |
| 1b3e46faffba | tag | nhdp | nhdp | 2 | 1 |
| c74070a05e4a | tag | appnp | appnp+gate | 8 | 1 |
| a3d02f8d09f8 | tag | gcnii | gcnii+gate | 16 | 1 |
| 6ff49041d297 | tag | gcnii | gcnii+cosine | 16 | 1 |
| f0371a239417 | tag | gcnii | gcnii | 8 | 1 |
| 4bc89f6d8381 | tag | sgc | sgc | 2 | 1 |
| 99dc705fefef | tag | mlp | mlp | 2 | 1 |
| 46a6fba64d42 | tag | appnp | appnp+gate | 8 | 2 |
| 6344c39a5bd5 | tag | gcnii | gcnii+gate | 16 | 2 |
| 7d600077c8fd | tag | gcn | gcn+gate | 2 | 2 |
| ef5f43182762 | tag | appnp | appnp+cosine | 8 | 2 |
| 3c6a397f2711 | tag | gcnii | gcnii+cosine | 16 | 2 |
| 2bfd263bb686 | tag | gcnii | gcnii | 8 | 2 |
| cdc157c4ec80 | tag | mlp | mlp | 2 | 2 |
| f3832cc97a37 | tag | nhdp | nhdp-published | 2 | 3 |
| 0b4e909a00a5 | tag | gcnii | gcnii+gate | 16 | 3 |
| c779cc087636 | tag | appnp | appnp+cosine | 8 | 3 |
| 93171441a809 | tag | gcnii | gcnii+cosine | 16 | 3 |
| e1893fc71555 | tag | gcn | gcn+cosine | 2 | 3 |
| 6494ee3b70f1 | tag | appnp | appnp | 8 | 3 |
| a5fc5e037b84 | tag | gcnii | gcnii | 8 | 3 |
| 1a50434d9b0a | tag | mlp | mlp | 2 | 3 |
| 4f902b026cb0 | tag | gcnii | gcnii+gate | 16 | 4 |
| 14809480a6ff | tag | sgc | sgc+gate | 4 | 4 |
| a8e36b886c71 | tag | gcnii | gcnii+cosine | 16 | 4 |
| 3f74f02ecb1e | tag | appnp | appnp | 8 | 4 |
| 30ed7bbdc471 | tag | gcnii | gcnii | 8 | 4 |
| 037f51de9997 | tag | gcn | gcn | 2 | 4 |
| e29cacbdba0d | tag | gat | gat | 2 | 4 |
| c0021ec0fab7 | tag | mlp | mlp | 2 | 4 |
| 852d78f72e6d | tag | gcnii | gcnii+gate | 16 | 5 |
| 4d2c4ca6bc4b | tag | gcnii | gcnii+cosine | 16 | 5 |
| b423ac3db63f | tag | sgc | sgc+cosine | 4 | 5 |
| be569061cfe7 | tag | gcnii | gcnii | 8 | 5 |
| e7bfbaafc961 | tag | gat | gat | 2 | 5 |
| 170de480a5a7 | tag | mlp | mlp | 2 | 5 |
| 677f4b46ca5e | tag | nhdp | nhdp | 2 | 6 |
| dce70bc0b6b9 | tag | appnp | appnp+gate | 8 | 6 |
| 903a4ff9b4ad | tag | gcnii | gcnii+gate | 16 | 6 |
| e84ed4cca0f4 | tag | gcnii | gcnii+cosine | 16 | 6 |
| cf05df99507d | tag | gcnii | gcnii | 8 | 6 |
| 3bdc0a473a95 | tag | sgc | sgc | 2 | 6 |
| 1abbaaf47e39 | tag | mlp | mlp | 2 | 6 |
| 1265a5df3a4f | tag | appnp | appnp+gate | 8 | 7 |
| 514d3b42277b | tag | gcnii | gcnii+gate | 16 | 7 |
| 618b20d64d6c | tag | gcn | gcn+gate | 2 | 7 |
| af9d10857b79 | tag | appnp | appnp+cosine | 8 | 7 |
| 4357bfa31b86 | tag | gcnii | gcnii+cosine | 16 | 7 |
| af6e0d5e0729 | tag | gcnii | gcnii | 8 | 7 |
| 5775d32c0737 | tag | mlp | mlp | 2 | 7 |
| 07a7ded8b4b1 | tag | nhdp | nhdp-published | 2 | 8 |
| a17e8a20ba9c | tag | gcnii | gcnii+gate | 16 | 8 |
| 771105c3b243 | tag | appnp | appnp+cosine | 8 | 8 |
| b02211a983e9 | tag | gcnii | gcnii+cosine | 16 | 8 |
| 83bb7625a8a9 | tag | gcn | gcn+cosine | 2 | 8 |
| 4c8960c70588 | tag | appnp | appnp | 8 | 8 |
| 40dfa71da12f | tag | gcnii | gcnii | 8 | 8 |
| 82cc17835aef | tag | mlp | mlp | 2 | 8 |
| 311f84123269 | tag | gcnii | gcnii+gate | 16 | 9 |
| d51a2187082e | tag | sgc | sgc+gate | 4 | 9 |
| d35d7d170e80 | tag | gcnii | gcnii+cosine | 16 | 9 |
| 9a7ce748192f | tag | appnp | appnp | 8 | 9 |
| 780a1ed21b55 | tag | gcnii | gcnii | 8 | 9 |
| b4e89797e5e5 | tag | gcn | gcn | 2 | 9 |
| 7e89b282c80f | tag | gat | gat | 2 | 9 |
| a5573f4f0d36 | tag | mlp | mlp | 2 | 9 |
| f0defd8f7bf5 | tag | gcnii | gcnii+gate | 16 | 0 |
| d6832c1111af | tag | gcnii | gcnii+cosine | 16 | 0 |
| baf5b6bdac85 | tag | sgc | sgc+cosine | 4 | 0 |
| 80ffbb1c186b | tag | gcnii | gcnii | 8 | 0 |
| 95aecd13a4ab | tag | gat | gat | 2 | 0 |
| 8841a7111586 | tag | mlp | mlp | 2 | 0 |
| 5fa262d1e873 | tag | nhdp | nhdp | 2 | 1 |
| 0145768ff7ed | tag | appnp | appnp+gate | 8 | 1 |
| a71379ad23d5 | tag | gcnii | gcnii+gate | 16 | 1 |
| 4dc435395d7e | tag | gcnii | gcnii+cosine | 16 | 1 |
| 8e0c3f3c6124 | tag | gcnii | gcnii | 8 | 1 |
| 463fe7fa82f0 | tag | sgc | sgc | 2 | 1 |
| d730f793b5bd | tag | mlp | mlp | 2 | 1 |
| e8b4aad1b5b7 | tag | appnp | appnp+gate | 8 | 2 |
| bc125a710b15 | tag | gcnii | gcnii+gate | 16 | 2 |
| 4a3736535620 | tag | gcn | gcn+gate | 2 | 2 |
| 0f211fc84156 | tag | appnp | appnp+cosine | 8 | 2 |
| a24c6dd24e17 | tag | gcnii | gcnii+cosine | 16 | 2 |
| 51406b64ad87 | tag | gcnii | gcnii | 8 | 2 |
| 314fd26e9d60 | tag | mlp | mlp | 2 | 2 |
| a1ea7779e107 | tag | nhdp | nhdp-published | 2 | 3 |
| 5968705504fa | tag | gcnii | gcnii+gate | 16 | 3 |
| ee6d53973f27 | tag | appnp | appnp+cosine | 8 | 3 |
| a83a02cebab7 | tag | gcnii | gcnii+cosine | 16 | 3 |
| dd6aae402c47 | tag | gcn | gcn+cosine | 2 | 3 |
| 7b606ea22dac | tag | appnp | appnp | 8 | 3 |
| 654c82ffaaf8 | tag | gcnii | gcnii | 8 | 3 |
| 5c07754cad7c | tag | mlp | mlp | 2 | 3 |
| b89d65799b0e | tag | gcnii | gcnii+gate | 16 | 4 |
| 126930529b6f | tag | sgc | sgc+gate | 4 | 4 |
| 8f0ad06f9455 | tag | gcnii | gcnii+cosine | 16 | 4 |
| 3b1319572f0c | tag | appnp | appnp | 8 | 4 |
| 55ec4d87ac70 | tag | gcnii | gcnii | 8 | 4 |
| d951ca6bee8a | tag | gcn | gcn | 2 | 4 |
| d60822416772 | tag | gat | gat | 2 | 4 |
| e67398ab9aad | tag | mlp | mlp | 2 | 4 |
| c8415e4c416f | tag | gcnii | gcnii+gate | 16 | 5 |
| ae44f7bc0bcf | tag | gcnii | gcnii+cosine | 16 | 5 |
| dbaf1d6ed0de | tag | sgc | sgc+cosine | 4 | 5 |
| 303658dd5e40 | tag | gcnii | gcnii | 8 | 5 |
| 503669911d69 | tag | gat | gat | 2 | 5 |
| da62f80fb1fe | tag | mlp | mlp | 2 | 5 |
| d0a4bd520949 | tag | nhdp | nhdp | 2 | 6 |
| 16f5b3d543e8 | tag | appnp | appnp+gate | 8 | 6 |
| 324110ad9add | tag | gcnii | gcnii+gate | 16 | 6 |
| b15d199b3182 | tag | gcnii | gcnii+cosine | 16 | 6 |
| 3628397fc36c | tag | gcnii | gcnii | 8 | 6 |
| 5beabed6f813 | tag | sgc | sgc | 2 | 6 |
| 11bbb78248ea | tag | mlp | mlp | 2 | 6 |
| 5343f4cbb12f | tag | appnp | appnp+gate | 8 | 7 |
| e581642ae9b9 | tag | gcnii | gcnii+gate | 16 | 7 |
| 224b8a071117 | tag | gcn | gcn+gate | 2 | 7 |
| 452c7d0f596a | tag | appnp | appnp+cosine | 8 | 7 |
| 341fa9355889 | tag | gcnii | gcnii+cosine | 16 | 7 |
| f1b2f3fff0f0 | tag | gcnii | gcnii | 8 | 7 |
| 50d3a5250bae | tag | mlp | mlp | 2 | 7 |
| 6286440e39ba | tag | nhdp | nhdp-published | 2 | 8 |
| fc9270d0465c | tag | gcnii | gcnii+gate | 16 | 8 |
| d2a22fd5f824 | tag | appnp | appnp+cosine | 8 | 8 |
| 818fddc0224f | tag | gcnii | gcnii+cosine | 16 | 8 |
| 27f0a806e9fd | tag | gcn | gcn+cosine | 2 | 8 |
| 75337a278cbb | tag | appnp | appnp | 8 | 8 |
| 05b583270539 | tag | gcnii | gcnii | 8 | 8 |
| efbc34e8c32b | tag | mlp | mlp | 2 | 8 |
| d1375cf3735c | tag | gcnii | gcnii+gate | 16 | 9 |
| 50666ac8df2a | tag | sgc | sgc+gate | 4 | 9 |
| ee2874e00eba | tag | gcnii | gcnii+cosine | 16 | 9 |
| 88f104be0004 | tag | appnp | appnp | 8 | 9 |
| a74706d18055 | tag | gcnii | gcnii | 8 | 9 |
| efa0ec73e563 | tag | gcn | gcn | 2 | 9 |
| 03e41a4e1604 | tag | gat | gat | 2 | 9 |
| 04cff510886e | tag | mlp | mlp | 2 | 9 |
