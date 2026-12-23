# tag_depth

Sweep `configs/tag_depth.toml`: 1050 runs expected, 14 completed, 0 failed, 1036 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 68acb45d589a218180030d51492e29e40e43f8c8

## test (accuracy in %)

**test**

| tag | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|
| appnp+gate | 84.05 (n=1) |  | 84.20 (n=1) |  |  |
| appnp+gate b=1 |  | 79.88 (n=1) |  | 82.63 (n=1) |  |
| gat | 80.04 (n=1) |  | 11.25 (n=1) |  |  |
| gcn+gate | 86.34 (n=1) |  |  | 12.13 (n=1) |  |
| gcn+gate b=1 |  | 79.61 (n=1) |  |  | 16.40 (n=1) |
| gcnii |  |  | 81.03 (n=1) |  | 84.72 (n=1) |
| sgc+cosine |  | 82.47 (n=1) |  | 70.90 (n=1) |  |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| e7c83619fabf | tag | nhdp | nhdp-published | 2 | 0 |
| e8fa35435927 | tag | nhdp | nhdp | 2 | 0 |
| f64d30031bf7 | tag | gcnii | gcnii+gate | 2 | 0 |
| 640ef1e75a89 | tag | sgc | sgc+gate | 2 | 0 |
| 026c1c69a00a | tag | gcn | gcn+gate | 2 | 0 |
| 302403e5f9df | tag | appnp | appnp+cosine | 2 | 0 |
| 54a617926ab1 | tag | gcnii | gcnii+cosine | 2 | 0 |
| 999d58069523 | tag | sgc | sgc+cosine | 2 | 0 |
| 1d529d326757 | tag | gcn | gcn+cosine | 2 | 0 |
| 045e116d2666 | tag | appnp | appnp | 2 | 0 |
| 5d3f546a749d | tag | gcnii | gcnii | 2 | 0 |
| 8f189f4be91d | tag | sgc | sgc | 2 | 0 |
| 559d3221223d | tag | gcn | gcn | 2 | 0 |
| 5faec92e4520 | tag | gat | gat | 2 | 0 |
| 6180d8abfbc5 | tag | dropedge | dropedge | 2 | 0 |
| 9a0941b648ea | tag | pairnorm | pairnorm | 2 | 0 |
| 1cf457f9cde8 | tag | appnp | appnp+gate b=1 | 2 | 0 |
| 934c59036d10 | tag | gcnii | gcnii+gate b=1 | 2 | 0 |
| 0cd89baed404 | tag | sgc | sgc+gate b=1 | 2 | 0 |
| 6b09853c0ddb | tag | gcn | gcn+gate b=1 | 2 | 0 |
| 604e37f35538 | tag | nhdp | nhdp-published | 2 | 1 |
| 9ea56cadbd40 | tag | nhdp | nhdp | 2 | 1 |
| c14046d2ac78 | tag | appnp | appnp+gate | 2 | 1 |
| 04984e7ff66c | tag | gcnii | gcnii+gate | 2 | 1 |
| a1cbdf6e1787 | tag | sgc | sgc+gate | 2 | 1 |
| 30f769d1b3bd | tag | gcn | gcn+gate | 2 | 1 |
| 2ecb08e93d71 | tag | appnp | appnp+cosine | 2 | 1 |
| 16741de07de3 | tag | gcnii | gcnii+cosine | 2 | 1 |
| 17e0358541c2 | tag | sgc | sgc+cosine | 2 | 1 |
| 61578e744bcc | tag | gcn | gcn+cosine | 2 | 1 |
| 764cb9b28dbd | tag | appnp | appnp | 2 | 1 |
| 4a7bbe6da152 | tag | gcnii | gcnii | 2 | 1 |
| afc17addbbd0 | tag | sgc | sgc | 2 | 1 |
| d0f69a111b33 | tag | gcn | gcn | 2 | 1 |
| b69f07398f87 | tag | gat | gat | 2 | 1 |
| 07ba7144a8ca | tag | dropedge | dropedge | 2 | 1 |
| 4251cf539355 | tag | pairnorm | pairnorm | 2 | 1 |
| 33d923cd676d | tag | appnp | appnp+gate b=1 | 2 | 1 |
| 160875510171 | tag | gcnii | gcnii+gate b=1 | 2 | 1 |
| 103ddc1b303e | tag | sgc | sgc+gate b=1 | 2 | 1 |
| 533c7df60a4a | tag | gcn | gcn+gate b=1 | 2 | 1 |
| 84b989d1fe8b | tag | nhdp | nhdp-published | 2 | 2 |
| 06716c23a754 | tag | nhdp | nhdp | 2 | 2 |
| 8813091639df | tag | appnp | appnp+gate | 2 | 2 |
| 6cd6304e9c70 | tag | gcnii | gcnii+gate | 2 | 2 |
| 8562809216e1 | tag | sgc | sgc+gate | 2 | 2 |
| c701a0c17a1a | tag | gcn | gcn+gate | 2 | 2 |
| d566a5cf3f99 | tag | appnp | appnp+cosine | 2 | 2 |
| 9a095374e0bf | tag | gcnii | gcnii+cosine | 2 | 2 |
| f68cd2ea669d | tag | sgc | sgc+cosine | 2 | 2 |
| 754a7edc29b9 | tag | gcn | gcn+cosine | 2 | 2 |
| 23d9e939026e | tag | appnp | appnp | 2 | 2 |
| c720da08db54 | tag | gcnii | gcnii | 2 | 2 |
| 627f1348ea81 | tag | sgc | sgc | 2 | 2 |
| b61f1937d462 | tag | gcn | gcn | 2 | 2 |
| b31562c51f9a | tag | gat | gat | 2 | 2 |
| e8495ed714da | tag | dropedge | dropedge | 2 | 2 |
| c97622b8abe5 | tag | pairnorm | pairnorm | 2 | 2 |
| e040c7f46bd7 | tag | appnp | appnp+gate b=1 | 2 | 2 |
| 1ab412d46743 | tag | gcnii | gcnii+gate b=1 | 2 | 2 |
| 1fa1a4f213ae | tag | sgc | sgc+gate b=1 | 2 | 2 |
| d82a8cdff5a1 | tag | gcn | gcn+gate b=1 | 2 | 2 |
| cc4d63e2b98a | tag | nhdp | nhdp-published | 2 | 3 |
| 5f07257766b1 | tag | nhdp | nhdp | 2 | 3 |
| f68d92de6ac1 | tag | appnp | appnp+gate | 2 | 3 |
| 09741a85ddf7 | tag | gcnii | gcnii+gate | 2 | 3 |
| da95ba617359 | tag | sgc | sgc+gate | 2 | 3 |
| 9db9cb09fb7c | tag | gcn | gcn+gate | 2 | 3 |
| 802d3bd6c07f | tag | appnp | appnp+cosine | 2 | 3 |
| 0f4a424285cb | tag | gcnii | gcnii+cosine | 2 | 3 |
| ae83576dc16f | tag | sgc | sgc+cosine | 2 | 3 |
| 7d1e2400f13b | tag | gcn | gcn+cosine | 2 | 3 |
| d465e082b418 | tag | appnp | appnp | 2 | 3 |
| 87e6b0c25f9e | tag | gcnii | gcnii | 2 | 3 |
| a4c0aa1fd055 | tag | sgc | sgc | 2 | 3 |
| 2137aa4d29b2 | tag | gcn | gcn | 2 | 3 |
| 96781f78ad0a | tag | dropedge | dropedge | 2 | 3 |
| f70c2a402af9 | tag | pairnorm | pairnorm | 2 | 3 |
| 3e29142c6817 | tag | appnp | appnp+gate b=1 | 2 | 3 |
| 458a2b73a758 | tag | gcnii | gcnii+gate b=1 | 2 | 3 |
| 5141628f3bfd | tag | sgc | sgc+gate b=1 | 2 | 3 |
| cef24c3e7f4d | tag | gcn | gcn+gate b=1 | 2 | 3 |
| c1ff27ae9cc7 | tag | nhdp | nhdp-published | 2 | 4 |
| d6e418f2acfc | tag | nhdp | nhdp | 2 | 4 |
| bc0b9a99c860 | tag | appnp | appnp+gate | 2 | 4 |
| 55b1a3d301e7 | tag | gcnii | gcnii+gate | 2 | 4 |
| 3b37f1453e78 | tag | sgc | sgc+gate | 2 | 4 |
| de3db9fdee08 | tag | gcn | gcn+gate | 2 | 4 |
| d97605712eda | tag | appnp | appnp+cosine | 2 | 4 |
| 35bf3de93d7c | tag | gcnii | gcnii+cosine | 2 | 4 |
| 8585d783f13a | tag | sgc | sgc+cosine | 2 | 4 |
| 7c223c1c3ee6 | tag | gcn | gcn+cosine | 2 | 4 |
| b43294d092af | tag | appnp | appnp | 2 | 4 |
| efd90b481c12 | tag | gcnii | gcnii | 2 | 4 |
| 7c01ab4555e3 | tag | sgc | sgc | 2 | 4 |
| 9e53f6730b6c | tag | gcn | gcn | 2 | 4 |
| 98fe93a28bc8 | tag | gat | gat | 2 | 4 |
| 0023c2b6bee0 | tag | dropedge | dropedge | 2 | 4 |
| f9b0697a7c5a | tag | pairnorm | pairnorm | 2 | 4 |
| 1b751a3faf85 | tag | appnp | appnp+gate b=1 | 2 | 4 |
| 14e25f717889 | tag | gcnii | gcnii+gate b=1 | 2 | 4 |
| fc0d9a43cf03 | tag | sgc | sgc+gate b=1 | 2 | 4 |
| 21030eac1189 | tag | gcn | gcn+gate b=1 | 2 | 4 |
| 5062b4772e8e | tag | nhdp | nhdp-published | 2 | 5 |
| 6a685a04d163 | tag | nhdp | nhdp | 2 | 5 |
| 04a63b30fd60 | tag | appnp | appnp+gate | 2 | 5 |
| 68327881c907 | tag | gcnii | gcnii+gate | 2 | 5 |
| 8503b236d704 | tag | sgc | sgc+gate | 2 | 5 |
| e6c4bd8b8d82 | tag | gcn | gcn+gate | 2 | 5 |
| cdb0d81dc819 | tag | appnp | appnp+cosine | 2 | 5 |
| 311d91ae5962 | tag | gcnii | gcnii+cosine | 2 | 5 |
| e70e471c7639 | tag | sgc | sgc+cosine | 2 | 5 |
| e0f1bfd0fde5 | tag | gcn | gcn+cosine | 2 | 5 |
| 3423d9882c30 | tag | appnp | appnp | 2 | 5 |
| fd144a1ccac0 | tag | gcnii | gcnii | 2 | 5 |
| b52ca99457ac | tag | sgc | sgc | 2 | 5 |
| 036eb4509fd5 | tag | gcn | gcn | 2 | 5 |
| b6a1d8b770b0 | tag | gat | gat | 2 | 5 |
| da367b8cdc10 | tag | dropedge | dropedge | 2 | 5 |
| d741c0e0a878 | tag | pairnorm | pairnorm | 2 | 5 |
| 07d7cfaffd8d | tag | appnp | appnp+gate b=1 | 2 | 5 |
| 880aee647b29 | tag | gcnii | gcnii+gate b=1 | 2 | 5 |
| e32e8bc31f22 | tag | sgc | sgc+gate b=1 | 2 | 5 |
| e7a886a557d8 | tag | gcn | gcn+gate b=1 | 2 | 5 |
| 1c4fa055efc6 | tag | nhdp | nhdp-published | 2 | 6 |
| 7830618d1d2c | tag | nhdp | nhdp | 2 | 6 |
| 911fe9f2e876 | tag | appnp | appnp+gate | 2 | 6 |
| 490ad0f6643a | tag | gcnii | gcnii+gate | 2 | 6 |
| 2ce5581f29f5 | tag | sgc | sgc+gate | 2 | 6 |
| 3510cbfaef45 | tag | gcn | gcn+gate | 2 | 6 |
| 9ae7e71cf0c4 | tag | appnp | appnp+cosine | 2 | 6 |
| 01b1d5b4ddd7 | tag | gcnii | gcnii+cosine | 2 | 6 |
| bf5a317d48f3 | tag | sgc | sgc+cosine | 2 | 6 |
| 849bf6fc1cb3 | tag | gcn | gcn+cosine | 2 | 6 |
| 072512ae52de | tag | appnp | appnp | 2 | 6 |
| 25f265838277 | tag | gcnii | gcnii | 2 | 6 |
| 0705a67ba9d0 | tag | sgc | sgc | 2 | 6 |
| 26c7589d4ed0 | tag | gcn | gcn | 2 | 6 |
| e3d9c339931b | tag | gat | gat | 2 | 6 |
| ebad756017aa | tag | dropedge | dropedge | 2 | 6 |
| 4cdcf46f77e9 | tag | pairnorm | pairnorm | 2 | 6 |
| 23f60a5e87b3 | tag | appnp | appnp+gate b=1 | 2 | 6 |
| 887ccf136bbc | tag | gcnii | gcnii+gate b=1 | 2 | 6 |
| 958eb7cf2ee6 | tag | sgc | sgc+gate b=1 | 2 | 6 |
| fed1545c67a3 | tag | gcn | gcn+gate b=1 | 2 | 6 |
| 96e08d9919a1 | tag | nhdp | nhdp-published | 2 | 7 |
| 439bd14c7c52 | tag | nhdp | nhdp | 2 | 7 |
| 36c249a65d5a | tag | appnp | appnp+gate | 2 | 7 |
| 9ff59fb795d2 | tag | gcnii | gcnii+gate | 2 | 7 |
| 6ab9437d5c5d | tag | sgc | sgc+gate | 2 | 7 |
| 1681c3f3756d | tag | appnp | appnp+cosine | 2 | 7 |
| 0d2546cc478a | tag | gcnii | gcnii+cosine | 2 | 7 |
| f4c3283bfba9 | tag | sgc | sgc+cosine | 2 | 7 |
| e5c8321a7bb0 | tag | gcn | gcn+cosine | 2 | 7 |
| 1c6bb1d238e6 | tag | appnp | appnp | 2 | 7 |
| 3024919c6eff | tag | gcnii | gcnii | 2 | 7 |
| 668dfffdb596 | tag | sgc | sgc | 2 | 7 |
| 38a9e4409a8f | tag | gcn | gcn | 2 | 7 |
| 08d25209c699 | tag | gat | gat | 2 | 7 |
| e113379de8d7 | tag | dropedge | dropedge | 2 | 7 |
| 754b7949b482 | tag | pairnorm | pairnorm | 2 | 7 |
| 71da333a792b | tag | appnp | appnp+gate b=1 | 2 | 7 |
| fd9aa700f0cf | tag | gcnii | gcnii+gate b=1 | 2 | 7 |
| 1619e3c35e4a | tag | sgc | sgc+gate b=1 | 2 | 7 |
| 08060af3d517 | tag | gcn | gcn+gate b=1 | 2 | 7 |
| 14c1bd2f1cb1 | tag | nhdp | nhdp-published | 2 | 8 |
| a1330435d0d7 | tag | nhdp | nhdp | 2 | 8 |
| fd00afc41bfa | tag | appnp | appnp+gate | 2 | 8 |
| d6f14d5b24e2 | tag | gcnii | gcnii+gate | 2 | 8 |
| 1e68f4aadcde | tag | sgc | sgc+gate | 2 | 8 |
| 2d0512c66fae | tag | gcn | gcn+gate | 2 | 8 |
| c3c989594168 | tag | appnp | appnp+cosine | 2 | 8 |
| c274dd087eac | tag | gcnii | gcnii+cosine | 2 | 8 |
| 3a0c13ac4633 | tag | sgc | sgc+cosine | 2 | 8 |
| 8bbc5a76ce63 | tag | gcn | gcn+cosine | 2 | 8 |
| 80f15e523cd4 | tag | appnp | appnp | 2 | 8 |
| e7d61d6f80eb | tag | gcnii | gcnii | 2 | 8 |
| ed09218918ec | tag | sgc | sgc | 2 | 8 |
| 7a267155ede4 | tag | gcn | gcn | 2 | 8 |
| 5f9d9e686a7d | tag | gat | gat | 2 | 8 |
| 21a071de7ec2 | tag | dropedge | dropedge | 2 | 8 |
| 3aa79e4550e4 | tag | pairnorm | pairnorm | 2 | 8 |
| fc418e4f1a2e | tag | appnp | appnp+gate b=1 | 2 | 8 |
| f3eda8a396d5 | tag | gcnii | gcnii+gate b=1 | 2 | 8 |
| 13e9a0289e64 | tag | sgc | sgc+gate b=1 | 2 | 8 |
| 7278cec8e879 | tag | gcn | gcn+gate b=1 | 2 | 8 |
| b8faf01f8784 | tag | nhdp | nhdp-published | 2 | 9 |
| b6fa022e5302 | tag | nhdp | nhdp | 2 | 9 |
| 5fb03e23248a | tag | appnp | appnp+gate | 2 | 9 |
| 4e3b274b484f | tag | gcnii | gcnii+gate | 2 | 9 |
| 222e21cd8e49 | tag | sgc | sgc+gate | 2 | 9 |
| 216df02096fc | tag | gcn | gcn+gate | 2 | 9 |
| 05d780e751c6 | tag | appnp | appnp+cosine | 2 | 9 |
| 3c5064291897 | tag | gcnii | gcnii+cosine | 2 | 9 |
| c2b12107f11b | tag | sgc | sgc+cosine | 2 | 9 |
| 7c7c82806b15 | tag | gcn | gcn+cosine | 2 | 9 |
| 8bbc46acbe7f | tag | appnp | appnp | 2 | 9 |
| cb61659c6cdf | tag | gcnii | gcnii | 2 | 9 |
| d94be36c5dd6 | tag | sgc | sgc | 2 | 9 |
| 64a21e5d5f4b | tag | gcn | gcn | 2 | 9 |
| c64d4cb9c144 | tag | gat | gat | 2 | 9 |
| d8990bf56457 | tag | dropedge | dropedge | 2 | 9 |
| a23c3ec06ef8 | tag | pairnorm | pairnorm | 2 | 9 |
| 7cb80fd0e65b | tag | appnp | appnp+gate b=1 | 2 | 9 |
| 5c130a2a0ff6 | tag | gcnii | gcnii+gate b=1 | 2 | 9 |
| 03d5f21fa6ab | tag | sgc | sgc+gate b=1 | 2 | 9 |
| bb2c9fdf64a9 | tag | gcn | gcn+gate b=1 | 2 | 9 |
| ed72f3f71df2 | tag | nhdp | nhdp-published | 4 | 0 |
| ad96065d4c0c | tag | nhdp | nhdp | 4 | 0 |
| 920b4f0d2253 | tag | appnp | appnp+gate | 4 | 0 |
| e1cad856c1ec | tag | gcnii | gcnii+gate | 4 | 0 |
| 96f728704bae | tag | sgc | sgc+gate | 4 | 0 |
| 8286e575f83b | tag | gcn | gcn+gate | 4 | 0 |
| 4bd70e77f208 | tag | appnp | appnp+cosine | 4 | 0 |
| 1a182f7ee217 | tag | gcnii | gcnii+cosine | 4 | 0 |
| 9f827af486ed | tag | sgc | sgc+cosine | 4 | 0 |
| ba5d07ec301c | tag | gcn | gcn+cosine | 4 | 0 |
| 2f5f6aa79c1e | tag | appnp | appnp | 4 | 0 |
| c9c99a2c5e39 | tag | gcnii | gcnii | 4 | 0 |
| a84d141ea667 | tag | sgc | sgc | 4 | 0 |
| c3a9f371e330 | tag | gcn | gcn | 4 | 0 |
| dbc47227f71e | tag | gat | gat | 4 | 0 |
| 0b455d82b10d | tag | dropedge | dropedge | 4 | 0 |
| 98483753b9fc | tag | pairnorm | pairnorm | 4 | 0 |
| 7223b9012a66 | tag | gcnii | gcnii+gate b=1 | 4 | 0 |
| d23edca9f28d | tag | sgc | sgc+gate b=1 | 4 | 0 |
| fec16bcb57e3 | tag | gcn | gcn+gate b=1 | 4 | 0 |
| 905fcc6257a1 | tag | nhdp | nhdp-published | 4 | 1 |
| 36bbf0785257 | tag | nhdp | nhdp | 4 | 1 |
| e597fd48d3df | tag | appnp | appnp+gate | 4 | 1 |
| 2babd45c7219 | tag | gcnii | gcnii+gate | 4 | 1 |
| ba7cf399e4c3 | tag | sgc | sgc+gate | 4 | 1 |
| c811363d09be | tag | gcn | gcn+gate | 4 | 1 |
| fc883fe23355 | tag | appnp | appnp+cosine | 4 | 1 |
| 6ea9dd1cf06f | tag | gcnii | gcnii+cosine | 4 | 1 |
| eaa729dd56fc | tag | sgc | sgc+cosine | 4 | 1 |
| cecb6be9c12b | tag | gcn | gcn+cosine | 4 | 1 |
| e36a861f001f | tag | appnp | appnp | 4 | 1 |
| 067ac41f2826 | tag | gcnii | gcnii | 4 | 1 |
| 1de1b98e75d2 | tag | sgc | sgc | 4 | 1 |
| 2b44639b64ec | tag | gcn | gcn | 4 | 1 |
| 26a45c383ccc | tag | gat | gat | 4 | 1 |
| a3b511235058 | tag | dropedge | dropedge | 4 | 1 |
| 06930ed9bbf3 | tag | pairnorm | pairnorm | 4 | 1 |
| 9619f2ff10c4 | tag | appnp | appnp+gate b=1 | 4 | 1 |
| 8484d4162e92 | tag | gcnii | gcnii+gate b=1 | 4 | 1 |
| 08032a0e0e31 | tag | sgc | sgc+gate b=1 | 4 | 1 |
| 91a0664202f5 | tag | gcn | gcn+gate b=1 | 4 | 1 |
| eb7e6f8b4e5c | tag | nhdp | nhdp-published | 4 | 2 |
| 24b0ecd55f61 | tag | nhdp | nhdp | 4 | 2 |
| 2cdb3b380677 | tag | appnp | appnp+gate | 4 | 2 |
| 5e7b6e3c346c | tag | gcnii | gcnii+gate | 4 | 2 |
| 4cd15f401a54 | tag | sgc | sgc+gate | 4 | 2 |
| 94508c5732e8 | tag | gcn | gcn+gate | 4 | 2 |
| 9861cef1e54d | tag | appnp | appnp+cosine | 4 | 2 |
| 4dbde3165aa7 | tag | gcnii | gcnii+cosine | 4 | 2 |
| e6844ff00670 | tag | sgc | sgc+cosine | 4 | 2 |
| a966345d28b0 | tag | gcn | gcn+cosine | 4 | 2 |
| 615c0a67f2df | tag | appnp | appnp | 4 | 2 |
| be5b7fb80a39 | tag | gcnii | gcnii | 4 | 2 |
| c71b23fc4491 | tag | sgc | sgc | 4 | 2 |
| 1670b71c084d | tag | gcn | gcn | 4 | 2 |
| 5aea007ddf97 | tag | gat | gat | 4 | 2 |
| bf170aaaf203 | tag | dropedge | dropedge | 4 | 2 |
| c1d83121e61a | tag | pairnorm | pairnorm | 4 | 2 |
| 0ccdb0ab9cba | tag | appnp | appnp+gate b=1 | 4 | 2 |
| 29a4bb5527a5 | tag | gcnii | gcnii+gate b=1 | 4 | 2 |
| bc109f36f710 | tag | sgc | sgc+gate b=1 | 4 | 2 |
| 7323db485310 | tag | gcn | gcn+gate b=1 | 4 | 2 |
| 12d1b7d18e83 | tag | nhdp | nhdp-published | 4 | 3 |
| 63b3b3619f3b | tag | nhdp | nhdp | 4 | 3 |
| 9ab36490200a | tag | appnp | appnp+gate | 4 | 3 |
| 9f6a6b1b2732 | tag | gcnii | gcnii+gate | 4 | 3 |
| 9790900a21a6 | tag | sgc | sgc+gate | 4 | 3 |
| 24066a0616b9 | tag | gcn | gcn+gate | 4 | 3 |
| b1d0e1195aeb | tag | appnp | appnp+cosine | 4 | 3 |
| f41f5027c957 | tag | gcnii | gcnii+cosine | 4 | 3 |
| a811db1f9e8e | tag | sgc | sgc+cosine | 4 | 3 |
| 2bc026085c85 | tag | gcn | gcn+cosine | 4 | 3 |
| d0de26d27f8b | tag | appnp | appnp | 4 | 3 |
| db200f1e0d6d | tag | gcnii | gcnii | 4 | 3 |
| 017e7e254885 | tag | sgc | sgc | 4 | 3 |
| 8d1ef8f7190d | tag | gcn | gcn | 4 | 3 |
| c5c882b3d092 | tag | gat | gat | 4 | 3 |
| f35809b641fd | tag | dropedge | dropedge | 4 | 3 |
| 7dab94b6289e | tag | pairnorm | pairnorm | 4 | 3 |
| 7ceba8f5277b | tag | appnp | appnp+gate b=1 | 4 | 3 |
| 1636de7c310f | tag | gcnii | gcnii+gate b=1 | 4 | 3 |
| 32bc001428fc | tag | sgc | sgc+gate b=1 | 4 | 3 |
| 5ecf2fbbad44 | tag | gcn | gcn+gate b=1 | 4 | 3 |
| ebccc18511cf | tag | nhdp | nhdp-published | 4 | 4 |
| 23af5deb960f | tag | nhdp | nhdp | 4 | 4 |
| 8dee4554d3ae | tag | appnp | appnp+gate | 4 | 4 |
| 55c68fdb6d2c | tag | gcnii | gcnii+gate | 4 | 4 |
| 040cf0882d9c | tag | sgc | sgc+gate | 4 | 4 |
| 864a807ac8cc | tag | gcn | gcn+gate | 4 | 4 |
| 43c0a53b77d2 | tag | appnp | appnp+cosine | 4 | 4 |
| fbb1fbdf340b | tag | gcnii | gcnii+cosine | 4 | 4 |
| 5949911f0b94 | tag | gcn | gcn+cosine | 4 | 4 |
| 927831c47f02 | tag | appnp | appnp | 4 | 4 |
| 832948049096 | tag | gcnii | gcnii | 4 | 4 |
| fcead329f431 | tag | sgc | sgc | 4 | 4 |
| fbefaf7ce4b5 | tag | gcn | gcn | 4 | 4 |
| 917634c3c99c | tag | gat | gat | 4 | 4 |
| 506d4711f354 | tag | dropedge | dropedge | 4 | 4 |
| 87b322f17e99 | tag | pairnorm | pairnorm | 4 | 4 |
| abe837eb9b2f | tag | appnp | appnp+gate b=1 | 4 | 4 |
| f82fcad7c13f | tag | gcnii | gcnii+gate b=1 | 4 | 4 |
| c1e80565bd31 | tag | sgc | sgc+gate b=1 | 4 | 4 |
| 339573b5974d | tag | gcn | gcn+gate b=1 | 4 | 4 |
| ec32674f9771 | tag | nhdp | nhdp-published | 4 | 5 |
| b3d03671d405 | tag | nhdp | nhdp | 4 | 5 |
| 64255dadc29c | tag | appnp | appnp+gate | 4 | 5 |
| 3f69a3cbe2d9 | tag | gcnii | gcnii+gate | 4 | 5 |
| b503a3571efc | tag | sgc | sgc+gate | 4 | 5 |
| 92745b52cb00 | tag | gcn | gcn+gate | 4 | 5 |
| ebc7dd5cdc3f | tag | appnp | appnp+cosine | 4 | 5 |
| bee5bc392e27 | tag | gcnii | gcnii+cosine | 4 | 5 |
| 6f6c9df1f11c | tag | sgc | sgc+cosine | 4 | 5 |
| 7ba76b1363f6 | tag | gcn | gcn+cosine | 4 | 5 |
| 7f52f06d71dc | tag | appnp | appnp | 4 | 5 |
| a9dad7c1ce58 | tag | gcnii | gcnii | 4 | 5 |
| c79743d64710 | tag | sgc | sgc | 4 | 5 |
| 72a2d9093239 | tag | gcn | gcn | 4 | 5 |
| dd54fbc1713e | tag | gat | gat | 4 | 5 |
| 4edc792f563c | tag | dropedge | dropedge | 4 | 5 |
| f89138be950b | tag | pairnorm | pairnorm | 4 | 5 |
| bd4d32f9b7ee | tag | appnp | appnp+gate b=1 | 4 | 5 |
| 805965c012d5 | tag | gcnii | gcnii+gate b=1 | 4 | 5 |
| 0d52213aea1c | tag | sgc | sgc+gate b=1 | 4 | 5 |
| c34696cf7981 | tag | gcn | gcn+gate b=1 | 4 | 5 |
| 32497df78dea | tag | nhdp | nhdp-published | 4 | 6 |
| 30473d6c3cdd | tag | nhdp | nhdp | 4 | 6 |
| fc367c8a86ff | tag | appnp | appnp+gate | 4 | 6 |
| 9f40dd931582 | tag | gcnii | gcnii+gate | 4 | 6 |
| dfaee73f6154 | tag | sgc | sgc+gate | 4 | 6 |
| 7d505f3e34b0 | tag | gcn | gcn+gate | 4 | 6 |
| 62e9190ec91b | tag | appnp | appnp+cosine | 4 | 6 |
| fd688d387a7a | tag | gcnii | gcnii+cosine | 4 | 6 |
| c9395e47f48d | tag | sgc | sgc+cosine | 4 | 6 |
| 53396d92274a | tag | gcn | gcn+cosine | 4 | 6 |
| 353185c9aa43 | tag | appnp | appnp | 4 | 6 |
| 1ce112dfddcc | tag | gcnii | gcnii | 4 | 6 |
| c6823e460a2c | tag | sgc | sgc | 4 | 6 |
| 3580a193cec7 | tag | gcn | gcn | 4 | 6 |
| fa4122f0c614 | tag | gat | gat | 4 | 6 |
| 239fb7c13276 | tag | dropedge | dropedge | 4 | 6 |
| 4f13f7a3d087 | tag | pairnorm | pairnorm | 4 | 6 |
| de7e2d69affe | tag | appnp | appnp+gate b=1 | 4 | 6 |
| 284264f4beb8 | tag | gcnii | gcnii+gate b=1 | 4 | 6 |
| 3fb059981059 | tag | sgc | sgc+gate b=1 | 4 | 6 |
| d32b4b2fff31 | tag | gcn | gcn+gate b=1 | 4 | 6 |
| b432ddc52ab0 | tag | nhdp | nhdp-published | 4 | 7 |
| 2e456d97f84d | tag | nhdp | nhdp | 4 | 7 |
| bdc111d9071d | tag | appnp | appnp+gate | 4 | 7 |
| 0c81ffa9adb8 | tag | gcnii | gcnii+gate | 4 | 7 |
| 2d1f6803e238 | tag | sgc | sgc+gate | 4 | 7 |
| 73ad5c3e483c | tag | gcn | gcn+gate | 4 | 7 |
| 38fad5b757cf | tag | appnp | appnp+cosine | 4 | 7 |
| 39f686683c2a | tag | gcnii | gcnii+cosine | 4 | 7 |
| 56018e4fc422 | tag | sgc | sgc+cosine | 4 | 7 |
| ce1e8f97b5e2 | tag | gcn | gcn+cosine | 4 | 7 |
| f64a1f065acc | tag | appnp | appnp | 4 | 7 |
| cd763ef61911 | tag | gcnii | gcnii | 4 | 7 |
| a6dea3b7f181 | tag | sgc | sgc | 4 | 7 |
| 0791dafdc7be | tag | gcn | gcn | 4 | 7 |
| ed53b5fd1a38 | tag | gat | gat | 4 | 7 |
| cb483d914656 | tag | dropedge | dropedge | 4 | 7 |
| f1bc5d7f5a34 | tag | pairnorm | pairnorm | 4 | 7 |
| 8ea8c3bf8e97 | tag | appnp | appnp+gate b=1 | 4 | 7 |
| 4a9179e3511c | tag | gcnii | gcnii+gate b=1 | 4 | 7 |
| 2f996e9f9f00 | tag | sgc | sgc+gate b=1 | 4 | 7 |
| 1696cdeb8690 | tag | nhdp | nhdp-published | 4 | 8 |
| 1953e3c0976c | tag | nhdp | nhdp | 4 | 8 |
| 2db6bf1fdb52 | tag | appnp | appnp+gate | 4 | 8 |
| 18f2085eeb7f | tag | gcnii | gcnii+gate | 4 | 8 |
| e8f4874129d2 | tag | sgc | sgc+gate | 4 | 8 |
| 2876bd9b9b9d | tag | gcn | gcn+gate | 4 | 8 |
| 13ea000642c5 | tag | appnp | appnp+cosine | 4 | 8 |
| 9b0d583bf51c | tag | gcnii | gcnii+cosine | 4 | 8 |
| 57ccb06e0b66 | tag | sgc | sgc+cosine | 4 | 8 |
| 6ff5a62cf2ca | tag | gcn | gcn+cosine | 4 | 8 |
| c1ec72eb9029 | tag | appnp | appnp | 4 | 8 |
| b3e2515735a5 | tag | gcnii | gcnii | 4 | 8 |
| a423398a9e41 | tag | sgc | sgc | 4 | 8 |
| 3459e2de5939 | tag | gcn | gcn | 4 | 8 |
| 2db497b3eba1 | tag | gat | gat | 4 | 8 |
| 399a26d27b40 | tag | dropedge | dropedge | 4 | 8 |
| 662c78f114a6 | tag | pairnorm | pairnorm | 4 | 8 |
| 085779b1044e | tag | appnp | appnp+gate b=1 | 4 | 8 |
| a76131fe9adf | tag | gcnii | gcnii+gate b=1 | 4 | 8 |
| 3213b66b3c93 | tag | sgc | sgc+gate b=1 | 4 | 8 |
| d6c03304246e | tag | gcn | gcn+gate b=1 | 4 | 8 |
| 8bf760d55ce3 | tag | nhdp | nhdp-published | 4 | 9 |
| 5533a4547d44 | tag | nhdp | nhdp | 4 | 9 |
| 7caf30f31da4 | tag | appnp | appnp+gate | 4 | 9 |
| 2d6f89eddc19 | tag | gcnii | gcnii+gate | 4 | 9 |
| 0f7d23f7f0c0 | tag | sgc | sgc+gate | 4 | 9 |
| f1b98a654620 | tag | gcn | gcn+gate | 4 | 9 |
| 19a665bff955 | tag | appnp | appnp+cosine | 4 | 9 |
| 9555b21bbd70 | tag | gcnii | gcnii+cosine | 4 | 9 |
| 471a026158c3 | tag | sgc | sgc+cosine | 4 | 9 |
| e737a0e1f4d5 | tag | gcn | gcn+cosine | 4 | 9 |
| 9890f649e131 | tag | appnp | appnp | 4 | 9 |
| f2d8374b8140 | tag | gcnii | gcnii | 4 | 9 |
| 9c49546cf43e | tag | sgc | sgc | 4 | 9 |
| 23be162c95db | tag | gcn | gcn | 4 | 9 |
| f3fa3b3e5063 | tag | gat | gat | 4 | 9 |
| 18be73da0930 | tag | dropedge | dropedge | 4 | 9 |
| 73c9379f0141 | tag | pairnorm | pairnorm | 4 | 9 |
| 79b2c3356252 | tag | appnp | appnp+gate b=1 | 4 | 9 |
| 98fa7d40da38 | tag | gcnii | gcnii+gate b=1 | 4 | 9 |
| b5011ef2365c | tag | sgc | sgc+gate b=1 | 4 | 9 |
| e7428d87d11d | tag | gcn | gcn+gate b=1 | 4 | 9 |
| 3a51510b8f8e | tag | nhdp | nhdp-published | 8 | 0 |
| a36a7c5004d2 | tag | nhdp | nhdp | 8 | 0 |
| cd6d154b7823 | tag | appnp | appnp+gate | 8 | 0 |
| fc6e5b781c00 | tag | gcnii | gcnii+gate | 8 | 0 |
| 04ee4bfb2271 | tag | sgc | sgc+gate | 8 | 0 |
| f43a77762417 | tag | gcn | gcn+gate | 8 | 0 |
| f5720ec27613 | tag | appnp | appnp+cosine | 8 | 0 |
| e509676e2b93 | tag | gcnii | gcnii+cosine | 8 | 0 |
| d7238f5a73f3 | tag | sgc | sgc+cosine | 8 | 0 |
| 498355d5786c | tag | gcn | gcn+cosine | 8 | 0 |
| 2334d5e43776 | tag | appnp | appnp | 8 | 0 |
| 0f27b61b0b9d | tag | gcnii | gcnii | 8 | 0 |
| 098e3fe56a61 | tag | sgc | sgc | 8 | 0 |
| dc93d94beedd | tag | gcn | gcn | 8 | 0 |
| 508a5a03b545 | tag | gat | gat | 8 | 0 |
| abcfd5aec29f | tag | dropedge | dropedge | 8 | 0 |
| 0c3456a0c125 | tag | pairnorm | pairnorm | 8 | 0 |
| a8da7eafbbc3 | tag | appnp | appnp+gate b=1 | 8 | 0 |
| ed4074027efc | tag | gcnii | gcnii+gate b=1 | 8 | 0 |
| 4b00be75179e | tag | sgc | sgc+gate b=1 | 8 | 0 |
| 96b46bfd22aa | tag | gcn | gcn+gate b=1 | 8 | 0 |
| 07beb28ca8d7 | tag | nhdp | nhdp-published | 8 | 1 |
| 86a97fb61dac | tag | nhdp | nhdp | 8 | 1 |
| 51ceaa926d33 | tag | appnp | appnp+gate | 8 | 1 |
| 680d3fec6c7f | tag | gcnii | gcnii+gate | 8 | 1 |
| 51c9564a9b3c | tag | sgc | sgc+gate | 8 | 1 |
| ca2a7bf82140 | tag | gcn | gcn+gate | 8 | 1 |
| e09ddf95ede7 | tag | appnp | appnp+cosine | 8 | 1 |
| c0b844920b9a | tag | gcnii | gcnii+cosine | 8 | 1 |
| 471e2f38f695 | tag | sgc | sgc+cosine | 8 | 1 |
| c62e193599c3 | tag | gcn | gcn+cosine | 8 | 1 |
| 731546e0d424 | tag | appnp | appnp | 8 | 1 |
| ae77ecb4f803 | tag | sgc | sgc | 8 | 1 |
| 4540745c52cb | tag | gcn | gcn | 8 | 1 |
| 439b87602f95 | tag | gat | gat | 8 | 1 |
| ab0daea18ae3 | tag | dropedge | dropedge | 8 | 1 |
| bb616aa10dc3 | tag | pairnorm | pairnorm | 8 | 1 |
| be4b4c253c29 | tag | appnp | appnp+gate b=1 | 8 | 1 |
| b52401dfe831 | tag | gcnii | gcnii+gate b=1 | 8 | 1 |
| b0cec991079c | tag | sgc | sgc+gate b=1 | 8 | 1 |
| 0eafbd498111 | tag | gcn | gcn+gate b=1 | 8 | 1 |
| 95b294c3403f | tag | nhdp | nhdp-published | 8 | 2 |
| 94bb635a799d | tag | nhdp | nhdp | 8 | 2 |
| 0c423dd7a48d | tag | appnp | appnp+gate | 8 | 2 |
| 271ac5c99da5 | tag | gcnii | gcnii+gate | 8 | 2 |
| c15d350d55df | tag | sgc | sgc+gate | 8 | 2 |
| b445dcef2aa0 | tag | gcn | gcn+gate | 8 | 2 |
| 3844fce08fda | tag | appnp | appnp+cosine | 8 | 2 |
| 7a984e6649d9 | tag | gcnii | gcnii+cosine | 8 | 2 |
| d92dd2a6b5bf | tag | sgc | sgc+cosine | 8 | 2 |
| 51bc8d56e512 | tag | gcn | gcn+cosine | 8 | 2 |
| 60e7e11ce690 | tag | appnp | appnp | 8 | 2 |
| a7e9f6b7827c | tag | gcnii | gcnii | 8 | 2 |
| d8673019d131 | tag | sgc | sgc | 8 | 2 |
| 16b4d0932e4e | tag | gcn | gcn | 8 | 2 |
| 6ac4bcba4bf8 | tag | gat | gat | 8 | 2 |
| ee5d4734e979 | tag | dropedge | dropedge | 8 | 2 |
| 3b93e2f9c92f | tag | pairnorm | pairnorm | 8 | 2 |
| d2e783aac3f4 | tag | appnp | appnp+gate b=1 | 8 | 2 |
| fee9b807d75c | tag | gcnii | gcnii+gate b=1 | 8 | 2 |
| 727d8b35c2a7 | tag | sgc | sgc+gate b=1 | 8 | 2 |
| a7af6b2aec30 | tag | gcn | gcn+gate b=1 | 8 | 2 |
| 519962e25863 | tag | nhdp | nhdp-published | 8 | 3 |
| cab564f4e73e | tag | nhdp | nhdp | 8 | 3 |
| 0634cd5e10dc | tag | appnp | appnp+gate | 8 | 3 |
| b23a8cb7d98d | tag | gcnii | gcnii+gate | 8 | 3 |
| 670ba367bed1 | tag | sgc | sgc+gate | 8 | 3 |
| 879add948004 | tag | gcn | gcn+gate | 8 | 3 |
| ab7f66719586 | tag | appnp | appnp+cosine | 8 | 3 |
| 2082a5891165 | tag | gcnii | gcnii+cosine | 8 | 3 |
| ad21aaea780c | tag | sgc | sgc+cosine | 8 | 3 |
| d89131fea23c | tag | gcn | gcn+cosine | 8 | 3 |
| bae0e025e054 | tag | appnp | appnp | 8 | 3 |
| 5ac9776c1afa | tag | gcnii | gcnii | 8 | 3 |
| d9ac3f62dacd | tag | sgc | sgc | 8 | 3 |
| 4788c98a9cc0 | tag | gcn | gcn | 8 | 3 |
| 5ccc45a359c2 | tag | gat | gat | 8 | 3 |
| c67c29778eee | tag | dropedge | dropedge | 8 | 3 |
| 0154eae6f3e7 | tag | pairnorm | pairnorm | 8 | 3 |
| 6fd8535122c0 | tag | appnp | appnp+gate b=1 | 8 | 3 |
| accd935b9117 | tag | gcnii | gcnii+gate b=1 | 8 | 3 |
| 7fbb850aee99 | tag | sgc | sgc+gate b=1 | 8 | 3 |
| 27779d290826 | tag | gcn | gcn+gate b=1 | 8 | 3 |
| fed3119b9590 | tag | nhdp | nhdp-published | 8 | 4 |
| 27eb7c6edcf1 | tag | nhdp | nhdp | 8 | 4 |
| f2ab377905dc | tag | appnp | appnp+gate | 8 | 4 |
| a065fe5b4c51 | tag | gcnii | gcnii+gate | 8 | 4 |
| 135760276047 | tag | sgc | sgc+gate | 8 | 4 |
| fe8923612a78 | tag | gcn | gcn+gate | 8 | 4 |
| 98e770b250c7 | tag | appnp | appnp+cosine | 8 | 4 |
| 6f3a66c22f99 | tag | gcnii | gcnii+cosine | 8 | 4 |
| 0e64c56d00f4 | tag | sgc | sgc+cosine | 8 | 4 |
| 57202284d997 | tag | gcn | gcn+cosine | 8 | 4 |
| b867cd37ab90 | tag | appnp | appnp | 8 | 4 |
| 39eb9850aabe | tag | gcnii | gcnii | 8 | 4 |
| 971e9cc360f5 | tag | sgc | sgc | 8 | 4 |
| 006f40c60067 | tag | gcn | gcn | 8 | 4 |
| 7baeab096887 | tag | gat | gat | 8 | 4 |
| 33197fc8fb95 | tag | dropedge | dropedge | 8 | 4 |
| cb9a458f397f | tag | pairnorm | pairnorm | 8 | 4 |
| 11264b6e01e3 | tag | appnp | appnp+gate b=1 | 8 | 4 |
| 1aeef0ebfc59 | tag | gcnii | gcnii+gate b=1 | 8 | 4 |
| 0f8b1fdbc561 | tag | sgc | sgc+gate b=1 | 8 | 4 |
| 8ad1219522f2 | tag | gcn | gcn+gate b=1 | 8 | 4 |
| 16a593988549 | tag | nhdp | nhdp-published | 8 | 5 |
| f243631e7452 | tag | nhdp | nhdp | 8 | 5 |
| 2dae1b8ba1c6 | tag | gcnii | gcnii+gate | 8 | 5 |
| 3b97433a3ce2 | tag | sgc | sgc+gate | 8 | 5 |
| bf7f89b3708d | tag | gcn | gcn+gate | 8 | 5 |
| 658b33fd265b | tag | appnp | appnp+cosine | 8 | 5 |
| 451712ad64b6 | tag | gcnii | gcnii+cosine | 8 | 5 |
| 05bc1b149cb1 | tag | sgc | sgc+cosine | 8 | 5 |
| d9d0f6127d0e | tag | gcn | gcn+cosine | 8 | 5 |
| 80f45c1a6a0d | tag | appnp | appnp | 8 | 5 |
| c95696fde5d5 | tag | gcnii | gcnii | 8 | 5 |
| 44e7ac74d28a | tag | sgc | sgc | 8 | 5 |
| 4fd1005cd9fe | tag | gcn | gcn | 8 | 5 |
| 1b44695ecccc | tag | gat | gat | 8 | 5 |
| 449bda70264e | tag | dropedge | dropedge | 8 | 5 |
| f1ac67bab45a | tag | pairnorm | pairnorm | 8 | 5 |
| bf2fb561bb76 | tag | appnp | appnp+gate b=1 | 8 | 5 |
| 2a49b9130252 | tag | gcnii | gcnii+gate b=1 | 8 | 5 |
| 127475efe28f | tag | sgc | sgc+gate b=1 | 8 | 5 |
| eee9328f51a7 | tag | gcn | gcn+gate b=1 | 8 | 5 |
| 5c5743066274 | tag | nhdp | nhdp-published | 8 | 6 |
| 3b1e49c6632c | tag | nhdp | nhdp | 8 | 6 |
| 99b600222e5d | tag | appnp | appnp+gate | 8 | 6 |
| 39a48de50037 | tag | gcnii | gcnii+gate | 8 | 6 |
| 4553bb1c1ffd | tag | sgc | sgc+gate | 8 | 6 |
| 5098c77bae93 | tag | gcn | gcn+gate | 8 | 6 |
| 88f67d8bc5e7 | tag | appnp | appnp+cosine | 8 | 6 |
| 49381a61f52e | tag | gcnii | gcnii+cosine | 8 | 6 |
| bcb18b0f2677 | tag | sgc | sgc+cosine | 8 | 6 |
| 2fd0b329a1e6 | tag | gcn | gcn+cosine | 8 | 6 |
| a49ff23e6a4a | tag | appnp | appnp | 8 | 6 |
| d77dcebc5cae | tag | gcnii | gcnii | 8 | 6 |
| 071ae8c1eec1 | tag | sgc | sgc | 8 | 6 |
| 6e1158eb5a48 | tag | gcn | gcn | 8 | 6 |
| 86fee0069b66 | tag | gat | gat | 8 | 6 |
| 70ba4cb3f751 | tag | dropedge | dropedge | 8 | 6 |
| dcf58ab4ff78 | tag | pairnorm | pairnorm | 8 | 6 |
| 109e18a64649 | tag | appnp | appnp+gate b=1 | 8 | 6 |
| 8c60037028e9 | tag | gcnii | gcnii+gate b=1 | 8 | 6 |
| b84a7b0a9bf9 | tag | sgc | sgc+gate b=1 | 8 | 6 |
| 9c7295678ab5 | tag | gcn | gcn+gate b=1 | 8 | 6 |
| 9d1459cb162d | tag | nhdp | nhdp-published | 8 | 7 |
| ad32b84d5990 | tag | nhdp | nhdp | 8 | 7 |
| 50f805ad3590 | tag | appnp | appnp+gate | 8 | 7 |
| 6b27057a5a01 | tag | gcnii | gcnii+gate | 8 | 7 |
| 6d8eec46f8af | tag | sgc | sgc+gate | 8 | 7 |
| 2b74db508772 | tag | gcn | gcn+gate | 8 | 7 |
| 98d84707fb88 | tag | appnp | appnp+cosine | 8 | 7 |
| 85dc16ba9cda | tag | gcnii | gcnii+cosine | 8 | 7 |
| 82fbbcf239b7 | tag | sgc | sgc+cosine | 8 | 7 |
| bf03fc201ea3 | tag | gcn | gcn+cosine | 8 | 7 |
| 7e7e52ad9f7e | tag | appnp | appnp | 8 | 7 |
| 672b81d45f6e | tag | gcnii | gcnii | 8 | 7 |
| 8a471f5a7130 | tag | sgc | sgc | 8 | 7 |
| 51ea45cc24c5 | tag | gcn | gcn | 8 | 7 |
| 105f3669b39e | tag | gat | gat | 8 | 7 |
| 13f34159dcbc | tag | dropedge | dropedge | 8 | 7 |
| baf2d758f9cb | tag | pairnorm | pairnorm | 8 | 7 |
| 005cfeb00cef | tag | appnp | appnp+gate b=1 | 8 | 7 |
| 827373f07207 | tag | gcnii | gcnii+gate b=1 | 8 | 7 |
| aa7e150580f0 | tag | sgc | sgc+gate b=1 | 8 | 7 |
| 5be99542a789 | tag | gcn | gcn+gate b=1 | 8 | 7 |
| d5e5b5fd5170 | tag | nhdp | nhdp-published | 8 | 8 |
| b3397f5dca30 | tag | nhdp | nhdp | 8 | 8 |
| 99f334df230f | tag | appnp | appnp+gate | 8 | 8 |
| ecb5255a39b6 | tag | gcnii | gcnii+gate | 8 | 8 |
| 58661e0cb355 | tag | sgc | sgc+gate | 8 | 8 |
| 9d1b23c4a091 | tag | gcn | gcn+gate | 8 | 8 |
| 22e3fc201e5f | tag | appnp | appnp+cosine | 8 | 8 |
| da8dd8d1e292 | tag | gcnii | gcnii+cosine | 8 | 8 |
| b953335d8380 | tag | sgc | sgc+cosine | 8 | 8 |
| df983110e298 | tag | gcn | gcn+cosine | 8 | 8 |
| 7d4a0054e311 | tag | appnp | appnp | 8 | 8 |
| fa1ee5c48189 | tag | gcnii | gcnii | 8 | 8 |
| 7b0af15233a1 | tag | sgc | sgc | 8 | 8 |
| ec66497ebeb9 | tag | gcn | gcn | 8 | 8 |
| 89e6d780dbe7 | tag | dropedge | dropedge | 8 | 8 |
| 9a76f58800fa | tag | pairnorm | pairnorm | 8 | 8 |
| d7f3541afa7e | tag | appnp | appnp+gate b=1 | 8 | 8 |
| 2c1c8d7527e3 | tag | gcnii | gcnii+gate b=1 | 8 | 8 |
| ee2433eda343 | tag | sgc | sgc+gate b=1 | 8 | 8 |
| 965e3f63eda9 | tag | gcn | gcn+gate b=1 | 8 | 8 |
| 5ac5bee584b2 | tag | nhdp | nhdp-published | 8 | 9 |
| c3b62e7d30fd | tag | nhdp | nhdp | 8 | 9 |
| 4ac1f9511aa1 | tag | appnp | appnp+gate | 8 | 9 |
| 2e250d228091 | tag | gcnii | gcnii+gate | 8 | 9 |
| 81cb71362ab8 | tag | sgc | sgc+gate | 8 | 9 |
| fe287d95553c | tag | gcn | gcn+gate | 8 | 9 |
| bd1cd39e8afb | tag | appnp | appnp+cosine | 8 | 9 |
| dbc87fb44035 | tag | gcnii | gcnii+cosine | 8 | 9 |
| af243037456a | tag | sgc | sgc+cosine | 8 | 9 |
| 66b4ddc8452c | tag | gcn | gcn+cosine | 8 | 9 |
| ce20b733394d | tag | appnp | appnp | 8 | 9 |
| 0cc55ff7b090 | tag | gcnii | gcnii | 8 | 9 |
| 04add8ae825b | tag | sgc | sgc | 8 | 9 |
| 3ff3a94bee57 | tag | gcn | gcn | 8 | 9 |
| d1f5425aa808 | tag | gat | gat | 8 | 9 |
| 9b2a42ecc8a9 | tag | dropedge | dropedge | 8 | 9 |
| 604861291282 | tag | pairnorm | pairnorm | 8 | 9 |
| 172c12e3fb26 | tag | appnp | appnp+gate b=1 | 8 | 9 |
| a4baf761c437 | tag | gcnii | gcnii+gate b=1 | 8 | 9 |
| d363f6f64d62 | tag | sgc | sgc+gate b=1 | 8 | 9 |
| fe2cdc35e31d | tag | gcn | gcn+gate b=1 | 8 | 9 |
| 4eff63030332 | tag | nhdp | nhdp-published | 16 | 0 |
| e8e6dce3044a | tag | nhdp | nhdp | 16 | 0 |
| 473f46ad6d77 | tag | appnp | appnp+gate | 16 | 0 |
| 82e55b2d2d1b | tag | gcnii | gcnii+gate | 16 | 0 |
| 5b5a9864f628 | tag | sgc | sgc+gate | 16 | 0 |
| a364ed95c487 | tag | gcn | gcn+gate | 16 | 0 |
| 923e7d25217f | tag | appnp | appnp+cosine | 16 | 0 |
| 4878dad8c168 | tag | gcnii | gcnii+cosine | 16 | 0 |
| 2270a55b76ea | tag | sgc | sgc+cosine | 16 | 0 |
| 8298b180d3d2 | tag | gcn | gcn+cosine | 16 | 0 |
| a5d6ee68c634 | tag | appnp | appnp | 16 | 0 |
| 697efdae15b4 | tag | gcnii | gcnii | 16 | 0 |
| 4a63e0fa5f5f | tag | sgc | sgc | 16 | 0 |
| 3b97199e0bf8 | tag | gcn | gcn | 16 | 0 |
| 10309bdca9ff | tag | gat | gat | 16 | 0 |
| 32dc167f8bcd | tag | dropedge | dropedge | 16 | 0 |
| d25e2af4afd0 | tag | pairnorm | pairnorm | 16 | 0 |
| af9f29021cf1 | tag | appnp | appnp+gate b=1 | 16 | 0 |
| b9438e453f4c | tag | gcnii | gcnii+gate b=1 | 16 | 0 |
| 0a319d6fbf98 | tag | sgc | sgc+gate b=1 | 16 | 0 |
| 0aea0f126948 | tag | gcn | gcn+gate b=1 | 16 | 0 |
| 692e88428250 | tag | nhdp | nhdp-published | 16 | 1 |
| 8db2ed9ca3b9 | tag | nhdp | nhdp | 16 | 1 |
| e7d8f46ab243 | tag | appnp | appnp+gate | 16 | 1 |
| cf88803337a4 | tag | gcnii | gcnii+gate | 16 | 1 |
| 05d1684fc9dc | tag | sgc | sgc+gate | 16 | 1 |
| 0dcbc8629379 | tag | gcn | gcn+gate | 16 | 1 |
| 797a768cfa3e | tag | appnp | appnp+cosine | 16 | 1 |
| 84386ef33e52 | tag | gcnii | gcnii+cosine | 16 | 1 |
| 22479428c8a4 | tag | sgc | sgc+cosine | 16 | 1 |
| c1a04140275a | tag | gcn | gcn+cosine | 16 | 1 |
| 022e6b5810aa | tag | appnp | appnp | 16 | 1 |
| d1f483c6e670 | tag | gcnii | gcnii | 16 | 1 |
| 5fdd88da3d2f | tag | sgc | sgc | 16 | 1 |
| 5c9ba3406c84 | tag | gcn | gcn | 16 | 1 |
| 5be99283c63a | tag | gat | gat | 16 | 1 |
| 4573ba014124 | tag | dropedge | dropedge | 16 | 1 |
| efa5db470169 | tag | pairnorm | pairnorm | 16 | 1 |
| e58386bfc4b9 | tag | appnp | appnp+gate b=1 | 16 | 1 |
| 26e8fce594c7 | tag | gcnii | gcnii+gate b=1 | 16 | 1 |
| 1b340f461675 | tag | sgc | sgc+gate b=1 | 16 | 1 |
| 81a713a810fa | tag | gcn | gcn+gate b=1 | 16 | 1 |
| 1e8db776f610 | tag | nhdp | nhdp-published | 16 | 2 |
| 2c8f7c0e46ce | tag | nhdp | nhdp | 16 | 2 |
| 897c3ff412d1 | tag | appnp | appnp+gate | 16 | 2 |
| 2128748f5d4c | tag | gcnii | gcnii+gate | 16 | 2 |
| c333ce92583f | tag | sgc | sgc+gate | 16 | 2 |
| 1115718a8ff2 | tag | appnp | appnp+cosine | 16 | 2 |
| 98faed3ac472 | tag | gcnii | gcnii+cosine | 16 | 2 |
| 9294d0ec3227 | tag | sgc | sgc+cosine | 16 | 2 |
| 27eaf11d1a5c | tag | gcn | gcn+cosine | 16 | 2 |
| a4df43fbbd5c | tag | appnp | appnp | 16 | 2 |
| 7c9e2653ba9d | tag | gcnii | gcnii | 16 | 2 |
| f199c02ee3f5 | tag | sgc | sgc | 16 | 2 |
| 3ef12df3b25d | tag | gcn | gcn | 16 | 2 |
| b07702b9d7dc | tag | gat | gat | 16 | 2 |
| aa64ec8a762b | tag | dropedge | dropedge | 16 | 2 |
| 42aee1fc3ae2 | tag | pairnorm | pairnorm | 16 | 2 |
| 1c573c9c4dc4 | tag | appnp | appnp+gate b=1 | 16 | 2 |
| 915037ec33a4 | tag | gcnii | gcnii+gate b=1 | 16 | 2 |
| 1af24cb7fcf5 | tag | sgc | sgc+gate b=1 | 16 | 2 |
| 1d92f56f9fc8 | tag | gcn | gcn+gate b=1 | 16 | 2 |
| 828753185f5f | tag | nhdp | nhdp-published | 16 | 3 |
| ea5abebe851d | tag | nhdp | nhdp | 16 | 3 |
| ce5f3690343d | tag | appnp | appnp+gate | 16 | 3 |
| e0aa18c6a029 | tag | gcnii | gcnii+gate | 16 | 3 |
| b62b0984720c | tag | sgc | sgc+gate | 16 | 3 |
| 1dbcf1235a32 | tag | gcn | gcn+gate | 16 | 3 |
| cb77feaedc1f | tag | appnp | appnp+cosine | 16 | 3 |
| ebd287ba1d03 | tag | gcnii | gcnii+cosine | 16 | 3 |
| 73bafa507b92 | tag | sgc | sgc+cosine | 16 | 3 |
| 58b6fba9e260 | tag | gcn | gcn+cosine | 16 | 3 |
| 27af24c463d9 | tag | appnp | appnp | 16 | 3 |
| 5034ab8c67b5 | tag | gcnii | gcnii | 16 | 3 |
| 15c424866a62 | tag | sgc | sgc | 16 | 3 |
| 77337e409dc6 | tag | gcn | gcn | 16 | 3 |
| 30a1289d9475 | tag | gat | gat | 16 | 3 |
| be2ac14eb7c5 | tag | dropedge | dropedge | 16 | 3 |
| 5d015012833b | tag | pairnorm | pairnorm | 16 | 3 |
| a5f8c9270b54 | tag | appnp | appnp+gate b=1 | 16 | 3 |
| 992e2c053577 | tag | gcnii | gcnii+gate b=1 | 16 | 3 |
| 037a04feae9d | tag | sgc | sgc+gate b=1 | 16 | 3 |
| ac85955ca45e | tag | gcn | gcn+gate b=1 | 16 | 3 |
| a82334cbb627 | tag | nhdp | nhdp-published | 16 | 4 |
| 7f845c453d2c | tag | nhdp | nhdp | 16 | 4 |
| 1cc798e7336c | tag | appnp | appnp+gate | 16 | 4 |
| ac8768be5cad | tag | gcnii | gcnii+gate | 16 | 4 |
| 8a6068b6d4ff | tag | sgc | sgc+gate | 16 | 4 |
| 7a4b5123b916 | tag | gcn | gcn+gate | 16 | 4 |
| aeb8dec70b32 | tag | appnp | appnp+cosine | 16 | 4 |
| fefac95e2f75 | tag | gcnii | gcnii+cosine | 16 | 4 |
| 92f3e9b5a94d | tag | sgc | sgc+cosine | 16 | 4 |
| 6ef3b6b0a739 | tag | gcn | gcn+cosine | 16 | 4 |
| 7328eedb7482 | tag | appnp | appnp | 16 | 4 |
| 5b94225e8dbd | tag | gcnii | gcnii | 16 | 4 |
| 42235503315c | tag | sgc | sgc | 16 | 4 |
| 880648478497 | tag | gcn | gcn | 16 | 4 |
| 8868adf551e6 | tag | gat | gat | 16 | 4 |
| 8990a4a9d760 | tag | dropedge | dropedge | 16 | 4 |
| ea54a6fe31ef | tag | pairnorm | pairnorm | 16 | 4 |
| 28324240d02f | tag | appnp | appnp+gate b=1 | 16 | 4 |
| 68cf014b6256 | tag | gcnii | gcnii+gate b=1 | 16 | 4 |
| 4ec707cf55b2 | tag | sgc | sgc+gate b=1 | 16 | 4 |
| a80b6c10d7fa | tag | gcn | gcn+gate b=1 | 16 | 4 |
| 048402e95cdf | tag | nhdp | nhdp-published | 16 | 5 |
| 25b8609eb7a2 | tag | nhdp | nhdp | 16 | 5 |
| f358f20af333 | tag | appnp | appnp+gate | 16 | 5 |
| e42737b0885b | tag | gcnii | gcnii+gate | 16 | 5 |
| 1a1580c38cf6 | tag | sgc | sgc+gate | 16 | 5 |
| b07c4d2633a7 | tag | gcn | gcn+gate | 16 | 5 |
| 520643716f1e | tag | appnp | appnp+cosine | 16 | 5 |
| b6a736b93e81 | tag | gcnii | gcnii+cosine | 16 | 5 |
| 305a41d5dda7 | tag | sgc | sgc+cosine | 16 | 5 |
| 3fd1dee47d45 | tag | gcn | gcn+cosine | 16 | 5 |
| ed740e51aac7 | tag | appnp | appnp | 16 | 5 |
| 78a6ceb67a2b | tag | gcnii | gcnii | 16 | 5 |
| ce28d3c86bb9 | tag | sgc | sgc | 16 | 5 |
| 7883a9096a36 | tag | gcn | gcn | 16 | 5 |
| a31704e2f65b | tag | gat | gat | 16 | 5 |
| dcde9ce75419 | tag | dropedge | dropedge | 16 | 5 |
| 48db9a816d68 | tag | pairnorm | pairnorm | 16 | 5 |
| 15b06235ddfb | tag | gcnii | gcnii+gate b=1 | 16 | 5 |
| b357efc491e8 | tag | sgc | sgc+gate b=1 | 16 | 5 |
| b74fc227a284 | tag | gcn | gcn+gate b=1 | 16 | 5 |
| 4628105bea5c | tag | nhdp | nhdp-published | 16 | 6 |
| 3ecf0f88cabf | tag | nhdp | nhdp | 16 | 6 |
| ee3a4bc2fed1 | tag | appnp | appnp+gate | 16 | 6 |
| 59e16c376cf7 | tag | gcnii | gcnii+gate | 16 | 6 |
| b08c850b4590 | tag | sgc | sgc+gate | 16 | 6 |
| ea2908cb5876 | tag | gcn | gcn+gate | 16 | 6 |
| 6d45ce22ea56 | tag | appnp | appnp+cosine | 16 | 6 |
| 83747a6b086e | tag | gcnii | gcnii+cosine | 16 | 6 |
| 8ccd4698074a | tag | sgc | sgc+cosine | 16 | 6 |
| 3544d31756b6 | tag | gcn | gcn+cosine | 16 | 6 |
| c68b170da4ba | tag | appnp | appnp | 16 | 6 |
| 42b42964643c | tag | gcnii | gcnii | 16 | 6 |
| 95f99de6f89d | tag | sgc | sgc | 16 | 6 |
| 54d0b45fd510 | tag | gcn | gcn | 16 | 6 |
| 109fc9db7886 | tag | gat | gat | 16 | 6 |
| dbb9f7413aa0 | tag | dropedge | dropedge | 16 | 6 |
| 203f6ceeca94 | tag | pairnorm | pairnorm | 16 | 6 |
| 9948b40d2cb6 | tag | appnp | appnp+gate b=1 | 16 | 6 |
| fbfc2bf71e48 | tag | gcnii | gcnii+gate b=1 | 16 | 6 |
| 47750a9749fc | tag | sgc | sgc+gate b=1 | 16 | 6 |
| 4a75056e2089 | tag | gcn | gcn+gate b=1 | 16 | 6 |
| 401a3b8fac0f | tag | nhdp | nhdp-published | 16 | 7 |
| 1428c53ff3d8 | tag | nhdp | nhdp | 16 | 7 |
| ab9e5fd6d692 | tag | appnp | appnp+gate | 16 | 7 |
| 95e3ecb9de1b | tag | gcnii | gcnii+gate | 16 | 7 |
| 0fbbee80e8a8 | tag | sgc | sgc+gate | 16 | 7 |
| 245dca7f9118 | tag | gcn | gcn+gate | 16 | 7 |
| 3e3ec9798039 | tag | appnp | appnp+cosine | 16 | 7 |
| 75c129135698 | tag | gcnii | gcnii+cosine | 16 | 7 |
| ddb6711a687c | tag | sgc | sgc+cosine | 16 | 7 |
| c9315e10e721 | tag | gcn | gcn+cosine | 16 | 7 |
| 0d37b15f6eed | tag | appnp | appnp | 16 | 7 |
| 35b2fd142930 | tag | gcnii | gcnii | 16 | 7 |
| d2e8c6866240 | tag | sgc | sgc | 16 | 7 |
| 24aba2a843d5 | tag | gcn | gcn | 16 | 7 |
| 4276836ec9f3 | tag | gat | gat | 16 | 7 |
| 970bf7f4692c | tag | dropedge | dropedge | 16 | 7 |
| a13bd44766d8 | tag | pairnorm | pairnorm | 16 | 7 |
| 148109ca8d49 | tag | appnp | appnp+gate b=1 | 16 | 7 |
| b513be1a25f5 | tag | gcnii | gcnii+gate b=1 | 16 | 7 |
| 7dd51f7e80b5 | tag | sgc | sgc+gate b=1 | 16 | 7 |
| e613253403c3 | tag | gcn | gcn+gate b=1 | 16 | 7 |
| b637623de6a5 | tag | nhdp | nhdp-published | 16 | 8 |
| f4809cd23042 | tag | nhdp | nhdp | 16 | 8 |
| 5fc7ef5183b9 | tag | appnp | appnp+gate | 16 | 8 |
| 468ac72034ed | tag | gcnii | gcnii+gate | 16 | 8 |
| ba481653dce4 | tag | sgc | sgc+gate | 16 | 8 |
| 31f5e6debd23 | tag | gcn | gcn+gate | 16 | 8 |
| c613518c6801 | tag | appnp | appnp+cosine | 16 | 8 |
| b4f81dcbd95b | tag | gcnii | gcnii+cosine | 16 | 8 |
| e58469963407 | tag | sgc | sgc+cosine | 16 | 8 |
| 3a2d815d27f9 | tag | gcn | gcn+cosine | 16 | 8 |
| e6cc47b2759b | tag | appnp | appnp | 16 | 8 |
| 244746725bd6 | tag | gcnii | gcnii | 16 | 8 |
| 7fb79d24ff65 | tag | sgc | sgc | 16 | 8 |
| d0d194fd205c | tag | gcn | gcn | 16 | 8 |
| 2b198e32df10 | tag | gat | gat | 16 | 8 |
| e51c71f6b6a8 | tag | dropedge | dropedge | 16 | 8 |
| 33d99cc7a2e1 | tag | pairnorm | pairnorm | 16 | 8 |
| 17e4571cf210 | tag | appnp | appnp+gate b=1 | 16 | 8 |
| 101bc39984d6 | tag | gcnii | gcnii+gate b=1 | 16 | 8 |
| 1708319ea4a6 | tag | sgc | sgc+gate b=1 | 16 | 8 |
| ef2ba93e2f1e | tag | gcn | gcn+gate b=1 | 16 | 8 |
| 7818060a2ba8 | tag | nhdp | nhdp-published | 16 | 9 |
| 4b770312d1e4 | tag | nhdp | nhdp | 16 | 9 |
| f47af717d17d | tag | appnp | appnp+gate | 16 | 9 |
| cebf9e804bf2 | tag | gcnii | gcnii+gate | 16 | 9 |
| 38cf7fe71abb | tag | sgc | sgc+gate | 16 | 9 |
| d98c73457b58 | tag | gcn | gcn+gate | 16 | 9 |
| 5da391343214 | tag | appnp | appnp+cosine | 16 | 9 |
| b571fa620a97 | tag | gcnii | gcnii+cosine | 16 | 9 |
| 88cd2f7bd1cd | tag | gcn | gcn+cosine | 16 | 9 |
| 0136dd727488 | tag | appnp | appnp | 16 | 9 |
| c18b5919aaca | tag | gcnii | gcnii | 16 | 9 |
| fb74a0d73070 | tag | sgc | sgc | 16 | 9 |
| 16219a045b6f | tag | gcn | gcn | 16 | 9 |
| 0f7ab9db61b3 | tag | gat | gat | 16 | 9 |
| 9f2982a0facc | tag | dropedge | dropedge | 16 | 9 |
| 21807d5b0fa0 | tag | pairnorm | pairnorm | 16 | 9 |
| 1f9bcfc5b599 | tag | appnp | appnp+gate b=1 | 16 | 9 |
| 72ad955c6ab1 | tag | gcnii | gcnii+gate b=1 | 16 | 9 |
| 7352d85827fa | tag | sgc | sgc+gate b=1 | 16 | 9 |
| 37d8fe59aaf9 | tag | gcn | gcn+gate b=1 | 16 | 9 |
| 75e3f253a38a | tag | nhdp | nhdp-published | 32 | 0 |
| bb97b5b01cc9 | tag | nhdp | nhdp | 32 | 0 |
| d85a2d25f94b | tag | appnp | appnp+gate | 32 | 0 |
| 34f8b340ec5b | tag | gcnii | gcnii+gate | 32 | 0 |
| 4e9e7726eacb | tag | sgc | sgc+gate | 32 | 0 |
| f4d389fbed36 | tag | gcn | gcn+gate | 32 | 0 |
| 4b27b90e921c | tag | appnp | appnp+cosine | 32 | 0 |
| 13652d0ce7ff | tag | gcnii | gcnii+cosine | 32 | 0 |
| f0104f9d7d19 | tag | sgc | sgc+cosine | 32 | 0 |
| a7ffe9805823 | tag | gcn | gcn+cosine | 32 | 0 |
| a2486f4f8397 | tag | appnp | appnp | 32 | 0 |
| 52fde3a4c552 | tag | gcnii | gcnii | 32 | 0 |
| 52267d664be7 | tag | sgc | sgc | 32 | 0 |
| 778f0d0ed070 | tag | gcn | gcn | 32 | 0 |
| cb9f5f278599 | tag | gat | gat | 32 | 0 |
| 78bf04f01583 | tag | dropedge | dropedge | 32 | 0 |
| b750430d65c8 | tag | pairnorm | pairnorm | 32 | 0 |
| 7498851b5d6f | tag | appnp | appnp+gate b=1 | 32 | 0 |
| ea910d102867 | tag | gcnii | gcnii+gate b=1 | 32 | 0 |
| cd77764a9449 | tag | sgc | sgc+gate b=1 | 32 | 0 |
| fb51cacba17d | tag | gcn | gcn+gate b=1 | 32 | 0 |
| 8cebee875bcf | tag | nhdp | nhdp-published | 32 | 1 |
| 3eb29d501b5c | tag | nhdp | nhdp | 32 | 1 |
| 1fbeaf2537cc | tag | appnp | appnp+gate | 32 | 1 |
| 7a64b2efe48b | tag | gcnii | gcnii+gate | 32 | 1 |
| 982167452f76 | tag | sgc | sgc+gate | 32 | 1 |
| 7205672c04c1 | tag | gcn | gcn+gate | 32 | 1 |
| 646bc951cfe6 | tag | appnp | appnp+cosine | 32 | 1 |
| 6ee0a1a71abe | tag | gcnii | gcnii+cosine | 32 | 1 |
| c4d0bfc3ccfb | tag | sgc | sgc+cosine | 32 | 1 |
| d797ddfddf8c | tag | gcn | gcn+cosine | 32 | 1 |
| 57a3bd032d82 | tag | appnp | appnp | 32 | 1 |
| ff892348f585 | tag | gcnii | gcnii | 32 | 1 |
| 5d07a85cd9cd | tag | sgc | sgc | 32 | 1 |
| 52da6f67df33 | tag | gcn | gcn | 32 | 1 |
| a72dbfbcc7cd | tag | gat | gat | 32 | 1 |
| 008efca23585 | tag | dropedge | dropedge | 32 | 1 |
| f925e2849be9 | tag | pairnorm | pairnorm | 32 | 1 |
| 967ebd09e7a8 | tag | appnp | appnp+gate b=1 | 32 | 1 |
| 1c09ca952135 | tag | gcnii | gcnii+gate b=1 | 32 | 1 |
| fd081838a1c0 | tag | sgc | sgc+gate b=1 | 32 | 1 |
| 22128d6ed400 | tag | gcn | gcn+gate b=1 | 32 | 1 |
| 238a47309360 | tag | nhdp | nhdp-published | 32 | 2 |
| 8207945c64f4 | tag | nhdp | nhdp | 32 | 2 |
| 51a29e92d329 | tag | appnp | appnp+gate | 32 | 2 |
| f2a01686ffe0 | tag | gcnii | gcnii+gate | 32 | 2 |
| 2d07ddfb5ff0 | tag | sgc | sgc+gate | 32 | 2 |
| a49256f06f02 | tag | gcn | gcn+gate | 32 | 2 |
| 97437b9bd3a0 | tag | appnp | appnp+cosine | 32 | 2 |
| 463d7ac07819 | tag | gcnii | gcnii+cosine | 32 | 2 |
| 66ae65b4b5d8 | tag | sgc | sgc+cosine | 32 | 2 |
| 5ccad7eacf24 | tag | gcn | gcn+cosine | 32 | 2 |
| 8080685c1e77 | tag | appnp | appnp | 32 | 2 |
| 1101b897b98b | tag | gcnii | gcnii | 32 | 2 |
| e6128510103e | tag | sgc | sgc | 32 | 2 |
| c2f550de7785 | tag | gcn | gcn | 32 | 2 |
| 4160fd528802 | tag | gat | gat | 32 | 2 |
| 87452034dbdf | tag | dropedge | dropedge | 32 | 2 |
| ec8b6b1fddf7 | tag | pairnorm | pairnorm | 32 | 2 |
| 52b44b6bd748 | tag | appnp | appnp+gate b=1 | 32 | 2 |
| ea761c5243fd | tag | gcnii | gcnii+gate b=1 | 32 | 2 |
| cb59e3c850d4 | tag | sgc | sgc+gate b=1 | 32 | 2 |
| bd81148c3fb2 | tag | nhdp | nhdp-published | 32 | 3 |
| 067a13fce45f | tag | nhdp | nhdp | 32 | 3 |
| 2b8676342d2e | tag | appnp | appnp+gate | 32 | 3 |
| bd0b5b3c4bf5 | tag | gcnii | gcnii+gate | 32 | 3 |
| 5cdc465639e1 | tag | sgc | sgc+gate | 32 | 3 |
| 6ada2855ffe4 | tag | gcn | gcn+gate | 32 | 3 |
| 65982f708b60 | tag | appnp | appnp+cosine | 32 | 3 |
| 0eba53ae01b7 | tag | gcnii | gcnii+cosine | 32 | 3 |
| 4950a43ba516 | tag | sgc | sgc+cosine | 32 | 3 |
| 7aad4077b67a | tag | gcn | gcn+cosine | 32 | 3 |
| 6307f3a75a75 | tag | appnp | appnp | 32 | 3 |
| 48ed01caaf8d | tag | gcnii | gcnii | 32 | 3 |
| 13ec988df816 | tag | sgc | sgc | 32 | 3 |
| ba3ec96045c1 | tag | gcn | gcn | 32 | 3 |
| 755c43b9c5cd | tag | gat | gat | 32 | 3 |
| 756d4f1ef7e5 | tag | dropedge | dropedge | 32 | 3 |
| 4a1fbb619395 | tag | pairnorm | pairnorm | 32 | 3 |
| faa705fd47da | tag | appnp | appnp+gate b=1 | 32 | 3 |
| 8abab3362fcd | tag | gcnii | gcnii+gate b=1 | 32 | 3 |
| 742cbaa3969c | tag | sgc | sgc+gate b=1 | 32 | 3 |
| ccc54e1eab30 | tag | gcn | gcn+gate b=1 | 32 | 3 |
| 5a450eddf543 | tag | nhdp | nhdp-published | 32 | 4 |
| b025aead762a | tag | nhdp | nhdp | 32 | 4 |
| 493bb68ed280 | tag | appnp | appnp+gate | 32 | 4 |
| 29118cb02a63 | tag | gcnii | gcnii+gate | 32 | 4 |
| 3427012f36f7 | tag | sgc | sgc+gate | 32 | 4 |
| 02d7e9b9d66f | tag | gcn | gcn+gate | 32 | 4 |
| f1ab42a9a8cd | tag | appnp | appnp+cosine | 32 | 4 |
| 96bd3e8326b0 | tag | gcnii | gcnii+cosine | 32 | 4 |
| 8eb464f50ebd | tag | sgc | sgc+cosine | 32 | 4 |
| 32095cc1a68c | tag | gcn | gcn+cosine | 32 | 4 |
| b7598f86f847 | tag | appnp | appnp | 32 | 4 |
| 2c8dc54dac0f | tag | gcnii | gcnii | 32 | 4 |
| f8c982528815 | tag | sgc | sgc | 32 | 4 |
| e3b746f86dab | tag | gcn | gcn | 32 | 4 |
| 3ee77f861f58 | tag | gat | gat | 32 | 4 |
| 92741174a29e | tag | dropedge | dropedge | 32 | 4 |
| b8870571cbfc | tag | pairnorm | pairnorm | 32 | 4 |
| 40b65de58266 | tag | appnp | appnp+gate b=1 | 32 | 4 |
| 1e9cf3ee51d1 | tag | gcnii | gcnii+gate b=1 | 32 | 4 |
| a833e1f394b7 | tag | sgc | sgc+gate b=1 | 32 | 4 |
| 5a548981c71d | tag | gcn | gcn+gate b=1 | 32 | 4 |
| 1c6828d4fea3 | tag | nhdp | nhdp-published | 32 | 5 |
| 0db9f8870b8c | tag | nhdp | nhdp | 32 | 5 |
| df9f42a1f052 | tag | appnp | appnp+gate | 32 | 5 |
| 9b9944713c16 | tag | gcnii | gcnii+gate | 32 | 5 |
| fa8006f5dd13 | tag | sgc | sgc+gate | 32 | 5 |
| e4d00425939c | tag | gcn | gcn+gate | 32 | 5 |
| 0fb5d2ea9e4e | tag | appnp | appnp+cosine | 32 | 5 |
| 20504e11d707 | tag | gcnii | gcnii+cosine | 32 | 5 |
| 9ce2495d2a4a | tag | sgc | sgc+cosine | 32 | 5 |
| 8b26434ee254 | tag | gcn | gcn+cosine | 32 | 5 |
| d19757017f24 | tag | appnp | appnp | 32 | 5 |
| ed687cd32806 | tag | gcnii | gcnii | 32 | 5 |
| 09678ddbd91b | tag | sgc | sgc | 32 | 5 |
| 1e672aa85394 | tag | gcn | gcn | 32 | 5 |
| ab7225a0dcfe | tag | gat | gat | 32 | 5 |
| 4484968224ee | tag | dropedge | dropedge | 32 | 5 |
| 5acf3f0134ad | tag | pairnorm | pairnorm | 32 | 5 |
| 81bb5e41de3b | tag | appnp | appnp+gate b=1 | 32 | 5 |
| 193df18dac19 | tag | gcnii | gcnii+gate b=1 | 32 | 5 |
| 4b6f773dfa9e | tag | sgc | sgc+gate b=1 | 32 | 5 |
| c47b2da3c459 | tag | gcn | gcn+gate b=1 | 32 | 5 |
| fc5d11bb9987 | tag | nhdp | nhdp-published | 32 | 6 |
| 52275ead9e50 | tag | nhdp | nhdp | 32 | 6 |
| a694a5ef2c85 | tag | appnp | appnp+gate | 32 | 6 |
| 0f6e09d749b1 | tag | gcnii | gcnii+gate | 32 | 6 |
| db9d91b381d5 | tag | sgc | sgc+gate | 32 | 6 |
| d85271585ec8 | tag | gcn | gcn+gate | 32 | 6 |
| b9f8d3efd934 | tag | appnp | appnp+cosine | 32 | 6 |
| 11a91cb29b5a | tag | gcnii | gcnii+cosine | 32 | 6 |
| 6b8465075b02 | tag | sgc | sgc+cosine | 32 | 6 |
| 7606d021422d | tag | gcn | gcn+cosine | 32 | 6 |
| b3a3bab310bd | tag | appnp | appnp | 32 | 6 |
| 2d8890bbb320 | tag | sgc | sgc | 32 | 6 |
| 20f84a52b7a9 | tag | gcn | gcn | 32 | 6 |
| 9c81ce138261 | tag | gat | gat | 32 | 6 |
| f2792cbf564f | tag | dropedge | dropedge | 32 | 6 |
| 0721f494a1a6 | tag | pairnorm | pairnorm | 32 | 6 |
| 6e89a9fa547d | tag | appnp | appnp+gate b=1 | 32 | 6 |
| 6981f287b98e | tag | gcnii | gcnii+gate b=1 | 32 | 6 |
| a3d7ba1e8450 | tag | sgc | sgc+gate b=1 | 32 | 6 |
| 4a3f8a2128aa | tag | gcn | gcn+gate b=1 | 32 | 6 |
| d44e5eff599a | tag | nhdp | nhdp-published | 32 | 7 |
| 0fc0eded6fdb | tag | nhdp | nhdp | 32 | 7 |
| c60f87dba0c9 | tag | appnp | appnp+gate | 32 | 7 |
| d7d573a35a75 | tag | gcnii | gcnii+gate | 32 | 7 |
| f0facecdf921 | tag | sgc | sgc+gate | 32 | 7 |
| e87c79c16071 | tag | gcn | gcn+gate | 32 | 7 |
| 1ebb185480bf | tag | appnp | appnp+cosine | 32 | 7 |
| b91881486b52 | tag | gcnii | gcnii+cosine | 32 | 7 |
| 9b51d3157a29 | tag | sgc | sgc+cosine | 32 | 7 |
| 93d843c3acd6 | tag | gcn | gcn+cosine | 32 | 7 |
| 8212bc04193e | tag | appnp | appnp | 32 | 7 |
| 55ea34ecbf4f | tag | gcnii | gcnii | 32 | 7 |
| a2012acba20a | tag | sgc | sgc | 32 | 7 |
| e53aa31048ec | tag | gcn | gcn | 32 | 7 |
| 95b8f211645e | tag | gat | gat | 32 | 7 |
| ebd73db38ba0 | tag | dropedge | dropedge | 32 | 7 |
| f8f714b3661e | tag | pairnorm | pairnorm | 32 | 7 |
| d32d0b17d45d | tag | appnp | appnp+gate b=1 | 32 | 7 |
| a1098010d14d | tag | gcnii | gcnii+gate b=1 | 32 | 7 |
| 520a05c8815d | tag | sgc | sgc+gate b=1 | 32 | 7 |
| 98c143d63fcd | tag | gcn | gcn+gate b=1 | 32 | 7 |
| b74df108ee16 | tag | nhdp | nhdp-published | 32 | 8 |
| 237712f0b9d4 | tag | nhdp | nhdp | 32 | 8 |
| 7c615c0d9d1b | tag | appnp | appnp+gate | 32 | 8 |
| 7acf38b461ac | tag | gcnii | gcnii+gate | 32 | 8 |
| c97e4b78ce83 | tag | sgc | sgc+gate | 32 | 8 |
| cb9ce9c6a9a3 | tag | gcn | gcn+gate | 32 | 8 |
| e6e29889091d | tag | appnp | appnp+cosine | 32 | 8 |
| 235c0357ee65 | tag | gcnii | gcnii+cosine | 32 | 8 |
| b590e4f332f7 | tag | sgc | sgc+cosine | 32 | 8 |
| edcb00ba6897 | tag | gcn | gcn+cosine | 32 | 8 |
| 78c4613b2ad8 | tag | appnp | appnp | 32 | 8 |
| 51d1de27959d | tag | gcnii | gcnii | 32 | 8 |
| f14d811c1144 | tag | sgc | sgc | 32 | 8 |
| 63ab1f9bab64 | tag | gcn | gcn | 32 | 8 |
| 0d56e1be288f | tag | gat | gat | 32 | 8 |
| c305a92eec47 | tag | dropedge | dropedge | 32 | 8 |
| 22a3573ae72b | tag | pairnorm | pairnorm | 32 | 8 |
| 4e17fdbe7d97 | tag | appnp | appnp+gate b=1 | 32 | 8 |
| b23d089683e0 | tag | gcnii | gcnii+gate b=1 | 32 | 8 |
| 874efe94df1e | tag | sgc | sgc+gate b=1 | 32 | 8 |
| cd7b515a1763 | tag | gcn | gcn+gate b=1 | 32 | 8 |
| 2ea5d0a46f8d | tag | nhdp | nhdp-published | 32 | 9 |
| 4a40db4fe959 | tag | nhdp | nhdp | 32 | 9 |
| f1e9ebe71e48 | tag | appnp | appnp+gate | 32 | 9 |
| 5d99fa3df52a | tag | gcnii | gcnii+gate | 32 | 9 |
| 796f476e96bc | tag | sgc | sgc+gate | 32 | 9 |
| 31f2b6b3ecff | tag | gcn | gcn+gate | 32 | 9 |
| ddaacc86bc16 | tag | appnp | appnp+cosine | 32 | 9 |
| 75655a9a54d7 | tag | gcnii | gcnii+cosine | 32 | 9 |
| 93ce76a8c1cc | tag | sgc | sgc+cosine | 32 | 9 |
| b9422fd2dc83 | tag | gcn | gcn+cosine | 32 | 9 |
| c34b7d6d8242 | tag | appnp | appnp | 32 | 9 |
| b68fb40a1117 | tag | gcnii | gcnii | 32 | 9 |
| 22e8b61fa921 | tag | sgc | sgc | 32 | 9 |
| b93714d28616 | tag | gcn | gcn | 32 | 9 |
| a367efb4c1fd | tag | gat | gat | 32 | 9 |
| 6093c8f19eb7 | tag | dropedge | dropedge | 32 | 9 |
| 16f3372a5270 | tag | pairnorm | pairnorm | 32 | 9 |
| 2859c1e9e401 | tag | appnp | appnp+gate b=1 | 32 | 9 |
| 010dba16d453 | tag | gcnii | gcnii+gate b=1 | 32 | 9 |
| 9fe0bc52a42e | tag | sgc | sgc+gate b=1 | 32 | 9 |
| 80a10c96e25a | tag | gcn | gcn+gate b=1 | 32 | 9 |
