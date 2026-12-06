# variance

Sweep `configs/variance.toml`: 400 runs expected, 128 completed, 0 failed, 272 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 66270525eaf5bd3cbaf19a7238233ef6655d5546

## test: where the variance comes from

**Variance of test** (x100): ANOVA estimates of a two-way crossed random-effects model, split seed x initialisation seed, one run per pair. *Residual* holds the interaction and everything else that one run per pair cannot separate; *CPU share* is the part of the residual variance that lines up with the CPU model of the run (eta squared, F-test p-value).

| dataset / model / depth | split seeds x init seeds | sd | split | init | residual | CPU models | CPU share of the residual |
|---|---|---|---|---|---|---|---|
| citeseer / appnp / 2 | 2 x 3 | 4.97 | 98% | 0% | 2% (init < 0, set to 0) | 2 | 0.00 (p 0.94) |
| citeseer / appnp / 10 | 2 x 3 | 4.49 | 97% | 1% | 2% | 2 | 0.88 (p 0.0055) |
| citeseer / gat / 2 | 2 x 3 | 4.27 | 99% | 0% | 1% (init < 0, set to 0) | 2 | 0.46 (p 0.14) |
| citeseer / gat / 10 | 2 x 3 | 4.32 | 99% | 1% | 1% | 2 | 0.35 (p 0.22) |
| citeseer / gcn / 2 | 2 x 3 | 4.60 | 99% | 0% | 1% | 2 | 0.00 (p 1) |
| citeseer / gcn / 10 | 2 x 3 | 4.81 | 99% | 1% | 0% | 2 | 0.38 (p 0.19) |
| citeseer / nhdp / 2 | 2 x 3 | 2.66 | 94% | 4% | 2% | 2 | 0.33 (p 0.23) |
| citeseer / nhdp / 10 | 2 x 3 | 1.53 | 53% | 42% | 5% | 2 | 0.11 (p 0.51) |
| cora / appnp / 2 | 2 x 3 | 0.84 | 98% | 1% | 1% | 2 | 0.22 (p 0.35) |
| cora / appnp / 10 | 2 x 3 | 2.60 | 97% | 0% | 2% | 2 | 0.79 (p 0.017) |
| cora / gat / 2 | 2 x 3 | 2.70 | 96% | 0% | 4% (init < 0, set to 0) | 2 | 0.07 (p 0.62) |
| cora / gat / 10 | 2 x 3 | 2.20 | 94% | 5% | 1% | 2 | 0.79 (p 0.017) |
| cora / gcn / 2 | 2 x 3 | 1.69 | 94% | 0% | 6% | 2 | 0.51 (p 0.11) |
| cora / gcn / 10 | 2 x 3 | 1.55 | 79% | 15% | 6% | 2 | 0.89 (p 0.0048) |
| cora / nhdp / 2 | 2 x 3 | 0.88 | 12% | 0% | 88% (init < 0, set to 0) | 2 | 0.89 (p 0.0048) |
| cora / nhdp / 10 | 2 x 3 | 1.14 | 0% | 0% | 100% (split < 0, set to 0) (init < 0, set to 0) | 2 | 0.88 (p 0.0059) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| c655d310147b | cora | nhdp |  | 2 | 3 |
| f557d9820142 | cora | nhdp |  | 2 | 4 |
| 99abe71be335 | cora | nhdp |  | 2 | 0 |
| 8fcead0e6c17 | cora | nhdp |  | 2 | 1 |
| e09676f47645 | cora | nhdp |  | 2 | 2 |
| c30b213945f5 | cora | nhdp |  | 2 | 3 |
| 2ae276c4e2cb | cora | nhdp |  | 2 | 4 |
| 262db1565fc4 | cora | nhdp |  | 2 | 0 |
| e678c252c852 | cora | nhdp |  | 2 | 1 |
| 7c5f28205fc3 | cora | nhdp |  | 2 | 2 |
| 0b633f1a3f47 | cora | nhdp |  | 2 | 3 |
| 69fffd1d3eff | cora | nhdp |  | 2 | 4 |
| b2c250964d46 | cora | nhdp |  | 2 | 0 |
| 6d12d40d464d | cora | nhdp |  | 2 | 1 |
| eb6d728eb27b | cora | nhdp |  | 2 | 2 |
| db1b21dfcdbe | cora | nhdp |  | 2 | 3 |
| a7c4cf0ea480 | cora | nhdp |  | 2 | 4 |
| 379061720629 | cora | nhdp |  | 10 | 3 |
| 9bb48a6856ec | cora | nhdp |  | 10 | 4 |
| 57b4ac9fc0f7 | cora | nhdp |  | 10 | 0 |
| 71f24e611d12 | cora | nhdp |  | 10 | 1 |
| 93d51f7efd6b | cora | nhdp |  | 10 | 2 |
| 4b59ff16fab9 | cora | nhdp |  | 10 | 3 |
| 62bacf5c56a1 | cora | nhdp |  | 10 | 4 |
| 7fb4fab66e39 | cora | nhdp |  | 10 | 0 |
| 13c78a279b6a | cora | nhdp |  | 10 | 1 |
| a6ceafad0764 | cora | nhdp |  | 10 | 2 |
| 5ee2076fb88f | cora | nhdp |  | 10 | 3 |
| 7d758e77d501 | cora | nhdp |  | 10 | 4 |
| 2460ff2b7afa | cora | nhdp |  | 10 | 0 |
| 752379d9a0bb | cora | nhdp |  | 10 | 1 |
| 0c5cb01c549f | cora | nhdp |  | 10 | 2 |
| e48fd55d0c4b | cora | nhdp |  | 10 | 3 |
| 3d1aca471089 | cora | nhdp |  | 10 | 4 |
| 0d181bd90256 | cora | gcn |  | 2 | 3 |
| 3034aa94af93 | cora | gcn |  | 2 | 4 |
| 68ff9f3dc183 | cora | gcn |  | 2 | 0 |
| d55f8ae30791 | cora | gcn |  | 2 | 1 |
| b34eeaa38b7d | cora | gcn |  | 2 | 2 |
| 55f93d922399 | cora | gcn |  | 2 | 3 |
| 83c5284594db | cora | gcn |  | 2 | 4 |
| a9ede2dec469 | cora | gcn |  | 2 | 0 |
| d835f939f1dd | cora | gcn |  | 2 | 1 |
| b033a409255b | cora | gcn |  | 2 | 2 |
| 6f1b004321da | cora | gcn |  | 2 | 3 |
| 2eb34b69f22c | cora | gcn |  | 2 | 4 |
| 1aba06dc4ae0 | cora | gcn |  | 2 | 0 |
| 58352ef1efae | cora | gcn |  | 2 | 1 |
| b72853c10c8c | cora | gcn |  | 2 | 2 |
| 89e26d5fcbdf | cora | gcn |  | 2 | 3 |
| 772e53fb72be | cora | gcn |  | 2 | 4 |
| b9f696f9b7d1 | cora | gcn |  | 10 | 3 |
| ee5a274acf36 | cora | gcn |  | 10 | 4 |
| d758bbb90ace | cora | gcn |  | 10 | 0 |
| 7e110155a7da | cora | gcn |  | 10 | 1 |
| b81e0f776598 | cora | gcn |  | 10 | 2 |
| 8860f5a4a2ad | cora | gcn |  | 10 | 3 |
| e11c8695b9e1 | cora | gcn |  | 10 | 4 |
| ea1d568e6f81 | cora | gcn |  | 10 | 0 |
| 52af5aa6dffe | cora | gcn |  | 10 | 1 |
| 4eb0f3fe6419 | cora | gcn |  | 10 | 2 |
| 9b1d63e3ddcf | cora | gcn |  | 10 | 3 |
| 598c3551f27b | cora | gcn |  | 10 | 4 |
| 1b038e42344f | cora | gcn |  | 10 | 0 |
| 8457617b5b7d | cora | gcn |  | 10 | 1 |
| 0990618baf95 | cora | gcn |  | 10 | 2 |
| 610e3d47f8bd | cora | gcn |  | 10 | 3 |
| e563ea96a3b5 | cora | gcn |  | 10 | 4 |
| 73fe577062ea | cora | gat |  | 2 | 3 |
| 1c338e60256a | cora | gat |  | 2 | 4 |
| cc5d8a0c0d1f | cora | gat |  | 2 | 0 |
| 62c68158f4f1 | cora | gat |  | 2 | 1 |
| 922f733f9a19 | cora | gat |  | 2 | 2 |
| a1b5d76f191c | cora | gat |  | 2 | 3 |
| ec177904ddc7 | cora | gat |  | 2 | 4 |
| ef56c6a93648 | cora | gat |  | 2 | 0 |
| fecefe143026 | cora | gat |  | 2 | 1 |
| f939e160c271 | cora | gat |  | 2 | 2 |
| 5282d84ed712 | cora | gat |  | 2 | 3 |
| bf6f23986dc7 | cora | gat |  | 2 | 4 |
| 51651e0e3122 | cora | gat |  | 2 | 0 |
| 3941eefce3ba | cora | gat |  | 2 | 1 |
| eeaffdca8633 | cora | gat |  | 2 | 2 |
| 2db103043f70 | cora | gat |  | 2 | 3 |
| ff21b20f8a88 | cora | gat |  | 2 | 4 |
| d40fedbd756b | cora | gat |  | 10 | 3 |
| 7831e6e9dadb | cora | gat |  | 10 | 4 |
| 6d781d89e4dd | cora | gat |  | 10 | 0 |
| 65dc93f08b7c | cora | gat |  | 10 | 1 |
| 50edb0bf7fea | cora | gat |  | 10 | 2 |
| 9bb3706f3ee0 | cora | gat |  | 10 | 3 |
| 8814dd89d0e5 | cora | gat |  | 10 | 4 |
| 24070f4db230 | cora | gat |  | 10 | 0 |
| 713b2424774e | cora | gat |  | 10 | 1 |
| 1019a9589386 | cora | gat |  | 10 | 2 |
| 2aefd7529d5d | cora | gat |  | 10 | 3 |
| c01eef1ce508 | cora | gat |  | 10 | 4 |
| 60d562cd527b | cora | gat |  | 10 | 0 |
| 21ed066a4633 | cora | gat |  | 10 | 1 |
| d000aa101b13 | cora | gat |  | 10 | 2 |
| 659723eb593e | cora | gat |  | 10 | 3 |
| f7d31679796c | cora | gat |  | 10 | 4 |
| 71ff54a880e2 | cora | appnp |  | 2 | 3 |
| 2f98a1c6c610 | cora | appnp |  | 2 | 4 |
| 0410c639c663 | cora | appnp |  | 2 | 0 |
| f47ecf56213e | cora | appnp |  | 2 | 1 |
| a60396afbc90 | cora | appnp |  | 2 | 2 |
| 1d35eb35da3e | cora | appnp |  | 2 | 3 |
| 1c3a3391e686 | cora | appnp |  | 2 | 4 |
| b71534ca436a | cora | appnp |  | 2 | 0 |
| e2fe66dff931 | cora | appnp |  | 2 | 1 |
| d7299e0ea7e9 | cora | appnp |  | 2 | 2 |
| a9d904c066a7 | cora | appnp |  | 2 | 3 |
| 838bf2a6282d | cora | appnp |  | 2 | 4 |
| 4aeedfc2e546 | cora | appnp |  | 2 | 0 |
| 5ed5190e6605 | cora | appnp |  | 2 | 1 |
| cbe549d39006 | cora | appnp |  | 2 | 2 |
| 067fd6825a0e | cora | appnp |  | 2 | 3 |
| a365644aa872 | cora | appnp |  | 2 | 4 |
| 977fb270e0f6 | cora | appnp |  | 10 | 3 |
| d52c1519896e | cora | appnp |  | 10 | 4 |
| 84e4feb21e53 | cora | appnp |  | 10 | 0 |
| dc96ef08e3d3 | cora | appnp |  | 10 | 1 |
| 23c0e5449210 | cora | appnp |  | 10 | 2 |
| 4bb77c543efb | cora | appnp |  | 10 | 3 |
| 1b8ff3b71e57 | cora | appnp |  | 10 | 4 |
| 3b6c594a9556 | cora | appnp |  | 10 | 0 |
| ccba4c2e9568 | cora | appnp |  | 10 | 1 |
| 24295cf56ed1 | cora | appnp |  | 10 | 2 |
| 7269b9357dd6 | cora | appnp |  | 10 | 3 |
| f62899bad239 | cora | appnp |  | 10 | 4 |
| 52a1079ba093 | cora | appnp |  | 10 | 0 |
| 0e5bb305b4c0 | cora | appnp |  | 10 | 1 |
| 37e6b276ff32 | cora | appnp |  | 10 | 2 |
| 2a0ed0be4f78 | cora | appnp |  | 10 | 3 |
| 74257f2ea02f | cora | appnp |  | 10 | 4 |
| 4a1f61327f18 | citeseer | nhdp |  | 2 | 3 |
| 6feab08820e7 | citeseer | nhdp |  | 2 | 4 |
| c855ee97d6ba | citeseer | nhdp |  | 2 | 0 |
| 8562baf580bd | citeseer | nhdp |  | 2 | 1 |
| 09be2f165726 | citeseer | nhdp |  | 2 | 2 |
| a75a9fa20cc9 | citeseer | nhdp |  | 2 | 3 |
| 47c1b0eb1883 | citeseer | nhdp |  | 2 | 4 |
| c7aa8da3b383 | citeseer | nhdp |  | 2 | 0 |
| 476cf11e3368 | citeseer | nhdp |  | 2 | 1 |
| 4a3072627b73 | citeseer | nhdp |  | 2 | 2 |
| d4bc0073fc31 | citeseer | nhdp |  | 2 | 3 |
| 3ee8ad397539 | citeseer | nhdp |  | 2 | 4 |
| 1365827805cb | citeseer | nhdp |  | 2 | 0 |
| 5b0be33c691e | citeseer | nhdp |  | 2 | 1 |
| fc8ce9404411 | citeseer | nhdp |  | 2 | 2 |
| 8cafd2d78eca | citeseer | nhdp |  | 2 | 3 |
| 884cb46e97c4 | citeseer | nhdp |  | 2 | 4 |
| af7af5ef2d09 | citeseer | nhdp |  | 10 | 3 |
| 6195712a35e6 | citeseer | nhdp |  | 10 | 4 |
| 400362e02a2d | citeseer | nhdp |  | 10 | 0 |
| 54b34ad51888 | citeseer | nhdp |  | 10 | 1 |
| dc7006986980 | citeseer | nhdp |  | 10 | 2 |
| 5c144c3b34cd | citeseer | nhdp |  | 10 | 3 |
| 258b1ea8a50f | citeseer | nhdp |  | 10 | 4 |
| d063551a4c7d | citeseer | nhdp |  | 10 | 0 |
| ac2b5e00f336 | citeseer | nhdp |  | 10 | 1 |
| b8e848bcce59 | citeseer | nhdp |  | 10 | 2 |
| 34f2656c3e4b | citeseer | nhdp |  | 10 | 3 |
| 1935da64c835 | citeseer | nhdp |  | 10 | 4 |
| befb840d92bc | citeseer | nhdp |  | 10 | 0 |
| 232ec5922b8d | citeseer | nhdp |  | 10 | 1 |
| 83915ca2e30c | citeseer | nhdp |  | 10 | 2 |
| 28fe85eedff3 | citeseer | nhdp |  | 10 | 3 |
| 3c422ca95f9c | citeseer | nhdp |  | 10 | 4 |
| 252f2c259bc5 | citeseer | gcn |  | 2 | 3 |
| 4d5d012de021 | citeseer | gcn |  | 2 | 4 |
| d56e57275026 | citeseer | gcn |  | 2 | 0 |
| 553670a4bafb | citeseer | gcn |  | 2 | 1 |
| cb19a1c694dc | citeseer | gcn |  | 2 | 2 |
| 95d8d97c17e2 | citeseer | gcn |  | 2 | 3 |
| 79fd362794f6 | citeseer | gcn |  | 2 | 4 |
| f4eb342d0b70 | citeseer | gcn |  | 2 | 0 |
| a1317a999e35 | citeseer | gcn |  | 2 | 1 |
| 9365df893ef8 | citeseer | gcn |  | 2 | 2 |
| b6fd789ef813 | citeseer | gcn |  | 2 | 3 |
| 192c5af4c400 | citeseer | gcn |  | 2 | 4 |
| bd820c8df616 | citeseer | gcn |  | 2 | 0 |
| 5e5dfb926932 | citeseer | gcn |  | 2 | 1 |
| 12c099bb45ba | citeseer | gcn |  | 2 | 2 |
| 93f4294bdcc5 | citeseer | gcn |  | 2 | 3 |
| 36d62e553b78 | citeseer | gcn |  | 2 | 4 |
| b52df9d94d53 | citeseer | gcn |  | 10 | 3 |
| b29f37f50cba | citeseer | gcn |  | 10 | 4 |
| 4a05589c65e7 | citeseer | gcn |  | 10 | 0 |
| 484e1c5d7f30 | citeseer | gcn |  | 10 | 1 |
| 01ff87f22574 | citeseer | gcn |  | 10 | 2 |
| 0391973f17fe | citeseer | gcn |  | 10 | 3 |
| a9f1b156f3a4 | citeseer | gcn |  | 10 | 4 |
| 29d809fa032a | citeseer | gcn |  | 10 | 0 |
| 2c8ed628b981 | citeseer | gcn |  | 10 | 1 |
| 267f4d14c7f1 | citeseer | gcn |  | 10 | 2 |
| bfd776e2c989 | citeseer | gcn |  | 10 | 3 |
| 2cc2fc177cfc | citeseer | gcn |  | 10 | 4 |
| 5f2af1935fcb | citeseer | gcn |  | 10 | 0 |
| 7623a82eda2e | citeseer | gcn |  | 10 | 1 |
| eec5f4134b21 | citeseer | gcn |  | 10 | 2 |
| d3dd07330928 | citeseer | gcn |  | 10 | 3 |
| bba116eb31af | citeseer | gcn |  | 10 | 4 |
| a2cee0e756c3 | citeseer | gat |  | 2 | 3 |
| 8d2a943f342a | citeseer | gat |  | 2 | 4 |
| c53b92c6080b | citeseer | gat |  | 2 | 0 |
| a1a572d5db82 | citeseer | gat |  | 2 | 1 |
| b95805e3b580 | citeseer | gat |  | 2 | 2 |
| a4cab0147c85 | citeseer | gat |  | 2 | 3 |
| 49ca55d5f66c | citeseer | gat |  | 2 | 4 |
| 003b768011a6 | citeseer | gat |  | 2 | 0 |
| 6f3785f52c58 | citeseer | gat |  | 2 | 1 |
| 542977c72ffc | citeseer | gat |  | 2 | 2 |
| 598c9a1548df | citeseer | gat |  | 2 | 3 |
| b5b2e8c036f9 | citeseer | gat |  | 2 | 4 |
| 63e9b523b08d | citeseer | gat |  | 2 | 0 |
| 1b2e793c8c8f | citeseer | gat |  | 2 | 1 |
| 0498a4824d27 | citeseer | gat |  | 2 | 2 |
| 07716c68622d | citeseer | gat |  | 2 | 3 |
| 22da47737fac | citeseer | gat |  | 2 | 4 |
| 5700a0f97fe0 | citeseer | gat |  | 10 | 3 |
| 6b790da65738 | citeseer | gat |  | 10 | 4 |
| f60e3ebc0903 | citeseer | gat |  | 10 | 0 |
| 46c094562e16 | citeseer | gat |  | 10 | 1 |
| 620d0a7ce02c | citeseer | gat |  | 10 | 2 |
| e99aab81fc19 | citeseer | gat |  | 10 | 3 |
| 85b493ab5e29 | citeseer | gat |  | 10 | 4 |
| 95be91b0bf18 | citeseer | gat |  | 10 | 0 |
| 8b5cbe2a06f8 | citeseer | gat |  | 10 | 1 |
| 0ecd1adc7d4d | citeseer | gat |  | 10 | 2 |
| 103a1226cdaa | citeseer | gat |  | 10 | 3 |
| 14a0d214a04c | citeseer | gat |  | 10 | 4 |
| bee52ba79717 | citeseer | gat |  | 10 | 0 |
| 234394a88af3 | citeseer | gat |  | 10 | 1 |
| 5485e97b2709 | citeseer | gat |  | 10 | 2 |
| 785132660eb1 | citeseer | gat |  | 10 | 3 |
| e8c03aebf757 | citeseer | gat |  | 10 | 4 |
| 16d340bb8820 | citeseer | appnp |  | 2 | 3 |
| 40178fdfd1f0 | citeseer | appnp |  | 2 | 4 |
| 24e8b1e4323a | citeseer | appnp |  | 2 | 0 |
| 6e482ddd6c49 | citeseer | appnp |  | 2 | 1 |
| e4e288bb5621 | citeseer | appnp |  | 2 | 2 |
| 054ce797398f | citeseer | appnp |  | 2 | 3 |
| fcad22ee5a81 | citeseer | appnp |  | 2 | 4 |
| 38d364cc711c | citeseer | appnp |  | 2 | 0 |
| e99a4f600b4c | citeseer | appnp |  | 2 | 1 |
| 7c98d6c3e8e6 | citeseer | appnp |  | 2 | 2 |
| 52a282421ab3 | citeseer | appnp |  | 2 | 3 |
| 0b1016665949 | citeseer | appnp |  | 2 | 4 |
| 742defc52693 | citeseer | appnp |  | 2 | 0 |
| 2b99e63c66a5 | citeseer | appnp |  | 2 | 1 |
| f393b6ccf20a | citeseer | appnp |  | 2 | 2 |
| c462c17506f4 | citeseer | appnp |  | 2 | 3 |
| 96f432c74cc3 | citeseer | appnp |  | 2 | 4 |
| 5f97ad1a2f7f | citeseer | appnp |  | 10 | 3 |
| 66cc6cb85554 | citeseer | appnp |  | 10 | 4 |
| 7886bd7d55ff | citeseer | appnp |  | 10 | 0 |
| 33cdb0eb1eaf | citeseer | appnp |  | 10 | 1 |
| 6e4375bc28d3 | citeseer | appnp |  | 10 | 2 |
| 8caa28df0a6b | citeseer | appnp |  | 10 | 3 |
| 6448891e3bb1 | citeseer | appnp |  | 10 | 4 |
| c28a82f775e6 | citeseer | appnp |  | 10 | 0 |
| 76b0bc4daa78 | citeseer | appnp |  | 10 | 1 |
| 839830d35794 | citeseer | appnp |  | 10 | 2 |
| 8a126b10ac02 | citeseer | appnp |  | 10 | 3 |
| eadb9b108966 | citeseer | appnp |  | 10 | 4 |
| 351274b2c67e | citeseer | appnp |  | 10 | 0 |
| b25b2cd371ea | citeseer | appnp |  | 10 | 1 |
| 9eb8057f3159 | citeseer | appnp |  | 10 | 2 |
| ebf9c6dd8f5f | citeseer | appnp |  | 10 | 3 |
| 5cb8cb3efbbb | citeseer | appnp |  | 10 | 4 |
