# comm_reference

Sweep `configs/comm_reference.toml`: 90 runs expected, 15 completed, 0 failed, 75 missing.

Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.

Code commit(s) of the runs: 66270525eaf5bd3cbaf19a7238233ef6655d5546

## test (accuracy in %)

**test**

| tag | citeseer | computers | cora | photo | pubmed |
|---|---|---|---|---|---|
| gcn | 76.61 ± 8.98 (n=3) | 83.93 ± 2.68 (n=3) | 87.65 ± 1.48 (n=3) | 92.15 ± 1.33 (n=3) | 87.88 ± 1.14 (n=3) |

## systems.peak_rss_mb.max (peak resident memory of the largest rank in MB)

**systems.peak_rss_mb.max**

| tag | citeseer | computers | cora | photo | pubmed |
|---|---|---|---|---|---|
| gcn | 753.89 ± 1.89 (n=3) | 1053.61 ± 11.36 (n=3) | 612.22 ± 1.38 (n=3) | 806.95 ± 5.56 (n=3) | 758.67 ± 4.76 (n=3) |

## Missing runs

Not attempted, or stopped by the job's deadline.

| key | dataset | model | tag | depth | seed |
|---|---|---|---|---|---|
| ff03eea49fdb | cora | gat | gat | 2 | 0 |
| adb14a70e7f9 | cora | gcnii | gcnii | 2 | 0 |
| 5dc5ad85d525 | cora | nhdp | nhdp | 2 | 0 |
| fe3549a59722 | cora | nhdp | nhdp-nogate | 2 | 0 |
| cde88fdbd4a3 | cora | nhdp | nhdp-louvain | 2 | 0 |
| 5ec0996b57af | cora | gat | gat | 2 | 1 |
| 9b4a7319e324 | cora | gcnii | gcnii | 2 | 1 |
| f304cd4387ed | cora | nhdp | nhdp | 2 | 1 |
| 8ffaba5a7cd4 | cora | nhdp | nhdp-nogate | 2 | 1 |
| 3dd1d23083fd | cora | nhdp | nhdp-louvain | 2 | 1 |
| 7078212493a7 | cora | gat | gat | 2 | 2 |
| 26322a5f8ece | cora | gcnii | gcnii | 2 | 2 |
| 409e2f439abd | cora | nhdp | nhdp | 2 | 2 |
| f80a6d125a5b | cora | nhdp | nhdp-nogate | 2 | 2 |
| 632a12ff811e | cora | nhdp | nhdp-louvain | 2 | 2 |
| b8ce28ccd6ba | citeseer | gat | gat | 2 | 0 |
| 6e5c52035a96 | citeseer | gcnii | gcnii | 2 | 0 |
| ddf67b859d82 | citeseer | nhdp | nhdp | 2 | 0 |
| d703a9c34adc | citeseer | nhdp | nhdp-nogate | 2 | 0 |
| e6db2dfb7bea | citeseer | nhdp | nhdp-louvain | 2 | 0 |
| 8132e90fb563 | citeseer | gat | gat | 2 | 1 |
| 815d48f5ba5f | citeseer | gcnii | gcnii | 2 | 1 |
| 94c71151f33f | citeseer | nhdp | nhdp | 2 | 1 |
| e7219e75e9db | citeseer | nhdp | nhdp-nogate | 2 | 1 |
| 292d8e623fad | citeseer | nhdp | nhdp-louvain | 2 | 1 |
| 8c7cd71ac321 | citeseer | gat | gat | 2 | 2 |
| f468c413bb54 | citeseer | gcnii | gcnii | 2 | 2 |
| 28c6b092f02c | citeseer | nhdp | nhdp | 2 | 2 |
| 166b54e60def | citeseer | nhdp | nhdp-nogate | 2 | 2 |
| 0bb6e3393a2a | citeseer | nhdp | nhdp-louvain | 2 | 2 |
| 153ff23c493e | pubmed | gat | gat | 2 | 0 |
| 3b7c69520c87 | pubmed | gcnii | gcnii | 2 | 0 |
| 44e649844e6b | pubmed | nhdp | nhdp | 2 | 0 |
| f6b56d863d9b | pubmed | nhdp | nhdp-nogate | 2 | 0 |
| 47dfab150038 | pubmed | nhdp | nhdp-louvain | 2 | 0 |
| 32f587dc94d4 | pubmed | gat | gat | 2 | 1 |
| 58abc3adf8ef | pubmed | gcnii | gcnii | 2 | 1 |
| 6ff3ddef0f57 | pubmed | nhdp | nhdp | 2 | 1 |
| 2db4c5b5dd12 | pubmed | nhdp | nhdp-nogate | 2 | 1 |
| 78e0d6c10613 | pubmed | nhdp | nhdp-louvain | 2 | 1 |
| 349a33b378e4 | pubmed | gat | gat | 2 | 2 |
| 9c519635e51a | pubmed | gcnii | gcnii | 2 | 2 |
| 74a13769315e | pubmed | nhdp | nhdp | 2 | 2 |
| 1df91edcd383 | pubmed | nhdp | nhdp-nogate | 2 | 2 |
| d70116b56026 | pubmed | nhdp | nhdp-louvain | 2 | 2 |
| b68902c5772c | photo | gat | gat | 2 | 0 |
| 6df96ebb74b6 | photo | gcnii | gcnii | 2 | 0 |
| e9e33ed714b9 | photo | nhdp | nhdp | 2 | 0 |
| 329e24256ae3 | photo | nhdp | nhdp-nogate | 2 | 0 |
| 8d2de552a757 | photo | nhdp | nhdp-louvain | 2 | 0 |
| 1a48740dd7e4 | photo | gat | gat | 2 | 1 |
| fb0a3dcbae3c | photo | gcnii | gcnii | 2 | 1 |
| 675d8bebcea0 | photo | nhdp | nhdp | 2 | 1 |
| a4d09001bb4a | photo | nhdp | nhdp-nogate | 2 | 1 |
| 609d96ec41c1 | photo | nhdp | nhdp-louvain | 2 | 1 |
| 0d18eed90385 | photo | gat | gat | 2 | 2 |
| 0bfce6c9f175 | photo | gcnii | gcnii | 2 | 2 |
| 7b31c1fdc06c | photo | nhdp | nhdp | 2 | 2 |
| 0ad3b05b0ad5 | photo | nhdp | nhdp-nogate | 2 | 2 |
| 2cb4e839aa5b | photo | nhdp | nhdp-louvain | 2 | 2 |
| 9e31b8bfbb5e | computers | gat | gat | 2 | 0 |
| 8bd87def9672 | computers | gcnii | gcnii | 2 | 0 |
| 0601224615dd | computers | nhdp | nhdp | 2 | 0 |
| 60a8e969e2e4 | computers | nhdp | nhdp-nogate | 2 | 0 |
| 42045c116037 | computers | nhdp | nhdp-louvain | 2 | 0 |
| 1885e6f34764 | computers | gat | gat | 2 | 1 |
| 8825490349d8 | computers | gcnii | gcnii | 2 | 1 |
| 820cc053af18 | computers | nhdp | nhdp | 2 | 1 |
| e2041d64be99 | computers | nhdp | nhdp-nogate | 2 | 1 |
| 54a4afe58abc | computers | nhdp | nhdp-louvain | 2 | 1 |
| f16f400363df | computers | gat | gat | 2 | 2 |
| 8655e92d949a | computers | gcnii | gcnii | 2 | 2 |
| f28aea8354a1 | computers | nhdp | nhdp | 2 | 2 |
| 2eb12a6b3797 | computers | nhdp | nhdp-nogate | 2 | 2 |
| 4f569b140565 | computers | nhdp | nhdp-louvain | 2 | 2 |
