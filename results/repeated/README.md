# Published runs, repeated on GitHub

Reports of the [reproducibility workflow](../../.github/workflows/reproducibility.yml): published runs, drawn at random, were trained again from their recorded configuration and compared with their records (`python -m nhdp_gnn.repeat`). The workflow repeats another sample every Monday; its newest result is in the [Actions tab](https://github.com/VKHS/n-HDP-GNN/actions/workflows/reproducibility.yml), and this folder keeps the ones that the documents quote. [docs/REPRODUCING.md](../../docs/REPRODUCING.md#what-may-differ-on-another-machine-and-why) says why runs differ between machines.

## 24 December 2026

[Workflow run](https://github.com/VKHS/n-HDP-GNN/actions/runs/51555586702), commit `2cfccb0`, data in [2026-12-24.json](2026-12-24.json).

The same 96 runs had been repeated shortly before ([workflow run](https://github.com/VKHS/n-HDP-GNN/actions/runs/51552480191)), and that check ended as failed. Its rule asked for equal digits whenever the CPU model was the same. One of 15 such runs (a GCN on 100,000 nodes) gave the recorded score but other last digits. Its record comes from an AMD EPYC 9V74 without AVX-512; most machines of this model offer it, and the check did not look at that. The rule now asks for equal instruction sets too (see the example under *before and after changes that save memory*), and the check was repeated with it.

| | runs | exactly the recorded score | every digit of everything | median distance, points | mean difference, points | largest |
|---|---|---|---|---|---|---|
| all | 96 | 74 | 61 | 0.00 | +0.27 | +23.68 |
| n-HDP-GNN | 21 | 9 | 9 | 0.29 | +0.19 | +14.85 |
| the other models | 75 | 65 | 52 | 0.00 | +0.29 | +23.68 |
| runs on the CPU of their record | 7 | 7 | 7 | 0.00 | 0.00 | 0.00 |

**Reproduced.** Of 96 repeated runs, 74 gave exactly the recorded score and 61 agreed in every digit of everything they compute. Mean difference +0.27 points (95% interval ± 0.61), largest +23.68.

*Scatter*: the standard deviation of the recorded scores over the seeds of the same configuration, in points.

| from | run | recorded, % | repeated, % | points | scatter | |
|---|---|---|---|---|---|---|
| results/table1_ablation | cora full nhdp depth=2 seed=9 full-louvain-hard | 86.11 | 85.74 | -0.37 | 1.7 | other score; the record does not name its machine |
| examples/output | synthetic semi gcn depth=2 seed=1 gcn | 91.67 | 91.67 | 0 | 1.0 | identical in every digit |
| results/table5_clustering | citeseer full sgc depth=2 seed=3 | 75.30 | 75.30 | 0 | 1.7 | identical in every digit |
| results/table1_ablation | photo full nhdp depth=2 seed=5 full-gate-off | 66.45 | 81.29 | +14.85 | 10.3 | other score; the record does not name its machine |
| examples/output | synthetic semi gcnii depth=2 seed=3 gcnii | 92.19 | 92.19 | 0 | 1.2 | identical in every digit |
| results/table5_clustering | citeseer full gcnii depth=2 seed=4 | 77.71 | 77.71 | 0 | 1.6 | identical in every digit |
| results/table1_ablation | citeseer full nhdp depth=2 seed=3 nhdp-gnn | 69.58 | 69.58 | 0 | 2.2 | identical in every digit |
| examples/output | synthetic semi nhdp depth=2 seed=2 nhdp_gate_off | 92.71 | 92.71 | 0 | 1.4 | identical in every digit |
| results/table5_clustering | photo full nhdp depth=2 seed=3 | 88.36 | 88.23 | -0.13 | 5.2 | other score; the record does not name its machine |
| results/table1_ablation | citeseer full nhdp depth=2 seed=9 hdp-gnn | 69.73 | 69.73 | 0 | 1.6 | identical in every digit |
| examples/output | synthetic semi gcn depth=2 seed=3 gcn | 92.19 | 92.19 | 0 | 1.0 | identical in every digit |
| results/table5_clustering | cora full gcnii depth=2 seed=3 | 86.67 | 86.67 | 0 | 0.9 | identical in every digit |
| results/comm_reference | cora full gat depth=2 seed=0 gat | 88.70 | 88.70 | 0 | 1.3 | identical in every digit |
| results/comm_reference | computers full gcn depth=2 seed=1 gcn | 83.45 | 83.45 | 0 | 1.1 | identical in every digit |
| results/comm_reference | citeseer full gcnii depth=2 seed=0 gcnii | 71.54 | 71.54 | 0 | 3.1 | identical in every digit |
| results/comm_reference | citeseer full nhdp depth=2 seed=1 nhdp-louvain | 78.77 | 78.77 | 0 | 2.7 | identical in every digit |
| results/table3_semi | cora semi pairnorm depth=10 seed=8 | 70.30 | 70.30 | 0 | 2.7 | identical in every digit |
| results/tuned_search | cora full graphunet depth=10 seed=0 trial-11 | 87.41 | 87.78 | +0.37 |  | other score; another CPU model |
| results/table2_full | citeseer full appnp depth=2 seed=4 | 78.61 | 78.61 | 0 | 2.2 | identical in every digit |
| results/table4_scarce | citeseer scarce nhdp depth=20 seed=8 | 60.09 | 59.79 | -0.30 | 3.0 | other score; the record does not name its machine |
| results/table3_semi | pubmed semi appnp depth=20 seed=4 | 77.90 | 77.90 | 0 | 0.3 | identical in every digit |
| results/tuned_search | cora full gcn depth=2 seed=0 trial-10 | 88.33 | 88.33 | 0 |  | identical in every digit |
| results/table2_full | photo full gcnii depth=2 seed=7 | 93.46 | 93.39 | -0.07 | 0.6 | other score; the record does not name its machine |
| results/table4_scarce | pubmed scarce dropedge depth=10 seed=4 | 83.19 | 83.19 | 0 | 0.5 | identical in every digit |
| results/table3_semi | pubmed semi nhdp depth=30 seed=2 | 69.20 | 69.20 | 0 | 1.8 | identical in every digit |
| results/tuned_search | cora full sgc depth=30 seed=0 trial-20 | 44.63 | 44.63 | 0 |  | identical in every digit |
| results/table2_full | photo full dropedge depth=8 seed=9 | 90.19 | 90.19 | 0 | 0.4 | identical in every digit |
| results/table4_scarce | citeseer scarce gcn depth=20 seed=8 | 48.49 | 43.83 | -4.67 | 5.2 | other score; the record does not name its machine |
| results/table3_semi | pubmed semi gcnii depth=20 seed=9 | 79.80 | 79.80 | 0 | 0.6 | identical in every digit |
| results/tuned_search | pubmed full appnp depth=30 seed=0 trial-05 | 88.36 | 88.36 | 0 |  | identical in every digit |
| results/table2_full | citeseer full dropedge depth=10 seed=9 | 73.80 | 73.80 | 0 | 1.8 | identical in every digit |
| results/table4_scarce | citeseer scarce graphunet depth=8 seed=5 | 67.47 | 70.63 | +3.16 | 1.1 | other score; the record does not name its machine |
| results/variance | citeseer full appnp depth=2 seed=3 | 78.01 | 78.01 | 0 | 0.2 | same score; another CPU model |
| results/fig11_heads | cora full nhdp depth=10 seed=2 heads-2 | 83.52 | 79.26 | -4.26 | 1.7 | other score; the record does not name its machine |
| results/tuned_final | pubmed full gcnii depth=2 seed=3 tuned | 89.45 | 90.21 | +0.76 | 0.5 | other score; another CPU model |
| results/variance | citeseer full gat depth=10 seed=4 | 74.25 | 73.19 | -1.05 | 0.8 | other score; another CPU model |
| results/fig11_heads | citeseer full nhdp depth=10 seed=0 heads-14 | 69.13 | 65.96 | -3.16 | 1.2 | other score; the record does not name its machine |
| results/tuned_final | photo full dropedge depth=2 seed=0 tuned | 93.33 | 93.33 | 0 | 0.7 | same score; another CPU model |
| results/variance | citeseer full nhdp depth=2 seed=1 | 72.74 | 74.25 | +1.51 | 0.5 | other score; another CPU model |
| results/fig11_heads | citeseer full nhdp depth=10 seed=4 heads-2 | 67.62 | 67.62 | 0 | 3.2 | identical in every digit |
| results/tuned_final | photo full gat depth=30 seed=6 tuned | 47.35 | 71.03 | +23.68 | 9.5 | other score; another CPU model |
| results/variance | citeseer full nhdp depth=2 seed=2 | 71.23 | 70.93 | -0.30 | 0.7 | other score; another CPU model |
| results/fig11_heads | citeseer full nhdp depth=10 seed=2 heads-16 | 71.84 | 66.57 | -5.27 | 1.6 | other score; the record does not name its machine |
| results/tuned_final | pubmed full nhdp depth=2 seed=8 tuned | 87.09 | 87.62 | +0.53 | 0.6 | other score; another CPU model |
| results/comm_study | computers full nhdp depth=2 seed=2 nhdp-louvain | 90.15 | 90.44 | +0.29 | 0.4 | other score; another CPU model |
| results/comm_study | citeseer full gat depth=2 seed=1 gat-halo | 79.37 | 79.37 | 0 | 2.9 | identical in every digit |
| results/comm_study | computers full gcn depth=2 seed=1 gcn-halo | 84.18 | 84.22 | +0.04 | 0.9 | other score; another CPU model |
| results/comm_study | cora full gcnii depth=2 seed=1 gcnii-drop | 85.93 | 85.93 | 0 | 1.3 | identical in every digit |
| artifacts/tag/tuning | tag semi appnp depth=4 seed=900 appnp trial 06 | 73.65 | 73.65 | 0 |  | identical in every digit |
| artifacts/tag/communities | tag+community_size=30 semi gcn depth=2 seed=5 gcn+cosine | 86.61 | 86.61 | 0 | 0.4 | identical in every digit |
| artifacts/tag/labels | tag semi gcn depth=2 seed=7 gcn+gate | 87.99 | 87.99 | 0 | 1.4 | identical in every digit |
| artifacts/tag/reference | tag semi gcnii depth=16 seed=5 gcnii+gate | 81.53 | 81.53 | 0 | 1.3 | identical in every digit |
| artifacts/tag/depth | tag semi sgc depth=8 seed=7 sgc | 71.06 | 71.06 | 0 | 2.6 | identical in every digit |
| artifacts/tag/imbalance | tag+imbalance=1 scarce nhdp depth=2 seed=3 nhdp | 81.00 | 81.00 | 0 | 1.7 | identical in every digit |
| artifacts/tag/mixing | tag+a0=1 semi mlp depth=2 seed=6 mlp | 58.05 | 58.05 | 0 | 0.8 | identical in every digit |
| artifacts/tag/topics | tag+topics_per_class=2 semi nhdp depth=2 seed=1 nhdp | 84.33 | 84.33 | 0 | 1.3 | identical in every digit |
| artifacts/tag/design | tag semi nhdp depth=8 seed=1 depth-8 | 79.26 | 79.26 | 0 | 2.0 | identical in every digit |
| artifacts/tag/text | tag+words=200 semi sgc depth=4 seed=4 sgc+gate | 91.72 | 91.72 | 0 | 1.3 | identical in every digit |
| artifacts/tag/calibration | tag+on_topic=0.24 semi gcn depth=2 seed=992 | 74.30 | 74.30 | 0 | 3.2 | identical in every digit |
| artifacts/tag/noise | tag+noise=0.4 semi sgc depth=4 seed=1 sgc+gate | 66.68 | 66.68 | 0 | 2.2 | same score; another CPU model |
| artifacts/tag/development | tag+noise=0.4 semi probe depth=2 seed=901 n-HDP from DP | 75.62 | 75.62 | 0 |  | identical in every digit |
| artifacts/tag/probe | tag+topics_per_class=8 semi probe depth=2 seed=9 cosine | 79.53 | 79.53 | 0 | 1.6 | identical in every digit |
| artifacts/tag/machines | tag semi gcnii depth=16 seed=3 gcnii+gate drop | 83.17 | 83.17 | 0 | 1.1 | same score; another CPU model |
| artifacts/tag/real | pubmed semi gcnii depth=2 seed=4 gcnii+gate 1 | 73.40 | 73.10 | -0.30 | 0.7 | other score; another CPU model |
| artifacts/tag/depth | tag semi appnp depth=2 seed=2 appnp+gate b=1 | 80.20 | 80.20 | 0 | 1.3 | identical in every digit |
| artifacts/tag/imbalance | tag+imbalance=10 scarce appnp depth=8 seed=1 appnp+gate | 87.32 | 87.32 | 0 | 1.6 | same score; another CPU model |
| artifacts/tag/mixing | tag+a0=3 semi mlp depth=2 seed=6 mlp | 56.81 | 56.81 | 0 | 1.4 | identical in every digit |
| artifacts/tag/topics | tag+topics_per_class=2 semi sgc depth=4 seed=3 sgc+cosine | 84.30 | 84.30 | 0 | 1.1 | identical in every digit |
| artifacts/tag/design | tag+noise=0.4 semi nhdp depth=2 seed=7 one-head | 64.68 | 65.21 | +0.53 | 1.4 | other score; another CPU model |
| artifacts/tag/text | tag+words=25 semi mlp depth=2 seed=5 mlp | 38.49 | 38.49 | 0 | 1.4 | identical in every digit |
| artifacts/tag/calibration | tag semi mlp depth=2 seed=990 | 56.39 | 56.39 | 0 | 0.7 | identical in every digit |
| artifacts/tag/noise | tag+noise=0.8 semi gcn depth=2 seed=5 gcn+cosine | 52.64 | 52.64 | 0 | 1.5 | identical in every digit |
| artifacts/tag/scale | tag+nodes=100000 semi gcn depth=2 seed=2 gcn+gate | 89.64 | 89.64 | 0 | 0.5 | same score; another CPU model |
| artifacts/tag/tuning | tag semi gcn depth=4 seed=900 gcn trial 06 | 76.15 | 76.15 | 0 |  | identical in every digit |
| artifacts/tag/communities | tag+community_size=300 semi appnp depth=8 seed=9 appnp+cosine | 76.80 | 76.80 | 0 | 2.5 | identical in every digit |
| artifacts/tag/labels | tag semi sgc depth=4 seed=1 sgc+cosine | 82.78 | 82.78 | 0 | 1.8 | identical in every digit |
| artifacts/tag/real | pubmed+noise=0.2 semi gcnii depth=2 seed=3 gcnii+cosine | 75.90 | 75.90 | 0 | 0.7 | identical in every digit |
| artifacts/tag/probe | tag+a0=10 semi probe depth=2 seed=9 HDP | 67.54 | 67.54 | 0 | 1.4 | same score; another CPU model |
| artifacts/tag/development | tag+noise=0.4 semi probe depth=2 seed=900 n-HDP | 77.42 | 77.42 | 0 |  | identical in every digit |
| artifacts/tag/machines | tag semi gcn depth=2 seed=3 gcn halo | 80.82 | 80.82 | 0 | 1.9 | identical in every digit |
| artifacts/tag/probe | tag+noise=0.2 semi probe depth=2 seed=8 n-HDP | 81.90 | 81.90 | 0 | 1.4 | same score; another CPU model |
| artifacts/tag/development | tag semi probe depth=2 seed=900 n-HDP from DP | 87.22 | 87.22 | 0 |  | same score; another CPU model |
| artifacts/tag/text | tag+words=10 semi sgc depth=4 seed=9 sgc+gate | 41.93 | 41.93 | 0 | 2.9 | same score; another CPU model |
| artifacts/tag/calibration | tag+on_topic=0.24 semi mlp depth=2 seed=992 | 48.27 | 48.27 | 0 | 1.7 | same score; another CPU model |
| artifacts/tag/noise | tag+noise=0.8 semi appnp depth=8 seed=1 appnp | 55.19 | 55.19 | 0 | 1.4 | identical in every digit |
| artifacts/tag/scale | tag+nodes=50000 semi appnp depth=8 seed=0 appnp | 87.56 | 87.56 | 0 | 0.6 | identical in every digit |
| artifacts/tag/tuning | tag semi appnp depth=8 seed=901 appnp+cosine trial 11 | 72.64 | 72.64 | 0 |  | identical in every digit |
| artifacts/tag/communities | tag+community_size=10 semi gcnii depth=16 seed=6 gcnii+cosine | 83.65 | 83.65 | 0 | 1.3 | identical in every digit |
| artifacts/tag/labels | tag semi appnp depth=8 seed=9 appnp+gate | 88.22 | 88.22 | 0 | 1.2 | same score; another CPU model |
| artifacts/tag/reference | tag semi appnp depth=8 seed=8 appnp+cosine | 84.40 | 84.40 | 0 | 1.5 | identical in every digit |
| artifacts/tag/depth | tag semi sgc depth=8 seed=0 sgc+gate | 80.78 | 80.78 | 0 | 2.1 | same score; another CPU model |
| artifacts/tag/imbalance | tag+imbalance=30 scarce appnp depth=8 seed=7 appnp+cosine | 84.25 | 84.25 | 0 | 1.1 | identical in every digit |
| artifacts/tag/mixing | tag+a0=3 semi gcnii depth=16 seed=6 gcnii+cosine | 68.74 | 68.74 | 0 | 1.5 | identical in every digit |
| artifacts/tag/topics | tag+topics_per_class=1 semi gat depth=2 seed=2 gat | 87.50 | 87.50 | 0 | 0.8 | identical in every digit |
| artifacts/tag/machines | tag semi gcnii depth=8 seed=3 gcnii drop | 80.12 | 79.86 | -0.25 | 1.8 | other score; another CPU model |
| artifacts/tag/real | pubmed+noise=0.2 semi probe depth=2 seed=5 Louvain | 73.40 | 73.40 | 0 | 1.2 | identical in every digit |

CPU models of the records: not recorded (24), AMD EPYC 9V74 80-Core Processor (21), AMD EPYC 7763 64-Core Processor (17), Intel(R) Xeon(R) 6975P-C (12), AMD EPYC 9V45 96-Core Processor (10), INTEL(R) XEON(R) PLATINUM 8573C (8), Intel(R) Xeon(R) 6973P-C (2), Intel(R) Xeon(R) Platinum 8370C CPU @ 2.80GHz (2). Of the repeated runs: AMD EPYC 9V45 96-Core Processor (48), Intel(R) Xeon(R) 6975P-C (32), Intel(R) Xeon(R) 6973P-C (16).

Not in the draw: 2,307 runs longer than 15 minutes, 942 runs for more processes than this machine has cores, 13 runs without a recorded time.

## 24 December 2026: before and after changes that save memory

Workflow runs [1](https://github.com/VKHS/n-HDP-GNN/actions/runs/51529605234), [2](https://github.com/VKHS/n-HDP-GNN/actions/runs/51529601291), [3](https://github.com/VKHS/n-HDP-GNN/actions/runs/51550733422), [4](https://github.com/VKHS/n-HDP-GNN/actions/runs/51550736841), commits `36e7ddb`, `cde04b2`, data in [2026-12-24-memory.json](2026-12-24-memory.json).

Not a random draw: the 54 runs of SGC and of the published n-HDP-GNN on graphs of 50,000 to 200,000 nodes and on three graphs of the reference, trained again after changes that only save memory. In between, SGC began to propagate its features in blocks of columns, an auxiliary table is freed before the backward pass, and the partitioner no longer keeps one array per component of the graph. *Recorded* is the first run; *repeated* is the second one, which is the one in [artifacts/tag](../../artifacts/tag/README.md).

The run `tag+nodes=50000 semi sgc depth=4 seed=2 sgc+gate` shows why a CPU model is not enough to name a machine. It ran twice on an AMD EPYC 9V74, first where the cloud hides AVX-512 and then where it does not. The scores agree, but the ELBO differs in its last digit (−2099359.3766764416 and −2099359.376676441). On a third machine, OpenBLAS's Haswell kernel gave exactly the first number and its SkylakeX kernel another one. All runs that met the same CPU with the same instruction sets agree in every digit.

| | runs | exactly the recorded score | every digit of everything | median distance, points | mean difference, points | largest |
|---|---|---|---|---|---|---|
| all | 54 | 42 | 32 | 0.00 | +0.03 | +1.25 |
| n-HDP-GNN | 21 | 9 | 9 | 0.18 | +0.08 | +1.25 |
| the other models | 33 | 33 | 23 | 0.00 | 0.00 | 0.00 |
| runs on the CPU of their record | 10 | 10 | 10 | 0.00 | 0.00 | 0.00 |

**Reproduced.** Of 54 repeated runs, 42 gave exactly the recorded score and 32 agreed in every digit of everything they compute. Mean difference +0.03 points (95% interval ± 0.07), largest +1.25.

*Scatter*: the standard deviation of the recorded scores over the seeds of the same configuration, in points.

| from | run | recorded, % | repeated, % | points | scatter | |
|---|---|---|---|---|---|---|
| artifacts/tag/reference | tag semi nhdp depth=2 seed=0 nhdp-published | 76.66 | 76.66 | 0 | 1.5 | identical in every digit |
| artifacts/tag/reference | tag semi nhdp depth=2 seed=1 nhdp-published | 77.58 | 77.58 | 0 | 1.5 | identical in every digit |
| artifacts/tag/reference | tag semi nhdp depth=2 seed=2 nhdp-published | 77.94 | 77.94 | 0 | 1.5 | identical in every digit |
| artifacts/tag/reference | tag semi sgc depth=2 seed=0 sgc | 76.11 | 76.11 | 0 | 2.6 | identical in every digit |
| artifacts/tag/reference | tag semi sgc depth=2 seed=1 sgc | 74.21 | 74.21 | 0 | 2.6 | identical in every digit |
| artifacts/tag/reference | tag semi sgc depth=2 seed=2 sgc | 79.07 | 79.07 | 0 | 2.6 | identical in every digit |
| artifacts/tag/reference | tag semi sgc depth=4 seed=0 sgc+cosine | 79.21 | 79.21 | 0 | 2.4 | identical in every digit |
| artifacts/tag/reference | tag semi sgc depth=4 seed=0 sgc+gate | 80.63 | 80.63 | 0 | 1.8 | same score; another CPU model |
| artifacts/tag/reference | tag semi sgc depth=4 seed=1 sgc+cosine | 78.36 | 78.36 | 0 | 2.4 | identical in every digit |
| artifacts/tag/reference | tag semi sgc depth=4 seed=1 sgc+gate | 79.73 | 79.73 | 0 | 1.8 | same score; another CPU model |
| artifacts/tag/reference | tag semi sgc depth=4 seed=2 sgc+cosine | 82.85 | 82.85 | 0 | 2.4 | identical in every digit |
| artifacts/tag/reference | tag semi sgc depth=4 seed=2 sgc+gate | 84.25 | 84.25 | 0 | 1.8 | same score; another CPU model |
| artifacts/tag/scale | tag+nodes=100000 semi nhdp depth=2 seed=0 nhdp-published | 80.01 | 80.43 | +0.42 | 1.8 | other score; another CPU model |
| artifacts/tag/scale | tag+nodes=100000 semi nhdp depth=2 seed=0 nhdp-published 8 parts | 79.53 | 79.84 | +0.30 | 1.3 | other score; another CPU model |
| artifacts/tag/scale | tag+nodes=100000 semi nhdp depth=2 seed=1 nhdp-published | 78.86 | 78.86 | 0 | 1.8 | identical in every digit |
| artifacts/tag/scale | tag+nodes=100000 semi nhdp depth=2 seed=1 nhdp-published 8 parts | 78.38 | 78.38 | +0.00 | 1.3 | other score; another CPU model |
| artifacts/tag/scale | tag+nodes=100000 semi nhdp depth=2 seed=2 nhdp-published | 82.41 | 82.15 | -0.27 | 1.8 | other score; another CPU model |
| artifacts/tag/scale | tag+nodes=100000 semi nhdp depth=2 seed=2 nhdp-published 8 parts | 80.95 | 81.13 | +0.18 | 1.3 | other score; another CPU model |
| artifacts/tag/scale | tag+nodes=100000 semi sgc depth=2 seed=0 sgc | 82.42 | 82.42 | 0 | 1.8 | identical in every digit |
| artifacts/tag/scale | tag+nodes=100000 semi sgc depth=2 seed=1 sgc | 80.20 | 80.20 | 0 | 1.8 | identical in every digit |
| artifacts/tag/scale | tag+nodes=100000 semi sgc depth=2 seed=2 sgc | 83.67 | 83.67 | 0 | 1.8 | identical in every digit |
| artifacts/tag/scale | tag+nodes=100000 semi sgc depth=4 seed=0 sgc+cosine | 84.80 | 84.80 | 0 | 1.4 | identical in every digit |
| artifacts/tag/scale | tag+nodes=100000 semi sgc depth=4 seed=0 sgc+gate | 86.41 | 86.41 | 0 | 1.6 | identical in every digit |
| artifacts/tag/scale | tag+nodes=100000 semi sgc depth=4 seed=1 sgc+cosine | 83.29 | 83.29 | 0 | 1.4 | identical in every digit |
| artifacts/tag/scale | tag+nodes=100000 semi sgc depth=4 seed=1 sgc+gate | 84.74 | 84.74 | 0 | 1.6 | identical in every digit |
| artifacts/tag/scale | tag+nodes=100000 semi sgc depth=4 seed=2 sgc+cosine | 86.09 | 86.09 | 0 | 1.4 | identical in every digit |
| artifacts/tag/scale | tag+nodes=100000 semi sgc depth=4 seed=2 sgc+gate | 87.87 | 87.87 | 0 | 1.6 | same score; another CPU model |
| artifacts/tag/scale | tag+nodes=200000 semi nhdp depth=2 seed=0 nhdp-published | 80.24 | 79.96 | -0.28 | 0.3 | other score; another CPU model |
| artifacts/tag/scale | tag+nodes=200000 semi nhdp depth=2 seed=0 nhdp-published 8 parts | 78.43 | 78.65 | +0.22 | 0.6 | other score; another CPU model |
| artifacts/tag/scale | tag+nodes=200000 semi nhdp depth=2 seed=1 nhdp-published | 80.34 | 80.34 | 0 | 0.3 | identical in every digit |
| artifacts/tag/scale | tag+nodes=200000 semi nhdp depth=2 seed=1 nhdp-published 8 parts | 79.24 | 79.49 | +0.25 | 0.6 | other score; another CPU model |
| artifacts/tag/scale | tag+nodes=200000 semi nhdp depth=2 seed=2 nhdp-published | 79.70 | 78.73 | -0.96 | 0.3 | other score; another CPU model |
| artifacts/tag/scale | tag+nodes=200000 semi nhdp depth=2 seed=2 nhdp-published 8 parts | 79.61 | 79.61 | 0 | 0.6 | identical in every digit |
| artifacts/tag/scale | tag+nodes=200000 semi sgc depth=2 seed=0 sgc | 82.12 | 82.12 | 0 | 0.3 | identical in every digit |
| artifacts/tag/scale | tag+nodes=200000 semi sgc depth=2 seed=1 sgc | 81.61 | 81.61 | 0 | 0.3 | identical in every digit |
| artifacts/tag/scale | tag+nodes=200000 semi sgc depth=2 seed=2 sgc | 81.71 | 81.71 | 0 | 0.3 | identical in every digit |
| artifacts/tag/scale | tag+nodes=200000 semi sgc depth=4 seed=0 sgc+gate | 86.04 | 86.04 | 0 | 0.2 | same score; another CPU model |
| artifacts/tag/scale | tag+nodes=200000 semi sgc depth=4 seed=1 sgc+gate | 86.24 | 86.24 | 0 | 0.2 | same score; another CPU model |
| artifacts/tag/scale | tag+nodes=200000 semi sgc depth=4 seed=2 sgc+gate | 86.34 | 86.34 | 0 | 0.2 | same score; another CPU model |
| artifacts/tag/scale | tag+nodes=50000 semi nhdp depth=2 seed=0 nhdp-published | 77.08 | 78.33 | +1.25 | 1.2 | other score; another CPU model |
| artifacts/tag/scale | tag+nodes=50000 semi nhdp depth=2 seed=0 nhdp-published 8 parts | 75.73 | 75.73 | 0 | 1.1 | identical in every digit |
| artifacts/tag/scale | tag+nodes=50000 semi nhdp depth=2 seed=1 nhdp-published | 78.47 | 78.77 | +0.30 | 1.2 | other score; another CPU model |
| artifacts/tag/scale | tag+nodes=50000 semi nhdp depth=2 seed=1 nhdp-published 8 parts | 76.97 | 77.24 | +0.27 | 1.1 | other score; another CPU model |
| artifacts/tag/scale | tag+nodes=50000 semi nhdp depth=2 seed=2 nhdp-published | 79.55 | 79.55 | 0 | 1.2 | identical in every digit |
| artifacts/tag/scale | tag+nodes=50000 semi nhdp depth=2 seed=2 nhdp-published 8 parts | 77.84 | 77.84 | 0 | 1.1 | identical in every digit |
| artifacts/tag/scale | tag+nodes=50000 semi sgc depth=2 seed=0 sgc | 78.67 | 78.67 | 0 | 1.8 | identical in every digit |
| artifacts/tag/scale | tag+nodes=50000 semi sgc depth=2 seed=1 sgc | 79.09 | 79.09 | 0 | 1.8 | identical in every digit |
| artifacts/tag/scale | tag+nodes=50000 semi sgc depth=2 seed=2 sgc | 81.99 | 81.99 | 0 | 1.8 | identical in every digit |
| artifacts/tag/scale | tag+nodes=50000 semi sgc depth=4 seed=0 sgc+cosine | 81.77 | 81.77 | 0 | 1.4 | identical in every digit |
| artifacts/tag/scale | tag+nodes=50000 semi sgc depth=4 seed=0 sgc+gate | 84.20 | 84.20 | 0 | 1.1 | same score; another CPU model |
| artifacts/tag/scale | tag+nodes=50000 semi sgc depth=4 seed=1 sgc+cosine | 82.01 | 82.01 | 0 | 1.4 | identical in every digit |
| artifacts/tag/scale | tag+nodes=50000 semi sgc depth=4 seed=1 sgc+gate | 84.02 | 84.02 | 0 | 1.1 | same score; another CPU model |
| artifacts/tag/scale | tag+nodes=50000 semi sgc depth=4 seed=2 sgc+cosine | 84.38 | 84.38 | 0 | 1.4 | identical in every digit |
| artifacts/tag/scale | tag+nodes=50000 semi sgc depth=4 seed=2 sgc+gate | 86.08 | 86.08 | 0 | 1.1 | same score; the same CPU model with other instruction sets |

CPU models of the records: AMD EPYC 9V74 80-Core Processor (17), INTEL(R) XEON(R) PLATINUM 8573C (12), AMD EPYC 9V45 96-Core Processor (11), AMD EPYC 7763 64-Core Processor (6), Intel(R) Xeon(R) 6973P-C (4), Intel(R) Xeon(R) 6975P-C (3), Intel(R) Xeon(R) Platinum 8370C CPU @ 2.80GHz (1). Of the repeated runs: Intel(R) Xeon(R) 6973P-C (12), AMD EPYC 7763 64-Core Processor (10), AMD EPYC 9V74 80-Core Processor (10), INTEL(R) XEON(R) PLATINUM 8573C (8), Intel(R) Xeon(R) 6975P-C (7), Intel(R) Xeon(R) Platinum 8370C CPU @ 2.80GHz (5), AMD EPYC 9V45 96-Core Processor (2).

## 23 December 2026

[Workflow run](https://github.com/VKHS/n-HDP-GNN/actions/runs/51410826571), commit `c4bcf35`, data in [2026-12-23.json](2026-12-23.json).

| | runs | exactly the recorded score | every digit of everything | median distance, points | mean difference, points | largest |
|---|---|---|---|---|---|---|
| all | 96 | 57 | 38 | 0.00 | −0.02 | −9.55 |
| n-HDP-GNN | 40 | 19 | 15 | 0.18 | −0.09 | −9.55 |
| the other models | 56 | 38 | 23 | 0.00 | +0.03 | +2.49 |
| runs on the CPU of their record | 8 | 8 | 8 | 0.00 | 0.00 | 0.00 |

**Reproduced.** Of 96 repeated runs, 57 gave exactly the recorded score and 38 agreed in every digit of everything they compute. Mean difference -0.02 points (95% interval ± 0.25), largest -9.55.

*Scatter*: the standard deviation of the recorded scores over the seeds of the same configuration, in points.

| from | run | recorded, % | repeated, % | points | scatter | |
|---|---|---|---|---|---|---|
| results/table2_full | citeseer full gat depth=4 seed=0 | 70.03 | 70.03 | 0 | 2.7 | same score; the record does not name its machine |
| results/table2_full | cora full dropedge depth=2 seed=9 | 87.78 | 87.78 | 0 | 1.0 | same score; the record does not name its machine |
| results/table2_full | citeseer full arma depth=2 seed=5 | 78.31 | 78.31 | 0 | 1.5 | same score; the record does not name its machine |
| results/table2_full | photo full nhdp depth=8 seed=3 | 86.27 | 88.49 | +2.22 | 5.2 | other score; the record does not name its machine |
| results/table2_full | pubmed full gat depth=20 seed=1 | 40.10 | 40.10 | 0 | 15.5 | identical in every digit |
| results/table2_full | cora full pairnorm depth=8 seed=2 | 85.56 | 85.37 | -0.19 | 1.8 | other score; the record does not name its machine |
| results/table2_full | cora full dropedge depth=8 seed=0 | 86.48 | 85.74 | -0.74 | 1.4 | other score; the record does not name its machine |
| results/table2_full | citeseer full nhdp depth=2 seed=2 | 71.23 | 70.93 | -0.30 | 1.9 | other score; the record does not name its machine |
| results/comm_reference | photo full nhdp depth=2 seed=1 nhdp-nogate | 94.51 | 94.51 | 0 | 0.5 | same score; another CPU model and other versions |
| results/comm_reference | citeseer full nhdp depth=2 seed=0 nhdp-nogate | 72.74 | 72.59 | -0.15 | 2.9 | other score; another CPU model and other versions |
| results/comm_reference | pubmed full gcn depth=2 seed=0 gcn | 87.83 | 87.83 | 0 | 0.5 | identical in every digit |
| results/comm_reference | pubmed full nhdp depth=2 seed=2 nhdp | 88.05 | 88.05 | 0 | 0.1 | identical in every digit |
| results/comm_reference | computers full nhdp depth=2 seed=0 nhdp | 87.64 | 87.64 | 0 | 0.3 | identical in every digit |
| results/comm_reference | pubmed full gcnii depth=2 seed=0 gcnii | 88.99 | 89.30 | +0.30 | 0.5 | other score; another CPU model and other versions |
| results/comm_reference | citeseer full nhdp depth=2 seed=0 nhdp-louvain | 73.64 | 73.64 | 0 | 2.7 | identical in every digit |
| results/comm_reference | citeseer full nhdp depth=2 seed=1 nhdp-nogate | 78.16 | 78.16 | 0 | 2.9 | same score; another CPU model and other versions |
| results/table3_semi | citeseer semi gcnii depth=2 seed=8 | 63.60 | 63.60 | 0 | 2.0 | identical in every digit |
| results/tuned_search | pubmed full nhdp depth=2 seed=0 trial-09 | 87.01 | 88.64 | +1.62 |  | other score; another CPU model and other versions |
| results/table3_semi | photo semi appnp depth=2 seed=7 | 88.49 | 88.49 | 0 | 2.2 | same score; the record does not name its machine |
| results/tuned_search | citeseer full pairnorm depth=30 seed=0 trial-05 | 21.69 | 21.54 | -0.15 |  | other score; another CPU model and other versions |
| results/table3_semi | photo semi arma depth=4 seed=2 | 90.78 | 90.78 | 0 | 1.4 | identical in every digit |
| results/tuned_search | pubmed full dropedge depth=30 seed=0 trial-08 | 39.99 | 40.48 | +0.48 |  | other score; another CPU model and other versions |
| results/table3_semi | cora semi arma depth=30 seed=5 | 31.20 | 31.20 | 0 | 9.1 | identical in every digit |
| results/tuned_search | photo full dropedge depth=2 seed=0 trial-07 | 90.32 | 90.32 | 0 |  | identical in every digit |
| results/table3_semi | pubmed semi nhdp depth=10 seed=8 | 70.80 | 71.20 | +0.40 | 1.0 | other score; the record does not name its machine |
| results/tuned_search | citeseer full appnp depth=10 seed=0 trial-08 | 71.23 | 71.23 | 0 |  | identical in every digit |
| results/table3_semi | cora semi gcn depth=10 seed=3 | 73.20 | 73.20 | 0 | 2.8 | identical in every digit |
| results/tuned_search | citeseer full arma depth=30 seed=0 trial-15 | 20.03 | 20.03 | 0 |  | same score; another CPU model and other versions |
| results/table3_semi | photo semi arma depth=4 seed=1 | 90.26 | 91.11 | +0.85 | 1.4 | other score; the record does not name its machine |
| results/tuned_search | citeseer full dropedge depth=30 seed=0 trial-20 | 47.14 | 47.14 | 0 |  | identical in every digit |
| results/table3_semi | cora semi dropedge depth=20 seed=8 | 28.20 | 28.20 | 0 | 8.3 | identical in every digit |
| results/tuned_search | cora full pairnorm depth=10 seed=0 trial-10 | 85.74 | 85.74 | 0 |  | identical in every digit |
| results/table1_ablation | citeseer full nhdp depth=2 seed=4 nhdp-gnn+res+gat2 | 72.74 | 72.44 | -0.30 | 1.9 | other score; the record does not name its machine |
| results/table1_ablation | citeseer full nhdp depth=2 seed=7 full-louvain-hard | 73.19 | 74.40 | +1.20 | 1.7 | other score; the record does not name its machine |
| results/table1_ablation | cora full nhdp depth=2 seed=7 full-louvain-hard | 87.41 | 87.41 | 0 | 1.7 | identical in every digit |
| results/table1_ablation | citeseer full nhdp depth=2 seed=3 nhdp-gnn+res+gat2 | 73.04 | 72.14 | -0.90 | 1.9 | other score; the record does not name its machine |
| results/table1_ablation | cora full nhdp depth=2 seed=0 full | 79.26 | 79.26 | 0 | 1.0 | identical in every digit |
| results/table1_ablation | pubmed full nhdp depth=2 seed=4 nhdp-gnn+res | 88.46 | 88.46 | 0 | 0.5 | identical in every digit |
| results/table1_ablation | photo full nhdp depth=2 seed=9 full-random-partition | 85.61 | 85.61 | 0 | 6.4 | identical in every digit |
| results/table1_ablation | photo full nhdp depth=2 seed=2 full-louvain-hard | 93.59 | 93.59 | 0 | 3.4 | identical in every digit |
| results/comm_study | photo full gcn depth=2 seed=1 gcn-drop | 92.15 | 92.15 | 0 | 0.7 | identical in every digit |
| results/comm_study | photo full gcnii depth=2 seed=0 gcnii-drop | 91.96 | 91.96 | 0 | 0.9 | identical in every digit |
| results/comm_study | cora full nhdp depth=2 seed=2 nhdp | 78.33 | 78.33 | 0 | 2.5 | same score; another CPU model and other versions |
| results/comm_study | photo full nhdp depth=2 seed=0 nhdp-nogate | 93.72 | 93.39 | -0.33 | 0.6 | other score; another CPU model and other versions |
| results/comm_study | cora full gcn depth=2 seed=0 gcn-drop | 87.78 | 87.78 | 0 | 1.3 | identical in every digit |
| results/comm_study | computers full nhdp depth=2 seed=1 nhdp-nogate | 89.71 | 89.71 | 0 | 0.8 | identical in every digit |
| results/comm_study | pubmed full gcnii depth=2 seed=2 gcnii-halo | 88.69 | 88.69 | 0 | 0.4 | identical in every digit |
| results/comm_study | computers full nhdp depth=2 seed=1 nhdp | 86.44 | 86.65 | +0.22 | 0.7 | other score; another CPU model and other versions |
| results/fig11_heads | cora full nhdp depth=10 seed=1 heads-1 | 54.63 | 56.11 | +1.48 | 7.6 | other score; the record does not name its machine |
| examples/output | synthetic semi appnp depth=32 seed=1 appnp | 92.19 | 92.19 | 0 | 0.6 | same score; another CPU model and other versions |
| results/fig11_heads | cora full nhdp depth=10 seed=1 heads-4 | 83.89 | 83.89 | 0 | 2.1 | identical in every digit |
| examples/output | synthetic semi gcn depth=32 seed=2 gcn | 22.40 | 22.92 | +0.52 | 2.1 | other score; another CPU model and other versions |
| results/fig11_heads | cora full nhdp depth=10 seed=1 heads-2 | 79.07 | 79.07 | 0 | 1.7 | identical in every digit |
| examples/output | synthetic semi nhdp depth=2 seed=0 nhdp | 97.92 | 96.88 | -1.04 | 0.5 | other score; another CPU model and other versions |
| results/fig11_heads | cora full nhdp depth=10 seed=2 heads-1 | 73.70 | 73.70 | 0 | 7.6 | identical in every digit |
| examples/output | synthetic semi nhdp depth=32 seed=2 nhdp_gate_off | 91.67 | 92.71 | +1.04 | 12.8 | other score; another CPU model and other versions |
| results/fig11_heads | cora full nhdp depth=10 seed=4 heads-14 | 81.30 | 83.89 | +2.59 | 0.8 | other score; the record does not name its machine |
| examples/output | synthetic semi nhdp depth=32 seed=3 nhdp | 96.88 | 96.35 | -0.52 | 20.8 | other score; another CPU model and other versions |
| results/fig11_heads | citeseer full nhdp depth=10 seed=3 heads-12 | 70.78 | 72.14 | +1.36 | 2.7 | other score; the record does not name its machine |
| examples/output | synthetic semi gcn depth=8 seed=4 gcn | 92.71 | 92.71 | 0 | 1.0 | same score; another CPU model and other versions |
| results/fig11_heads | photo full nhdp depth=10 seed=2 heads-8 | 78.55 | 69.00 | -9.55 | 10.0 | other score; the record does not name its machine |
| examples/output | synthetic semi nhdp depth=32 seed=3 nhdp_gate_off | 90.10 | 92.19 | +2.08 | 12.8 | other score; another CPU model and other versions |
| results/fig11_heads | citeseer full nhdp depth=10 seed=4 heads-10 | 70.63 | 68.22 | -2.41 | 6.7 | other score; the record does not name its machine |
| examples/output | synthetic semi nhdp depth=2 seed=3 nhdp | 96.88 | 96.88 | 0 | 0.5 | same score; another CPU model and other versions |
| results/table5_clustering | citeseer full gcn depth=2 seed=3 | 76.81 | 76.81 | 0 | 2.9 | same score; the record does not name its machine |
| results/tuned_final | photo full pairnorm depth=2 seed=4 tuned | 93.46 | 93.39 | -0.07 | 0.6 | other score; another CPU model and other versions |
| results/table5_clustering | photo full gcn depth=2 seed=3 | 91.63 | 91.63 | 0 | 0.6 | same score; the record does not name its machine |
| results/tuned_final | pubmed full dropedge depth=2 seed=7 tuned | 89.50 | 89.50 | 0 | 0.5 | identical in every digit |
| results/table5_clustering | cora full sgc depth=2 seed=0 | 55.19 | 55.19 | 0 | 18.4 | same score; the record does not name its machine |
| results/tuned_final | citeseer full pairnorm depth=10 seed=8 tuned | 72.44 | 72.59 | +0.15 | 1.8 | other score; another CPU model and other versions |
| results/table5_clustering | pubmed full appnp depth=2 seed=0 | 88.56 | 88.56 | 0 | 0.3 | same score; the record does not name its machine |
| results/tuned_final | pubmed full dropedge depth=10 seed=0 tuned | 85.80 | 85.75 | -0.05 | 0.8 | other score; another CPU model and other versions |
| results/table5_clustering | cora full gcnii depth=2 seed=3 | 86.67 | 86.67 | 0 | 0.9 | same score; the record does not name its machine |
| results/tuned_final | citeseer full appnp depth=10 seed=2 tuned | 79.52 | 79.52 | 0 | 1.6 | same score; another CPU model and other versions |
| results/table5_clustering | citeseer full nhdp depth=2 seed=3 | 71.99 | 71.99 | 0 | 1.7 | identical in every digit |
| results/tuned_final | citeseer full gat depth=10 seed=7 tuned | 74.85 | 74.55 | -0.30 | 2.0 | other score; another CPU model and other versions |
| results/table5_clustering | photo full gcn depth=2 seed=1 | 92.54 | 92.54 | 0 | 0.6 | same score; the record does not name its machine |
| results/tuned_final | photo full gcn depth=30 seed=8 tuned | 42.12 | 44.60 | +2.49 | 9.8 | other score; another CPU model and other versions |
| results/table5_clustering | pubmed full gcnii depth=2 seed=3 | 88.44 | 88.54 | +0.10 | 0.4 | other score; the record does not name its machine |
| results/tuned_final | pubmed full gat depth=10 seed=7 tuned | 85.14 | 85.09 | -0.05 | 3.6 | other score; another CPU model and other versions |
| results/table4_scarce | pubmed scarce dropedge depth=20 seed=5 | 40.48 | 40.40 | -0.08 | 17.6 | other score; the record does not name its machine |
| results/variance | citeseer full gat depth=10 seed=3 | 75.30 | 75.00 | -0.30 | 0.8 | other score; another CPU model and other versions |
| results/table4_scarce | citeseer scarce appnp depth=4 seed=7 | 69.28 | 69.28 | 0 | 2.0 | same score; the record does not name its machine |
| results/variance | cora full nhdp depth=10 seed=0 | 84.44 | 84.44 | 0 | 1.3 | identical in every digit |
| results/table4_scarce | cora scarce gcnii depth=4 seed=9 | 70.93 | 70.93 | 0 | 2.6 | identical in every digit |
| results/variance | cora full gcn depth=10 seed=1 | 86.11 | 86.11 | 0 | 0.8 | identical in every digit |
| results/table4_scarce | citeseer scarce gcnii depth=8 seed=1 | 65.36 | 65.36 | 0 | 2.6 | identical in every digit |
| results/variance | cora full nhdp depth=10 seed=0 | 82.59 | 82.59 | 0 | 0.5 | identical in every digit |
| results/table4_scarce | photo scarce gcn depth=2 seed=3 | 90.78 | 90.78 | 0 | 0.5 | identical in every digit |
| results/variance | citeseer full appnp depth=10 seed=4 | 78.61 | 78.61 | 0 | 0.6 | identical in every digit |
| results/table4_scarce | photo scarce gcnii depth=4 seed=2 | 90.97 | 91.24 | +0.26 | 0.9 | other score; the record does not name its machine |
| results/variance | cora full gat depth=10 seed=4 | 87.04 | 85.56 | -1.48 | 0.3 | other score; another CPU model and other versions |
| results/table4_scarce | citeseer scarce nhdp depth=2 seed=4 | 62.35 | 62.65 | +0.30 | 3.4 | other score; the record does not name its machine |
| results/variance | citeseer full appnp depth=2 seed=3 | 78.92 | 78.92 | 0 | 0.6 | identical in every digit |
| results/table4_scarce | cora scarce gat depth=8 seed=1 | 78.15 | 78.15 | 0 | 1.5 | identical in every digit |
| results/variance | citeseer full nhdp depth=10 seed=3 | 68.52 | 65.96 | -2.56 | 2.7 | other score; another CPU model and other versions |

CPU models of the records: not recorded (48), AMD EPYC 9V74 80-Core Processor (22), AMD EPYC 7763 64-Core Processor (9), AMD EPYC 9V45 96-Core Processor (8), Intel(R) Xeon(R) 6975P-C (6), INTEL(R) XEON(R) PLATINUM 8573C (2), Intel(R) Xeon(R) 6973P-C (1). Of the repeated runs: AMD EPYC 9V74 80-Core Processor (32), Intel(R) Xeon(R) 6975P-C (32), Intel(R) Xeon(R) Platinum 8370C CPU @ 2.80GHz (16), AMD EPYC 9V45 96-Core Processor (16).
Library versions that differ from the records: scikit-learn 1.9.1 there, 1.10.0 here.

Not in the draw: 1,945 runs longer than 15 minutes, 807 runs for more processes than this machine has cores, 13 runs without a recorded time.
