# Published runs, repeated on GitHub

Reports of the [reproducibility workflow](../../.github/workflows/reproducibility.yml): published runs, drawn at random, were trained again from their recorded configuration and compared with their records (`python -m nhdp_gnn.repeat`). The workflow repeats another sample every Monday; its newest result is in the [Actions tab](https://github.com/VKHS/n-HDP-GNN/actions/workflows/reproducibility.yml), and this folder keeps the ones that the documents quote. [docs/REPRODUCING.md](../../docs/REPRODUCING.md#what-may-differ-on-another-machine-and-why) says why runs differ between machines.

## 24 December 2026: before and after changes that save memory

Workflow runs [1](https://github.com/VKHS/n-HDP-GNN/actions/runs/51529605234), [2](https://github.com/VKHS/n-HDP-GNN/actions/runs/51529601291), [3](https://github.com/VKHS/n-HDP-GNN/actions/runs/51550733422), [4](https://github.com/VKHS/n-HDP-GNN/actions/runs/51550736841), commit `36e7ddb`, data in [2026-12-24-memory.json](2026-12-24-memory.json).

Not a random draw: the 48 runs of SGC and of the published n-HDP-GNN on graphs of 50,000 to 200,000 nodes and on three graphs of the reference, trained again after changes that only save memory. In between, SGC began to propagate its features in blocks of columns, an auxiliary table is freed before the backward pass, and the partitioner no longer keeps one array per component of the graph. *Recorded* is the first run; *repeated* is the second one, which is the one in [artifacts/tag](../../artifacts/tag/README.md).

The run `tag+nodes=50000 semi sgc depth=4 seed=2 sgc+gate` shows why a CPU model is not enough to name a machine. It ran twice on an AMD EPYC 9V74, first where the cloud hides AVX-512 and then where it does not. The scores agree, but the ELBO differs in its last digit (−2099359.3766764416 and −2099359.376676441). On a third machine, OpenBLAS's Haswell kernel gave exactly the first number and its SkylakeX kernel another one. All runs that met the same CPU with the same instruction sets agree in every digit.

| | runs | exactly the recorded score | every digit of everything | median distance, points | mean difference, points | largest |
|---|---|---|---|---|---|---|
| all | 48 | 41 | 31 | 0.00 | +0.01 | +1.25 |
| n-HDP-GNN | 15 | 8 | 8 | 0.00 | +0.05 | +1.25 |
| the other models | 33 | 33 | 23 | 0.00 | 0.00 | 0.00 |
| runs on the CPU of their record | 9 | 9 | 9 | 0.00 | 0.00 | 0.00 |

**Reproduced.** Of 48 repeated runs, 41 gave exactly the recorded score and 31 agreed in every digit of everything they compute. Mean difference +0.01 points (95% interval ± 0.07), largest +1.25.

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
| artifacts/tag/scale | tag+nodes=100000 semi nhdp depth=2 seed=1 nhdp-published | 78.86 | 78.86 | 0 | 1.8 | identical in every digit |
| artifacts/tag/scale | tag+nodes=100000 semi nhdp depth=2 seed=2 nhdp-published | 82.41 | 82.15 | -0.27 | 1.8 | other score; another CPU model |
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
| artifacts/tag/scale | tag+nodes=200000 semi nhdp depth=2 seed=0 nhdp-published 8 parts | 78.43 | 78.43 | 0 | 0.6 | identical in every digit |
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
| artifacts/tag/scale | tag+nodes=50000 semi nhdp depth=2 seed=1 nhdp-published | 78.47 | 78.77 | +0.30 | 1.2 | other score; another CPU model |
| artifacts/tag/scale | tag+nodes=50000 semi nhdp depth=2 seed=2 nhdp-published | 79.55 | 79.55 | 0 | 1.2 | identical in every digit |
| artifacts/tag/scale | tag+nodes=50000 semi sgc depth=2 seed=0 sgc | 78.67 | 78.67 | 0 | 1.8 | identical in every digit |
| artifacts/tag/scale | tag+nodes=50000 semi sgc depth=2 seed=1 sgc | 79.09 | 79.09 | 0 | 1.8 | identical in every digit |
| artifacts/tag/scale | tag+nodes=50000 semi sgc depth=2 seed=2 sgc | 81.99 | 81.99 | 0 | 1.8 | identical in every digit |
| artifacts/tag/scale | tag+nodes=50000 semi sgc depth=4 seed=0 sgc+cosine | 81.77 | 81.77 | 0 | 1.4 | identical in every digit |
| artifacts/tag/scale | tag+nodes=50000 semi sgc depth=4 seed=0 sgc+gate | 84.20 | 84.20 | 0 | 1.1 | same score; another CPU model |
| artifacts/tag/scale | tag+nodes=50000 semi sgc depth=4 seed=1 sgc+cosine | 82.01 | 82.01 | 0 | 1.4 | identical in every digit |
| artifacts/tag/scale | tag+nodes=50000 semi sgc depth=4 seed=1 sgc+gate | 84.02 | 84.02 | 0 | 1.1 | same score; another CPU model |
| artifacts/tag/scale | tag+nodes=50000 semi sgc depth=4 seed=2 sgc+cosine | 84.38 | 84.38 | 0 | 1.4 | identical in every digit |
| artifacts/tag/scale | tag+nodes=50000 semi sgc depth=4 seed=2 sgc+gate | 86.08 | 86.08 | 0 | 1.1 | same score; the same CPU model with other instruction sets |

CPU models of the records: AMD EPYC 9V74 80-Core Processor (15), INTEL(R) XEON(R) PLATINUM 8573C (11), AMD EPYC 9V45 96-Core Processor (10), AMD EPYC 7763 64-Core Processor (6), Intel(R) Xeon(R) 6973P-C (4), Intel(R) Xeon(R) 6975P-C (2). Of the repeated runs: Intel(R) Xeon(R) 6973P-C (12), AMD EPYC 9V74 80-Core Processor (11), AMD EPYC 7763 64-Core Processor (8), Intel(R) Xeon(R) Platinum 8370C CPU @ 2.80GHz (6), INTEL(R) XEON(R) PLATINUM 8573C (6), Intel(R) Xeon(R) 6975P-C (5).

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
