# The hyper-parameter search

**Which settings does each model run with, and does the gate depend on them?**

*Synthetic data: the documents, classes and edges are invented by [nhdp_gnn/tag.py](../../../nhdp_gnn/tag.py). The accuracies are measured on them. How the study was planned and which rules were fixed in advance: [docs/TAG.md](../../../docs/TAG.md).*

Every model got 24 trials on two graphs that are used nowhere else (seeds 900 and 901). A trial gives all models the same value of the settings they share, so SGC, APPNP, GCN and GCNII exist with and without the gate at every trial.

![Every trial with the gate against the same trial without it](figure.png)

*One point per trial of the search: the same settings with the gate and without it, on the two tuning graphs. Above the line the gate is higher.*

## What came out

- **Same settings, with and without the gate.** At 8 and 16 layers the gate gives the higher validation accuracy in 39 of 48 pairs, at 2 and 4 layers in 26 of 48.
- **The strength that won.** The search picked a gate strength of 0.9 for SGC, 0.8 for APPNP, 0.8 for GCN, 0.5 for GCNII and 0.8 for n-HDP-GNN (1 is the published gate).

## Trials in which the gate gives the higher validation accuracy

Number of trials, and the median difference in points.

| network | 2 layers | 4 layers | 8 layers | 16 layers |
|---|---|---|---|---|
| SGC | 4 of 6 (+2.1) | 6 of 6 (+5.5) | 6 of 6 (+9.1) | 6 of 6 (+24.2) |
| APPNP | 0 of 6 (−1.3) | 2 of 6 (−0.7) | 4 of 6 (+0.5) | 4 of 6 (+0.2) |
| GCN | 4 of 6 (+2.3) | 6 of 6 (+6.5) | 6 of 6 (+9.9) | 4 of 6 (+0.7) |
| GCNII | 1 of 6 (−0.4) | 3 of 6 (−0.2) | 4 of 6 (+1.2) | 5 of 6 (+0.6) |

## The chosen settings

The trial with the highest mean validation accuracy. All other settings are the defaults.

| model | validation accuracy, % | trial | settings |
|---|---|---|---|
| n-HDP-GNN, tuned | 81.0 | 13 | depth 2, lr 0.00131, weight decay 3.78e-05, dropout 0.581, attn dropout 0.0923, heads 2, topk 4, gate strength 0.8, node op gcn, residual res, alpha 0.243, norm layer, community yes, global attn yes |
| APPNP + n-HDP gate | 87.4 | 3 | depth 8, lr 0.00221, weight decay 1.47e-06, dropout 0.277, alpha 0.0851, gate strength 0.8 |
| GCNII + n-HDP gate | 84.5 | 4 | depth 16, lr 0.00391, weight decay 9.95e-06, dropout 0.194, alpha 0.287, theta 0.33, gate strength 0.5 |
| SGC + n-HDP gate | 84.1 | 10 | depth 4, lr 0.00428, weight decay 0.000688, gate strength 0.9 |
| GCN + n-HDP gate | 86.1 | 21 | depth 2, lr 0.00162, weight decay 2.38e-05, dropout 0.747, gate strength 0.8 |
| APPNP + cosine gate | 86.9 | 3 | depth 8, lr 0.00221, weight decay 1.47e-06, dropout 0.277, alpha 0.0851, gate strength 0.8 |
| GCNII + cosine gate | 83.3 | 4 | depth 16, lr 0.00391, weight decay 9.95e-06, dropout 0.194, alpha 0.287, theta 0.33, gate strength 0.5 |
| SGC + cosine gate | 81.1 | 10 | depth 4, lr 0.00428, weight decay 0.000688, gate strength 0.9 |
| GCN + cosine gate | 84.7 | 21 | depth 2, lr 0.00162, weight decay 2.38e-05, dropout 0.747, gate strength 0.8 |
| APPNP | 86.3 | 15 | depth 8, lr 0.0286, weight decay 0.000747, dropout 0.445, alpha 0.147 |
| GCNII | 83.8 | 15 | depth 8, lr 0.0286, weight decay 0.000747, dropout 0.445, alpha 0.147, theta 0.556 |
| SGC | 78.8 | 1 | depth 2, lr 0.02, weight decay 8.67e-05 |
| GCN | 83.0 | 21 | depth 2, lr 0.00162, weight decay 2.38e-05, dropout 0.747 |
| GAT | 81.8 | 21 | depth 2, lr 0.00162, weight decay 2.38e-05, dropout 0.747, heads 8 |
| MLP (text only) | 54.7 | 19 | lr 0.00308, weight decay 3.5e-05, dropout 0.71 |
| DropEdge | 82.9 | 21 | depth 2, lr 0.00162, weight decay 2.38e-05, dropout 0.747 |
| PairNorm | 81.7 | 21 | depth 2, lr 0.00162, weight decay 2.38e-05, dropout 0.747 |

## Files

- `runs.jsonl.gz`: 816 runs
- `accuracy.csv`: the pairs of trials
- `by_depth.csv`: the first table
- `graphs.csv`: the two graphs and their SHA-256
