# The auxiliary task

**What does the network's community prediction cost, and what is it worth?**

*Synthetic data: the documents, classes and edges are invented by [nhdp_gnn/tag.py](../../../nhdp_gnn/tag.py). The accuracies are measured on them. How the study was planned and which rules were fixed in advance: [docs/TAG.md](../../../docs/TAG.md).*

The published network is also trained to predict the Louvain community of every node (weight 0.01 in the loss). For that it scores every node against every community of the graph in every epoch, and both numbers grow with the graph. *Added on 24 December 2026, after the first results; the runs with the task are those of [design](../design/README.md) and [scale](../scale/README.md).*

![Seconds per epoch and accuracy with and without the auxiliary task](figure.png)

*In **a**: the graph in 8 parts, one core of a GitHub runner, means over three graphs; the dotted line grows in proportion to the graph. In **b**: the difference on the same graphs with its 95% interval, ten graphs for the first two and three for the others; blue is clearly better (adjusted p below 0.05), orange clearly worse, grey no clear difference.*

## What came out

- **What it is worth.** Without the task the accuracy changes by −0.8 ± 0.7 points on the reference graph and +0.8 ± 1.1 points with 40% random edges, and by −0.7 to +0.5 points on larger graphs in 8 parts. None of these differences is clear. The −0.8 points on the reference graph come nearest to it, with p = 0.03 alone and 0.20 after the correction for 6 comparisons.
- **What it costs.** On 500,000 nodes an epoch takes 54.7 s with the task and 10.4 s without it, and a run needs 8.8 and 5.6 GB. From 200,000 to 500,000 nodes (2.5 times as many) an epoch becomes 4.8 times as long with the task and 2.2 times without it.
- **How to leave it out.** `aux_weight = 0`. The distributed runs of [machines](../machines/README.md) always do, because their communities are numbered on each machine by itself.

## With and without the task

Accuracy in % and its difference in points (without minus with, 95% interval; bold: Holm-adjusted p < 0.05), seconds per epoch, and the peak memory in GB.

| graph | with | without | difference | s per epoch, with | without | GB, with | without |
|---|---|---|---|---|---|---|---|
| reference graph | 76.5 | 75.8 | −0.8 ± 0.7 | 0.65 | 0.56 | 1.1 | 1.0 |
| 40% random edges | 64.5 | 65.3 | +0.8 ± 1.1 | 0.66 | 0.58 | 1.1 | 1.0 |
| 50,000 nodes, 8 parts | 76.9 | 76.2 | −0.7 ± 2.6 | 1.22 | 0.88 | 1.1 | 1.1 |
| 100,000 nodes, 8 parts | 79.8 | 79.6 | −0.2 ± 1.8 | 4.09 | 2.19 | 1.5 | 1.5 |
| 200,000 nodes, 8 parts | 79.3 | 79.7 | +0.5 ± 0.8 | 11.38 | 4.69 | 2.7 | 2.5 |
| 500,000 nodes, 8 parts | 80.1 | 80.2 | +0.1 ± 0.6 | 54.74 | 10.40 | 8.8 | 5.6 |

## Files

- `runs.jsonl.gz`: 32 runs without the task
- `against.csv`: the differences with p-values
- `cost.csv`: accuracy, time and memory with and without the task
- `graphs.csv`: the graphs and their SHA-256
