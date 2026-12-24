# Community size

**The nested prior shares strength inside communities: which sizes does it need?**

*Synthetic data: the documents, classes and edges are invented by [nhdp_gnn/tag.py](../../../nhdp_gnn/tag.py). The accuracies are measured on them. How the study was planned and which rules were fixed in advance: [docs/TAG.md](../../../docs/TAG.md).*

![Community size: accuracy with and without the n-HDP gate, and what the gate does](figure.png)

*Means over the graphs with 95% intervals. A clear difference (adjusted p below 0.05) has a filled marker in **g** and a coloured one in **h**, blue for better and orange for worse; open and grey markers are no clear difference.*

## What came out

- **What the gate does to the messages.** Without seeing a label, the published gate changes the share of the message weight that stays inside a class from 59% to 92% with 10 nodes per community and from 24% to 48% with 1,000 nodes per community.
- **The gate as a plug-in.** Added to a tuned network (SGC, APPNP, GCN, GCNII), the gate makes it better in 20 of 20 comparisons, worse in 0, and gives no clear difference in 0. The largest gain is +8.0 points (GCN with 1,000 nodes per community).
- **Against the simplest gate.** In the same networks, tuned alike, the n-HDP gate is better than the cosine similarity of the texts in 20 of 20 comparisons and worse in 0 (extremes: +3.5 points in SGC with 10 nodes per community).
- **The best model with the gate** is above the best baseline at every level (+0.7 to +2.2 points).
- **n-HDP-GNN, tuned,** is below the best baseline at every level (−11.2 to −2.5 points).
- **n-HDP-GNN as published** is below the best baseline at every level (−9.0 to −6.7 points).

## Accuracy on the test nodes, in %

Mean ± 95% interval over 10 graphs. Bold: the highest mean of a column.

| model | 10 nodes | 30 nodes | 100 nodes | 300 nodes | 1,000 nodes |
|---|---|---|---|---|---|
| *with the n-HDP gate* |  |  |  |  |  |
| n-HDP-GNN, as published | 79.9 ± 1.1 | 79.7 ± 0.8 | 76.5 ± 1.1 | 67.3 ± 1.7 | 51.2 ± 1.2 |
| n-HDP-GNN, tuned | 84.1 ± 1.0 | 83.8 ± 1.2 | 78.7 ± 1.0 | 67.8 ± 2.0 | 48.3 ± 1.9 |
| APPNP + n-HDP gate | **88.8 ± 0.4** | **89.9 ± 0.4** | **86.4 ± 1.0** | **76.9 ± 1.8** | 59.9 ± 1.2 |
| GCNII + n-HDP gate | 84.0 ± 0.8 | 86.2 ± 0.5 | 82.6 ± 0.9 | 74.0 ± 1.6 | **60.1 ± 1.1** |
| SGC + n-HDP gate | 84.0 ± 0.6 | 85.6 ± 0.4 | 80.8 ± 1.3 | 68.8 ± 2.2 | 44.7 ± 1.8 |
| GCN + n-HDP gate | 88.5 ± 0.4 | 88.7 ± 0.4 | 85.0 ± 1.0 | 74.6 ± 1.9 | 55.1 ± 1.5 |
| *without it* |  |  |  |  |  |
| APPNP + cosine gate | 86.6 ± 0.6 | 88.7 ± 0.6 | 85.5 ± 1.0 | 76.1 ± 1.8 | 59.3 ± 1.2 |
| GCNII + cosine gate | 81.8 ± 0.9 | 84.5 ± 0.6 | 81.5 ± 0.9 | 73.3 ± 1.6 | 59.5 ± 1.2 |
| SGC + cosine gate | 80.4 ± 0.7 | 83.3 ± 0.6 | 79.1 ± 1.7 | 66.8 ± 2.2 | 43.1 ± 1.9 |
| GCN + cosine gate | 86.2 ± 0.6 | 87.1 ± 0.3 | 83.4 ± 1.3 | 73.1 ± 1.8 | 53.9 ± 1.7 |
| APPNP | 85.1 ± 0.7 | 87.9 ± 0.5 | 84.6 ± 1.0 | 75.8 ± 1.7 | 59.3 ± 1.0 |
| GCNII | 82.8 ± 0.9 | 85.2 ± 0.6 | 81.8 ± 1.2 | 72.4 ± 1.9 | 55.9 ± 1.2 |
| SGC | 76.6 ± 0.9 | 80.4 ± 0.7 | 75.7 ± 1.9 | 61.7 ± 2.7 | 37.3 ± 1.8 |
| GCN | 84.1 ± 0.5 | 85.8 ± 0.5 | 81.8 ± 1.2 | 69.7 ± 2.1 | 47.1 ± 1.7 |
| GAT | 82.4 ± 0.7 | 84.4 ± 0.7 | 80.6 ± 1.5 | 67.7 ± 2.2 | 44.0 ± 1.4 |
| MLP (text only) | 56.1 ± 1.2 | 56.0 ± 1.1 | 56.3 ± 1.0 | 55.7 ± 1.3 | 56.1 ± 0.9 |

## What the gate adds to each network, in points

The network tuned with the gate minus the same network tuned without it, on the same graphs. Mean ± 95% interval; bold: Holm-adjusted p < 0.05 over this table.

| network | 10 nodes | 30 nodes | 100 nodes | 300 nodes | 1,000 nodes |
|---|---|---|---|---|---|
| SGC | **+7.3 ± 0.7** | **+5.2 ± 0.7** | **+5.1 ± 0.7** | **+7.1 ± 1.0** | **+7.4 ± 0.7** |
| APPNP | **+3.7 ± 0.4** | **+1.9 ± 0.3** | **+1.8 ± 0.4** | **+1.1 ± 0.5** | **+0.6 ± 0.4** |
| GCN | **+4.5 ± 0.4** | **+2.9 ± 0.3** | **+3.2 ± 0.4** | **+4.9 ± 0.6** | **+8.0 ± 0.7** |
| GCNII | **+1.2 ± 0.7** | **+1.0 ± 0.5** | **+0.8 ± 0.5** | **+1.7 ± 0.7** | **+4.2 ± 0.7** |

## The n-HDP gate against the cosine gate, in points

The control: the same network, tuned with the same search, whose edges are weighted by the cosine similarity of the features that stage B clusters. Bold: Holm-adjusted p < 0.05 over this table.

| network | 10 nodes | 30 nodes | 100 nodes | 300 nodes | 1,000 nodes |
|---|---|---|---|---|---|
| SGC | **+3.5 ± 0.4** | **+2.4 ± 0.6** | **+1.7 ± 0.6** | **+2.0 ± 0.3** | **+1.7 ± 0.7** |
| APPNP | **+2.2 ± 0.3** | **+1.2 ± 0.3** | **+0.9 ± 0.1** | **+0.8 ± 0.3** | **+0.6 ± 0.5** |
| GCN | **+2.3 ± 0.3** | **+1.6 ± 0.2** | **+1.6 ± 0.4** | **+1.4 ± 0.4** | **+1.2 ± 0.5** |
| GCNII | **+2.2 ± 0.2** | **+1.7 ± 0.3** | **+1.1 ± 0.1** | **+0.7 ± 0.3** | **+0.7 ± 0.2** |

## Against the best baseline, in points

The best model of a group is picked by its validation accuracy, not by its test accuracy. The baselines are all models without the n-HDP gate, the cosine-gated ones included.

|  | 10 nodes | 30 nodes | 100 nodes | 300 nodes | 1,000 nodes |
|---|---|---|---|---|---|
| best model with the gate | **+2.2 ± 0.3** | **+1.2 ± 0.3** | **+0.9 ± 0.1** | **+0.8 ± 0.3** | **+0.7 ± 0.2** |
| *which is* | APPNP + n-HDP gate | APPNP + n-HDP gate | APPNP + n-HDP gate | APPNP + n-HDP gate | GCNII + n-HDP gate |
| n-HDP-GNN, tuned | **−2.5 ± 0.7** | **−4.9 ± 1.2** | **−6.8 ± 0.8** | **−8.2 ± 1.0** | **−11.2 ± 1.3** |
| n-HDP-GNN, as published | **−6.7 ± 1.0** | **−9.0 ± 1.1** | **−9.0 ± 1.0** | **−8.8 ± 1.0** | **−8.3 ± 1.3** |
| *compared with* | APPNP + cosine gate | APPNP + cosine gate | APPNP + cosine gate | APPNP + cosine gate | GCNII + cosine gate |

## The gate itself

The published stage B (64 atoms, full strength) against the planted truth. It uses no label.

|  | 10 nodes | 30 nodes | 100 nodes | 300 nodes | 1,000 nodes |
|---|---|---|---|---|---|
| edges inside a class, share | 0.59 | 0.64 | 0.60 | 0.45 | 0.24 |
| the same share, weighted by the gate | 0.92 | 0.93 | 0.90 | 0.78 | 0.48 |
| mean gate of an edge inside a class | 0.58 | 0.52 | 0.46 | 0.41 | 0.36 |
| mean gate of an edge between classes | 0.07 | 0.06 | 0.07 | 0.10 | 0.12 |
| chance that the first is larger than the second | 0.89 | 0.88 | 0.85 | 0.79 | 0.72 |
| atoms that hold 90% of the nodes | 38 | 40 | 41 | 36 | 29 |

## Files

- `runs.jsonl.gz`: 640 runs, one JSON object per line (settings, seeds, scores, timings, the graph's SHA-256, versions, CPU)
- `accuracy.csv`: every mean, its interval and the single graphs
- `gain.csv`: the table above with p-values
- `control.csv`: the table above with p-values
- `versus.csv`: the table above with p-values
- `gate.csv`: the table above with p-values
- `graphs.csv`: the graphs of these runs and their SHA-256; `python -m nhdp_gnn.tag <graph> --seed <seed>` draws any of them again
