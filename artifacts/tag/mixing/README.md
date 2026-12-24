# Mixed communities

**What if a community holds several topics, so that community and class disagree?**

*Synthetic data: the documents, classes and edges are invented by [nhdp_gnn/tag.py](../../../nhdp_gnn/tag.py). The accuracies are measured on them. How the study was planned and which rules were fixed in advance: [docs/TAG.md](../../../docs/TAG.md).*

![Mixed communities: accuracy with and without the n-HDP gate, and what the gate does](figure.png)

*Means over the graphs with 95% intervals. A clear difference (adjusted p below 0.05) has a filled marker in **g** and a coloured one in **h**, blue for better and orange for worse; open and grey markers are no clear difference.*

## What came out

- **What the gate does to the messages.** Without seeing a label, the published gate changes the share of the message weight that stays inside a class from 60% to 90% at a0 = 0.3 and from 25% to 56% at a0 = 10.
- **The gate as a plug-in.** Added to a tuned network (SGC, APPNP, GCN, GCNII), the gate makes it better in 16 of 16 comparisons, worse in 0, and gives no clear difference in 0. The largest gain is +10.4 points (SGC at a0 = 3).
- **Against the simplest gate.** In the same networks, tuned alike, the n-HDP gate is better than the cosine similarity of the texts in 16 of 16 comparisons and worse in 0 (extremes: +4.8 points in SGC at a0 = 3).
- **The best model with the gate** is above the best baseline at every level (+0.9 to +2.0 points).
- **n-HDP-GNN, tuned,** is below the best baseline at every level (−9.6 to −6.5 points).
- **n-HDP-GNN as published** is below the best baseline at every level (−9.0 to −4.5 points).

## Accuracy on the test nodes, in %

Mean ± 95% interval over 10 graphs. Bold: the highest mean of a column.

| model | a0 = 0.3 | a0 = 1 | a0 = 3 | a0 = 10 |
|---|---|---|---|---|
| *with the n-HDP gate* |  |  |  |  |
| n-HDP-GNN, as published | 76.5 ± 1.1 | 72.5 ± 1.0 | 64.9 ± 1.0 | 56.4 ± 1.5 |
| n-HDP-GNN, tuned | 78.7 ± 1.0 | 72.7 ± 1.0 | 62.3 ± 1.3 | 51.9 ± 2.0 |
| APPNP + n-HDP gate | **86.4 ± 1.0** | **80.7 ± 1.2** | **71.4 ± 0.8** | **62.7 ± 1.1** |
| GCNII + n-HDP gate | 82.6 ± 0.9 | 77.2 ± 1.1 | 68.8 ± 1.0 | 62.4 ± 1.3 |
| SGC + n-HDP gate | 80.8 ± 1.3 | 73.7 ± 1.5 | 60.9 ± 1.0 | 48.7 ± 1.0 |
| GCN + n-HDP gate | 85.0 ± 1.0 | 78.9 ± 1.1 | 69.0 ± 0.7 | 58.5 ± 1.1 |
| *without it* |  |  |  |  |
| APPNP + cosine gate | 85.5 ± 1.0 | 79.2 ± 1.3 | 69.3 ± 0.9 | 60.9 ± 1.2 |
| GCNII + cosine gate | 81.5 ± 0.9 | 76.1 ± 1.1 | 67.7 ± 1.1 | 61.5 ± 1.4 |
| SGC + cosine gate | 79.1 ± 1.7 | 70.0 ± 1.4 | 56.1 ± 1.4 | 45.0 ± 1.1 |
| GCN + cosine gate | 83.4 ± 1.3 | 76.3 ± 1.2 | 65.6 ± 1.0 | 55.7 ± 1.1 |
| APPNP | 84.6 ± 1.0 | 78.5 ± 1.3 | 69.1 ± 0.9 | 61.4 ± 1.6 |
| GCNII | 81.8 ± 1.2 | 74.9 ± 1.5 | 64.8 ± 1.1 | 57.6 ± 1.6 |
| SGC | 75.7 ± 1.9 | 65.1 ± 1.6 | 50.4 ± 1.2 | 38.9 ± 1.2 |
| GCN | 81.8 ± 1.2 | 73.1 ± 1.1 | 59.9 ± 0.8 | 48.3 ± 1.3 |
| GAT | 80.6 ± 1.5 | 71.2 ± 1.2 | 56.9 ± 1.5 | 45.4 ± 1.6 |
| MLP (text only) | 56.3 ± 1.0 | 56.9 ± 0.6 | 56.3 ± 1.0 | 56.3 ± 1.4 |

## What the gate adds to each network, in points

The network tuned with the gate minus the same network tuned without it, on the same graphs. Mean ± 95% interval; bold: Holm-adjusted p < 0.05 over this table.

| network | a0 = 0.3 | a0 = 1 | a0 = 3 | a0 = 10 |
|---|---|---|---|---|
| SGC | **+5.1 ± 0.7** | **+8.6 ± 0.6** | **+10.4 ± 0.7** | **+9.8 ± 0.5** |
| APPNP | **+1.8 ± 0.4** | **+2.2 ± 0.5** | **+2.2 ± 0.5** | **+1.3 ± 0.7** |
| GCN | **+3.2 ± 0.4** | **+5.8 ± 0.5** | **+9.0 ± 0.6** | **+10.2 ± 0.6** |
| GCNII | **+0.8 ± 0.5** | **+2.4 ± 0.8** | **+4.0 ± 0.5** | **+4.7 ± 1.4** |

## The n-HDP gate against the cosine gate, in points

The control: the same network, tuned with the same search, whose edges are weighted by the cosine similarity of the features that stage B clusters. Bold: Holm-adjusted p < 0.05 over this table.

| network | a0 = 0.3 | a0 = 1 | a0 = 3 | a0 = 10 |
|---|---|---|---|---|
| SGC | **+1.7 ± 0.6** | **+3.7 ± 0.3** | **+4.8 ± 0.8** | **+3.7 ± 0.4** |
| APPNP | **+0.9 ± 0.1** | **+1.4 ± 0.3** | **+2.0 ± 0.4** | **+1.7 ± 0.3** |
| GCN | **+1.6 ± 0.4** | **+2.6 ± 0.3** | **+3.3 ± 0.5** | **+2.8 ± 0.4** |
| GCNII | **+1.1 ± 0.1** | **+1.1 ± 0.3** | **+1.0 ± 0.3** | **+0.8 ± 0.3** |

## Against the best baseline, in points

The best model of a group is picked by its validation accuracy, not by its test accuracy. The baselines are all models without the n-HDP gate, the cosine-gated ones included.

|  | a0 = 0.3 | a0 = 1 | a0 = 3 | a0 = 10 |
|---|---|---|---|---|
| best model with the gate | **+0.9 ± 0.1** | **+1.4 ± 0.3** | **+2.0 ± 0.4** | **+1.1 ± 0.8** |
| *which is* | APPNP + n-HDP gate | APPNP + n-HDP gate | APPNP + n-HDP gate | APPNP + n-HDP gate |
| n-HDP-GNN, tuned | **−6.8 ± 0.8** | **−6.5 ± 0.8** | **−7.1 ± 1.3** | **−9.6 ± 1.9** |
| n-HDP-GNN, as published | **−9.0 ± 1.0** | **−6.7 ± 1.1** | **−4.5 ± 1.2** | **−5.1 ± 1.8** |
| *compared with* | APPNP + cosine gate | APPNP + cosine gate | APPNP + cosine gate | GCNII + cosine gate |

## The gate itself

The published stage B (64 atoms, full strength) against the planted truth. It uses no label.

|  | a0 = 0.3 | a0 = 1 | a0 = 3 | a0 = 10 |
|---|---|---|---|---|
| edges inside a class, share | 0.60 | 0.49 | 0.35 | 0.25 |
| the same share, weighted by the gate | 0.90 | 0.85 | 0.71 | 0.56 |
| mean gate of an edge inside a class | 0.46 | 0.44 | 0.41 | 0.38 |
| mean gate of an edge between classes | 0.07 | 0.08 | 0.09 | 0.10 |
| chance that the first is larger than the second | 0.85 | 0.83 | 0.79 | 0.76 |
| atoms that hold 90% of the nodes | 41 | 40 | 39 | 38 |

## Files

- `runs.jsonl.gz`: 480 runs, one JSON object per line (settings, seeds, scores, timings, the graph's SHA-256, versions, CPU)
- `accuracy.csv`: every mean, its interval and the single graphs
- `gain.csv`: the table above with p-values
- `control.csv`: the table above with p-values
- `versus.csv`: the table above with p-values
- `gate.csv`: the table above with p-values
- `graphs.csv`: the graphs of these runs and their SHA-256; `python -m nhdp_gnn.tag <graph> --seed <seed>` draws any of them again
