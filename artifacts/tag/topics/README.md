# More topics than atoms

**Stage B has 64 atoms: what if the graph has fewer topics, or many more?**

*Synthetic data: the documents, classes and edges are invented by [nhdp_gnn/tag.py](../../../nhdp_gnn/tag.py). The accuracies are measured on them. How the study was planned and which rules were fixed in advance: [docs/TAG.md](../../../docs/TAG.md).*

![More topics than atoms: accuracy with and without the n-HDP gate, and what the gate does](figure.png)

*Means over the graphs with 95% intervals. A clear difference (adjusted p below 0.05) has a filled marker in **g** and a coloured one in **h**, blue for better and orange for worse; open and grey markers are no clear difference.*

## What came out

- **What the gate does to the messages.** Without seeing a label, the published gate changes the share of the message weight that stays inside a class from 66% to 93% with 10 topics and from 40% to 68% with 160 topics.
- **The gate as a plug-in.** Added to a tuned network (SGC, APPNP, GCN, GCNII), the gate makes it better in 20 of 20 comparisons, worse in 0, and gives no clear difference in 0. The largest gain is +7.6 points (SGC with 160 topics).
- **Against the simplest gate.** In the same networks, tuned alike, the n-HDP gate is better than the cosine similarity of the texts in 20 of 20 comparisons and worse in 0 (extremes: +3.4 points in SGC with 160 topics).
- **The best model with the gate** is above the best baseline at every level (+0.5 to +1.2 points).
- **n-HDP-GNN, tuned,** is below the best baseline at every level (−11.3 to −2.9 points).
- **n-HDP-GNN as published** is below the best baseline at every level (−11.0 to −5.6 points).

## Accuracy on the test nodes, in %

Mean ± 95% interval over 10 graphs. Bold: the highest mean of a column.

| model | 10 topics | 20 topics | 40 topics | 80 topics | 160 topics |
|---|---|---|---|---|---|
| *with the n-HDP gate* |  |  |  |  |  |
| n-HDP-GNN, as published | 85.6 ± 0.8 | 81.9 ± 0.9 | 76.5 ± 1.1 | 68.5 ± 2.2 | 57.0 ± 1.3 |
| n-HDP-GNN, tuned | 88.3 ± 0.7 | 85.6 ± 0.9 | 78.7 ± 1.0 | 70.1 ± 1.3 | 56.7 ± 1.4 |
| APPNP + n-HDP gate | **91.6 ± 0.2** | **89.8 ± 0.7** | **86.4 ± 1.0** | **80.5 ± 1.1** | **69.3 ± 1.1** |
| GCNII + n-HDP gate | 91.1 ± 0.5 | 88.0 ± 0.8 | 82.6 ± 0.9 | 75.3 ± 1.3 | 63.8 ± 1.2 |
| SGC + n-HDP gate | 88.6 ± 0.4 | 86.3 ± 0.7 | 80.8 ± 1.3 | 71.3 ± 1.2 | 55.8 ± 1.3 |
| GCN + n-HDP gate | 91.1 ± 0.2 | 89.1 ± 0.6 | 85.0 ± 1.0 | 77.9 ± 1.1 | 65.8 ± 1.4 |
| *without it* |  |  |  |  |  |
| APPNP + cosine gate | 90.9 ± 0.3 | 89.1 ± 0.7 | 85.5 ± 1.0 | 79.2 ± 1.2 | 68.0 ± 1.2 |
| GCNII + cosine gate | 90.6 ± 0.4 | 87.0 ± 0.7 | 81.5 ± 0.9 | 74.1 ± 1.3 | 62.6 ± 1.2 |
| SGC + cosine gate | 86.7 ± 0.7 | 84.6 ± 0.8 | 79.1 ± 1.7 | 68.1 ± 1.2 | 52.4 ± 1.7 |
| GCN + cosine gate | 90.2 ± 0.3 | 87.8 ± 0.8 | 83.4 ± 1.3 | 76.3 ± 1.1 | 64.0 ± 1.6 |
| APPNP | 91.2 ± 0.3 | 89.0 ± 0.7 | 84.6 ± 1.0 | 78.2 ± 1.3 | 67.0 ± 1.1 |
| GCNII | 89.6 ± 0.5 | 86.6 ± 0.7 | 81.8 ± 1.2 | 74.4 ± 0.8 | 62.9 ± 1.4 |
| SGC | 84.7 ± 0.7 | 81.7 ± 1.1 | 75.7 ± 1.9 | 64.6 ± 1.4 | 48.2 ± 1.7 |
| GCN | 87.7 ± 0.6 | 85.5 ± 0.9 | 81.8 ± 1.2 | 75.1 ± 1.1 | 61.8 ± 1.6 |
| GAT | 86.3 ± 0.6 | 84.3 ± 0.9 | 80.6 ± 1.5 | 73.6 ± 1.4 | 60.5 ± 1.6 |
| MLP (text only) | 70.1 ± 1.3 | 62.3 ± 1.3 | 56.3 ± 1.0 | 51.9 ± 1.1 | 49.4 ± 1.3 |

## What the gate adds to each network, in points

The network tuned with the gate minus the same network tuned without it, on the same graphs. Mean ± 95% interval; bold: Holm-adjusted p < 0.05 over this table.

| network | 10 topics | 20 topics | 40 topics | 80 topics | 160 topics |
|---|---|---|---|---|---|
| SGC | **+3.9 ± 0.4** | **+4.6 ± 0.6** | **+5.1 ± 0.7** | **+6.7 ± 1.1** | **+7.6 ± 0.8** |
| APPNP | **+0.5 ± 0.3** | **+0.8 ± 0.2** | **+1.8 ± 0.4** | **+2.3 ± 0.5** | **+2.3 ± 0.5** |
| GCN | **+3.5 ± 0.5** | **+3.6 ± 0.4** | **+3.2 ± 0.4** | **+2.8 ± 0.2** | **+4.0 ± 0.6** |
| GCNII | **+1.5 ± 0.4** | **+1.3 ± 0.3** | **+0.8 ± 0.5** | **+0.9 ± 0.7** | **+0.9 ± 0.8** |

## The n-HDP gate against the cosine gate, in points

The control: the same network, tuned with the same search, whose edges are weighted by the cosine similarity of the features that stage B clusters. Bold: Holm-adjusted p < 0.05 over this table.

| network | 10 topics | 20 topics | 40 topics | 80 topics | 160 topics |
|---|---|---|---|---|---|
| SGC | **+1.9 ± 0.5** | **+1.7 ± 0.5** | **+1.7 ± 0.6** | **+3.2 ± 0.7** | **+3.4 ± 1.0** |
| APPNP | **+0.8 ± 0.2** | **+0.7 ± 0.2** | **+0.9 ± 0.1** | **+1.2 ± 0.3** | **+1.2 ± 0.5** |
| GCN | **+1.0 ± 0.3** | **+1.3 ± 0.3** | **+1.6 ± 0.4** | **+1.6 ± 0.3** | **+1.8 ± 0.6** |
| GCNII | **+0.5 ± 0.1** | **+1.0 ± 0.3** | **+1.1 ± 0.1** | **+1.2 ± 0.3** | **+1.2 ± 0.3** |

## Against the best baseline, in points

The best model of a group is picked by its validation accuracy, not by its test accuracy. The baselines are all models without the n-HDP gate, the cosine-gated ones included.

|  | 10 topics | 20 topics | 40 topics | 80 topics | 160 topics |
|---|---|---|---|---|---|
| best model with the gate | **+0.5 ± 0.3** | **+0.7 ± 0.2** | **+0.9 ± 0.1** | **+1.2 ± 0.3** | **+1.2 ± 0.5** |
| *which is* | APPNP + n-HDP gate | APPNP + n-HDP gate | APPNP + n-HDP gate | APPNP + n-HDP gate | APPNP + n-HDP gate |
| n-HDP-GNN, tuned | **−2.9 ± 0.6** | **−3.5 ± 0.6** | **−6.8 ± 0.8** | **−9.1 ± 0.8** | **−11.3 ± 1.3** |
| n-HDP-GNN, as published | **−5.6 ± 0.7** | **−7.2 ± 0.9** | **−9.0 ± 1.0** | **−10.7 ± 1.8** | **−11.0 ± 1.2** |
| *compared with* | APPNP | APPNP + cosine gate | APPNP + cosine gate | APPNP + cosine gate | APPNP + cosine gate |

## The gate itself

The published stage B (64 atoms, full strength) against the planted truth. It uses no label.

|  | 10 topics | 20 topics | 40 topics | 80 topics | 160 topics |
|---|---|---|---|---|---|
| edges inside a class, share | 0.66 | 0.63 | 0.60 | 0.52 | 0.40 |
| the same share, weighted by the gate | 0.93 | 0.93 | 0.90 | 0.82 | 0.68 |
| mean gate of an edge inside a class | 0.40 | 0.45 | 0.46 | 0.40 | 0.37 |
| mean gate of an edge between classes | 0.06 | 0.05 | 0.07 | 0.10 | 0.11 |
| chance that the first is larger than the second | 0.87 | 0.87 | 0.85 | 0.80 | 0.76 |
| atoms that hold 90% of the nodes | 31 | 38 | 41 | 34 | 32 |

## Files

- `runs.jsonl.gz`: 640 runs, one JSON object per line (settings, seeds, scores, timings, the graph's SHA-256, versions, CPU)
- `accuracy.csv`: every mean, its interval and the single graphs
- `gain.csv`: the table above with p-values
- `control.csv`: the table above with p-values
- `versus.csv`: the table above with p-values
- `gate.csv`: the table above with p-values
- `graphs.csv`: the graphs of these runs and their SHA-256; `python -m nhdp_gnn.tag <graph> --seed <seed>` draws any of them again
