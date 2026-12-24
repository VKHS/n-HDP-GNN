# Few labels

**How many labels per class does each model need?**

*Synthetic data: the documents, classes and edges are invented by [nhdp_gnn/tag.py](../../../nhdp_gnn/tag.py). The accuracies are measured on them. How the study was planned and which rules were fixed in advance: [docs/TAG.md](../../../docs/TAG.md).*

![Few labels: accuracy with and without the n-HDP gate, and what the gate does](figure.png)

*Means over the graphs with 95% intervals. A clear difference (adjusted p below 0.05) has a filled marker in **g** and a coloured one in **h**, blue for better and orange for worse; open and grey markers are no clear difference.*

## What came out

- **What the gate does to the messages.** Without seeing a label, the published gate raises the share of the message weight that stays inside a class from 60% to 90%.
- **The gate as a plug-in.** Added to a tuned network (SGC, APPNP, GCN, GCNII), the gate makes it better in 14 of 20 comparisons, worse in 2, and gives no clear difference in 4. The largest gain is +9.8 points (SGC with 5 labels per class). The largest loss is −3.5 points (GCNII with 1 label per class).
- **Against the simplest gate.** In the same networks, tuned alike, the n-HDP gate is better than the cosine similarity of the texts in 20 of 20 comparisons and worse in 0 (extremes: +4.9 points in APPNP with 1 label per class).
- **The best model with the gate** is above the best baseline with 1, 5, 20 and 500 labels per class (+0.3 to +4.9 points); not clearly different with 100 labels per class.
- **n-HDP-GNN, tuned,** is below the best baseline at every level (−18.9 to −1.0 points).
- **n-HDP-GNN as published** is below the best baseline at every level (−13.0 to −4.1 points).

## Accuracy on the test nodes, in %

Mean ± 95% interval over 10 graphs. Bold: the highest mean of a column.

| model | 1 | 5 | 20 | 100 | 500 |
|---|---|---|---|---|---|
| *with the n-HDP gate* |  |  |  |  |  |
| n-HDP-GNN, as published | 36.4 ± 4.5 | 64.5 ± 2.3 | 76.5 ± 1.1 | 81.7 ± 0.9 | 84.7 ± 0.9 |
| n-HDP-GNN, tuned | 24.2 ± 2.3 | 64.5 ± 4.4 | 78.7 ± 1.0 | 85.2 ± 1.2 | 87.8 ± 1.1 |
| APPNP + n-HDP gate | **48.0 ± 6.0** | **80.2 ± 2.2** | **86.4 ± 1.0** | 87.7 ± 0.9 | 88.2 ± 0.9 |
| GCNII + n-HDP gate | 35.9 ± 2.7 | 69.1 ± 2.7 | 82.6 ± 0.9 | 87.4 ± 0.7 | **89.1 ± 0.7** |
| SGC + n-HDP gate | 36.5 ± 5.1 | 70.9 ± 2.9 | 80.8 ± 1.3 | 84.6 ± 1.2 | 85.4 ± 1.2 |
| GCN + n-HDP gate | 40.9 ± 3.7 | 75.7 ± 2.2 | 85.0 ± 1.0 | 87.2 ± 1.0 | 87.8 ± 0.9 |
| *without it* |  |  |  |  |  |
| APPNP + cosine gate | 43.1 ± 3.8 | 77.5 ± 2.7 | 85.5 ± 1.0 | 87.3 ± 0.9 | 87.9 ± 1.0 |
| GCNII + cosine gate | 33.9 ± 2.5 | 66.5 ± 2.4 | 81.5 ± 0.9 | 86.8 ± 0.8 | 88.8 ± 0.8 |
| SGC + cosine gate | 32.6 ± 3.5 | 66.4 ± 3.2 | 79.1 ± 1.7 | 83.2 ± 1.3 | 84.3 ± 1.3 |
| GCN + cosine gate | 36.6 ± 2.8 | 73.0 ± 2.5 | 83.4 ± 1.3 | 86.4 ± 1.1 | 87.1 ± 1.1 |
| APPNP | 42.5 ± 4.0 | 74.7 ± 2.6 | 84.6 ± 1.0 | **87.8 ± 0.9** | 88.8 ± 0.9 |
| GCNII | 39.4 ± 3.5 | 68.7 ± 2.2 | 81.8 ± 1.2 | 86.8 ± 0.8 | 88.6 ± 0.6 |
| SGC | 29.8 ± 3.3 | 61.1 ± 2.9 | 75.7 ± 1.9 | 81.6 ± 1.3 | 82.6 ± 1.4 |
| GCN | 37.9 ± 3.9 | 74.1 ± 2.7 | 81.8 ± 1.2 | 83.8 ± 1.2 | 84.2 ± 1.1 |
| GAT | 35.9 ± 5.3 | 72.1 ± 3.1 | 80.6 ± 1.5 | 82.4 ± 1.2 | 82.7 ± 1.2 |
| MLP (text only) | 20.7 ± 2.5 | 35.5 ± 2.2 | 56.3 ± 1.0 | 70.6 ± 0.6 | 75.2 ± 0.5 |

## What the gate adds to each network, in points

The network tuned with the gate minus the same network tuned without it, on the same graphs. Mean ± 95% interval; bold: Holm-adjusted p < 0.05 over this table.

| network | 1 | 5 | 20 | 100 | 500 |
|---|---|---|---|---|---|
| SGC | **+6.7 ± 2.7** | **+9.8 ± 1.0** | **+5.1 ± 0.7** | **+3.0 ± 0.2** | **+2.8 ± 0.5** |
| APPNP | +5.5 ± 4.1 | **+5.5 ± 1.3** | **+1.8 ± 0.4** | −0.1 ± 0.2 | **−0.6 ± 0.2** |
| GCN | **+3.0 ± 2.0** | +1.6 ± 1.5 | **+3.2 ± 0.4** | **+3.4 ± 0.3** | **+3.6 ± 0.3** |
| GCNII | **−3.5 ± 2.3** | +0.4 ± 1.1 | **+0.8 ± 0.5** | **+0.6 ± 0.3** | **+0.5 ± 0.1** |

## The n-HDP gate against the cosine gate, in points

The control: the same network, tuned with the same search, whose edges are weighted by the cosine similarity of the features that stage B clusters. Bold: Holm-adjusted p < 0.05 over this table.

| network | 1 | 5 | 20 | 100 | 500 |
|---|---|---|---|---|---|
| SGC | **+3.9 ± 3.7** | **+4.5 ± 1.4** | **+1.7 ± 0.6** | **+1.4 ± 0.3** | **+1.2 ± 0.4** |
| APPNP | **+4.9 ± 3.5** | **+2.7 ± 1.0** | **+0.9 ± 0.1** | **+0.5 ± 0.2** | **+0.3 ± 0.2** |
| GCN | **+4.3 ± 2.8** | **+2.7 ± 0.8** | **+1.6 ± 0.4** | **+0.8 ± 0.3** | **+0.7 ± 0.3** |
| GCNII | **+2.0 ± 0.9** | **+2.6 ± 0.8** | **+1.1 ± 0.1** | **+0.6 ± 0.2** | **+0.3 ± 0.1** |

## Against the best baseline, in points

The best model of a group is picked by its validation accuracy, not by its test accuracy. The baselines are all models without the n-HDP gate, the cosine-gated ones included.

|  | 1 | 5 | 20 | 100 | 500 |
|---|---|---|---|---|---|
| best model with the gate | **+4.9 ± 3.5** | **+2.7 ± 1.0** | **+0.9 ± 0.1** | −0.1 ± 0.2 | **+0.3 ± 0.2** |
| *which is* | APPNP + n-HDP gate | APPNP + n-HDP gate | APPNP + n-HDP gate | APPNP + n-HDP gate | GCNII + n-HDP gate |
| n-HDP-GNN, tuned | **−18.9 ± 2.4** | **−13.0 ± 3.2** | **−6.8 ± 0.8** | **−2.7 ± 0.5** | **−1.0 ± 0.3** |
| n-HDP-GNN, as published | **−6.7 ± 5.4** | **−13.0 ± 1.7** | **−9.0 ± 1.0** | **−6.1 ± 0.5** | **−4.1 ± 0.3** |
| *compared with* | APPNP + cosine gate | APPNP + cosine gate | APPNP + cosine gate | APPNP | APPNP |

## The gate itself

The published stage B (64 atoms, full strength) against the planted truth. It uses no label. The graph is the same at every level.

|  | all levels |
|---|---|
| edges inside a class, share | 0.60 |
| the same share, weighted by the gate | 0.90 |
| mean gate of an edge inside a class | 0.46 |
| mean gate of an edge between classes | 0.07 |
| chance that the first is larger than the second | 0.85 |
| atoms that hold 90% of the nodes | 41 |

## Files

- `runs.jsonl.gz`: 640 runs, one JSON object per line (settings, seeds, scores, timings, the graph's SHA-256, versions, CPU)
- `accuracy.csv`: every mean, its interval and the single graphs
- `gain.csv`: the table above with p-values
- `control.csv`: the table above with p-values
- `versus.csv`: the table above with p-values
- `gate.csv`: the table above with p-values
- `graphs.csv`: the graphs of these runs and their SHA-256; `python -m nhdp_gnn.tag <graph> --seed <seed>` draws any of them again
