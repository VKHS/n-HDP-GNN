# Noisy edges

**Does the gate keep the messages clean when edges join random nodes?**

*Synthetic data: the documents, classes and edges are invented by [nhdp_gnn/tag.py](../../../nhdp_gnn/tag.py). The accuracies are measured on them. How the study was planned and which rules were fixed in advance: [docs/TAG.md](../../../docs/TAG.md).*

![Noisy edges: accuracy with and without the n-HDP gate, and what the gate does](figure.png)

*Means over the graphs with 95% intervals. A clear difference (adjusted p below 0.05) has a filled marker in **g** and a coloured one in **h**, blue for better and orange for worse; open and grey markers are no clear difference.*

## What came out

- **What the gate does to the messages.** Without seeing a label, the published gate changes the share of the message weight that stays inside a class from 66% to 92% at 0% random edges and from 22% to 38% at 80% random edges.
- **The gate as a plug-in.** Added to a tuned network (SGC, APPNP, GCN, GCNII), the gate makes it better in 23 of 24 comparisons, worse in 0, and gives no clear difference in 1. The largest gain is +9.5 points (GCN at 80% random edges).
- **Against the simplest gate.** In the same networks, tuned alike, the n-HDP gate is better than the cosine similarity of the texts in 14 of 24 comparisons and worse in 6 (extremes: +1.9 points in SGC at 0% random edges and −2.6 points in SGC at 80% random edges).
- **The best model with the gate** is above the best baseline at 0%, 10%, 20% and 40% random edges (+0.6 to +1.0 points); below the best baseline at 60% random edges (−1.1 points); not clearly different at 80% random edges.
- **n-HDP-GNN, tuned,** is below the best baseline at every level (−11.6 to −5.1 points).
- **n-HDP-GNN as published** is below the best baseline at every level (−13.0 to −7.7 points).

## Accuracy on the test nodes, in %

Mean ± 95% interval over 10 graphs. Bold: the highest mean of a column.

| model | 0% | 10% | 20% | 40% | 60% | 80% |
|---|---|---|---|---|---|---|
| *with the n-HDP gate* |  |  |  |  |  |  |
| n-HDP-GNN, as published | 78.4 ± 1.1 | 76.5 ± 1.1 | 72.7 ± 1.5 | 64.9 ± 1.1 | 54.3 ± 1.8 | 45.9 ± 2.2 |
| n-HDP-GNN, tuned | 81.0 ± 1.4 | 78.7 ± 1.0 | 75.7 ± 1.8 | 67.6 ± 1.2 | 56.0 ± 2.0 | 45.4 ± 1.3 |
| APPNP + n-HDP gate | **87.1 ± 1.1** | **86.4 ± 1.0** | **84.7 ± 0.9** | **77.6 ± 1.1** | 66.2 ± 1.5 | 55.7 ± 1.2 |
| GCNII + n-HDP gate | 84.6 ± 1.1 | 82.6 ± 0.9 | 79.3 ± 0.9 | 71.2 ± 0.9 | 63.2 ± 1.0 | 56.9 ± 1.0 |
| SGC + n-HDP gate | 83.3 ± 1.5 | 80.8 ± 1.3 | 77.5 ± 1.4 | 66.5 ± 1.5 | 50.3 ± 1.4 | 36.3 ± 1.5 |
| GCN + n-HDP gate | 86.4 ± 1.2 | 85.0 ± 1.0 | 82.7 ± 1.1 | 75.5 ± 1.0 | 63.4 ± 1.5 | 51.0 ± 1.7 |
| *without it* |  |  |  |  |  |  |
| APPNP + cosine gate | 86.2 ± 1.1 | 85.5 ± 1.0 | 83.8 ± 1.0 | 77.0 ± 1.1 | **67.3 ± 1.2** | **57.0 ± 1.2** |
| GCNII + cosine gate | 83.8 ± 1.0 | 81.5 ± 0.9 | 77.8 ± 1.0 | 70.1 ± 0.9 | 63.0 ± 0.9 | 57.0 ± 1.0 |
| SGC + cosine gate | 81.3 ± 1.6 | 79.1 ± 1.7 | 75.9 ± 1.6 | 65.9 ± 2.0 | 52.5 ± 2.0 | 38.8 ± 1.0 |
| GCN + cosine gate | 84.9 ± 1.3 | 83.4 ± 1.3 | 81.5 ± 1.4 | 75.0 ± 1.3 | 65.3 ± 1.3 | 53.0 ± 1.1 |
| APPNP | 86.0 ± 1.1 | 84.6 ± 1.0 | 81.9 ± 1.0 | 73.3 ± 1.2 | 63.3 ± 1.0 | 55.7 ± 1.0 |
| GCNII | 83.2 ± 1.3 | 81.8 ± 1.2 | 78.5 ± 1.0 | 69.7 ± 1.1 | 60.8 ± 0.8 | 53.8 ± 0.9 |
| SGC | 79.1 ± 1.7 | 75.7 ± 1.9 | 71.4 ± 1.8 | 58.5 ± 1.8 | 43.1 ± 1.1 | 30.6 ± 0.9 |
| GCN | 83.4 ± 1.4 | 81.8 ± 1.2 | 79.5 ± 1.2 | 70.7 ± 1.4 | 56.3 ± 1.4 | 41.5 ± 1.2 |
| GAT | 82.3 ± 1.5 | 80.6 ± 1.5 | 77.7 ± 1.7 | 68.4 ± 1.5 | 51.6 ± 2.4 | 37.4 ± 1.7 |
| MLP (text only) | 56.3 ± 1.0 | 56.3 ± 1.0 | 56.3 ± 1.0 | 56.3 ± 1.0 | 56.3 ± 1.0 | 56.3 ± 1.0 |

## What the gate adds to each network, in points

The network tuned with the gate minus the same network tuned without it, on the same graphs. Mean ± 95% interval; bold: Holm-adjusted p < 0.05 over this table.

| network | 0% | 10% | 20% | 40% | 60% | 80% |
|---|---|---|---|---|---|---|
| SGC | **+4.2 ± 0.4** | **+5.1 ± 0.7** | **+6.2 ± 0.8** | **+8.0 ± 1.0** | **+7.1 ± 1.0** | **+5.7 ± 1.1** |
| APPNP | **+1.1 ± 0.2** | **+1.8 ± 0.4** | **+2.8 ± 0.5** | **+4.3 ± 0.6** | **+2.9 ± 0.7** | 0.0 ± 0.7 |
| GCN | **+2.9 ± 0.5** | **+3.2 ± 0.4** | **+3.2 ± 0.5** | **+4.8 ± 0.7** | **+7.1 ± 0.6** | **+9.5 ± 0.9** |
| GCNII | **+1.4 ± 0.5** | **+0.8 ± 0.5** | **+0.8 ± 0.4** | **+1.5 ± 0.8** | **+2.4 ± 0.7** | **+3.1 ± 0.5** |

## The n-HDP gate against the cosine gate, in points

The control: the same network, tuned with the same search, whose edges are weighted by the cosine similarity of the features that stage B clusters. Bold: Holm-adjusted p < 0.05 over this table.

| network | 0% | 10% | 20% | 40% | 60% | 80% |
|---|---|---|---|---|---|---|
| SGC | **+1.9 ± 0.4** | **+1.7 ± 0.6** | **+1.6 ± 0.5** | +0.5 ± 1.1 | **−2.2 ± 1.3** | **−2.6 ± 1.3** |
| APPNP | **+0.9 ± 0.1** | **+0.9 ± 0.1** | **+1.0 ± 0.3** | **+0.6 ± 0.4** | **−1.1 ± 0.6** | **−1.4 ± 0.7** |
| GCN | **+1.4 ± 0.4** | **+1.6 ± 0.4** | **+1.2 ± 0.5** | +0.5 ± 0.6 | **−1.9 ± 0.7** | **−2.0 ± 1.2** |
| GCNII | **+0.8 ± 0.3** | **+1.1 ± 0.1** | **+1.5 ± 0.3** | **+1.1 ± 0.3** | +0.2 ± 0.5 | −0.1 ± 0.2 |

## Against the best baseline, in points

The best model of a group is picked by its validation accuracy, not by its test accuracy. The baselines are all models without the n-HDP gate, the cosine-gated ones included.

|  | 0% | 10% | 20% | 40% | 60% | 80% |
|---|---|---|---|---|---|---|
| best model with the gate | **+0.9 ± 0.1** | **+0.9 ± 0.1** | **+1.0 ± 0.3** | **+0.6 ± 0.4** | **−1.1 ± 0.6** | −0.1 ± 0.7 |
| *which is* | APPNP + n-HDP gate | APPNP + n-HDP gate | APPNP + n-HDP gate | APPNP + n-HDP gate | APPNP + n-HDP gate | GCNII + n-HDP gate |
| n-HDP-GNN, tuned | **−5.1 ± 0.7** | **−6.8 ± 0.8** | **−8.1 ± 1.2** | **−9.5 ± 1.0** | **−11.3 ± 1.3** | **−11.6 ± 0.9** |
| n-HDP-GNN, as published | **−7.7 ± 0.6** | **−9.0 ± 1.0** | **−11.0 ± 1.1** | **−12.1 ± 1.4** | **−13.0 ± 1.7** | **−11.1 ± 2.3** |
| *compared with* | APPNP + cosine gate | APPNP + cosine gate | APPNP + cosine gate | APPNP + cosine gate | APPNP + cosine gate | APPNP + cosine gate |

## The gate itself

The published stage B (64 atoms, full strength) against the planted truth. It uses no label.

|  | 0% | 10% | 20% | 40% | 60% | 80% |
|---|---|---|---|---|---|---|
| edges inside a class, share | 0.66 | 0.60 | 0.54 | 0.43 | 0.33 | 0.22 |
| the same share, weighted by the gate | 0.92 | 0.90 | 0.88 | 0.78 | 0.58 | 0.38 |
| mean gate of an edge inside a class | 0.46 | 0.46 | 0.45 | 0.39 | 0.31 | 0.27 |
| mean gate of an edge between classes | 0.08 | 0.07 | 0.07 | 0.08 | 0.11 | 0.12 |
| chance that the first is larger than the second | 0.84 | 0.85 | 0.84 | 0.77 | 0.67 | 0.62 |
| atoms that hold 90% of the nodes | 41 | 41 | 41 | 40 | 33 | 32 |

## Files

- `runs.jsonl.gz`: 800 runs, one JSON object per line (settings, seeds, scores, timings, the graph's SHA-256, versions, CPU)
- `accuracy.csv`: every mean, its interval and the single graphs
- `gain.csv`: the table above with p-values
- `control.csv`: the table above with p-values
- `versus.csv`: the table above with p-values
- `gate.csv`: the table above with p-values
- `graphs.csv`: the graphs of these runs and their SHA-256; `python -m nhdp_gnn.tag <graph> --seed <seed>` draws any of them again
