# Unequal classes

**What happens to small classes, with 1% of the nodes labelled at random?**

*Synthetic data: the documents, classes and edges are invented by [nhdp_gnn/tag.py](../../../nhdp_gnn/tag.py). The accuracies are measured on them. How the study was planned and which rules were fixed in advance: [docs/TAG.md](../../../docs/TAG.md).*

![Unequal classes: accuracy with and without the n-HDP gate, and what the gate does](figure.png)

*Means over the graphs with 95% intervals. A clear difference (adjusted p below 0.05) has a filled marker in **g** and a coloured one in **h**, blue for better and orange for worse; open and grey markers are no clear difference.*

## What came out

- **What the gate does to the messages.** Without seeing a label, the published gate changes the share of the message weight that stays inside a class from 60% to 91% at 1 : 1 and from 66% to 90% at 100 : 1.
- **The gate as a plug-in.** Added to a tuned network (SGC, APPNP, GCN, GCNII), the gate makes it better in 10 of 16 comparisons, worse in 0, and gives no clear difference in 6. The largest gain is +4.6 points (SGC at 1 : 1).
- **Against the simplest gate.** In the same networks, tuned alike, the n-HDP gate is better than the cosine similarity of the texts in 15 of 16 comparisons and worse in 0 (extremes: +5.2 points in SGC at 10 : 1).
- **The best model with the gate** is above the best baseline at 1 : 1, 10 : 1 and 100 : 1 (+0.9 to +1.7 points); not clearly different at 30 : 1.
- **n-HDP-GNN, tuned,** is below the best baseline at every level (−7.4 to −5.4 points).
- **n-HDP-GNN as published** is below the best baseline at every level (−10.3 to −4.2 points).

## Macro-F1 (every class counts the same) on the test nodes, in %

Mean ± 95% interval over 10 graphs. Bold: the highest mean of a column.

| model | 1 : 1 | 10 : 1 | 30 : 1 | 100 : 1 |
|---|---|---|---|---|
| *with the n-HDP gate* |  |  |  |  |
| n-HDP-GNN, as published | 75.7 ± 1.3 | 70.9 ± 1.9 | 59.1 ± 2.4 | 48.4 ± 2.0 |
| n-HDP-GNN, tuned | 80.4 ± 1.2 | 71.3 ± 1.9 | 56.9 ± 2.0 | 47.2 ± 2.4 |
| APPNP + n-HDP gate | **86.9 ± 0.9** | **79.5 ± 2.1** | **66.3 ± 3.3** | **54.3 ± 2.9** |
| GCNII + n-HDP gate | 83.4 ± 1.3 | 73.1 ± 1.9 | 59.3 ± 2.1 | 49.8 ± 2.4 |
| SGC + n-HDP gate | 81.6 ± 1.4 | 66.4 ± 3.2 | 50.6 ± 1.7 | 35.8 ± 8.7 |
| GCN + n-HDP gate | 85.2 ± 1.0 | 74.0 ± 2.4 | 56.8 ± 1.8 | 47.5 ± 2.2 |
| *without it* |  |  |  |  |
| APPNP + cosine gate | 86.0 ± 0.9 | 78.3 ± 2.1 | 64.2 ± 1.7 | 52.4 ± 2.6 |
| GCNII + cosine gate | 82.3 ± 1.3 | 71.5 ± 2.0 | 57.9 ± 2.1 | 48.5 ± 2.2 |
| SGC + cosine gate | 79.6 ± 1.5 | 61.3 ± 2.9 | 46.5 ± 1.1 | 33.0 ± 7.6 |
| GCN + cosine gate | 83.8 ± 1.1 | 71.1 ± 2.3 | 54.2 ± 1.6 | 45.1 ± 2.2 |
| APPNP | 85.3 ± 1.1 | 76.7 ± 2.3 | 63.5 ± 3.0 | 52.6 ± 3.5 |
| GCNII | 82.4 ± 1.2 | 70.8 ± 2.7 | 58.0 ± 1.5 | 48.4 ± 2.0 |
| SGC | 77.0 ± 1.8 | 64.3 ± 2.4 | 50.9 ± 1.9 | 41.4 ± 2.7 |
| GCN | 82.3 ± 1.3 | 70.8 ± 2.7 | 54.3 ± 1.6 | 44.7 ± 2.0 |
| GAT | 81.1 ± 1.3 | 40.5 ± 2.8 | 30.9 ± 1.6 | 26.6 ± 1.9 |
| MLP (text only) | 56.1 ± 1.3 | 36.7 ± 1.5 | 30.0 ± 1.4 | 25.3 ± 1.1 |

## What the gate adds to each network, in points

The network tuned with the gate minus the same network tuned without it, on the same graphs. Mean ± 95% interval; bold: Holm-adjusted p < 0.05 over this table.

| network | 1 : 1 | 10 : 1 | 30 : 1 | 100 : 1 |
|---|---|---|---|---|
| SGC | **+4.6 ± 0.6** | **+2.1 ± 1.3** | −0.3 ± 1.1 | −5.7 ± 6.9 |
| APPNP | **+1.6 ± 0.3** | **+2.8 ± 0.5** | +2.8 ± 2.7 | +1.7 ± 1.2 |
| GCN | **+2.8 ± 0.3** | **+3.3 ± 0.8** | **+2.6 ± 0.9** | **+2.9 ± 0.6** |
| GCNII | **+1.0 ± 0.5** | **+2.3 ± 1.2** | +1.3 ± 2.0 | +1.4 ± 1.4 |

## The n-HDP gate against the cosine gate, in points

The control: the same network, tuned with the same search, whose edges are weighted by the cosine similarity of the features that stage B clusters. Bold: Holm-adjusted p < 0.05 over this table.

| network | 1 : 1 | 10 : 1 | 30 : 1 | 100 : 1 |
|---|---|---|---|---|
| SGC | **+2.0 ± 0.3** | **+5.2 ± 1.1** | **+4.1 ± 1.3** | **+2.8 ± 1.3** |
| APPNP | **+0.9 ± 0.3** | **+1.2 ± 0.4** | +2.1 ± 2.3 | **+1.9 ± 0.8** |
| GCN | **+1.4 ± 0.3** | **+3.0 ± 0.7** | **+2.6 ± 0.8** | **+2.4 ± 0.9** |
| GCNII | **+1.1 ± 0.2** | **+1.6 ± 0.5** | **+1.4 ± 0.6** | **+1.2 ± 0.3** |

## Against the best baseline, in points

The best model of a group is picked by its validation accuracy, not by its test accuracy. The baselines are all models without the n-HDP gate, the cosine-gated ones included.

|  | 1 : 1 | 10 : 1 | 30 : 1 | 100 : 1 |
|---|---|---|---|---|
| best model with the gate | **+0.9 ± 0.3** | **+1.2 ± 0.4** | +2.1 ± 2.3 | **+1.7 ± 1.2** |
| *which is* | APPNP + n-HDP gate | APPNP + n-HDP gate | APPNP + n-HDP gate | APPNP + n-HDP gate |
| n-HDP-GNN, tuned | **−5.6 ± 0.7** | **−7.0 ± 1.0** | **−7.4 ± 1.4** | **−5.4 ± 1.7** |
| n-HDP-GNN, as published | **−10.3 ± 0.9** | **−7.4 ± 1.8** | **−5.1 ± 1.5** | **−4.2 ± 2.3** |
| *compared with* | APPNP + cosine gate | APPNP + cosine gate | APPNP + cosine gate | APPNP |

## The gate itself

The published stage B (64 atoms, full strength) against the planted truth. It uses no label.

|  | 1 : 1 | 10 : 1 | 30 : 1 | 100 : 1 |
|---|---|---|---|---|
| edges inside a class, share | 0.60 | 0.63 | 0.63 | 0.66 |
| the same share, weighted by the gate | 0.91 | 0.91 | 0.90 | 0.90 |
| mean gate of an edge inside a class | 0.45 | 0.45 | 0.43 | 0.40 |
| mean gate of an edge between classes | 0.07 | 0.07 | 0.08 | 0.08 |
| chance that the first is larger than the second | 0.85 | 0.84 | 0.82 | 0.81 |
| atoms that hold 90% of the nodes | 42 | 39 | 37 | 35 |

## Files

- `runs.jsonl.gz`: 640 runs, one JSON object per line (settings, seeds, scores, timings, the graph's SHA-256, versions, CPU)
- `accuracy.csv`: every mean, its interval and the single graphs
- `gain.csv`: the table above with p-values
- `control.csv`: the table above with p-values
- `versus.csv`: the table above with p-values
- `gate.csv`: the table above with p-values
- `graphs.csv`: the graphs of these runs and their SHA-256; `python -m nhdp_gnn.tag <graph> --seed <seed>` draws any of them again
