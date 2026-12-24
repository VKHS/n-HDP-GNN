# The reference graph

**Where does every model stand on the graph all scenarios start from?**

*Synthetic data: the documents, classes and edges are invented by [nhdp_gnn/tag.py](../../../nhdp_gnn/tag.py). The accuracies are measured on them. How the study was planned and which rules were fixed in advance: [docs/TAG.md](../../../docs/TAG.md).*

![The reference graph: accuracy with and without the n-HDP gate, and what the gate does](figure.png)

*Large dots: means with 95% intervals; small dots: the single graphs. In **c**, blue is clearly better (adjusted p below 0.05), orange clearly worse, grey no clear difference.*

## What came out

- **What the gate does to the messages.** Without seeing a label, the published gate changes the share of the message weight that stays inside a class from 60% to 90% on the reference graph.
- **The gate as a plug-in.** Added to a tuned network (SGC, APPNP, GCN, GCNII), the gate makes it better in 4 of 4 comparisons, worse in 0, and gives no clear difference in 0. The largest gain is +5.1 points (SGC on the reference graph).
- **Against the simplest gate.** In the same networks, tuned alike, the n-HDP gate is better than the cosine similarity of the texts in 4 of 4 comparisons and worse in 0 (extremes: +1.7 points in SGC on the reference graph).
- **The best model with the gate** is above the best baseline on the reference graph (+0.9 points).
- **n-HDP-GNN, tuned,** is below the best baseline on the reference graph (−6.8 points).
- **n-HDP-GNN as published** is below the best baseline on the reference graph (−9.0 points).

## Accuracy on the test nodes, in %

Mean ± 95% interval over 10 graphs. Bold: the highest mean of a column.

| model | reference graph |
|---|---|
| *with the n-HDP gate* |  |
| n-HDP-GNN, as published | 76.5 ± 1.1 |
| n-HDP-GNN, tuned | 78.7 ± 1.0 |
| APPNP + n-HDP gate | **86.4 ± 1.0** |
| GCNII + n-HDP gate | 82.6 ± 0.9 |
| SGC + n-HDP gate | 80.8 ± 1.3 |
| GCN + n-HDP gate | 85.0 ± 1.0 |
| *without it* |  |
| APPNP + cosine gate | 85.5 ± 1.0 |
| GCNII + cosine gate | 81.5 ± 0.9 |
| SGC + cosine gate | 79.1 ± 1.7 |
| GCN + cosine gate | 83.4 ± 1.3 |
| APPNP | 84.6 ± 1.0 |
| GCNII | 81.8 ± 1.2 |
| SGC | 75.7 ± 1.9 |
| GCN | 81.8 ± 1.2 |
| GAT | 80.6 ± 1.5 |
| MLP (text only) | 56.3 ± 1.0 |
| DropEdge | 81.9 ± 1.3 |
| PairNorm | 79.6 ± 1.6 |

## What the gate adds to each network, in points

The network tuned with the gate minus the same network tuned without it, on the same graphs. Mean ± 95% interval; bold: Holm-adjusted p < 0.05 over this table.

| network | reference graph |
|---|---|
| SGC | **+5.1 ± 0.7** |
| APPNP | **+1.8 ± 0.4** |
| GCN | **+3.2 ± 0.4** |
| GCNII | **+0.8 ± 0.5** |

## The n-HDP gate against the cosine gate, in points

The control: the same network, tuned with the same search, whose edges are weighted by the cosine similarity of the features that stage B clusters. Bold: Holm-adjusted p < 0.05 over this table.

| network | reference graph |
|---|---|
| SGC | **+1.7 ± 0.6** |
| APPNP | **+0.9 ± 0.1** |
| GCN | **+1.6 ± 0.4** |
| GCNII | **+1.1 ± 0.1** |

## Against the best baseline, in points

The best model of a group is picked by its validation accuracy, not by its test accuracy. The baselines are all models without the n-HDP gate, the cosine-gated ones included.

|  | reference graph |
|---|---|
| best model with the gate | **+0.9 ± 0.1** |
| *which is* | APPNP + n-HDP gate |
| n-HDP-GNN, tuned | **−6.8 ± 0.8** |
| n-HDP-GNN, as published | **−9.0 ± 1.0** |
| *compared with* | APPNP + cosine gate |

## The gate itself

The published stage B (64 atoms, full strength) against the planted truth. It uses no label.

|  | reference graph |
|---|---|
| edges inside a class, share | 0.60 |
| the same share, weighted by the gate | 0.90 |
| mean gate of an edge inside a class | 0.46 |
| mean gate of an edge between classes | 0.07 |
| chance that the first is larger than the second | 0.85 |
| atoms that hold 90% of the nodes | 41 |

## Files

- `runs.jsonl.gz`: 180 runs, one JSON object per line (settings, seeds, scores, timings, the graph's SHA-256, versions, CPU)
- `accuracy.csv`: every mean, its interval and the single graphs
- `gain.csv`: the table above with p-values
- `control.csv`: the table above with p-values
- `versus.csv`: the table above with p-values
- `gate.csv`: the table above with p-values
- `graphs.csv`: the graphs of these runs and their SHA-256; `python -m nhdp_gnn.tag <graph> --seed <seed>` draws any of them again
