# Short texts

**The gate reads the documents: how short may they be?**

*Synthetic data: the documents, classes and edges are invented by [nhdp_gnn/tag.py](../../../nhdp_gnn/tag.py). The accuracies are measured on them. How the study was planned and which rules were fixed in advance: [docs/TAG.md](../../../docs/TAG.md).*

![Short texts: accuracy with and without the n-HDP gate, and what the gate does](figure.png)

*Means over the graphs with 95% intervals. A clear difference (adjusted p below 0.05) has a filled marker in **g** and a coloured one in **h**, blue for better and orange for worse; open and grey markers are no clear difference.*

## What came out

- **What the gate does to the messages.** Without seeing a label, the published gate changes the share of the message weight that stays inside a class from 60% to 65% with 10 words per document and from 60% to 97% with 200 words per document.
- **The gate as a plug-in.** Added to a tuned network (SGC, APPNP, GCN, GCNII), the gate makes it better in 14 of 20 comparisons, worse in 5, and gives no clear difference in 1. The largest gain is +7.3 points (GCN with 200 words per document). The largest loss is −13.6 points (GCN with 10 words per document).
- **Against the simplest gate.** In the same networks, tuned alike, the n-HDP gate is better than the cosine similarity of the texts in 14 of 20 comparisons and worse in 2 (extremes: +2.0 points in SGC with 25 words per document and −1.9 points in SGC with 10 words per document).
- **The best model with the gate** is above the best baseline with 25, 50, 100 and 200 words per document (+0.1 to +1.5 points); below the best baseline with 10 words per document (−4.5 points).
- **n-HDP-GNN, tuned,** is below the best baseline at every level (−26.3 to −1.9 points).
- **n-HDP-GNN as published** is below the best baseline at every level (−38.0 to −1.8 points).

## Accuracy on the test nodes, in %

Mean ± 95% interval over 10 graphs. Bold: the highest mean of a column.

| model | 10 words | 25 words | 50 words | 100 words | 200 words |
|---|---|---|---|---|---|
| *with the n-HDP gate* |  |  |  |  |  |
| n-HDP-GNN, as published | 23.0 ± 0.9 | 53.4 ± 1.7 | 76.5 ± 1.1 | 86.9 ± 0.9 | 92.0 ± 0.8 |
| n-HDP-GNN, tuned | 34.7 ± 2.1 | 61.4 ± 2.4 | 78.7 ± 1.0 | 87.8 ± 1.0 | 91.9 ± 0.8 |
| APPNP + n-HDP gate | 56.4 ± 2.1 | **78.6 ± 1.3** | **86.4 ± 1.0** | 89.7 ± 0.9 | 91.1 ± 0.7 |
| GCNII + n-HDP gate | 44.3 ± 2.3 | 68.4 ± 1.8 | 82.6 ± 0.9 | **90.3 ± 0.8** | **93.9 ± 0.5** |
| SGC + n-HDP gate | 40.6 ± 2.1 | 67.5 ± 2.0 | 80.8 ± 1.3 | 87.1 ± 1.2 | 90.2 ± 0.9 |
| GCN + n-HDP gate | 47.4 ± 2.2 | 73.7 ± 1.7 | 85.0 ± 1.0 | 89.9 ± 1.0 | 92.1 ± 0.7 |
| *without it* |  |  |  |  |  |
| APPNP + cosine gate | 56.6 ± 2.2 | 77.1 ± 1.2 | 85.5 ± 1.0 | 89.1 ± 1.0 | 91.0 ± 0.7 |
| GCNII + cosine gate | 44.0 ± 2.0 | 67.1 ± 1.8 | 81.5 ± 0.9 | 89.9 ± 0.8 | 93.8 ± 0.5 |
| SGC + cosine gate | 42.4 ± 2.1 | 65.6 ± 2.0 | 79.1 ± 1.7 | 86.5 ± 1.2 | 89.5 ± 1.0 |
| GCN + cosine gate | 48.1 ± 2.2 | 72.0 ± 1.6 | 83.4 ± 1.3 | 89.2 ± 0.9 | 91.6 ± 0.7 |
| APPNP | 54.5 ± 2.3 | 75.2 ± 1.4 | 84.6 ± 1.0 | 88.9 ± 1.0 | 90.7 ± 0.9 |
| GCNII | 50.5 ± 2.3 | 72.2 ± 1.6 | 81.8 ± 1.2 | 87.4 ± 0.9 | 90.6 ± 0.7 |
| SGC | 47.8 ± 2.8 | 66.2 ± 2.5 | 75.7 ± 1.9 | 81.0 ± 1.5 | 83.3 ± 1.4 |
| GCN | **60.9 ± 2.4** | 76.6 ± 1.5 | 81.8 ± 1.2 | 83.9 ± 1.2 | 84.9 ± 1.1 |
| GAT | 60.6 ± 3.0 | 76.2 ± 1.9 | 80.6 ± 1.5 | 82.3 ± 1.4 | 83.1 ± 1.2 |
| MLP (text only) | 21.7 ± 0.6 | 36.6 ± 1.0 | 56.3 ± 1.0 | 74.0 ± 1.1 | 86.7 ± 0.6 |

## What the gate adds to each network, in points

The network tuned with the gate minus the same network tuned without it, on the same graphs. Mean ± 95% interval; bold: Holm-adjusted p < 0.05 over this table.

| network | 10 words | 25 words | 50 words | 100 words | 200 words |
|---|---|---|---|---|---|
| SGC | **−7.3 ± 1.3** | **+1.3 ± 0.9** | **+5.1 ± 0.7** | **+6.1 ± 0.8** | **+6.9 ± 0.7** |
| APPNP | **+1.9 ± 0.7** | **+3.4 ± 0.7** | **+1.8 ± 0.4** | **+0.8 ± 0.3** | +0.4 ± 0.4 |
| GCN | **−13.6 ± 0.8** | **−2.9 ± 0.7** | **+3.2 ± 0.4** | **+5.9 ± 0.4** | **+7.3 ± 0.5** |
| GCNII | **−6.2 ± 1.2** | **−3.8 ± 1.0** | **+0.8 ± 0.5** | **+2.9 ± 0.3** | **+3.3 ± 0.4** |

## The n-HDP gate against the cosine gate, in points

The control: the same network, tuned with the same search, whose edges are weighted by the cosine similarity of the features that stage B clusters. Bold: Holm-adjusted p < 0.05 over this table.

| network | 10 words | 25 words | 50 words | 100 words | 200 words |
|---|---|---|---|---|---|
| SGC | **−1.9 ± 0.6** | **+2.0 ± 0.8** | **+1.7 ± 0.6** | **+0.6 ± 0.3** | **+0.6 ± 0.2** |
| APPNP | −0.2 ± 0.4 | **+1.5 ± 0.3** | **+0.9 ± 0.1** | **+0.6 ± 0.2** | +0.1 ± 0.2 |
| GCN | **−0.8 ± 0.4** | **+1.7 ± 0.4** | **+1.6 ± 0.4** | **+0.7 ± 0.3** | **+0.5 ± 0.3** |
| GCNII | +0.3 ± 0.5 | **+1.3 ± 0.3** | **+1.1 ± 0.1** | **+0.4 ± 0.1** | +0.1 ± 0.1 |

## Against the best baseline, in points

The best model of a group is picked by its validation accuracy, not by its test accuracy. The baselines are all models without the n-HDP gate, the cosine-gated ones included.

|  | 10 words | 25 words | 50 words | 100 words | 200 words |
|---|---|---|---|---|---|
| best model with the gate | **−4.5 ± 0.9** | **+1.5 ± 0.3** | **+0.9 ± 0.1** | **+0.4 ± 0.1** | **+0.1 ± 0.1** |
| *which is* | APPNP + n-HDP gate | APPNP + n-HDP gate | APPNP + n-HDP gate | GCNII + n-HDP gate | GCNII + n-HDP gate |
| n-HDP-GNN, tuned | **−26.3 ± 1.0** | **−15.7 ± 1.6** | **−6.8 ± 0.8** | **−2.1 ± 0.7** | **−1.9 ± 0.5** |
| n-HDP-GNN, as published | **−38.0 ± 2.0** | **−23.7 ± 1.1** | **−9.0 ± 1.0** | **−3.0 ± 0.6** | **−1.8 ± 0.5** |
| *compared with* | GCN | APPNP + cosine gate | APPNP + cosine gate | GCNII + cosine gate | GCNII + cosine gate |

## The gate itself

The published stage B (64 atoms, full strength) against the planted truth. It uses no label.

|  | 10 words | 25 words | 50 words | 100 words | 200 words |
|---|---|---|---|---|---|
| edges inside a class, share | 0.60 | 0.60 | 0.60 | 0.60 | 0.60 |
| the same share, weighted by the gate | 0.65 | 0.78 | 0.90 | 0.95 | 0.97 |
| mean gate of an edge inside a class | 0.15 | 0.28 | 0.46 | 0.51 | 0.54 |
| mean gate of an edge between classes | 0.12 | 0.12 | 0.07 | 0.04 | 0.03 |
| chance that the first is larger than the second | 0.54 | 0.68 | 0.85 | 0.89 | 0.92 |
| atoms that hold 90% of the nodes | 21 | 27 | 41 | 50 | 51 |

## Files

- `runs.jsonl.gz`: 640 runs, one JSON object per line (settings, seeds, scores, timings, the graph's SHA-256, versions, CPU)
- `accuracy.csv`: every mean, its interval and the single graphs
- `gain.csv`: the table above with p-values
- `control.csv`: the table above with p-values
- `versus.csv`: the table above with p-values
- `gate.csv`: the table above with p-values
- `graphs.csv`: the graphs of these runs and their SHA-256; `python -m nhdp_gnn.tag <graph> --seed <seed>` draws any of them again
