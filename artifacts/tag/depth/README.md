# Depth

**Does the n-HDP gate stop over-smoothing when a network gets deep?**

*Synthetic data: the documents, classes and edges are invented by [nhdp_gnn/tag.py](../../../nhdp_gnn/tag.py). The accuracies are measured on them. How the study was planned and which rules were fixed in advance: [docs/TAG.md](../../../docs/TAG.md).*

![Depth: accuracy with and without the n-HDP gate, and what the gate does](figure.png)

*Means over the graphs with 95% intervals. A clear difference (adjusted p below 0.05) has a filled marker in **g** and a coloured one in **h**, blue for better and orange for worse; open and grey markers are no clear difference.*

## What came out

- **What the gate does to the messages.** Without seeing a label, the published gate raises the share of the message weight that stays inside a class from 60% to 90%.
- **Over-smoothing.** From 2 to 32 layers the accuracy changes by −44.8 points in SGC (+9.7 with the published gate), +0.9 points in APPNP (+5.4 with the published gate), −69.0 points in GCN (−66.8 with the published gate) and +5.3 points in GCNII (+4.9 with the published gate).
- At 32 layers the published gate changes the accuracy of SGC by +51.3 points, APPNP by −0.5 points, GCN by +0.4 points (no clear difference) and GCNII by −5.2 points.
- SGC has no trained layers between its steps, so it shows what the messages are worth: with the gate they still give 82.1% after 32 steps. A GCN of that depth gets the same messages and reaches 13.2%: what fails there is the training of many layers, and the gate does not change that.
- The published n-HDP-GNN changes by +1.8 points from 2 to 32 layers.
- **The gate as a plug-in.** Added to a tuned network (SGC, APPNP, GCN, GCNII), the gate makes it better in 11 of 20 comparisons, worse in 1, and gives no clear difference in 8. The largest gain is +37.8 points (SGC at 32 layers).
- **Against the simplest gate.** In the same networks, tuned alike, the n-HDP gate is better than the cosine similarity of the texts in 17 of 20 comparisons and worse in 0 (extremes: +16.1 points in SGC at 32 layers).
- **The best model with the gate** is above the best baseline at every level (+0.9 to +1.6 points).
- **n-HDP-GNN, tuned,** is below the best baseline at every level (−5.9 to −4.6 points).
- **n-HDP-GNN as published** is below the best baseline at every level (−7.3 to −5.9 points).

## Accuracy on the test nodes, in %

Mean ± 95% interval over 10 graphs. Bold: the highest mean of a column.

| model | 2 layers | 4 layers | 8 layers | 16 layers | 32 layers |
|---|---|---|---|---|---|
| *with the n-HDP gate* |  |  |  |  |  |
| n-HDP-GNN, as published | 76.5 ± 0.9 | 78.4 ± 1.2 | 79.6 ± 1.0 | 79.5 ± 1.4 | 78.3 ± 1.7 |
| n-HDP-GNN, tuned | 78.6 ± 1.0 | 80.2 ± 1.3 | 80.3 ± 1.5 | 79.9 ± 1.4 | 79.6 ± 1.7 |
| APPNP + n-HDP gate | 83.6 ± 1.1 | **85.7 ± 1.0** | **86.4 ± 1.0** | **86.6 ± 0.9** | **86.6 ± 0.9** |
| GCNII + n-HDP gate | 78.5 ± 1.2 | 81.2 ± 1.1 | 82.6 ± 1.0 | 82.6 ± 0.9 | 81.6 ± 1.0 |
| SGC + n-HDP gate | 76.2 ± 1.2 | 80.8 ± 1.3 | 81.1 ± 1.5 | 78.0 ± 1.8 | 68.6 ± 2.6 |
| GCN + n-HDP gate | **85.0 ± 1.0** | 81.2 ± 1.7 | 16.1 ± 2.8 | 13.1 ± 1.4 | 14.3 ± 1.2 |
| APPNP + n-HDP gate (published strength) | 78.4 ± 0.9 | 81.0 ± 0.9 | 82.7 ± 0.8 | 83.5 ± 0.9 | 83.8 ± 0.9 |
| GCNII + n-HDP gate (published strength) | 73.5 ± 0.9 | 76.5 ± 1.0 | 78.4 ± 0.7 | 79.5 ± 0.7 | 78.4 ± 0.9 |
| SGC + n-HDP gate (published strength) | 72.4 ± 1.1 | 77.1 ± 1.3 | 80.0 ± 1.3 | 81.4 ± 1.3 | 82.1 ± 1.1 |
| GCN + n-HDP gate (published strength) | 80.0 ± 0.8 | 77.8 ± 1.6 | 14.1 ± 1.9 | 13.6 ± 1.7 | 13.2 ± 2.3 |
| *without it* |  |  |  |  |  |
| APPNP + cosine gate | 82.3 ± 1.1 | 84.8 ± 1.1 | 85.5 ± 1.0 | 85.7 ± 1.0 | 85.6 ± 1.0 |
| GCNII + cosine gate | 77.2 ± 1.3 | 80.0 ± 1.2 | 81.8 ± 1.1 | 81.6 ± 0.9 | 80.5 ± 0.9 |
| SGC + cosine gate | 73.8 ± 1.6 | 79.1 ± 1.7 | 78.6 ± 1.7 | 73.5 ± 1.8 | 52.5 ± 2.5 |
| GCN + cosine gate | 83.4 ± 1.3 | 78.9 ± 2.0 | 14.1 ± 2.4 | 14.0 ± 1.2 | 14.6 ± 1.1 |
| APPNP | 83.3 ± 1.1 | 84.6 ± 1.0 | 84.6 ± 1.0 | 84.4 ± 1.1 | 84.3 ± 1.1 |
| GCNII | 78.3 ± 1.5 | 79.7 ± 0.9 | 81.9 ± 1.1 | 83.1 ± 1.1 | 83.6 ± 1.0 |
| SGC | 75.7 ± 1.9 | 75.0 ± 1.8 | 70.0 ± 1.8 | 53.2 ± 2.4 | 30.8 ± 3.2 |
| GCN | 81.8 ± 1.2 | 75.2 ± 2.1 | 24.6 ± 6.5 | 12.6 ± 1.5 | 12.8 ± 1.5 |
| GAT | 80.6 ± 1.5 | 64.1 ± 6.2 | 12.7 ± 1.4 | 15.0 ± 1.3 | 13.8 ± 2.7 |
| DropEdge | 81.9 ± 1.3 | 74.5 ± 2.5 | 13.9 ± 1.6 | 13.9 ± 1.1 | 13.9 ± 1.0 |
| PairNorm | 79.6 ± 1.6 | 69.8 ± 3.6 | 15.5 ± 3.7 | 14.1 ± 1.3 | 12.4 ± 2.4 |

## What the gate adds to each network, in points

The network tuned with the gate minus the same network tuned without it, on the same graphs. Mean ± 95% interval; bold: Holm-adjusted p < 0.05 over this table.

| network | 2 layers | 4 layers | 8 layers | 16 layers | 32 layers |
|---|---|---|---|---|---|
| SGC | +0.6 ± 1.0 | **+5.8 ± 0.7** | **+11.1 ± 0.9** | **+24.8 ± 1.6** | **+37.8 ± 3.1** |
| APPNP | +0.3 ± 0.3 | **+1.2 ± 0.4** | **+1.8 ± 0.4** | **+2.3 ± 0.5** | **+2.4 ± 0.5** |
| GCN | **+3.2 ± 0.4** | **+6.0 ± 0.8** | −8.5 ± 7.1 | +0.5 ± 1.5 | +1.5 ± 1.2 |
| GCNII | +0.2 ± 1.3 | **+1.5 ± 0.8** | +0.7 ± 0.5 | −0.4 ± 0.5 | **−2.0 ± 0.6** |

## The n-HDP gate against the cosine gate, in points

The control: the same network, tuned with the same search, whose edges are weighted by the cosine similarity of the features that stage B clusters. Bold: Holm-adjusted p < 0.05 over this table.

| network | 2 layers | 4 layers | 8 layers | 16 layers | 32 layers |
|---|---|---|---|---|---|
| SGC | **+2.4 ± 0.8** | **+1.7 ± 0.6** | **+2.5 ± 0.5** | **+4.5 ± 0.6** | **+16.1 ± 1.2** |
| APPNP | **+1.4 ± 0.3** | **+1.0 ± 0.2** | **+0.9 ± 0.1** | **+0.9 ± 0.3** | **+1.0 ± 0.3** |
| GCN | **+1.6 ± 0.4** | **+2.4 ± 0.4** | +2.1 ± 2.6 | −0.9 ± 0.9 | −0.3 ± 1.3 |
| GCNII | **+1.3 ± 0.3** | **+1.2 ± 0.2** | **+0.8 ± 0.2** | **+1.1 ± 0.2** | **+1.1 ± 0.2** |

## Against the best baseline, in points

The best model of a group is picked by its validation accuracy, not by its test accuracy. The baselines are all models without the n-HDP gate, the cosine-gated ones included.

|  | 2 layers | 4 layers | 8 layers | 16 layers | 32 layers |
|---|---|---|---|---|---|
| best model with the gate | **+1.6 ± 0.4** | **+1.0 ± 0.2** | **+0.9 ± 0.1** | **+0.9 ± 0.3** | **+1.0 ± 0.3** |
| *which is* | GCN + n-HDP gate | APPNP + n-HDP gate | APPNP + n-HDP gate | APPNP + n-HDP gate | APPNP + n-HDP gate |
| n-HDP-GNN, tuned | **−4.7 ± 0.9** | **−4.6 ± 0.8** | **−5.2 ± 0.9** | **−5.8 ± 0.7** | **−5.9 ± 1.2** |
| n-HDP-GNN, as published | **−6.8 ± 0.6** | **−6.3 ± 0.7** | **−5.9 ± 0.8** | **−6.2 ± 1.0** | **−7.3 ± 1.4** |
| *compared with* | APPNP | APPNP + cosine gate | APPNP + cosine gate | APPNP + cosine gate | APPNP + cosine gate |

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

## Over-smoothing

Accuracy at 32 layers minus accuracy at 2 layers, in points (bold: adjusted p < 0.05).

| model | 2 → 32 layers |
|---|---|
| SGC + n-HDP gate (published strength) | **+9.7 ± 0.8** |
| APPNP + n-HDP gate (published strength) | **+5.4 ± 0.5** |
| GCNII | **+5.3 ± 1.3** |
| GCNII + n-HDP gate (published strength) | **+4.9 ± 0.5** |
| APPNP + cosine gate | **+3.3 ± 0.5** |
| GCNII + cosine gate | **+3.2 ± 0.6** |
| GCNII + n-HDP gate | **+3.1 ± 0.5** |
| APPNP + n-HDP gate | **+3.0 ± 0.7** |
| n-HDP-GNN, as published | **+1.8 ± 0.9** |
| n-HDP-GNN, tuned | +1.0 ± 1.3 |
| APPNP | **+0.9 ± 0.5** |
| SGC + n-HDP gate | **−7.6 ± 1.8** |
| SGC + cosine gate | **−21.3 ± 1.9** |
| SGC | **−44.8 ± 2.4** |
| GCN + n-HDP gate (published strength) | **−66.8 ± 2.2** |
| GAT | **−66.9 ± 3.2** |
| PairNorm | **−67.3 ± 3.3** |
| DropEdge | **−68.0 ± 1.2** |
| GCN + cosine gate | **−68.8 ± 1.5** |
| GCN | **−69.0 ± 2.1** |
| GCN + n-HDP gate | **−70.7 ± 1.1** |

The published gate (strength 1) in each network minus the same network without a gate, in points:

| network | 2 layers | 4 layers | 8 layers | 16 layers | 32 layers |
|---|---|---|---|---|---|
| SGC | **−3.3 ± 1.3** | **+2.1 ± 1.1** | **+10.0 ± 1.2** | **+28.2 ± 1.6** | **+51.3 ± 2.5** |
| APPNP | **−5.0 ± 0.6** | **−3.6 ± 0.6** | **−1.9 ± 0.5** | **−0.8 ± 0.4** | **−0.5 ± 0.4** |
| GCN | **−1.8 ± 0.9** | **+2.5 ± 1.8** | **−10.5 ± 6.3** | +1.0 ± 1.6 | +0.4 ± 2.1 |
| GCNII | **−4.9 ± 1.5** | **−3.2 ± 1.2** | **−3.6 ± 0.7** | **−3.6 ± 0.8** | **−5.2 ± 0.9** |

## Files

- `runs.jsonl.gz`: 1,050 runs, one JSON object per line (settings, seeds, scores, timings, the graph's SHA-256, versions, CPU)
- `accuracy.csv`: every mean, its interval and the single graphs
- `gain.csv`: the table above with p-values
- `control.csv`: the table above with p-values
- `versus.csv`: the table above with p-values
- `gate.csv`: the table above with p-values
- `graphs.csv`: the graphs of these runs and their SHA-256; `python -m nhdp_gnn.tag <graph> --seed <seed>` draws any of them again
