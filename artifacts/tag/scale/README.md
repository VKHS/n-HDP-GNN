# Graph size

**Do accuracy, time and memory hold up to half a million documents?**

*Synthetic data: the documents, classes and edges are invented by [nhdp_gnn/tag.py](../../../nhdp_gnn/tag.py). The accuracies are measured on them. How the study was planned and which rules were fixed in advance: [docs/TAG.md](../../../docs/TAG.md).*

![Graph size: accuracy with and without the n-HDP gate, and what the gate does](figure.png)

*In **a** and **b**: means over three graphs; their intervals are in the table below. In **c**: the difference on the same graphs with its 95% interval; blue is clearly better (adjusted p below 0.05), orange clearly worse, grey no clear difference. **d** to **f**: measured on GitHub's machines, one core per run; the dotted line grows in proportion to the graph.*

## What came out

- **What the gate does to the messages.** Without seeing a label, the published gate changes the share of the message weight that stays inside a class from 61% to 91% at 20,000 nodes and from 66% to 94% at 200,000 nodes.
- **The gate as a plug-in.** Added to a tuned network (SGC, APPNP, GCN, GCNII), the gate makes it better in 11 of 16 comparisons, worse in 0, and gives no clear difference in 5. The largest gain is +5.1 points (SGC at 20,000 nodes).
- **Against the simplest gate.** In the same networks, tuned alike, the n-HDP gate is better than the cosine similarity of the texts in 4 of 12 comparisons and worse in 0.
- **The best model with the gate** is above the best baseline at every level (+0.8 to +1.6 points).
- **n-HDP-GNN, tuned,** is below the best baseline at every level (−7.4 to −5.7 points).
- **n-HDP-GNN as published** is below the best baseline at every level (−9.4 to −8.7 points).
- **Cost.** From 20,000 to 500,000 nodes (25 times as many) the preparation of the gate, which runs once, takes 20 times as long (23 s to 446 s on one core), a training epoch of APPNP with the gate 31 times (0.31 s to 9.7 s), and the memory grows from 0.8 to 5.6 GB. The published n-HDP-GNN in one piece needs 10.2 GB at 200,000 nodes and more than the 13 GB that a run may use at 500,000; in 8 parts it needs 8.8 GB there. An epoch takes 55 s there, 5 times as long as on 200,000 nodes, because the network also scores every node against every community of the graph; without this [auxiliary task](../auxiliary/README.md) it takes 10 s.

## Accuracy on the test nodes, in %

Mean ± 95% interval over 3 graphs. Bold: the highest mean of a column.

| model | 20,000 nodes | 50,000 nodes | 100,000 nodes | 200,000 nodes | 500,000 nodes |
|---|---|---|---|---|---|
| *with the n-HDP gate* |  |  |  |  |  |
| n-HDP-GNN, as published | 77.4 ± 1.7 | 78.9 ± 1.5 | 80.5 ± 4.1 | 79.7 ± 2.1 | – |
| n-HDP-GNN, as published, in 8 parts | – | 76.9 ± 2.7 | 79.8 ± 3.4 | 79.3 ± 1.3 | 80.1 ± 2.4 |
| n-HDP-GNN, tuned | 78.7 ± 3.0 | 82.6 ± 2.1 | 83.3 ± 2.8 | – | – |
| APPNP + n-HDP gate | **86.9 ± 4.2** | **89.5 ± 1.7** | **90.5 ± 1.5** | **90.1 ± 0.4** | **89.9 ± 0.9** |
| GCNII + n-HDP gate | 82.8 ± 3.9 | 85.9 ± 2.4 | 86.9 ± 3.3 | – | – |
| SGC + n-HDP gate | 81.5 ± 5.9 | 84.8 ± 2.8 | 86.3 ± 3.9 | 86.2 ± 0.4 | 86.1 ± 1.1 |
| GCN + n-HDP gate | 85.2 ± 3.8 | 87.9 ± 2.1 | 89.1 ± 1.2 | – | – |
| *without it* |  |  |  |  |  |
| APPNP + cosine gate | 86.1 ± 4.2 | 88.3 ± 1.7 | 89.6 ± 1.2 | – | – |
| GCNII + cosine gate | 81.9 ± 3.4 | 84.7 ± 2.5 | 85.8 ± 3.8 | – | – |
| SGC + cosine gate | 80.1 ± 5.9 | 82.7 ± 3.6 | 84.7 ± 3.5 | – | – |
| GCN + cosine gate | 84.3 ± 4.5 | 86.3 ± 2.2 | 88.0 ± 1.7 | – | – |
| APPNP | 85.0 ± 4.0 | 88.1 ± 1.5 | 89.1 ± 1.6 | 88.6 ± 0.8 | 88.5 ± 1.1 |
| GCNII | 82.1 ± 5.1 | 85.0 ± 3.9 | 86.5 ± 3.2 | – | – |
| SGC | 76.5 ± 6.1 | 79.9 ± 4.5 | 82.1 ± 4.4 | 81.8 ± 0.7 | 81.6 ± 2.7 |
| GCN | 82.3 ± 5.3 | 85.4 ± 1.7 | 87.0 ± 1.5 | 86.4 ± 0.7 | 86.3 ± 1.1 |
| GAT | 81.1 ± 5.9 | 84.6 ± 1.7 | 86.1 ± 1.9 | – | – |
| MLP (text only) | 56.5 ± 4.7 | 57.8 ± 3.2 | 56.1 ± 4.3 | 56.3 ± 2.1 | 56.4 ± 3.0 |

## What the gate adds to each network, in points

The network tuned with the gate minus the same network tuned without it, on the same graphs. Mean ± 95% interval; bold: Holm-adjusted p < 0.05 over this table.

| network | 20,000 nodes | 50,000 nodes | 100,000 nodes | 200,000 nodes | 500,000 nodes |
|---|---|---|---|---|---|
| SGC | **+5.1 ± 1.3** | **+4.8 ± 1.8** | **+4.2 ± 0.7** | **+4.4 ± 1.0** | +4.5 ± 2.3 |
| APPNP | **+1.9 ± 0.2** | **+1.4 ± 0.2** | **+1.4 ± 0.3** | **+1.6 ± 0.4** | **+1.4 ± 0.3** |
| GCN | +2.9 ± 1.6 | **+2.4 ± 0.7** | **+2.2 ± 0.3** | – | – |
| GCNII | +0.7 ± 2.5 | +0.9 ± 1.5 | +0.4 ± 0.4 | – | – |

## The n-HDP gate against the cosine gate, in points

The control: the same network, tuned with the same search, whose edges are weighted by the cosine similarity of the features that stage B clusters. Bold: Holm-adjusted p < 0.05 over this table.

| network | 20,000 nodes | 50,000 nodes | 100,000 nodes | 200,000 nodes | 500,000 nodes |
|---|---|---|---|---|---|
| SGC | **+1.4 ± 0.1** | +2.0 ± 0.9 | **+1.6 ± 0.4** | – | – |
| APPNP | +0.8 ± 0.4 | +1.2 ± 0.9 | +0.9 ± 0.3 | – | – |
| GCN | +0.9 ± 0.9 | **+1.5 ± 0.4** | +1.2 ± 0.7 | – | – |
| GCNII | +1.0 ± 0.5 | **+1.2 ± 0.2** | +1.1 ± 0.6 | – | – |

## Against the best baseline, in points

The best model of a group is picked by its validation accuracy, not by its test accuracy. The baselines are all models without the n-HDP gate, the cosine-gated ones included.

|  | 20,000 nodes | 50,000 nodes | 100,000 nodes | 200,000 nodes | 500,000 nodes |
|---|---|---|---|---|---|
| best model with the gate | **+0.8 ± 0.4** | **+1.2 ± 0.9** | **+0.9 ± 0.3** | **+1.6 ± 0.4** | **+1.4 ± 0.3** |
| *which is* | APPNP + n-HDP gate | APPNP + n-HDP gate | APPNP + n-HDP gate | APPNP + n-HDP gate | APPNP + n-HDP gate |
| n-HDP-GNN, tuned | **−7.4 ± 1.3** | **−5.7 ± 0.4** | **−6.4 ± 2.5** | – | – |
| n-HDP-GNN, as published | **−8.7 ± 4.1** | **−9.4 ± 0.7** | **−9.2 ± 2.9** | **−8.9 ± 2.5** | – |
| *compared with* | APPNP + cosine gate | APPNP + cosine gate | APPNP + cosine gate | APPNP | APPNP |

## The gate itself

The published stage B (64 atoms, full strength) against the planted truth. It uses no label.

|  | 20,000 nodes | 50,000 nodes | 100,000 nodes | 200,000 nodes |
|---|---|---|---|---|
| edges inside a class, share | 0.61 | 0.64 | 0.66 | 0.66 |
| the same share, weighted by the gate | 0.91 | 0.93 | 0.94 | 0.94 |
| mean gate of an edge inside a class | 0.45 | 0.45 | 0.45 | 0.45 |
| mean gate of an edge between classes | 0.07 | 0.06 | 0.05 | 0.06 |
| chance that the first is larger than the second | 0.85 | 0.86 | 0.87 | 0.86 |
| atoms that hold 90% of the nodes | 39 | 44 | 43 | 45 |

## Time and memory

One core of a GitHub runner. Seconds per training epoch, seconds for the stages before training (drawing the graph is not counted), and the peak memory of the process.

*seconds per epoch*

| model | 20,000 nodes | 50,000 nodes | 100,000 nodes | 200,000 nodes | 500,000 nodes |
|---|---|---|---|---|---|
| n-HDP-GNN, as published | 0.74 | 2.00 | 5.08 | 11.79 | – |
| n-HDP-GNN, as published, in 8 parts | – | 1.22 | 4.09 | 11.38 | 54.74 |
| n-HDP-GNN, tuned | 0.65 | 1.38 | 3.77 | – | – |
| APPNP + n-HDP gate | 0.31 | 0.67 | 1.05 | 3.31 | 9.65 |
| GCNII + n-HDP gate | 2.84 | 4.41 | 8.60 | – | – |
| SGC + n-HDP gate | 0.02 | 0.04 | 0.09 | 0.15 | 0.39 |
| GCN + n-HDP gate | 0.44 | 0.65 | 1.33 | – | – |
| APPNP + cosine gate | 0.34 | 0.56 | 1.32 | – | – |
| GCNII + cosine gate | 2.73 | 3.87 | 7.98 | – | – |
| SGC + cosine gate | 0.02 | 0.05 | 0.08 | – | – |
| GCN + cosine gate | 0.42 | 0.54 | 1.39 | – | – |
| APPNP | 0.27 | 0.65 | 1.10 | 3.20 | 11.89 |
| GCNII | 1.55 | 2.50 | 4.79 | – | – |
| SGC | 0.02 | 0.05 | 0.09 | 0.14 | 0.35 |
| GCN | 0.40 | 0.56 | 1.57 | 2.53 | 7.14 |
| GAT | 0.47 | 0.85 | 1.64 | – | – |
| MLP (text only) | 0.27 | 0.41 | 0.86 | 1.89 | 4.15 |

*stages A and B, seconds*

| model | 20,000 nodes | 50,000 nodes | 100,000 nodes | 200,000 nodes | 500,000 nodes |
|---|---|---|---|---|---|
| n-HDP-GNN, as published | 24 | 43 | 94 | 227 | – |
| n-HDP-GNN, as published, in 8 parts | – | 33 | 58 | 183 | 531 |
| n-HDP-GNN, tuned | 28 | 29 | 55 | – | – |
| APPNP + n-HDP gate | 23 | 39 | 66 | 202 | 446 |
| GCNII + n-HDP gate | 33 | 33 | 85 | – | – |
| SGC + n-HDP gate | 24 | 42 | 97 | 191 | 478 |
| GCN + n-HDP gate | 21 | 35 | 71 | – | – |
| APPNP + cosine gate | 1 | 1 | 3 | – | – |
| GCNII + cosine gate | 1 | 1 | 2 | – | – |
| SGC + cosine gate | 1 | 1 | 3 | – | – |
| GCN + cosine gate | 1 | 1 | 3 | – | – |
| APPNP | 0 | 0 | 0 | 0 | 0 |
| GCNII | 0 | 0 | 0 | – | – |
| SGC | 0 | 0 | 0 | 0 | 0 |
| GCN | 0 | 0 | 0 | 0 | 0 |
| GAT | 0 | 0 | 0 | – | – |
| MLP (text only) | 0 | 0 | 0 | 0 | 1 |

*peak memory, GB*

| model | 20,000 nodes | 50,000 nodes | 100,000 nodes | 200,000 nodes | 500,000 nodes |
|---|---|---|---|---|---|
| n-HDP-GNN, as published | 1.1 | 1.8 | 3.9 | 10.2 | – |
| n-HDP-GNN, as published, in 8 parts | – | 1.1 | 1.5 | 2.7 | 8.8 |
| n-HDP-GNN, tuned | 1.0 | 1.7 | 3.9 | – | – |
| APPNP + n-HDP gate | 0.8 | 1.1 | 1.6 | 2.5 | 5.6 |
| GCNII + n-HDP gate | 1.2 | 2.2 | 3.8 | – | – |
| SGC + n-HDP gate | 0.8 | 1.1 | 1.6 | 2.6 | 5.7 |
| GCN + n-HDP gate | 0.8 | 1.2 | 1.7 | – | – |
| APPNP + cosine gate | 0.7 | 1.0 | 1.5 | – | – |
| GCNII + cosine gate | 1.2 | 2.2 | 3.8 | – | – |
| SGC + cosine gate | 0.7 | 1.0 | 1.5 | – | – |
| GCN + cosine gate | 0.8 | 1.1 | 1.7 | – | – |
| APPNP | 0.7 | 1.0 | 1.5 | 2.3 | 5.0 |
| GCNII | 1.0 | 1.6 | 2.6 | – | – |
| SGC | 0.7 | 1.1 | 1.6 | 2.5 | 5.4 |
| GCN | 0.8 | 1.1 | 1.7 | 2.7 | 5.8 |
| GAT | 0.9 | 1.4 | 2.3 | – | – |
| MLP (text only) | 0.7 | 0.9 | 1.3 | 2.1 | 4.6 |

## Runs without a result

- n-HDP-GNN, as published on `tag+nodes=500000`: 3 runs, more memory than a run may use

## Files

- `runs.jsonl.gz`: 147 runs, one JSON object per line (settings, seeds, scores, timings, the graph's SHA-256, versions, CPU)
- `accuracy.csv`: every mean, its interval and the single graphs
- `gain.csv`: the table above with p-values
- `control.csv`: the table above with p-values
- `versus.csv`: the table above with p-values
- `gate.csv`: the table above with p-values
- `graphs.csv`: the graphs of these runs and their SHA-256; `python -m nhdp_gnn.tag <graph> --seed <seed>` draws any of them again
- `failures.jsonl.gz`: 3 runs without a result (memory 3); they are missing from the means above
