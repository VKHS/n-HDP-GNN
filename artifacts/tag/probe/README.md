# The gate on its own

**What does the gate do to propagation, before any network is trained?**

*Synthetic data: the documents, classes and edges are invented by [nhdp_gnn/tag.py](../../../nhdp_gnn/tag.py). The accuracies are measured on them. How the study was planned and which rules were fixed in advance: [docs/TAG.md](../../../docs/TAG.md).*

Nothing is trained here except a linear classifier on the labelled nodes. The features are propagated 1 to 64 times with the article's operator, P_ij = Â_ij · w_ij with w_ij = (1 − b) + b⟨π_i, π_j⟩, so every difference is a difference between operators ([nhdp_gnn/tagprobe.py](../../../nhdp_gnn/tagprobe.py)).

![The gate without a network: accuracy over steps and strength](figure.png)

*Means over ten graphs. **a**, **b**: the gates at full strength. **c**, **d**: every strength and number of steps; the frame marks the best cell. **e**: gate minus no gate with 95% intervals; pale means no clear difference.*

## What came out

- **After 64 steps** on the reference graph, plain propagation gives 30.9%, a hard Louvain gate 40.4% and the n-HDP gate 84.1% (+53.1 points against no gate).
- **Across 25 graph and label settings** the published gate is better than no gate after 64 steps in 24, worse in 0, not clearly different in 1.
- **At its best depth.** With strength and number of steps picked on the validation nodes, the gated operator gives 85.9% on the reference graph and the plain one 81.9% (+4.0 points). Over all settings the gate is better in 24 of 25, worse in 0, not clearly different in 1.
- **There is room above.** An operator that keeps exactly the edges inside a class would reach 96.6%.

## The n-HDP gate against no gate

Accuracy in %, difference in points with its 95% interval; bold: Holm-adjusted p < 0.05. *Best*: strength and steps picked on the validation nodes. *64 steps*: the published gate, strength 1.

| graph | best, no gate | best, n-HDP gate | difference | 64 steps, no gate | 64 steps, n-HDP gate | difference |
|---|---|---|---|---|---|---|
| reference graph | 81.9 | 85.9 | **+4.0 ± 0.4** | 30.9 | 84.1 | **+53.1 ± 2.6** |
| 0% random edges | 83.5 | 87.3 | **+3.8 ± 0.4** | 37.1 | 85.4 | **+48.3 ± 2.3** |
| 20% random edges | 79.5 | 83.8 | **+4.3 ± 0.6** | 14.8 | 81.4 | **+66.6 ± 3.1** |
| 40% random edges | 71.0 | 75.7 | **+4.7 ± 0.5** | 9.7 | 71.9 | **+62.2 ± 2.9** |
| 60% random edges | 57.3 | 65.6 | **+8.4 ± 0.7** | 10.6 | 55.4 | **+44.8 ± 2.9** |
| 80% random edges | 42.5 | 57.9 | **+15.5 ± 1.1** | 11.1 | 43.8 | **+32.7 ± 3.6** |
| mixed communities, a0 = 1 | 73.0 | 81.2 | **+8.3 ± 0.7** | 28.6 | 78.6 | **+49.9 ± 1.9** |
| mixed communities, a0 = 3 | 59.7 | 73.3 | **+13.6 ± 0.8** | 25.7 | 68.9 | **+43.2 ± 2.3** |
| mixed communities, a0 = 10 | 48.2 | 66.0 | **+17.8 ± 0.9** | 24.2 | 58.7 | **+34.4 ± 1.7** |
| 10 words per document | 70.8 | 70.6 | −0.2 ± 0.4 | 29.8 | 31.0 | +1.2 ± 2.5 |
| 25 words per document | 76.8 | 78.2 | **+1.5 ± 0.5** | 30.4 | 71.1 | **+40.8 ± 2.5** |
| 100 words per document | 84.1 | 91.6 | **+7.5 ± 0.7** | 30.9 | 90.0 | **+59.1 ± 2.6** |
| 200 words per document | 85.1 | 95.0 | **+10.0 ± 0.9** | 31.1 | 93.7 | **+62.6 ± 2.7** |
| communities of 10 nodes | 84.1 | 89.2 | **+5.1 ± 0.5** | 24.7 | 85.3 | **+60.7 ± 1.1** |
| communities of 30 nodes | 85.8 | 89.4 | **+3.7 ± 0.3** | 32.0 | 87.0 | **+55.0 ± 1.4** |
| communities of 300 nodes | 69.8 | 76.9 | **+7.1 ± 0.9** | 22.4 | 72.9 | **+50.5 ± 2.1** |
| communities of 1000 nodes | 46.7 | 62.3 | **+15.6 ± 1.6** | 15.5 | 51.9 | **+36.4 ± 3.0** |
| 10 topics | 87.8 | 91.7 | **+3.9 ± 0.5** | 34.9 | 89.4 | **+54.5 ± 3.2** |
| 20 topics | 85.5 | 89.8 | **+4.3 ± 0.5** | 33.9 | 88.3 | **+54.3 ± 1.4** |
| 80 topics | 75.3 | 79.8 | **+4.5 ± 0.5** | 26.3 | 77.2 | **+50.9 ± 1.6** |
| 160 topics | 62.5 | 69.7 | **+7.3 ± 0.8** | 20.0 | 65.8 | **+45.8 ± 1.7** |
| 1 label per class | 40.0 | 54.0 | **+14.0 ± 4.8** | 16.4 | 50.6 | **+34.1 ± 6.8** |
| 5 labels per class | 74.8 | 82.9 | **+8.1 ± 1.7** | 24.9 | 81.4 | **+56.5 ± 2.6** |
| 100 labels per class | 83.7 | 87.5 | **+3.8 ± 0.4** | 33.4 | 84.5 | **+51.1 ± 2.0** |
| 500 labels per class | 84.0 | 87.8 | **+3.7 ± 0.6** | 34.4 | 84.6 | **+50.2 ± 2.0** |

## The n-HDP gate against other gates

Points by which the n-HDP gate is above the other gate, each at its best strength and depth. *HDP* leaves out the super-communities, *from DP* starts stage B from the clusters of a plain Dirichlet-process fit.

| graph | HDP | n-HDP from DP | cosine | Louvain | random |
|---|---|---|---|---|---|
| reference graph | +0.2 ± 0.3 | +0.2 ± 0.3 | **+1.4 ± 0.4** | **+3.6 ± 0.5** | **+4.2 ± 0.6** |
| 0% random edges | +0.2 ± 0.2 | 0.0 ± 0.4 | **+1.4 ± 0.3** | **+3.8 ± 0.4** | **+3.7 ± 0.4** |
| 20% random edges | −0.4 ± 0.3 | −0.1 ± 0.5 | **+1.3 ± 0.2** | **+3.4 ± 0.7** | **+4.7 ± 0.7** |
| 40% random edges | **−1.9 ± 0.5** | **−1.5 ± 0.4** | −0.7 ± 0.7 | **+3.4 ± 0.7** | **+4.7 ± 0.7** |
| 60% random edges | **−4.3 ± 0.7** | **−3.8 ± 0.6** | **−3.9 ± 1.0** | **+8.7 ± 0.4** | **+3.5 ± 0.9** |
| 80% random edges | **−6.0 ± 1.4** | **−5.4 ± 1.2** | **−6.2 ± 1.4** | **+15.4 ± 1.1** | +1.4 ± 1.7 |
| mixed communities, a0 = 1 | +0.4 ± 0.4 | −0.1 ± 0.4 | **+3.2 ± 0.6** | **+7.8 ± 0.8** | **+7.6 ± 0.6** |
| mixed communities, a0 = 3 | −0.3 ± 0.5 | −0.5 ± 0.8 | **+2.6 ± 1.1** | **+13.2 ± 0.5** | **+9.0 ± 1.1** |
| mixed communities, a0 = 10 | −1.1 ± 0.5 | −0.9 ± 0.7 | +1.4 ± 0.9 | **+17.2 ± 0.9** | **+8.2 ± 0.9** |
| 10 words per document | −0.1 ± 0.2 | +0.2 ± 0.3 | +0.2 ± 0.3 | **−1.1 ± 0.5** | +0.4 ± 0.3 |
| 25 words per document | 0.0 ± 0.3 | +0.7 ± 0.4 | +0.8 ± 0.5 | +0.8 ± 0.6 | **+1.2 ± 0.5** |
| 100 words per document | **−0.8 ± 0.3** | −0.4 ± 0.2 | −0.5 ± 0.3 | **+7.5 ± 0.8** | **+4.4 ± 0.4** |
| 200 words per document | **−0.9 ± 0.3** | −0.4 ± 0.2 | **−1.0 ± 0.2** | **+10.0 ± 0.8** | **+3.7 ± 0.4** |
| communities of 10 nodes | +0.7 ± 0.3 | +0.1 ± 0.3 | **+2.6 ± 0.3** | **+3.9 ± 0.4** | **+4.6 ± 0.5** |
| communities of 30 nodes | +0.2 ± 0.2 | −0.1 ± 0.4 | **+1.7 ± 0.4** | **+3.2 ± 0.3** | **+3.6 ± 0.4** |
| communities of 300 nodes | −0.9 ± 0.6 | +0.3 ± 0.5 | +1.5 ± 0.8 | **+6.7 ± 1.0** | **+6.6 ± 0.8** |
| communities of 1000 nodes | **−2.5 ± 0.8** | −1.1 ± 0.9 | −1.0 ± 0.9 | **+14.8 ± 1.5** | **+8.2 ± 1.7** |
| 10 topics | 0.0 ± 0.4 | −0.3 ± 0.2 | **+1.2 ± 0.2** | **+3.8 ± 0.5** | **+2.7 ± 0.2** |
| 20 topics | +0.4 ± 0.3 | +0.1 ± 0.3 | **+1.4 ± 0.3** | **+4.1 ± 0.6** | **+4.1 ± 0.6** |
| 80 topics | −0.1 ± 0.4 | −0.3 ± 0.5 | **+1.8 ± 0.4** | **+4.2 ± 0.5** | **+4.9 ± 0.6** |
| 160 topics | −0.5 ± 0.5 | −0.2 ± 0.8 | +2.1 ± 1.2 | **+6.7 ± 1.0** | **+6.0 ± 1.1** |
| 1 label per class | +2.2 ± 3.6 | −2.7 ± 2.6 | +3.9 ± 3.9 | **+11.1 ± 4.4** | **+12.8 ± 4.3** |
| 5 labels per class | +0.9 ± 1.1 | +0.8 ± 0.7 | **+3.6 ± 0.9** | **+6.8 ± 1.4** | **+8.7 ± 1.6** |
| 100 labels per class | +0.1 ± 0.4 | +0.1 ± 0.2 | **+1.1 ± 0.3** | **+3.6 ± 0.5** | **+2.8 ± 0.4** |
| 500 labels per class | −0.1 ± 0.2 | +0.1 ± 0.3 | +0.6 ± 0.3 | **+3.7 ± 0.6** | **+2.5 ± 0.3** |

The same after 64 steps at full strength:

| graph | HDP | n-HDP from DP | cosine | Louvain | random |
|---|---|---|---|---|---|
| reference graph | +0.2 ± 0.6 | +0.5 ± 0.3 | **+11.2 ± 0.7** | **+43.6 ± 3.0** | **+24.9 ± 1.2** |
| 0% random edges | +0.1 ± 0.6 | +0.1 ± 0.3 | **+12.2 ± 0.9** | **+48.3 ± 2.3** | **+25.0 ± 1.1** |
| 20% random edges | +0.4 ± 0.4 | +0.4 ± 0.5 | **+10.3 ± 0.8** | **+38.0 ± 2.4** | **+23.4 ± 1.0** |
| 40% random edges | **−2.6 ± 0.8** | 0.0 ± 1.1 | **+10.6 ± 1.9** | **+40.0 ± 1.1** | **+15.6 ± 1.4** |
| 60% random edges | **−13.0 ± 1.4** | **−5.3 ± 1.7** | **+12.9 ± 3.2** | **+41.4 ± 1.5** | +1.7 ± 1.5 |
| 80% random edges | **−19.1 ± 2.4** | **−7.9 ± 2.6** | **+18.6 ± 3.1** | **+32.5 ± 2.3** | **−8.7 ± 2.7** |
| mixed communities, a0 = 1 | −0.9 ± 0.7 | −0.1 ± 0.7 | **+15.8 ± 0.9** | **+43.6 ± 1.4** | **+20.2 ± 0.8** |
| mixed communities, a0 = 3 | **−3.7 ± 0.4** | −0.2 ± 0.8 | **+20.0 ± 1.4** | **+40.5 ± 1.5** | **+13.3 ± 1.4** |
| mixed communities, a0 = 10 | **−6.1 ± 0.4** | +1.0 ± 0.8 | **+20.5 ± 1.1** | **+33.5 ± 1.7** | **+5.0 ± 1.2** |
| 10 words per document | **+5.6 ± 2.1** | **+4.1 ± 1.7** | **−13.8 ± 2.1** | −6.8 ± 3.1 | **+8.8 ± 1.7** |
| 25 words per document | **+4.7 ± 1.3** | **+4.7 ± 0.7** | **+6.3 ± 1.2** | **+31.7 ± 3.5** | **+31.5 ± 2.3** |
| 100 words per document | **−1.6 ± 0.6** | −0.1 ± 0.4 | **+10.7 ± 1.0** | **+49.3 ± 2.8** | **+15.1 ± 1.0** |
| 200 words per document | **−1.4 ± 0.5** | −0.1 ± 0.3 | **+10.9 ± 1.2** | **+53.0 ± 2.5** | **+8.6 ± 0.7** |
| communities of 10 nodes | **+2.0 ± 0.4** | +1.1 ± 0.7 | **+21.8 ± 0.5** | **+52.9 ± 1.2** | **+26.3 ± 1.3** |
| communities of 30 nodes | **+2.1 ± 0.5** | +0.1 ± 0.5 | **+13.8 ± 1.0** | **+53.1 ± 1.3** | **+27.5 ± 1.3** |
| communities of 300 nodes | **−3.3 ± 0.6** | +0.9 ± 0.7 | **+9.2 ± 1.3** | **+30.3 ± 2.4** | **+20.2 ± 2.1** |
| communities of 1000 nodes | **−9.2 ± 1.1** | +0.4 ± 1.6 | **+13.6 ± 2.3** | **+21.5 ± 1.7** | +6.5 ± 3.4 |
| 10 topics | +0.1 ± 0.5 | −0.4 ± 0.6 | **+10.6 ± 0.8** | **+51.4 ± 2.7** | **+17.4 ± 1.0** |
| 20 topics | **+1.1 ± 0.5** | +0.8 ± 0.4 | **+10.2 ± 0.7** | **+48.4 ± 2.2** | **+22.9 ± 1.2** |
| 80 topics | −1.0 ± 0.6 | −0.6 ± 0.5 | **+11.1 ± 0.8** | **+41.1 ± 1.4** | **+22.9 ± 1.0** |
| 160 topics | **−3.5 ± 0.7** | +0.2 ± 0.7 | **+12.2 ± 1.7** | **+38.8 ± 1.8** | **+14.3 ± 2.0** |
| 1 label per class | +2.3 ± 4.6 | −3.4 ± 3.6 | **+18.3 ± 5.1** | **+31.3 ± 5.4** | **+31.1 ± 6.2** |
| 5 labels per class | +0.7 ± 1.6 | +1.1 ± 1.9 | **+16.3 ± 2.8** | **+53.4 ± 2.2** | **+41.3 ± 2.0** |
| 100 labels per class | 0.0 ± 0.5 | +0.5 ± 0.3 | **+9.2 ± 0.7** | **+29.7 ± 2.1** | **+14.3 ± 0.8** |
| 500 labels per class | −0.1 ± 0.4 | +0.5 ± 0.3 | **+10.2 ± 0.6** | **+29.0 ± 2.1** | **+11.6 ± 1.0** |

## Files

- `runs.jsonl.gz`: 1,500 runs, each with the whole grid of 6 strengths and 7 numbers of steps
- `accuracy.csv`: the mean of every point of the grids
- `gain.csv`, `against.csv`: the comparisons with p-values
- `graphs.csv`: the graphs and their SHA-256
