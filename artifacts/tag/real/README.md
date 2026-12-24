# The same gate on real graphs

**Does what helps on synthetic graphs help on Cora, CiteSeer, PubMed and Photo?**

*Real data: the four graphs of the article, public Planetoid splits (Photo: 20 labels per class), with the settings of [results/table3_semi](../../../results/table3_semi/README.md) and no tuning.*

![The gate in four networks on four real graphs, clean and with random edges](figure.png)

*Top: means over five seeds, with the settings of the repository's own Table 3. Bottom: each dot is one of the four networks, the bar their mean.*

## What came out

- **The gate hardly separates these classes.** The chance that an edge inside a class has a larger gate than an edge between two classes is 0.54 to 0.66, where 0.5 is guessing ([synthetic reference graph](../reference/README.md): 0.85). These graphs are also clean: 81% of the edges of Cora, 74% of the edges of CiteSeer, 80% of the edges of PubMed and 83% of the edges of Photo stay inside a class.
- **So the gate alone changes little** at its best strength and depth: −0.5 points on Cora, +0.1 points on CiteSeer, +0.2 points on PubMed and +0.2 points on Photo. After 64 steps at full strength: −5.1 on Cora, −1.0 on CiteSeer, −3.3 on PubMed and +21.5 on Photo.
- **In trained networks, strength 0.9,** the gate is better than no gate in 1 of 48 comparisons, worse in 8, not clearly different in 39. Mean difference in points: −2.8 at 2 layers, −0.3 at 10 layers and +2.1 at 30 layers.
- **In trained networks, strength 1 (as published),** the gate is better than no gate in 0 of 48 comparisons, worse in 18, not clearly different in 30. Mean difference in points: −7.5 at 2 layers, −8.5 at 10 layers and −4.6 at 30 layers.
- **Real documents, noisy edges.** When random edges are added, the gate (strength 0.8, not tuned) is better than no gate in 0 of 48 comparisons and worse in 0. Mean difference in points: +0.8 at 20%, +2.5 at 40% and +3.1 at 60% random edges. Against the cosine gate it is better in 0 and worse in 2 of 48.

## Clean graphs, strength 0.9: difference to no gate, in points

Mean ± 95% interval over five seeds; bold: Holm-adjusted p < 0.05 over both strengths.

| graph | layers | SGC | APPNP | GCN | GCNII |
|---|---|---|---|---|---|
| Cora | 2 | **−7.6 ± 1.8** | **−6.8 ± 0.9** | **−6.5 ± 1.9** | −6.0 ± 2.0 |
| Cora | 10 | −1.1 ± 1.1 | −3.2 ± 1.5 | −5.9 ± 4.4 | −2.6 ± 1.9 |
| Cora | 30 | **+7.3 ± 1.3** | **−2.9 ± 0.6** | +8.8 ± 3.7 | −0.5 ± 2.3 |
| CiteSeer | 2 | −2.7 ± 2.1 | −2.8 ± 1.2 | −1.6 ± 1.4 | −2.7 ± 1.9 |
| CiteSeer | 10 | −0.7 ± 1.0 | −0.8 ± 1.5 | −6.7 ± 7.4 | +1.7 ± 4.5 |
| CiteSeer | 30 | +0.5 ± 0.6 | −0.8 ± 0.8 | **−6.2 ± 1.3** | +0.1 ± 2.2 |
| PubMed | 2 | −2.3 ± 2.3 | −3.1 ± 1.0 | **−2.5 ± 0.6** | **−2.4 ± 0.5** |
| PubMed | 10 | +1.8 ± 4.9 | −1.7 ± 1.1 | −2.5 ± 7.2 | +0.4 ± 0.6 |
| PubMed | 30 | +2.5 ± 1.1 | **−1.1 ± 0.1** | +5.9 ± 15.1 | −0.1 ± 1.1 |
| Photo | 2 | +7.7 ± 8.4 | −1.7 ± 1.9 | −0.9 ± 1.6 | −2.7 ± 3.3 |
| Photo | 10 | +8.6 ± 5.7 | 0.0 ± 1.0 | +4.2 ± 8.3 | +2.9 ± 5.7 |
| Photo | 30 | +5.9 ± 11.5 | −0.1 ± 1.2 | +6.2 ± 36.9 | +7.7 ± 8.8 |

## Clean graphs, strength 1 (the published gate): difference to no gate, in points

Mean ± 95% interval over five seeds; bold: Holm-adjusted p < 0.05 over both strengths.

| graph | layers | SGC | APPNP | GCN | GCNII |
|---|---|---|---|---|---|
| Cora | 2 | **−18.3 ± 2.8** | **−14.5 ± 2.1** | **−14.7 ± 0.7** | **−14.7 ± 2.5** |
| Cora | 10 | **−16.8 ± 1.1** | **−14.0 ± 2.4** | **−34.9 ± 7.4** | **−15.7 ± 3.7** |
| Cora | 30 | −8.2 ± 2.6 | **−14.3 ± 1.9** | −2.4 ± 12.8 | **−13.6 ± 2.5** |
| CiteSeer | 2 | **−8.3 ± 1.5** | −6.5 ± 2.5 | −6.1 ± 2.3 | −5.5 ± 2.1 |
| CiteSeer | 10 | **−7.4 ± 0.9** | −4.8 ± 1.7 | **−21.1 ± 2.6** | −5.4 ± 6.6 |
| CiteSeer | 30 | **−6.4 ± 1.5** | −5.0 ± 1.8 | **−19.5 ± 2.0** | −4.3 ± 3.2 |
| PubMed | 2 | −4.6 ± 2.2 | **−4.5 ± 1.3** | **−5.5 ± 0.8** | **−4.6 ± 0.8** |
| PubMed | 10 | −0.7 ± 4.5 | −5.0 ± 1.5 | −9.5 ± 11.0 | −3.9 ± 3.3 |
| PubMed | 30 | +2.8 ± 2.5 | −5.4 ± 1.8 | −1.2 ± 11.5 | −6.3 ± 2.4 |
| Photo | 2 | +4.3 ± 13.1 | −4.8 ± 2.8 | −4.4 ± 2.4 | −6.9 ± 4.0 |
| Photo | 10 | +19.0 ± 12.5 | −3.5 ± 2.3 | −9.6 ± 15.0 | −2.7 ± 6.8 |
| Photo | 30 | +29.3 ± 10.0 | −3.5 ± 2.4 | −11.1 ± 16.8 | −3.9 ± 12.5 |

## Noisy edges: the n-HDP gate against no gate, in points

Random edges are added until they make up the given share. 2 layers, strength 0.8 for both gates, five seeds; bold: Holm-adjusted p < 0.05 over the three tables.

| graph | random edges | SGC | APPNP | GCN | GCNII |
|---|---|---|---|---|---|
| Cora | 20% | −0.1 ± 2.8 | −1.5 ± 1.5 | 0.0 ± 2.5 | 0.0 ± 0.9 |
| Cora | 40% | +0.2 ± 1.4 | −0.2 ± 1.0 | +1.0 ± 1.5 | +2.0 ± 4.2 |
| Cora | 60% | +3.8 ± 2.8 | +0.3 ± 1.5 | +2.1 ± 2.1 | +3.7 ± 2.5 |
| CiteSeer | 20% | +0.8 ± 2.8 | +1.4 ± 0.7 | +1.2 ± 1.6 | +0.9 ± 1.8 |
| CiteSeer | 40% | +3.5 ± 2.6 | +1.6 ± 1.9 | +4.3 ± 2.5 | +4.9 ± 2.2 |
| CiteSeer | 60% | +5.4 ± 2.6 | +5.1 ± 2.3 | +5.7 ± 2.9 | +3.1 ± 3.5 |
| PubMed | 20% | −0.9 ± 0.8 | −1.2 ± 0.9 | −0.4 ± 0.9 | −0.2 ± 1.1 |
| PubMed | 40% | +2.0 ± 2.6 | −0.4 ± 1.3 | +1.1 ± 1.5 | +1.6 ± 1.1 |
| PubMed | 60% | +1.7 ± 1.3 | +0.6 ± 1.2 | +1.2 ± 2.7 | +0.3 ± 1.3 |
| Photo | 20% | +6.4 ± 3.5 | +0.3 ± 1.3 | +2.9 ± 1.6 | +3.6 ± 1.4 |
| Photo | 40% | +8.4 ± 8.8 | +1.0 ± 1.4 | +3.2 ± 1.1 | +5.3 ± 2.8 |
| Photo | 60% | +3.8 ± 11.4 | +0.1 ± 2.1 | +4.7 ± 3.1 | +7.8 ± 2.6 |

## Noisy edges: the cosine gate against no gate, in points

Random edges are added until they make up the given share. 2 layers, strength 0.8 for both gates, five seeds; bold: Holm-adjusted p < 0.05 over the three tables.

| graph | random edges | SGC | APPNP | GCN | GCNII |
|---|---|---|---|---|---|
| Cora | 20% | +1.6 ± 2.0 | +0.4 ± 1.3 | +1.1 ± 2.7 | 0.0 ± 0.9 |
| Cora | 40% | +2.6 ± 2.6 | +1.9 ± 1.1 | +3.5 ± 1.5 | +3.9 ± 3.6 |
| Cora | 60% | +8.2 ± 2.3 | **+3.7 ± 0.8** | +5.4 ± 2.0 | **+6.2 ± 1.0** |
| CiteSeer | 20% | +0.9 ± 1.3 | +1.7 ± 0.9 | +1.3 ± 1.6 | +2.3 ± 1.8 |
| CiteSeer | 40% | +5.0 ± 2.7 | +3.7 ± 2.0 | +5.5 ± 1.9 | +5.6 ± 2.4 |
| CiteSeer | 60% | +7.7 ± 2.2 | **+6.7 ± 1.2** | +7.6 ± 2.0 | +6.4 ± 2.6 |
| PubMed | 20% | +0.9 ± 1.5 | +0.5 ± 1.6 | +1.7 ± 2.2 | +1.7 ± 0.7 |
| PubMed | 40% | +3.4 ± 3.4 | +2.5 ± 0.8 | +3.3 ± 1.1 | **+3.9 ± 0.9** |
| PubMed | 60% | +4.2 ± 1.1 | **+3.6 ± 0.8** | +4.5 ± 2.1 | +4.1 ± 1.2 |
| Photo | 20% | +5.8 ± 3.7 | +0.7 ± 0.5 | +3.4 ± 1.6 | **+4.5 ± 0.9** |
| Photo | 40% | +6.7 ± 4.2 | +1.6 ± 1.3 | **+4.3 ± 0.7** | +8.2 ± 2.2 |
| Photo | 60% | +0.5 ± 7.3 | +0.2 ± 2.3 | +6.4 ± 2.2 | +8.4 ± 4.9 |

## Noisy edges: the n-HDP gate against the cosine gate, in points

Random edges are added until they make up the given share. 2 layers, strength 0.8 for both gates, five seeds; bold: Holm-adjusted p < 0.05 over the three tables.

| graph | random edges | SGC | APPNP | GCN | GCNII |
|---|---|---|---|---|---|
| Cora | 20% | −1.8 ± 1.1 | −1.9 ± 1.5 | −1.1 ± 0.6 | 0.0 ± 0.5 |
| Cora | 40% | −2.4 ± 2.6 | −2.1 ± 0.7 | −2.4 ± 1.3 | −1.8 ± 1.7 |
| Cora | 60% | −4.4 ± 2.8 | −3.5 ± 1.0 | −3.4 ± 2.9 | −2.4 ± 2.4 |
| CiteSeer | 20% | −0.1 ± 2.6 | −0.4 ± 1.2 | −0.1 ± 2.3 | −1.4 ± 2.1 |
| CiteSeer | 40% | −1.5 ± 2.4 | −2.1 ± 1.7 | −1.2 ± 1.4 | −0.7 ± 2.1 |
| CiteSeer | 60% | −2.3 ± 1.3 | −1.6 ± 1.6 | −1.9 ± 1.3 | −3.3 ± 3.1 |
| PubMed | 20% | −1.8 ± 1.0 | −1.7 ± 1.8 | −2.1 ± 1.3 | −1.9 ± 1.3 |
| PubMed | 40% | −1.3 ± 1.4 | −2.8 ± 1.0 | −2.1 ± 1.1 | −2.3 ± 0.9 |
| PubMed | 60% | −2.6 ± 1.2 | **−3.0 ± 0.6** | −3.3 ± 1.4 | **−3.9 ± 0.7** |
| Photo | 20% | +0.6 ± 4.4 | −0.4 ± 1.1 | −0.4 ± 0.5 | −0.9 ± 2.1 |
| Photo | 40% | +1.7 ± 6.1 | −0.6 ± 0.6 | −1.2 ± 1.0 | −2.9 ± 2.6 |
| Photo | 60% | +3.3 ± 6.6 | −0.1 ± 0.5 | −1.8 ± 1.9 | −0.6 ± 2.5 |

## The gate alone, with other settings of stage B (exploratory)

Difference to no gate in points, no trained network, ten seeds. *Best*: strength and steps picked on the validation nodes; *64 steps*: full strength. In brackets the chance that an edge inside a class has the larger gate.

| gate | Cora, best | Cora, 64 steps | CiteSeer, best | CiteSeer, 64 steps | PubMed, best | PubMed, 64 steps | Photo, best | Photo, 64 steps |
|---|---|---|---|---|---|---|---|---|
| n-HDP | −0.5 ± 0.8 (0.60) | **−5.1 ± 0.9** | +0.1 ± 0.3 (0.56) | −1.0 ± 0.7 | +0.2 ± 0.3 (0.54) | −3.3 ± 1.7 | +0.2 ± 0.5 (0.66) | **+21.5 ± 3.3** |
| HDP | −0.6 ± 0.7 (0.59) | **−8.8 ± 1.0** | +0.1 ± 0.3 (0.60) | **−3.8 ± 0.5** | −0.1 ± 0.3 (0.55) | **−4.8 ± 1.4** | +0.1 ± 0.5 (0.63) | **+22.5 ± 3.1** |
| n-HDP from DP | −0.9 ± 0.9 (0.59) | **−6.5 ± 1.0** | −0.2 ± 0.3 (0.58) | −1.1 ± 0.5 | +0.1 ± 0.3 (0.54) | **−4.1 ± 1.4** | 0.0 ± 0.2 (0.66) | **+21.3 ± 3.2** |
| cosine | −0.5 ± 0.9 (0.60) | **−0.7 ± 0.3** | +0.4 ± 0.3 (0.58) | **+1.6 ± 0.7** | +0.2 ± 0.1 (0.56) | **+1.4 ± 0.3** | +0.2 ± 0.3 (0.59) | **+20.9 ± 2.7** |
| Louvain | −0.7 ± 0.6 (0.59) | **−2.9 ± 0.7** | −0.3 ± 0.2 (0.50) | −0.5 ± 0.4 | −0.3 ± 0.4 (0.52) | **−6.3 ± 1.9** | −0.2 ± 0.3 (0.70) | **+18.4 ± 3.2** |
| random | −0.1 ± 0.8 (0.50) | **−14.1 ± 0.7** | 0.0 ± 0.3 (0.50) | **−8.8 ± 1.0** | +0.2 ± 0.2 (0.50) | **−1.7 ± 0.5** | +0.1 ± 0.2 (0.50) | −0.7 ± 2.2 |
| 16 atoms | 0.0 ± 0.6 (0.58) | **−3.5 ± 0.9** | −0.2 ± 0.2 (0.59) | −1.0 ± 0.8 | −0.2 ± 0.4 (0.55) | **−4.0 ± 1.3** | +0.2 ± 0.3 (0.64) | **+18.9 ± 2.8** |
| text smoothed 1 | −0.9 ± 0.6 (0.63) | **−2.3 ± 0.6** | −0.1 ± 0.2 (0.50) | +0.5 ± 0.6 | −0.1 ± 0.2 (0.49) | **−4.4 ± 1.5** | +0.1 ± 0.3 (0.74) | **+25.4 ± 3.3** |
| text smoothed 2 | −0.4 ± 0.5 (0.65) | −0.6 ± 1.4 | −0.2 ± 0.3 (0.51) | −0.3 ± 0.8 | −0.5 ± 0.3 (0.53) | **−6.2 ± 2.5** | +0.1 ± 0.3 (0.77) | **+24.3 ± 3.6** |
| text smoothed 4 | −0.1 ± 0.6 (0.68) | −0.9 ± 0.9 | **−0.4 ± 0.2** (0.49) | +0.3 ± 0.5 | **−0.4 ± 0.2** (0.52) | **−5.2 ± 1.2** | 0.0 ± 0.4 (0.75) | **+23.2 ± 3.4** |
| text smoothed 2 with 16 atoms | −0.7 ± 0.7 (0.66) | **−2.5 ± 0.6** | −0.4 ± 0.4 (0.57) | 0.0 ± 0.4 | −0.5 ± 0.4 (0.52) | **−4.9 ± 1.4** | −0.1 ± 0.2 (0.71) | **+17.4 ± 4.4** |

## The gate alone on noisy edges

Difference to no gate in points at the best strength and depth; in brackets as above.

| graph | random edges | n-HDP | cosine | Louvain |
|---|---|---|---|---|
| Cora | 20% | +0.8 ± 0.7 (0.67) | +1.1 ± 0.7 (0.68) | +0.5 ± 0.5 (0.67) |
| Cora | 40% | +0.8 ± 1.2 (0.67) | **+3.1 ± 1.0** (0.71) | +0.8 ± 0.9 (0.69) |
| Cora | 60% | **+2.2 ± 0.9** (0.63) | **+7.2 ± 1.6** (0.71) | **+2.2 ± 1.0** (0.65) |
| CiteSeer | 20% | +0.1 ± 0.7 (0.65) | +1.1 ± 0.7 (0.68) | −0.5 ± 0.6 (0.56) |
| CiteSeer | 40% | **+2.1 ± 0.7** (0.67) | **+4.2 ± 1.1** (0.72) | +0.8 ± 1.0 (0.60) |
| CiteSeer | 60% | **+5.5 ± 1.4** (0.65) | **+8.2 ± 1.2** (0.73) | +0.6 ± 1.3 (0.60) |
| PubMed | 20% | −0.4 ± 1.2 (0.60) | **+3.4 ± 1.0** (0.67) | −1.2 ± 1.4 (0.56) |
| PubMed | 40% | +1.6 ± 1.0 (0.63) | **+6.0 ± 1.2** (0.71) | −0.9 ± 0.8 (0.59) |
| PubMed | 60% | +1.9 ± 1.2 (0.61) | **+8.4 ± 0.8** (0.70) | +0.1 ± 1.6 (0.58) |
| Photo | 20% | +1.0 ± 0.6 (0.75) | **+1.8 ± 0.6** (0.70) | +0.3 ± 0.7 (0.82) |
| Photo | 40% | +0.5 ± 0.4 (0.76) | **+2.6 ± 0.6** (0.74) | −0.3 ± 0.5 (0.85) |
| Photo | 60% | +0.3 ± 0.5 (0.75) | **+4.3 ± 1.3** (0.75) | −1.6 ± 1.1 (0.84) |

## Accuracy without a gate on the clean graphs, in %

| graph | layers | SGC | APPNP | GCN | GCNII |
|---|---|---|---|---|---|
| Cora | 2 | 77.8 ± 1.1 | 81.8 ± 0.6 | 81.7 ± 0.8 | 78.1 ± 1.8 |
| Cora | 10 | 78.1 ± 0.9 | 82.0 ± 1.3 | 70.4 ± 4.5 | 77.6 ± 1.5 |
| Cora | 30 | 70.8 ± 1.4 | 82.3 ± 0.6 | 27.5 ± 7.0 | 79.1 ± 1.3 |
| CiteSeer | 2 | 67.4 ± 1.5 | 69.6 ± 0.6 | 69.1 ± 1.3 | 63.3 ± 2.6 |
| CiteSeer | 10 | 68.7 ± 0.9 | 70.1 ± 1.1 | 55.1 ± 4.1 | 63.4 ± 2.6 |
| CiteSeer | 30 | 68.8 ± 1.4 | 70.3 ± 0.3 | 36.7 ± 1.6 | 68.7 ± 2.2 |
| PubMed | 2 | 75.0 ± 1.1 | 76.9 ± 0.4 | 77.1 ± 0.2 | 77.0 ± 0.3 |
| PubMed | 10 | 70.8 ± 2.4 | 77.9 ± 0.4 | 74.7 ± 1.8 | 77.7 ± 1.4 |
| PubMed | 30 | 68.1 ± 1.6 | 78.1 ± 0.3 | 51.4 ± 11.6 | 78.8 ± 0.6 |
| Photo | 2 | 67.7 ± 7.6 | 90.2 ± 2.3 | 89.5 ± 2.7 | 88.4 ± 2.1 |
| Photo | 10 | 50.9 ± 7.6 | 89.5 ± 2.0 | 74.7 ± 8.5 | 81.2 ± 5.5 |
| Photo | 30 | 40.0 ± 8.7 | 89.5 ± 1.9 | 31.1 ± 11.4 | 68.1 ± 8.6 |

## Files

- `runs.jsonl.gz`: 2,240 runs of four sweeps
- `accuracy.csv`, `gain.csv`: trained networks on the clean graphs
- `noise.csv`: trained networks on the noisy graphs
- `alone.csv`, `noise_alone.csv`: the gate without a trained network
