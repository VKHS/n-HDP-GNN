# Several machines

**What do accuracy and traffic look like when 2 to 14 machines share the graph?**

*Synthetic data: the documents, classes and edges are invented by [nhdp_gnn/tag.py](../../../nhdp_gnn/tag.py). The accuracies are measured on them. How the study was planned and which rules were fixed in advance: [docs/TAG.md](../../../docs/TAG.md).*

Every run is a real distributed run of 1 to 14 processes on one computer (`nhdp_gnn.distributed`), so accuracy and bytes are measured; times are not reported, because the processes share four cores. *drop*: edges between machines are not used. *halo*: the states at their ends are exchanged at every layer.

Because of the small parts, all runs here, those on one machine too, use layer normalisation and leave out the [auxiliary task](../auxiliary/README.md) of n-HDP-GNN. So its accuracy on one machine is not the one of [reference](../reference/README.md). The other networks have neither.

![Accuracy and traffic on 2 to 14 machines](figure.png)

*Community-aware split, means over five graphs. In **c**: 95% intervals; APPNP and GCN send the same amount and are drawn side by side.*

## What came out

- **The split decides.** On 14 machines the community-aware split cuts 10% of the edges, a random split 93%.
- **Dropping the cut edges** on 14 machines (community-aware split) changes the accuracy, against the same code on one machine, by +0.4 points in n-HDP-GNN, as published, −0.6 points in APPNP + n-HDP gate, +0.3 points in GCNII + n-HDP gate, −0.1 points in GCN + n-HDP gate, 0.0 points in APPNP, 0.0 points in GCNII and +0.2 points in GCN. None of these differences is clear.
- **Traffic.** GCNII that exchanges the cut edges sends 3,337 KiB per machine and step on 14 machines; GCNII with the gate, which drops them, sends 713 KiB (5 times less).
- **Gate and no exchange against exchange and no gate** on 14 machines: GCN +2.9 points and GCNII +1.4 points (no clear difference).

## Accuracy in %, graph split by its communities

| model | 1 machine | 2 machines | 4 machines | 8 machines | 14 machines | 14 machines, random split |
|---|---|---|---|---|---|---|
| n-HDP-GNN, as published, cut edges dropped | 76.1 ± 1.0 | 76.0 ± 2.1 | 75.8 ± 1.7 | 76.0 ± 1.8 | 76.5 ± 2.0 | 53.0 ± 1.9 |
| APPNP + n-HDP gate, cut edges dropped | 86.9 ± 1.8 | 86.5 ± 1.8 | 86.4 ± 1.6 | 86.3 ± 2.0 | 86.2 ± 1.8 | 58.6 ± 2.0 |
| GCNII + n-HDP gate, cut edges dropped | 83.5 ± 1.6 | 83.7 ± 1.4 | 83.6 ± 1.6 | 83.6 ± 1.8 | 83.8 ± 1.6 | 56.9 ± 2.2 |
| GCN + n-HDP gate, cut edges dropped | 85.3 ± 1.6 | 85.2 ± 1.7 | 85.1 ± 1.6 | 85.2 ± 1.6 | 85.2 ± 1.8 | 59.7 ± 1.9 |
| APPNP, cut edges dropped | 85.3 ± 1.9 | 85.2 ± 1.9 | 84.9 ± 1.6 | 85.1 ± 1.5 | 85.3 ± 2.0 | 57.9 ± 2.5 |
| GCNII, cut edges dropped | 82.5 ± 1.4 | 82.8 ± 1.9 | 82.4 ± 2.3 | 82.8 ± 2.4 | 82.5 ± 1.4 | 54.3 ± 2.2 |
| GCN, cut edges dropped | 82.4 ± 2.2 | 82.4 ± 2.4 | 82.5 ± 2.3 | 82.7 ± 2.2 | 82.6 ± 2.2 | 58.4 ± 1.8 |
| GCNII, cut edges exchanged | – | 82.8 ± 1.9 | 82.3 ± 1.5 | 82.2 ± 2.6 | 82.4 ± 2.1 | 82.5 ± 2.6 |
| GCN, cut edges exchanged | – | 82.4 ± 2.1 | 82.5 ± 2.4 | 82.5 ± 2.3 | 82.3 ± 2.3 | 82.5 ± 2.1 |

## KiB that a machine sends per training step

| model | 2 machines | 4 machines | 8 machines | 14 machines |
|---|---|---|---|---|
| n-HDP-GNN, as published, cut edges dropped | 229 | 343 | 400 | 425 |
| APPNP + n-HDP gate, cut edges dropped | 128 | 192 | 224 | 237 |
| GCNII + n-HDP gate, cut edges dropped | 384 | 576 | 672 | 713 |
| GCN + n-HDP gate, cut edges dropped | 128 | 192 | 224 | 237 |
| APPNP, cut edges dropped | 128 | 192 | 224 | 237 |
| GCNII, cut edges dropped | 256 | 384 | 448 | 475 |
| GCN, cut edges dropped | 128 | 192 | 224 | 237 |
| GCNII, cut edges exchanged | 9,249 | 7,858 | 5,050 | 3,337 |
| GCN, cut edges exchanged | 1,412 | 1,259 | 881 | 646 |

## Files

- `runs.jsonl.gz`: 260 runs
- `accuracy.csv`: accuracy, difference to one machine with p-values, cut edges and bytes
- `drop_vs_halo.csv`: dropping against exchanging the cut edges, with p-values
- `graphs.csv`: the graphs and their SHA-256
