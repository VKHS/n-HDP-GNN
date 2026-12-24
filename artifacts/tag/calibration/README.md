# How difficult the reference graph is

**How strongly must the documents point to their topics, so that the graph is as difficult as the citation graphs?**

*Synthetic data: the documents, classes and edges are invented by [nhdp_gnn/tag.py](../../../nhdp_gnn/tag.py). The accuracies are measured on them. How the study was planned and which rules were fixed in advance: [docs/TAG.md](../../../docs/TAG.md).*

Two models that do not contain the method were trained on graphs that are used nowhere else (seeds 990, 991 and 992): a perceptron on the text alone and a 2-layer GCN, with 20 labels per class. The targets are the means over CiteSeer, Cora and PubMed in Table 3 of Kipf and Welling, [*Semi-Supervised Classification with Graph Convolutional Networks*](https://arxiv.org/abs/1609.02907) (ICLR 2017).

Test accuracy in %, mean over three graphs:

| words that come from the topic | perceptron | 2-layer GCN |
|---|---|---|
| 24% | 47.2 | 77.1 |
| 27% | 50.2 | 79.1 |
| 30% (chosen) | 57.1 | 79.3 |
| *the three citation graphs* | 57.7 | 76.9 |

## Files

- `runs.jsonl.gz`: 18 runs
- `graphs.csv`: the graphs and their SHA-256
