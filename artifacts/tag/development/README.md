# What was known before the protocol was fixed

**Which gates were looked at before the final runs, and on which graphs?**

*Synthetic data: the documents, classes and edges are invented by [nhdp_gnn/tag.py](../../../nhdp_gnn/tag.py). The accuracies are measured on them. How the study was planned and which rules were fixed in advance: [docs/TAG.md](../../../docs/TAG.md).*

Two graphs of each kind (seeds 900 and 901) served for development and for the [hyper-parameter search](../tuning/README.md); no other comparison uses them. The gates work without a network here, as in [probe](../probe/README.md). The cosine gate came later, with the control ([docs/TAG.md](../../../docs/TAG.md), section 5).

Test accuracy in %, mean over two graphs. *Best*: strength and steps picked on the validation nodes. *64 steps*: full strength. *Inside a class*: the share of the message weight on edges inside a class.

| graph | gate | inside a class | best | 64 steps |
|---|---|---|---|---|
| reference graph | none | 61% | 82.7 | 32.6 |
| reference graph | n-HDP | 91% | 86.7 | 85.0 |
| reference graph | HDP | 94% | 86.8 | 84.5 |
| reference graph | n-HDP from DP | 90% | 87.1 | 84.2 |
| reference graph | cosine | 83% | 84.8 | 73.9 |
| reference graph | Louvain | 66% | 82.9 | 42.2 |
| reference graph | random | 61% | 82.6 | 58.0 |
| 40% random edges | none | 44% | 71.2 | 8.0 |
| 40% random edges | n-HDP | 78% | 76.2 | 71.5 |
| 40% random edges | HDP | 88% | 78.2 | 73.6 |
| 40% random edges | n-HDP from DP | 75% | 77.1 | 71.7 |
| 40% random edges | cosine | 70% | 76.7 | 62.1 |
| 40% random edges | Louvain | 58% | 72.6 | 33.7 |
| 40% random edges | random | 44% | 71.2 | 54.3 |

## Files

- `runs.jsonl.gz`: 24 runs, each with the whole grid of strengths and steps
- `graphs.csv`: the graphs and their SHA-256
