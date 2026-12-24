# Large synthetic text-attributed graphs: the artifacts

11,187 runs on 275 different graphs of up to 500,000 synthetic documents. Each folder holds one scenario: its runs, tables, comparisons, a figure and a graph to look at.

*The documents and labels are synthetic, the results are measured. [docs/TAG.md](../../docs/TAG.md) says how the graphs are drawn, how the study was planned, and which rules were fixed before the runs.*

![All comparisons of the study at a glance](overview.png)

## All scenarios

Counts are *better / no clear difference / worse* (Holm-adjusted p < 0.05 inside each scenario).

| scenario | runs | the gate against no gate, same network | the gate against the cosine gate | best model with the gate against the best without | range of that difference, points |
|---|---|---|---|---|---|
| [The gate on its own](probe/README.md) | 1,500 | 24 / 1 / 0 | 12 / 10 / 3 |  |  |
| [The reference graph](reference/README.md) | 180 | 4 / 0 / 0 | 4 / 0 / 0 | 1 / 0 / 0 | +0.9 |
| [Depth](depth/README.md) | 1,050 | 11 / 8 / 1 | 17 / 3 / 0 | 5 / 0 / 0 | +0.9 to +1.6 |
| [Noisy edges](noise/README.md) | 800 | 23 / 1 / 0 | 14 / 4 / 6 | 4 / 1 / 1 | −1.1 to +1.0 |
| [Mixed communities](mixing/README.md) | 480 | 16 / 0 / 0 | 16 / 0 / 0 | 4 / 0 / 0 | +0.9 to +2.0 |
| [Few labels](labels/README.md) | 640 | 14 / 4 / 2 | 20 / 0 / 0 | 4 / 1 / 0 | −0.1 to +4.9 |
| [Short texts](text/README.md) | 640 | 14 / 1 / 5 | 14 / 4 / 2 | 4 / 0 / 1 | −4.5 to +1.5 |
| [Unequal classes](imbalance/README.md) | 640 | 10 / 6 / 0 | 15 / 1 / 0 | 3 / 1 / 0 | +0.9 to +2.1 |
| [Community size](communities/README.md) | 640 | 20 / 0 / 0 | 20 / 0 / 0 | 5 / 0 / 0 | +0.7 to +2.2 |
| [More topics than atoms](topics/README.md) | 640 | 20 / 0 / 0 | 20 / 0 / 0 | 5 / 0 / 0 | +0.5 to +1.2 |
| [Graph size](scale/README.md) | 147 | 11 / 5 / 0 | 4 / 8 / 0 | 5 / 0 / 0 | +0.8 to +1.6 |
| [Several machines](machines/README.md) | 260 |  |  |  |  |
| [The design taken apart](design/README.md) | 440 |  |  |  |  |
| [The auxiliary task](auxiliary/README.md) | 32 |  |  |  |  |
| [The hyper-parameter search](tuning/README.md) | 816 |  |  |  |  |
| [The same gate on real graphs](real/README.md) | 2,240 | 1 / 69 / 26 | 0 / 46 / 2 |  |  |

Over all scenarios with trained networks, a tuned network with the gate is better in 117 of 148 comparisons, worse in 8, than the same network without it. The best model with the gate is better in 33 of 38 settings, worse in 2, than the best model without it. The reference graph is a level of most scenarios and counts once here.

3 runs gave no result; the folders list them by reason.

Before the protocol was fixed: [calibration](calibration/README.md) (18 runs) and [development](development/README.md) (24 runs).

## Use a graph

```python
from nhdp_gnn.tag import generate, load
g = load("artifacts/tag/noise/tag+noise=0.4-seed0.npz")     # or: generate("tag+noise=0.4", seed=0)
g.edges, g.y, g.topic, g.community                         # 60,000 edges and the planted truth
g.text(17)                                                 # the document of node 17
g.features()                                               # TF-IDF, 20,000 x 500
```

## Rebuild

```bash
python scripts/tag_artifacts.py check      # tables and texts are what the records give
python -m nhdp_gnn.tag --check artifacts/tag/noise/tag+noise=0.4-seed0.npz
```
