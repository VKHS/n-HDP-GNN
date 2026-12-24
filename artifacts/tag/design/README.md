# The design taken apart

**Which part of the published design carries it, and which setting should change?**

*Synthetic data: the documents, classes and edges are invented by [nhdp_gnn/tag.py](../../../nhdp_gnn/tag.py). The accuracies are measured on them. How the study was planned and which rules were fixed in advance: [docs/TAG.md](../../../docs/TAG.md).*

![Every variant against the published design](figure.png)

*One change to the published network at a time, on the same ten graphs, with 95% intervals. Blue is clearly better than the published design (adjusted p below 0.05), orange clearly worse, grey no clear difference.*

## What came out

- **On the reference graph** the published design reaches 76.5%. Better than it: leaky gate (strength 0.9) (+3.8) and 8 layers (+2.5). Worse: random gate (control) (−27.5), gated GCN instead of attention (−12.1), hard n-HDP gate (top 1) (−4.3), hard Louvain gate (−3.4), HDP without super-communities (−2.5), no community attention (−2.0) and node attention only, gated (−1.1).
- **With 40% random edges** the published design reaches 64.5%. Better than it: leaky gate (strength 0.9) (+2.9), 8 layers (+2.5) and 16 atoms (+2.3). Worse: random gate (control) (−18.6), gated GCN instead of attention (−16.3), 8 layers, no gate (−13.1), hard Louvain gate (−7.7), no gate (−6.3) and node attention only, no gate (−6.3).

## Every variant

One change at a time, everything else as published (2 layers, 4 heads, 64 atoms, no tuning). Accuracy in %, difference to the published design in points, both with 95% intervals over ten graphs; bold: Holm-adjusted p < 0.05.

| variant | reference graph | difference | 40% random edges | difference |
|---|---|---|---|---|
| as published | 76.5 ± 1.0 |  | 64.5 ± 0.9 |  |
| no gate | 74.5 ± 1.8 | −2.0 ± 1.5 | 58.2 ± 1.8 | **−6.3 ± 1.6** |
| hard Louvain gate | 73.1 ± 1.3 | **−3.4 ± 0.9** | 56.8 ± 1.9 | **−7.7 ± 2.1** |
| random gate (control) | 49.0 ± 0.7 | **−27.5 ± 1.3** | 45.9 ± 1.2 | **−18.6 ± 1.6** |
| hard n-HDP gate (top 1) | 72.3 ± 1.1 | **−4.3 ± 0.7** | 63.1 ± 1.5 | −1.3 ± 1.2 |
| softer n-HDP gate (top 8) | 76.2 ± 0.8 | −0.3 ± 0.7 | 64.6 ± 1.4 | +0.2 ± 1.0 |
| leaky gate (strength 0.9) | 80.3 ± 1.2 | **+3.8 ± 0.7** | 67.3 ± 0.9 | **+2.9 ± 0.9** |
| HDP without super-communities | 74.1 ± 0.7 | **−2.5 ± 1.0** | 65.8 ± 0.9 | +1.3 ± 1.1 |
| stage B started from a DP fit | 75.7 ± 1.3 | −0.8 ± 0.7 | 66.4 ± 1.6 | +1.9 ± 1.2 |
| 16 atoms | 76.4 ± 1.3 | −0.1 ± 0.7 | 66.8 ± 1.0 | **+2.3 ± 0.8** |
| 128 atoms | 76.6 ± 1.3 | +0.1 ± 1.0 | 64.0 ± 1.1 | −0.5 ± 1.0 |
| text smoothed over 2 hops before stage B | 74.8 ± 1.9 | −1.7 ± 1.5 | 62.9 ± 1.9 | −1.6 ± 1.7 |
| no community attention | 74.6 ± 1.0 | **−2.0 ± 0.6** | 64.3 ± 1.2 | −0.2 ± 0.7 |
| no global attention | 76.0 ± 1.1 | −0.5 ± 0.6 | 65.8 ± 1.1 | +1.4 ± 1.0 |
| node attention only, gated | 75.4 ± 1.1 | **−1.1 ± 0.5** | 64.5 ± 1.3 | 0.0 ± 1.0 |
| node attention only, no gate | 74.0 ± 1.7 | −2.6 ± 1.5 | 58.2 ± 1.9 | **−6.3 ± 1.9** |
| gated GCN instead of attention | 64.4 ± 2.5 | **−12.1 ± 2.9** | 48.2 ± 3.9 | **−16.3 ± 3.4** |
| one attention head | 76.1 ± 0.9 | −0.4 ± 0.7 | 64.6 ± 1.0 | +0.1 ± 0.7 |
| no residual connection | 76.7 ± 1.1 | +0.2 ± 1.0 | 65.1 ± 1.1 | +0.6 ± 0.8 |
| layer norm instead of batch norm | 75.9 ± 0.8 | −0.6 ± 0.6 | 65.5 ± 1.0 | +1.0 ± 0.9 |
| 8 layers | 79.1 ± 1.4 | **+2.5 ± 1.3** | 67.0 ± 1.7 | **+2.5 ± 1.3** |
| 8 layers, no gate | 73.9 ± 4.1 | −2.6 ± 4.5 | 51.4 ± 5.2 | **−13.1 ± 5.4** |

## Files

- `runs.jsonl.gz`: 440 runs
- `accuracy.csv`, `against.csv`: the table above with p-values
- `graphs.csv`: the graphs and their SHA-256
