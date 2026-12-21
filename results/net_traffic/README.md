# net_traffic

Counted, not measured: what one training step of every run of the communication study
([`comm_study`](../comm_study/README.md), `configs/comm_study.toml`) puts on the network, recomputed from the runs'
own partitions and models by `scripts/net_traffic.py`, and checked against what the runs recorded.
[docs/NETWORK.md](../../docs/NETWORK.md#2-what-a-training-step-sends) explains and draws it.

| File | Content |
|---|---|
| `traffic.json` | per graph (Cora, CiteSeer, PubMed, Amazon Photo, Amazon Computers): nodes, directed edges, features and classes; per model (GCN, GAT, GCNII, n-HDP-GNN) the bytes of every gradient bucket that DistributedDataParallel all-reduces in a step, with the hidden width, heads and depth; per way of splitting (random, METIS, community-aware), world size (2, 4, 8, 14) and seed (0, 1, 2) the rows each rank sends each other rank in one halo exchange (`rows[i][q]`), the part sizes and the rows each rank sends and receives; `meta` (code commit, library versions, the study's file) and `check` |
| `checks.jsonl.gz` | one line per run of the study: the gradient payload, the boundary rows, the halo nodes and the bytes per step that the run recorded, the same recomputed here, and whether they match |

**Check.** 1,617 runs compared (540 of them with a halo), 0 mismatches. The three runs the study lost to memory
(n-HDP-GNN with the Louvain gate on PubMed at 14 random parts) have no record to compare with.

**What follows from it** (counted, quoted in docs/NETWORK.md and the README and recomputed by
`tests/test_network_results.py`): one gradient bucket per step for every model of the study, of 129,036 to
1,053,208 bytes; at 14 ranks the busiest port carries 0.23 to 1.68 MiB per step for GCN with the cut edges dropped
and up to 4.82 MiB with a halo under a random split (Computers, 13.7 times its 0.35 MiB with the cut edges
dropped); under a random split every rank exchanges rows with all 13 others.

**Provenance.** Code commit `7e4f62a`, with torch 2.15.0, networkx 3.7, scipy 1.18.1, numpy 2.5.3 and pymetis
2025.2.2 (in `meta`); computed as step e5 of `scripts/emulated_campaign.sh` on 2026-12-21 in 126 s, from the five
datasets in `data/`:

```bash
python scripts/net_traffic.py --out results/net_traffic
```
