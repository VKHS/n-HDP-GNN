# n-HDP-GNN

**A label-free edge gate against over-smoothing in deep graph neural networks.**
Add it to your PyTorch Geometric model in three lines, or use the full network and its distributed training.

[![tests](https://github.com/VKHS/n-HDP-GNN/actions/workflows/tests.yml/badge.svg)](https://github.com/VKHS/n-HDP-GNN/actions/workflows/tests.yml)
[![reproducibility](https://github.com/VKHS/n-HDP-GNN/actions/workflows/reproducibility.yml/badge.svg)](docs/REPRODUCING.md)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/VKHS/n-HDP-GNN/blob/main/examples/quickstart.ipynb)
[![article](https://img.shields.io/badge/article-J._Supercomputing_81%2C_1560-0072B2)](https://doi.org/10.1007/s11227-025-08017-9)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-0072B2)](#install)
[![licence: MIT](https://img.shields.io/badge/licence-MIT-0072B2)](LICENSE)

<p align="center">
  <img src="docs/images/oversmoothing.gif" width="100%" alt="Animation of 64 steps of message passing on five graphs, one after the other, left without and right with the n-HDP gate. Without the gate the four coloured classes run into one another, with it they stay apart. Nodes in the right class after 64 steps, without and with the gate: 20,000 documents (37%, 84%), 40% random edges (12%, 72%), mixed communities (31%, 69%), 200,000 documents (36%, 88%), the real graph Amazon Photo (63%, 83%).">
</p>
<p align="center"><sub>64 steps of message passing on five graphs, the last one real. On the first, a linear classifier then finds the right class for 37% of
the documents without the gate and for 84% with it (one graph each; <a href="scripts/make_hero.py">script</a>). The gate does not help everywhere:
<a href="#where-it-helps-and-where-it-does-not">nine other graphs</a>.</sub></p>

A graph neural network mixes every node with its neighbours, layer after layer, until all nodes look alike. n-HDP-GNN
decides **once, before training and without a label,** how much each edge may carry. It finds nested communities in the
edges, clusters the node features with a nested hierarchical Dirichlet process (n-HDP) that uses these communities as
its prior, and gives an edge between nodes that share no cluster a small weight.

## Add the gate to your GNN

```bash
pip install igraph "git+https://github.com/VKHS/n-HDP-GNN"
```

```python
from nhdp_gnn import NHDPGate

data = NHDPGate()(data)                              # adds data.edge_weight
h = conv(data.x, data.edge_index, data.edge_weight)  # GCNConv, SGConv, APPNP, ...
```

20,000 nodes take about 20 seconds on a CPU. The network, its loss and its training stay as they are. Without PyTorch
Geometric, `nhdp_gnn.edge_weights(x, edge_index)` returns the weights for arrays or tensors.

**Does it suit your graph?** Not every one. `gate.separation(edge_index, y, train_mask | val_mask)` says so before you
train: it compares the weights of edges inside a class and between classes, without the test labels, and gives a 95% interval,
because few labelled edges say little. The simplest alternative is built in as `NHDPGate(kind="cosine")`, the similarity of
the two texts without clusters; compare the two. The
[five-minute notebook](examples/quickstart.ipynb) goes through all of this on a CPU or on
[Colab](https://colab.research.google.com/github/VKHS/n-HDP-GNN/blob/main/examples/quickstart.ipynb).

## Where it helps, and where it does not

<p align="center">
  <img src="docs/images/situations.gif" width="100%" alt="Animation of 64 steps of message passing on nine graphs at the same time, left without and right with the n-HDP gate. Nodes in the right class after 64 steps, without and with the gate. The gate keeps the classes apart: 80% random edges (12%, 45%), 160 topics in 10 classes (17%, 66%), communities of 1,000 (11%, 51%), communities of 10 (24%, 86%), rare classes (33%, 83%), texts of 25 words (36%, 72%). It does not help, or does harm: texts of 10 words (35%, 30%), Cora (76%, 72%), CiteSeer (70%, 71%).">
</p>

The same 64 steps on nine other graphs; the synthetic ones differ from the first graph above in one thing each. In the first two rows the gate
keeps most of the accuracy that plain message passing loses: with 80% random edges, with more topics than the gate has clusters,
with very large and very small communities, with rare classes and with short texts. In the last row it does not. Ten words are
too few to find the topics, and on Cora and CiteSeer the gate hardly tells the edges inside a class from the others.

The study behind these pictures tests the gate in trained networks as well:

<!-- results of artifacts/tag, written by scripts/tag_artifacts.py build -->
11,187 runs on large graphs of synthetic documents, whose true classes are known, and on four real graphs. On the synthetic graphs all models got the same tuning. The rules were fixed before the final runs, and every run is in the repository. *Better* and *worse* mean a Holm-adjusted p below 0.05.

![The gate alone over 64 steps, and every comparison of the study: against no gate, against a cosine gate, and the best model with the gate against the best without](artifacts/tag/overview.png)

| what was tested | what came out |
|---|---|
| 64 steps of message passing, no network | **31% without a gate, 84% with it** (a hard Louvain gate: 40%); better in 24 of 25 kinds of graph, worse in 0 |
| the same at the best number of steps | 81.9% without, 85.9% with it; better in 24 of 25 kinds of graph, worse in 0 |
| the gate added to a tuned SGC, APPNP, GCN or GCNII | better in 117 of 148 comparisons, worse in 8; on average SGC +6.4, APPNP +1.9, GCN +3.3, GCNII +1.0 points |
| the best model with the gate against the best without | better in 33 of 38 settings, worse in 2; −4.5 to +4.9 points |
| the gate against the simplest alternative, the cosine similarity of two texts | in tuned networks: better in 119 of 144 comparisons, worse in 8; without a network: better in 12 of 25 kinds of graph, worse in 3; after 64 steps: better in 24 of 25 kinds of graph, worse in 1 |
| three levels (n-HDP) against two (HDP), no network | at the best number of steps: better in 0 of 25 kinds of graph, worse in 6; after 64 steps: better in 5 of 25 kinds of graph, worse in 10 |
| the whole network, n-HDP-GNN | the gate helps it (40% random edges: 58.2% without, 64.5% with it), but tuned like the others it stays below the best baseline in all 36 settings |
| very short texts, 10 words | the clusters cannot be found: −0.2 points without a network; in tuned networks −13.6 points (GCN) to +1.9 points (APPNP) |
| real graphs as they are: Cora, CiteSeer, PubMed, Photo | the gate hardly tells the edges inside a class from the others (score 0.54 to 0.66, where 0.5 is guessing; synthetic: 0.85): −0.5 to +0.2 points without a network; in networks better in 1 of 48 comparisons, worse in 8, on average SGC +1.7, APPNP −2.1, GCN −0.6, GCNII −0.4 (strength 0.9; at full strength, as published, better in 0, worse in 18) |
| the same real graphs with 20% to 60% random edges | better in 0 of 48 comparisons, worse in 0; on average SGC +2.9, APPNP +0.6, GCN +2.3, GCNII +2.7 points; against the cosine gate better in 0 of 48 comparisons, worse in 2 |

[artifacts/tag](artifacts/tag/README.md) has one folder per scenario with its runs, tables and figure; [docs/TAG.md](docs/TAG.md) explains the graphs and the plan.
<!-- end of these results -->

## Find your way

| You want to ... | Start here |
|---|---|
| see what the gate does, in five minutes | [examples/quickstart.ipynb](examples/quickstart.ipynb) |
| test a graph method on large text graphs whose truth is known (noise, few labels, short texts, up to 500,000 nodes), next to the results of 18 models | [docs/TAG.md](docs/TAG.md), [artifacts/tag](artifacts/tag/README.md) |
| understand Dirichlet processes, HDP and nested HDP, with figures | [The statistical model](#the-statistical-model) |
| train a GNN on a shelf of ordinary computers, and see what the network has to carry | [The 14-node testbed](#the-14-node-testbed), [The network](#the-network) |
| check or repeat the published results: from one minute (all tables from the run records) to a whole sweep | [Reproducing the results](#reproducing-the-results), [Results and artifacts](#results-and-artifacts) |
| build something on it, or report a result of your own | [CONTRIBUTING.md](CONTRIBUTING.md) |

## The article

Reference implementation, by Abdolvahab Khalili Sadaghiani (author of this repository and its code), of

> A. Khalili Sadaghiani and J. Nunez-Yanez,
> **n-HDP-GNN: community-aware Bayesian clustering for over-smoothing-resilient, communication-efficient distributed GNNs**,
> *The Journal of Supercomputing* 81, 1560 (2025). [doi:10.1007/s11227-025-08017-9](https://doi.org/10.1007/s11227-025-08017-9)

n-HDP-GNN infers soft community responsibilities π with a nested hierarchical
Dirichlet process over Louvain communities and uses them to gate message passing,
P = Σ_c Diag(π_c) Ã_c. Node-, community- and global-level attention then aggregate
features. The same partition-aligned structure organises distributed training on
CPU clusters.

<p align="center">
  <img src="docs/images/testbed.jpg" width="560" alt="Fourteen HP mini desktop computers on two wooden shelves, three on the top shelf and eleven on the middle shelf, each with a network cable running down to an HP switch on the shelf below; power adapters lie on the lower shelves and a Fujitsu CELSIUS tower stands on the floor.">
</p>
<p align="center"><sub>The cluster on which the article's distributed experiments ran: 14 HP mini desktops wired to one switch, and a tower.<br>What is in the photo and how a training run uses it: <b>The 14-node testbed</b>, below.</sub></p>

**Contents:** [Pipeline](#pipeline) · [The statistical model](#the-statistical-model) ·
[The 14-node testbed](#the-14-node-testbed) · [The network](#the-network) · [Install](#install) ·
[Quick start](#quick-start) · [Smoke check and demo](#smoke-check-and-demo) · [Reproducing the results](#reproducing-the-results) ·
[Results and artifacts](#results-and-artifacts) · [Tests](#tests) · [Related code](#related-code) · [Contributing](#contributing) ·
[Citation](#citation)

## Pipeline

| Stage | Article | Module |
|---|---|---|
| A. Edge cut and nested Louvain communities | Sects. 3, 5, 10 | `partition.py`, `communities.py` |
| B. Nested-HDP responsibilities π (variational inference, exact ELBO) | Sects. 4, 5, 7 | `nhdp.py` |
| C. π-gated node attention, community and global attention | Sects. 5, 6, 10 | `gating.py`, `layers.py`, `model.py` |
| Training: single process, or DistributedDataParallel on a CPU cluster | Sects. 8, 10 | `train.py`, `distributed.py` |
| Diagnostics: MADGap, centroid gap, k-means NMI/ARI, ρ, r_E | Sects. 8, 9, 10 | `metrics.py`, `gating.py` |
| Baselines: GCN, GAT, SGC, APPNP, ARMA, GCNII, PairNorm, DropEdge, Graph U-Net | Sect. 8 | `baselines.py` |

![The pipeline from the graph to the result record: input, stage A, stage B, batches, model, training and result](docs/diagrams/pipeline.svg)

[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) has the block diagrams of the layer, the modules, the experiments, the
cluster and the checks. [docs/METHOD.md](docs/METHOD.md) gives:

- every update equation;
- the mapping from the article's symbols to code;
- the behaviour of the gate at large depth;
- the implementation choices the article leaves open.

## The statistical model

Stage B is a Bayesian nonparametric clustering of the nodes. Its prior is a three-level hierarchical Dirichlet
process laid over the community tree of stage A; the Dirichlet-process mixture and the two-level HDP are the same
model with fewer levels, and the same code fits all three. This section sets out the three priors and the inference,
then compares the three models in demonstrations where the truth is known (`python examples/bnp_demo.py`). Every
result below is stored in [examples/bnp/results.json](examples/bnp/results.json), and
[examples/bnp/README.md](examples/bnp/README.md) describes how each figure was made.

![Plate diagrams of (a) the DP mixture, (b) the HDP with the communities as groups and (c) the three-level HDP of stage B, with the generative equations of each](examples/bnp/bnp_0_models.png)

### Three priors, one code path

The Dirichlet process ([Ferguson 1973](https://doi.org/10.1214/aos/1176342360)) is a random distribution
G ~ DP(α, H) whose atoms are drawn from H. Its weights follow the stick-breaking construction β ~ GEM(α)
(Sethuraman 1994, *Statistica Sinica* 4:639-650), and integrating G out gives the Pólya urn, or Chinese restaurant,
rule for the next draw ([Blackwell & MacQueen 1973](https://doi.org/10.1214/aos/1176342372)). The hierarchical DP
([Teh et al. 2006](https://doi.org/10.1198/016214506000000302)) gives every group its own DP with a shared random base
measure, so that all groups use the same atoms with weights of their own; Teh et al. also describe deeper
hierarchies, and stage B uses three levels:

```math
\beta \sim \mathrm{GEM}(\gamma), \qquad
\pi_s \mid \beta \sim \mathrm{DP}(\alpha_1, \beta), \qquad
\pi_j \mid \pi_{s(j)} \sim \mathrm{DP}(\alpha_0, \pi_{s(j)}), \qquad
z_i \sim \pi_{j(i)}, \qquad
x_i \mid z_i \sim \mathcal{N}\big(\mu_{z_i}, \mathrm{diag}(\lambda_{z_i})^{-1}\big)
```

with a Normal-Gamma prior on every atom (μ_k, λ_k). Here x_i is the 32-dimensional feature vector of node i (a
truncated SVD of its input features), j(i) its community and s(j) the super-community of community j, the two
lowest levels of the hierarchy of communities of communities that the Louvain method builds
([Blondel et al. 2008](https://doi.org/10.1088/1742-5468/2008/10/P10008)).

![Block diagram: the DP mixture has one random measure G0 for all nodes; the HDP adds one measure Gj per community drawn around G0; the three-level HDP of stage B adds one measure Gs per super-community between them, with the tree fixed by stage A](docs/diagrams/models.svg)

"Nested" here means communities nested in super-communities on a tree that stage A fixes before stage B runs. Two
models with similar names are different: the nested HDP of [Paisley et al. 2015](https://doi.org/10.1109/TPAMI.2014.2318728)
shares one global tree of topics among all documents and gives each document its own distribution over the tree's
paths, and the nested Chinese restaurant process of [Blei, Griffiths & Jordan 2010](https://doi.org/10.1145/1667053.1667056)
infers the tree itself. In stage B the tree is given, and every level draws from the same K global atoms.

**What the priors imply.** Under a DP(α) the expected number of occupied tables after n customers is
Σ_{i=1}^{n} α/(α+i−1), close to α log(1 + n/α) ([Antoniak 1974](https://doi.org/10.1214/aos/1176342871)): at α = 1
and the sizes of the five real graphs it ranges from 8.48 (Cora) to 10.47 (PubMed). Stage B truncates the global
sticks at K = 64; the expected weight beyond the first K sticks of a GEM(α) draw is (α/(1+α))^K, which is 5.4e-20 at
the α = 1 that stage B uses, 8.6e-06 at α = 5 and 8.1e-02 at α = 25. Truncated stick-breaking priors are studied by
[Ishwaran & James 2001](https://doi.org/10.1198/016214501750332758); in variational inference the truncation applies
to the variational distribution only and acts as one of its parameters
([Blei & Jordan 2006](https://doi.org/10.1214/06-BA104)).

![(a) Stick-breaking weights of one GEM draw for three concentrations, (b) the expected number of Chinese-restaurant tables against the number of customers with simulated ranges and the five graphs' sizes marked, (c) the expected weight beyond K sticks against K](examples/bnp/bnp_1_priors.png)

The tree changes what the prior shares. Under the HDP prior, the atom weights of two communities have the same
expected cosine similarity whether or not they share a super-community (0.67 and 0.67); under the three-level prior
with α1 = 1 it is 0.84 within a super-community and 0.57 between. α1 sets the strength of this tie: at α1 = 0.01 the
two values are 1.00 and 0.51, and at α1 = 100 they fall to the HDP's level, 0.66 and 0.65.

![(a) Four independent DP draws with atoms of their own, (b) four HDP groups sharing atoms with weights of their own, (c, d) expected similarity of the atom weights of 48 communities under the HDP and the three-level prior, (e) within and between super-community similarity against alpha1](examples/bnp/bnp_2_sharing.png)

### Inference

Stage B fits a mean-field variational approximation by coordinate ascent
([Blei, Kucukelbir & McAuliffe 2017](https://doi.org/10.1080/01621459.2017.1285773)). It uses the representation of
the Chinese restaurant franchise ([Teh et al. 2006](https://doi.org/10.1198/016214506000000302)) with a finite number
of slots: every community has T2 = 8 slots, each pointing to one of the T1 = 16 slots of its super-community, each
pointing to one of the K = 64 global atoms. The variational factors q(ζ), q(ψ) and q(φ) are distributions over these
pointers, as the group-level indicators of the variational HDP of
[Wang, Paisley & Blei 2011](https://proceedings.mlr.press/v15/wang11a.html), and the weights have truncated
stick-breaking factors ([Blei & Jordan 2006](https://doi.org/10.1214/06-BA104)). Every update is in closed form and
the ELBO is computed exactly; it rose at every iteration of every fit below and on the five real graphs.

![The three-level franchise: global atoms with their stick weights, super-community slots pointing to atoms, community slots pointing to super-community slots, and nodes pointing to community slots, so that every node reaches one atom](examples/bnp/bnp_0_franchise.png)

On a cluster every rank updates the factors of its own nodes, communities and super-communities; the ranks then sum
2K + 2Kd statistics, 4,224 numbers (33,792 bytes in float64) at K = 64 and d = 32, plus one number for the ELBO,
and every rank computes the same global factors from the sums.

![Block diagram of one iteration: a local step on every rank, an all-reduce of 4,224 statistics, the global step, the ELBO and the convergence test, then the responsibilities R, their top-4 entries and the gate on every edge](docs/diagrams/inference.svg)

Two properties of mean-field coordinate ascent shape what follows (Blei, Kucukelbir & McAuliffe 2017): it converges
to a local optimum of the ELBO, which depends on where it starts, and the approximation tends to underestimate
posterior variance. Stage B starts from k-means with K centres.

### Demonstrations

`python examples/bnp_demo.py` runs all of them (535 s of computation on two cores, NumPy and scikit-learn, no
download). The
planted graphs are hierarchical stochastic block models with 960 nodes in six super-communities and three classes
(super-communities s and s + 3 share a class), 16-dimensional features around one mean per class, and communities of
4, 8, 16 or 40 nodes; the communities of the five real graphs have median sizes of 1 to 6 nodes. "DP" is the same
code with all nodes in one group and "HDP" with the communities as groups. Ten seeds per setting; means with 95 %
t intervals.

**Which model recovers which structure.** Labels drawn from each prior on one tree (6 super-communities × 10
communities × 12 nodes), each model fitted to each dataset; NMI of the fitted atoms with the true ones:

| data drawn from | DP | HDP | n-HDP | atoms in the data | atoms fitted (DP / HDP / n-HDP) |
|---|---|---|---|---|---|
| DP prior | 0.98 ± 0.01 | 0.98 ± 0.01 | 0.74 ± 0.02 | 17.3 | 12.3 / 14.6 / 14.8 |
| HDP prior | 0.97 ± 0.02 | 1.00 ± 0.00 | 0.90 ± 0.02 | 13.5 | 10.0 / 12.6 / 14.6 |
| three-level HDP prior | 0.99 ± 0.02 | 0.99 ± 0.03 | 0.99 ± 0.01 | 6.7 | 6.2 / 6.9 / 6.8 |

The three-level model recovers data from its own prior as well as the others do and loses the most on data without
its structure ([figure](examples/bnp/bnp_3_recovery.png)).

**Planted graphs.**

![(a) A planted graph coloured by class; (b-d) the atoms of the DP, HDP and three-level fits, one shade per atom within a class hue; (e-g) NMI, atoms per class and the share of an atom's nodes in one super-community against the community size](examples/bnp/bnp_4_planted.png)

| NMI with the planted classes | 4 | 8 | 16 | 40 | atoms per class (4 / 8 / 16 / 40) |
|---|---|---|---|---|---|
| DP | 0.93 ± 0.05 | 0.93 ± 0.05 | 0.93 ± 0.05 | 0.93 ± 0.05 | 1.10 / 1.10 / 1.10 / 1.10 |
| HDP | 0.89 ± 0.06 | 0.85 ± 0.07 | 0.83 ± 0.10 | 0.78 ± 0.10 | 1.30 / 1.63 / 1.87 / 2.20 |
| n-HDP | 0.75 ± 0.07 | 0.72 ± 0.07 | 0.70 ± 0.06 | 0.70 ± 0.07 | 1.67 / 1.93 / 2.13 / 2.33 |

Columns 4 to 40 are the nodes per community; atoms per class counts the atoms that hold at least 5 % of a class,
averaged over the three classes. The DP ignores the tree, and the features and classes of a seed do not depend on the community size, so its row is
the same at every size. The HDP and the three-level HDP split a class into several atoms, and the three-level fits
tie their atoms to single super-communities: 64 to 71 % of the nodes lie in the main super-community of their atom,
against 46 % for the DP, whose atoms span both super-communities of their class (panel g). Coordinate ascent takes
the three-level fit of seed 0 from 49 atoms after its first iteration to 14 at convergence
([figure](examples/bnp/bnp_5_iterations.png)). At the pipeline's limit of 100 iterations, 9 of 10 DP fits, 2 of 10
HDP fits and 6 of 10 three-level fits converged on the graphs with 8 nodes per community; with 1,000, all did.

**The same objective from three starting points.** The three-level HDP with the same truncations (K = 64, T1 = 16,
T2 = 8) on the same graphs, started from k-means (as in stage B), from the clusters of the DP fit, or from the planted
classes:

![(a, b) Nodes of every atom in every super-community for the k-means start (14 atoms, several confined to one super-community) and the start from the DP fit (3 atoms spanning the two super-communities of their class); (c) ELBO per node gained over the k-means start, per graph; (d-f) NMI, atoms per class and atoms in use by start](examples/bnp/bnp_9_restarts.png)

| nodes per community | 4 | 8 | 16 | 40 |
|---|---|---|---|---|
| NMI, k-means start | 0.75 ± 0.07 | 0.72 ± 0.07 | 0.70 ± 0.06 | 0.70 ± 0.07 |
| NMI, start from the DP fit | 0.97 ± 0.02 | 0.96 ± 0.03 | 0.96 ± 0.03 | 0.97 ± 0.02 |
| atoms per class, k-means start | 1.67 | 1.93 | 2.13 | 2.33 |
| atoms per class, start from the DP fit | 1.00 | 1.03 | 1.00 | 1.00 |
| ELBO per node gained, start from the DP fit | 0.42 ± 0.10 | 0.55 ± 0.12 | 0.71 ± 0.14 | 0.65 ± 0.17 |
| ELBO per node gained, start from the planted classes | 0.57 ± 0.11 | 0.70 ± 0.13 | 0.86 ± 0.15 | 0.80 ± 0.19 |

The gain is positive in all 40 graphs for both starts. Model, truncation and data are the same, so the higher bound
is a better optimum of the same objective: the copies of a class that the k-means start leaves are a local optimum,
and the objective prefers them merged.

**The gate at depth.** The graph convolution is a form of Laplacian smoothing, and applied repeatedly it makes the
features of a connected component converge ([Li, Han & Wu 2018](https://doi.org/10.1609/aaai.v32i1.11604));
[Chen et al. 2020](https://doi.org/10.1609/aaai.v34i04.5747) trace over-smoothing to the share of messages that cross
classes. Each fit's top-4 responsibilities give the gate ⟨π_i, π_j⟩ of stage C. The DP and HDP gates give
cross-class edges a mean weight of 0.06 and 0.05 against 0.89 and 0.86 on same-class edges; the three-level gate,
0.10 against 0.64. Propagating the features as P^L X without training and probing them linearly (20 labels per
class, 5 splits), all operators start at 0.93; at L = 64 the probe reads 0.33 without a gate (chance is 1/3), 0.92
with the DP gate, 0.94 with the HDP gate and 0.39 with the three-level gate.

![(a-c) The planted graph with every edge drawn as dark as its gate under the DP, HDP and three-level fits; (d) linear-probe accuracy of P^L X against depth for no gate, the three gates and a hard gate on the planted super-communities; (e) mean gate on same-class and cross-class edges](examples/bnp/bnp_6_depth.png)

**Sensitivity** ([figure](examples/bnp/bnp_7_sensitivity.png)). With 8 nodes per community, the atoms in use follow
K up to K = 16 and stay near 11 above it, while NMI falls from 0.93 at K = 4 to 0.72 at K = 64. Over γ from 0.01 to
100 the atoms stay between 10.9 and 11.8 and NMI between 0.70 and 0.72. A stronger feature signal gives fewer atoms
(22.8 at signal 0.25, 6.4 at 4) and a higher NMI (0.46 to 0.87).

**Five real graphs.** Stage B as the pipeline ran it (records in [artifacts/stage_ab](artifacts/stage_ab)), against
the number of atoms that hold at least one node under the three-level prior on a balanced tree with the graph's
numbers of nodes, communities and super-communities (100 draws):

| graph | nodes | communities | super-communities | atoms in use | prior, mean (5-95 %) | iterations | purity, Louvain super-communities | purity, atoms | gate, same / cross class |
|---|---|---|---|---|---|---|---|---|---|
| Cora | 2,708 | 727 | 104 | 53 of 64 | 6.2 (3-10) | 44 | 0.76 | 0.56 | 0.31 / 0.20 |
| CiteSeer | 3,327 | 1,094 | 471 | 64 of 64 | 7.6 (4-12) | 52 | 0.75 | 0.61 | 0.37 / 0.32 |
| PubMed | 19,717 | 2,440 | 46 | 64 of 64 | 6.2 (3-10) | 40 | 0.74 | 0.74 | 0.32 / 0.27 |
| Photo | 7,650 | 245 | 151 | 51 of 64 | 6.5 (3-11) | 85 | 0.86 | 0.80 | 0.26 / 0.16 |
| Computers | 13,752 | 497 | 331 | 55 of 64 | 7.1 (3-11) | 92 | 0.74 | 0.64 | 0.19 / 0.15 |

![(a) Distance of the ELBO from its final value per iteration on the five graphs, (b) atoms in use against the truncation and the prior, (c) class purity of the Louvain super-communities and of the atoms, (d) mean gate on same-class and cross-class edges](examples/bnp/bnp_8_real_graphs.png)

The fits use 51 to 64 of the 64 atoms. A DP mixture's posterior number of clusters need not concentrate on the
number of components even when the data come from a finite mixture
([Miller & Harrison 2013](https://proceedings.neurips.cc/paper/2013/hash/f7e6c85504ce6e82442c770f7c8606f0-Abstract.html)),
so the count of atoms in use is a property of the fit, not an estimate of the number of classes.

### What the study shows, and what it indicates

Measured above:

- The tree helps when the data have its structure and costs when they do not: NMI 0.99 for every model on data from
  the three-level prior, but 0.74 for the three-level model against 0.98 for the DP on data from the DP prior.
- From the k-means start, the three-level HDP splits each planted class into 1.67 to 2.33 atoms, tied to single
  super-communities, and its gate puts less weight on same-class edges (0.64 against 0.89 for the DP gate); at L = 64
  its probe reads 0.39, near the 0.33 of no gate, against 0.92 with the DP gate.
- The bound itself prefers the merged solution: started from the DP fit, the same model at the same truncation ends
  with one atom per class, NMI 0.96 to 0.97 and a higher ELBO in every one of the 40 graphs.
- γ has no measurable effect over four orders of magnitude, whereas the truncation K, the start, α and the feature
  signal all change how many atoms a fit keeps.

Changes these results indicate for stage B (the pipeline does not make them; the restarts measured the first on
planted graphs only):

- Start stage B from the clusters of a DP fit (`init_labels` of `fit_nhdp`) instead of from k-means with K centres.
- Add merge moves, which merge two atoms only when the ELBO rises
  ([Bryant & Sudderth 2012](https://proceedings.neurips.cc/paper/2012/hash/838e8afb1ca34354ac209f53d90c3a43-Abstract.html);
  [Hughes & Sudderth 2013](https://proceedings.neurips.cc/paper/2013/hash/d490d7b4576290fa60eb31b5fc917ad1-Abstract.html));
  the restarts show that the bound rewards merging the copies.
- Report the atoms in use as a property of the fit rather than as a number of clusters in the data.

<details>
<summary>References of this section</summary>

- Antoniak, C. E. (1974). Mixtures of Dirichlet processes with applications to Bayesian nonparametric problems.
  *The Annals of Statistics* 2(6), 1152-1174. [doi:10.1214/aos/1176342871](https://doi.org/10.1214/aos/1176342871)
- Blackwell, D. and MacQueen, J. B. (1973). Ferguson distributions via Pólya urn schemes. *The Annals of Statistics*
  1(2), 353-355. [doi:10.1214/aos/1176342372](https://doi.org/10.1214/aos/1176342372)
- Blei, D. M., Griffiths, T. L. and Jordan, M. I. (2010). The nested Chinese restaurant process and Bayesian
  nonparametric inference of topic hierarchies. *Journal of the ACM* 57(2), 1-30.
  [doi:10.1145/1667053.1667056](https://doi.org/10.1145/1667053.1667056)
- Blei, D. M. and Jordan, M. I. (2006). Variational inference for Dirichlet process mixtures. *Bayesian Analysis*
  1(1), 121-143. [doi:10.1214/06-BA104](https://doi.org/10.1214/06-BA104)
- Blei, D. M., Kucukelbir, A. and McAuliffe, J. D. (2017). Variational inference: a review for statisticians.
  *Journal of the American Statistical Association* 112(518), 859-877.
  [doi:10.1080/01621459.2017.1285773](https://doi.org/10.1080/01621459.2017.1285773)
- Blondel, V. D., Guillaume, J.-L., Lambiotte, R. and Lefebvre, E. (2008). Fast unfolding of communities in large
  networks. *Journal of Statistical Mechanics: Theory and Experiment* 2008(10), P10008.
  [doi:10.1088/1742-5468/2008/10/P10008](https://doi.org/10.1088/1742-5468/2008/10/P10008)
- Bryant, M. and Sudderth, E. B. (2012). Truly nonparametric online variational inference for hierarchical Dirichlet
  processes. *Advances in Neural Information Processing Systems* 25.
  [proceedings](https://proceedings.neurips.cc/paper/2012/hash/838e8afb1ca34354ac209f53d90c3a43-Abstract.html)
- Chen, D., Lin, Y., Li, W., Li, P., Zhou, J. and Sun, X. (2020). Measuring and relieving the over-smoothing problem
  for graph neural networks from the topological view. *Proceedings of the AAAI Conference on Artificial
  Intelligence* 34(04), 3438-3445. [doi:10.1609/aaai.v34i04.5747](https://doi.org/10.1609/aaai.v34i04.5747)
- Ferguson, T. S. (1973). A Bayesian analysis of some nonparametric problems. *The Annals of Statistics* 1(2),
  209-230. [doi:10.1214/aos/1176342360](https://doi.org/10.1214/aos/1176342360)
- Hughes, M. C. and Sudderth, E. B. (2013). Memoized online variational inference for Dirichlet process mixture
  models. *Advances in Neural Information Processing Systems* 26.
  [proceedings](https://proceedings.neurips.cc/paper/2013/hash/d490d7b4576290fa60eb31b5fc917ad1-Abstract.html)
- Ishwaran, H. and James, L. F. (2001). Gibbs sampling methods for stick-breaking priors. *Journal of the American
  Statistical Association* 96(453), 161-173. [doi:10.1198/016214501750332758](https://doi.org/10.1198/016214501750332758)
- Li, Q., Han, Z. and Wu, X.-M. (2018). Deeper insights into graph convolutional networks for semi-supervised
  learning. *Proceedings of the AAAI Conference on Artificial Intelligence* 32(1).
  [doi:10.1609/aaai.v32i1.11604](https://doi.org/10.1609/aaai.v32i1.11604)
- Miller, J. W. and Harrison, M. T. (2013). A simple example of Dirichlet process mixture inconsistency for the
  number of components. *Advances in Neural Information Processing Systems* 26.
  [proceedings](https://proceedings.neurips.cc/paper/2013/hash/f7e6c85504ce6e82442c770f7c8606f0-Abstract.html)
- Paisley, J., Wang, C., Blei, D. M. and Jordan, M. I. (2015). Nested hierarchical Dirichlet processes. *IEEE
  Transactions on Pattern Analysis and Machine Intelligence* 37(2), 256-270.
  [doi:10.1109/TPAMI.2014.2318728](https://doi.org/10.1109/TPAMI.2014.2318728)
- Sethuraman, J. (1994). A constructive definition of Dirichlet priors. *Statistica Sinica* 4(2), 639-650.
- Teh, Y. W., Jordan, M. I., Beal, M. J. and Blei, D. M. (2006). Hierarchical Dirichlet processes. *Journal of the
  American Statistical Association* 101(476), 1566-1581.
  [doi:10.1198/016214506000000302](https://doi.org/10.1198/016214506000000302)
- Wang, C., Paisley, J. and Blei, D. M. (2011). Online variational inference for the hierarchical Dirichlet process.
  *Proceedings of the 14th International Conference on Artificial Intelligence and Statistics (AISTATS)*, PMLR 15.
  [proceedings](https://proceedings.mlr.press/v15/wang11a.html)

</details>

## The 14-node testbed

The distributed experiments of the article (Tables 9-12) ran on the small CPU cluster in the photo under
[The article](#the-article). This section explains what the photo shows, how the machines are wired, what a training run sends
between them, why the community-aware split matters on 14 machines, and what one worker runs. Three kinds of
statement are kept apart throughout: what the photo shows; what the article states in its Section 10 (collected in
[docs/CLUSTER.md](docs/CLUSTER.md#1-what-the-article-states)); and how this repository's code behaves, which the code
itself shows. The article gives no model numbers, memory sizes, host names or addresses, and the photo shows none
legibly, so none appear here; [docs/CLUSTER.md](docs/CLUSTER.md#8-recording-the-real-inventory) has the tool that
records them from the machines.

### What is in the photo

![The photo with its parts marked (a), and the same parts drawn as the network they form (b)](docs/images/testbed_annotated.png)

| Mark | What the photo shows | What the article states |
|---|---|---|
| 1-4 | 14 HP mini desktops: three on the top shelf (two stacked, one beside them) and eleven on the middle shelf in stacks of three, three and five. Each has one network cable, and the link light of every port is on. | 14 worker nodes, HP ProDesk desktops, each with a 6-thread CPU and Intel UHD Graphics 630 |
| S | One HP switch on the shelf below the desktops; every desktop's cable runs down to it. Its model label is too small to read in the photo. | One 24-port Gigabit Ethernet switch: a flat layer-2 network with static addressing, reserved for the timed runs |
| P | The desktops' external power adapters and the power strips, on the lower shelves | - |
| T | A Fujitsu CELSIUS tower on the floor | The master and launcher is one tower host, with a GTX 1080 Ti (11 GB) |

The tower in the photo is presumably the article's master host, but neither the photo nor the article says so in
as many words. The photo does not show which desktop is which host or rank either: the launcher gives rank 0 to the
first host of its hosts file, rank 1 to the second and so on, whatever their place on the shelf. Panel b keeps the
shelf layout of the photo so that the two can be compared box by box; its two lines marked "(article)" are the
article's values, not readings from the photo.

### How the machines are wired

Every desktop has its own cable to the same switch, so the cluster is a star: any two ranks are one switch hop
apart, and each rank's traffic has a 1 GbE link of its own (the article's figure for the switch). The master and
launcher sits on the same switch. The diagram below is the article's description of this platform, with the rank
numbers of this repository's launcher:

![The cluster as the article describes it: master and launcher, switch, 14 worker nodes](docs/diagrams/cluster.svg)

`scripts/launch_cluster.sh` runs on the master. For each world size p (1, 2, 4, 8 and 14 by default) it starts one
`torchrun` over ssh on each of the first p hosts of the hosts file; the first host is rank 0 and the rendezvous
point, on port 29500, and gloo then opens TCP connections between every pair of ranks. Each world size is a run of
its own, so the scaling study is five runs, one after another. The addressing plan (the 14 workers `nhdp-w01` to
`nhdp-w14` at `192.168.100.11` to `.24`, the master at `.10`), the node preparation and the checks to run before the
long runs are in [docs/CLUSTER.md](docs/CLUSTER.md#5-the-addressing-plan).

### What a run sends through the switch

The design keeps the graph off the network. Every host reads the dataset from its own disk (the article replicates
the datasets on every node, to avoid contention on shared storage), so the only message whose size grows with the
graph is stage A's partition: rank 0 computes the p-way edge cut and broadcasts one part number, 8 bytes, per node.
After that the ranks exchange statistics and gradients, never node features or edges:

![What the p ranks send each other through the switch, and how often](docs/diagrams/traffic.svg)

- **Stage B**, the nested-HDP inference, runs on every rank over its own nodes. Once per iteration the ranks
  all-reduce the global sufficient statistics, the stick counts and the Normal-Gamma moments of the atoms: 33,792
  bytes at the default truncation (K = 64 atoms, d = 32), plus the 8-byte ELBO, in five all-reduces, whatever the
  number of nodes. Every rank therefore sees the same global atoms while it updates the
  responsibilities π of its own nodes only.
- **Stage C** is data-parallel training. Each rank runs the forward and the backward pass on its own part, and
  DistributedDataParallel all-reduces the gradients in buckets. The payload is one float32 per model parameter, so it
  depends on the model and not on the graph; a ring all-reduce sends about 2(p-1)/p times the payload from each rank
  in every step. A communication hook measures the bytes and the time of every bucket, and the result file records
  both the measured payload and the ring estimate.
- **Evaluation** sends two counts per evaluation, correct and total predictions (multi-label datasets gather the
  logits on rank 0 instead).
- **The end** of a run all-reduces a few timings; rank 0 writes `runs/hpc/<key>-ddp<p>.json` on its own disk, and
  every rank waits at a barrier, leaves the process group and ends its process
  ([CHANGELOG](CHANGELOG.md) says why it ends with `os._exit`).

[docs/CLUSTER.md](docs/CLUSTER.md#4-how-a-run-uses-the-machines) shows the same run as a sequence diagram, from the
launcher to the result file.

### Why the split matters on 14 machines

Keeping the graph off the network has a price. In stage C each rank propagates messages only inside its own part,
the subgraph induced by its nodes, so an edge whose two ends land on different machines is not used in training.
The share of edges cut, ρ, is therefore the share of the graph that distributed training does not see, and it grows
with the number of machines. The repository has measured it on five datasets for p = 2, 4, 8 and 14 parts, the world
sizes of the launcher:

![The share of edges cut against the number of machines (a), and at 14 machines for three ways of splitting (b)](docs/images/testbed_partition.svg)

At p = 14, the full testbed, the community-aware split (Louvain communities packed into balanced parts) cuts 6% of
the edges of CiteSeer, 15% of Cora, 22% of PubMed, 31% of Photo and 36% of Computers, so between 64% and 94% of the
edges stay on one machine. A breadth-first split cuts 55% to 82%, and a random split cuts 93% on all five datasets,
close to the 1 - 1/p = 92.9% expected when the nodes are dealt into equal parts at random.

Which split a cluster run uses is set by `partition` in its configuration. The configurations for Tables 9-12
(`configs/hpc_*.toml`) name METIS explicitly (`partition = "metis"`), so a run on a node without `pymetis` fails
instead of falling back to the breadth-first split, as `auto` would; `partition = "community"` selects the
community-aware split, as `configs/cluster_check.toml` does, and `scripts/cluster_campaign.sh` runs both. METIS was not
installed when the study was measured, so the figure has no METIS values. On these five graphs the breadth-first split
drops more than half of the edges at 14 machines, so it is worth checking which method a run used before comparing
runs: the result file records the configuration and ρ.

These values were measured on one machine by `python -m nhdp_gnn.artifacts` (networkx Louvain, no METIS; the command,
commit and library versions are in [artifacts/manifest.json](artifacts/manifest.json)), not on the cluster: ρ is a
property of the graph and of the split, not of the hardware. What the dropped edges cost in accuracy at 14 machines
has not been measured yet; [artifacts/README.md](artifacts/README.md) has the full partition study, including the
share of the gate's mass that each split cuts.

### Inside one worker

![One worker node: the training process, torchrun, the shared environment, the operating system and the hardware](docs/diagrams/worker-node.svg)

Each worker runs one training process, `python -m nhdp_gnn.distributed`, under `torchrun`. The process reads the
whole dataset from the node's own copy and keeps its part of the graph: the nodes that stage A gave it, their
induced subgraph, their features and their n-HDP responsibilities π. It holds a full copy of the model, wrapped in
DistributedDataParallel, and talks to the other ranks only through the gloo process group. The environment is the
article's: Ubuntu Server with password-less OpenSSH, and one Python 3.12 environment, `/opt/cluster-env`, copied to
every node, with the CPU build of PyTorch. Training therefore runs on the 6-thread CPU of each desktop (the cluster
configurations set `threads = 6`); the Intel UHD Graphics 630 is not used by that build.

### What has and has not been measured on these machines

- Nothing in this repository has been measured on these machines yet. The multi-node tables of the article (9-12)
  have not been re-run with this code; the [results table](#results-and-artifacts) below lists them as needing the cluster.
- The trained results under `results/` and the demo come from GitHub's CPU runners. Training results depend on the
  CPU model ([examples/README.md](examples/README.md) compares three runs on three CPU models), so runs on these
  desktops can give values that differ from the runners', with the same code and seeds.
- A distributed run records, for each world size: time per epoch, edge updates per second, all-reduce time per step,
  the share of the step spent in communication (Comms%), bytes per step (measured payload and ring estimate), ρ and
  the super-graph edge reduction r_E. `python -m nhdp_gnn.report runs/hpc --scaling` turns them into speed-up S(p)
  and efficiency E(p).
- The network itself has been counted, emulated and modelled, not measured on these machines
  ([The network](#the-network), below); steps 02-05 of `scripts/cluster_campaign.sh` measure it there, and every
  distributed run records what each rank's interface counted.
- Before timed runs: record the inventory of the machines (below), run the cluster check of
  [docs/CLUSTER.md](docs/CLUSTER.md#7-checking-the-cluster-before-the-long-runs), and keep the switch to yourself, as
  the article does, so that every timing can be tied to the machines and the network that produced it.

### Running it

```bash
# once: record the machines (CPU, memory, network, versions) in docs/cluster/inventory.*
python scripts/cluster_inventory.py --hosts hosts.txt --master-local --repo /srv/n-HDP-GNN \
    --addresses subnet --out docs/cluster/inventory

# one run on all 14 workers
torchrun --nnodes 14 --nproc-per-node 1 --rdzv-backend c10d --rdzv-endpoint MASTER:29500 \
    -m nhdp_gnn.distributed --config configs/hpc_products.toml

# the scaling study: world sizes 1 2 4 8 14, then the table
HOSTFILE=hosts.txt scripts/launch_cluster.sh configs/hpc_products.toml
python -m nhdp_gnn.report runs/hpc --scaling      # S(p), E(p), Comms%, bytes/step

# or the whole campaign in one resumable file: inventory, cluster check, the network (docs/NETWORK.md),
# every scaling run, two zip files
HOSTFILE=hosts.txt GLOO_SOCKET_IFNAME=eno1 scripts/cluster_campaign.sh    # follow it: tail -f logs/campaign.out
python scripts/campaign_outputs.py ingest outputs/minimal.zip   # tables in results/cluster_campaign/
```

[docs/CLUSTER.md](docs/CLUSTER.md) gives everything the article states about the platform and what it leaves out,
the addressing plan, the preparation of the nodes, the checks to run before the long runs and the commands
for Tables 9-12. `scripts/make_testbed_figures.py` draws the two figures of this section from the photo and from
the measured partition study.

## The network

The 14 desktops talk through one Gigabit Ethernet switch. [docs/NETWORK.md](docs/NETWORK.md) treats that network as
a system: what a training step puts on the wire, what the wire adds to every message, what the collectives cost, and
what the network allows the testbed. Its numbers are of three kinds, and each says which: **counted** from the code
and the partitions, **emulated** on a copy of the star built on one machine (`scripts/emulate_star.py`: 14 network
namespaces with the addresses of the plan, on 1 Gbit/s links with Ethernet's framing overhead, and one with a bridge as
the switch), and **projected** with the latency-bandwidth model. None was measured on the desktops; steps 02-05 of
`scripts/cluster_campaign.sh` measure them there.

![Bytes per training step between every pair of 14 ranks under three ways of splitting, the busiest port per step on every graph, and the share of the other ranks each rank exchanges halo rows with](docs/images/net_traffic.png)

*Counted: bytes per training step between every pair of 14 ranks for GCN on Computers under three ways of splitting
the graph (a-c); the busiest port per step on every graph, with the cut edges dropped or the halo exchanged (d);
the share of the other ranks with which each rank exchanges halo rows (e).*

- **What a step sends** (counted, and checked against all 1,617 runs of the communication study, with no
  mismatch). With the cut edges dropped, as n-HDP-GNN does, a step makes one gradient all-reduce: 129,036 to
  1,053,208 bytes per model, whatever the size of the graph. With a halo the busiest port carries up to 13.7 times
  as much (GCN on Computers, random split), and the exchange becomes nearly an all-to-all: under a random split
  every rank sends rows to all 13 others.
- **What gloo does** (emulated, read from the bytes on every rank's wire and from its sockets): its all-reduce is a
  ring that sends 2(p−1)/p of the buffer from every rank; its broadcast is a binomial tree whose root sends
  ⌈log₂ p⌉ copies. At 14 ranks rank 0 holds 41 TCP connections and every other rank 27.
- **What the wire adds** (counted): a full frame carries 1448 data bytes in 1538 byte times, 941.5 Mbit/s of data at
  most. Small messages pay more: stage B's five all-reduces cost 2.46 wire byte times per data byte on the emulated
  star.
- **What the network allows** (projected, below): with the cut edges dropped, the network leaves room for 14 ranks
  on PubMed, Photo and Computers, not on Cora and CiteSeer; with a halo under a random split, on no graph.
- **Stage B** makes five all-reduces per n-HDP iteration where one packed buffer would carry the same 33,800 bytes:
  12.2 ms against 2.87 ms per iteration at 14 ranks (projected, 90 µs per message), and 7.60 ms against 0.49 ms
  between two emulated nodes.

![The speed-up that the network allows at 2 to 14 ranks, for n-HDP-GNN with the cut edges dropped and for GCN with a halo under METIS and under a random split](docs/images/net_ceiling.png)

*Projected: the one-process step time of the communication study's reference runs over the network time of one
step at 1 Gbit/s, for 2 to 14 ranks; solid with the bytes alone, dashed with a start-up of 90 µs per message, the
emulated pair's. Where a curve falls below the dotted line, the network alone keeps the run from a linear speed-up.*

The emulated star stands for the testbed in what it counts (bytes, packets, connections, retransmissions) and in
the times of one link between two nodes; with 14 ranks on its two processors its times are the processors', so
[docs/NETWORK.md](docs/NETWORK.md#6-the-emulated-star) quotes none beyond two ranks.

`./scripts/net_smoke.sh` checks every networking part end to end on the emulated star in about four minutes: the
links, incast, every byte that gloo's collectives, the study's traffic and two training runs put on the wire, the
trained weights against a run without the network, bit for bit, a slow link, a killed rank and a pulled cable, and four
networks broken on purpose that the checks must catch ([docs/NETWORK.md](docs/NETWORK.md#9-the-smoke-test),
[results/net_smoke](results/net_smoke/README.md)). The `net-smoke` workflow runs the same command on GitHub whenever the
networking code changes.

## Install

Python ≥ 3.11.

```bash
git clone --single-branch https://github.com/VKHS/n-HDP-GNN && cd n-HDP-GNN   # 60 MB; the other branches hold raw results, 500 MB
pip install -e ".[test,figures]"   # stages A and B, artifacts, CPU-only tests: numpy, scipy, scikit-learn, networkx
pip install "torch<2.16" --index-url https://download.pytorch.org/whl/cpu   # training: PyTorch (or a CUDA build)
pip install torch_geometric
pip install ogb pymetis igraph     # optional: OGB datasets, METIS partitions, fast Louvain
```

PyTorch 2.16 removed `torch.jit.script` and the rest of TorchScript's front end, which PyTorch Geometric 2.8.1
still calls when it is imported; until a release of PyTorch Geometric runs on it, use PyTorch 2.15 or earlier.

Cora, CiteSeer, PubMed and Amazon Photo/Computers are read from the original raw
files (downloaded on first use into `data/`, in PyTorch Geometric's layout), so
stages A and B run without PyTorch.

The exact environment of this repository's GitHub runs is pinned in
[`requirements/lock-cpu.txt`](requirements/README.md) (captured from a runner by the `environment` workflow) and built
into two images that the same workflow checks with the full smoke check: `Dockerfile.cpu` and `apptainer.def` (for
clusters that run Apptainer). It is this repository's environment, not the article's, which the article does not
record beyond Python 3.12 and the CPU build of PyTorch.

```bash
pip install --no-deps --extra-index-url https://download.pytorch.org/whl/cpu -r requirements/lock-cpu.txt && pip install --no-deps -e .
docker build -f Dockerfile.cpu -t n-hdp-gnn:cpu . && docker run --rm n-hdp-gnn:cpu        # the smoke check
sudo apptainer build n-hdp-gnn.sif apptainer.def && apptainer run n-hdp-gnn.sif --out smoke-check
```

## Quick start

```bash
# Cora, public Planetoid split, depth 8
python -m nhdp_gnn.train --dataset cora --regime semi --depth 8 --out_dir runs/cora

# a baseline under the same protocol
python -m nhdp_gnn.train --dataset cora --regime semi --depth 8 --model gcnii --out_dir runs/cora

# structure diagnostics without training: purity bounds, gate selectivity, rho, r_E
python scripts/regime_report.py --datasets cora citeseer --parts 14

# measured artifacts of stages A and B and the training-free depth study (no PyTorch needed)
python -m nhdp_gnn.artifacts --datasets cora citeseer --out artifacts
python scripts/make_figures.py --artifacts artifacts
```

Training uses the training nodes only. The model is selected by early stopping on
the validation metric, and the test metric is measured once with the selected
state.

Each run writes `<out_dir>/<key>.json` containing:

- validation and test metrics;
- timings;
- Stage A/B diagnostics;
- embedding diagnostics on the logits (the centroid gap of Eq. 28, topological MADGap, k-means NMI/ARI), plus the per-layer centroid gap of the hidden layers;
- the training curve.

`--save_embeddings true` also stores the hidden representation of every layer and the logits as `.npy` files.

## Smoke check and demo

```bash
make smoke          # seconds, no PyTorch: stages A and B, the gate, the partitioner, the depth study
make smoke-full     # with PyTorch: also the trainer, every model through the sweep runner, DDP, the tables
make demo-quick     # the demo on a small planted graph, in runs/demo-quick/output/
python examples/demo.py   # the full-size demo; it trains six models if PyTorch is installed
```

`scripts/smoke.py` runs the whole pipeline on a 270-node planted hierarchical graph that needs no download, and
reports the measured value of every check. A check that cannot run is reported as skipped, never as passed. The `smoke`
workflow runs it with PyTorch on GitHub's runners. `examples/demo.py` shows what each stage computes on one planted
graph, against the known truth; the output committed in [`examples/output/`](examples/output/demo.md) comes from a run
of the `demo` workflow; its training results depend on the CPU model of the runner (three runs on three CPU models are
compared in [examples/README.md](examples/README.md)). Neither the smoke check nor the demo says anything about
accuracy on real graphs; [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) shows how the repository is checked.

## Reproducing the results

```bash
python scripts/reproduce.py tables      # under a minute: every published table and quoted number again, from the run records
python scripts/reproduce.py runs        # about 10 minutes: random published runs trained again, next to their records
python scripts/reproduce.py figures     # seconds: every chart drawn again from the records
python scripts/reproduce.py studies     # about 15 minutes: what needs no training, measured again, value by value
```

Every run record holds its whole configuration, its seeds and its scores, and since December 2026 the machine and the library
versions. The [environment](requirements/README.md) is pinned, the datasets are checked against their SHA-256, and a
[workflow](.github/workflows/reproducibility.yml) repeats a new random sample of the published runs on GitHub every Monday.
The check of 24 December 2026 repeated 96 published runs: 74 gave exactly the recorded score, the mean difference was
+0.27 ± 0.61 points, and all 7 runs that met the CPU of their record agreed in every digit
([results/repeated](results/repeated/README.md)).
[docs/REPRODUCING.md](docs/REPRODUCING.md) says what every result cost and what may differ on another machine, and why.

`configs/` holds one sweep per table and figure of the article; a whole table from nothing:

```bash
python -m nhdp_gnn.sweep configs/table2_full.toml            # resumable; --shard i/n for job arrays
python -m nhdp_gnn.report runs/table2_full --reference nhdp   # mean ± 95% CI over seeds, paired Wilcoxon
python scripts/make_tables.py configs/table2_full.toml --out results/table2_full   # the article's layout
```

The `reproduce` workflow (Actions tab, "Run workflow", or a push to `reproduce/<sweep>`)
runs a sweep on GitHub's CPU runners, one process per run within a memory budget, and
publishes its tables to the branch `results/<sweep>`. Runs that exceed the memory budget
or the time limit are reported as failed, with the reason, instead of a value.

Runs can also save their predictions and, for chosen seeds, their weights. `scripts/bundle_outputs.py` packs a sweep's
records and files with their SHA-256 hashes, and `python -m nhdp_gnn.verify` checks that the published scores follow
from the saved predictions and that the saved weights give the saved outputs
([docs/REPRODUCING.md](docs/REPRODUCING.md#saved-predictions-and-weights-and-their-verification)).

## Results and artifacts

| Content | Location | Status |
|---|---|---|
| Stages A and B on Cora, CiteSeer, PubMed, Photo, Computers: n-HDP convergence, community and cluster purity, gate selectivity, purity bounds of the infinite-depth limit, partition study (ρ, ρ_g, r_E) | [`artifacts/`](artifacts/README.md) | measured, included |
| Training-free depth study: linear probe, centroid gap and MADGap of PᴸX for the normalised adjacency and the gated operators | [`artifacts/`](artifacts/README.md) | measured, included |
| Large synthetic text graphs in twelve scenarios: the gate alone, in four networks and in n-HDP-GNN, against 18 models tuned alike and a control gate, and the same gate on four real graphs (not in the article) | [`artifacts/tag/`](artifacts/tag/README.md) | complete, summary [above](#where-it-helps-and-where-it-does-not) |
| Trained models: Tables 1-8 and Fig. 11 (Cora, CiteSeer, PubMed, Photo; ogbn-arxiv in Table 5 and Fig. 11) | [`results/`](results/README.md) | Table 1 (400 runs), Table 2 (2248 of 2400 runs completed, 152 failed), Table 3 (2241 of 2400, 159 failed), Table 4 (2248 of 2400, 152 failed), Table 5 (190 of 200, 10 out of memory) and Fig. 11 (210 of 250, 40 out of memory or time) complete |
| Multi-node scaling (Tables 9-12) and OGB-scale depth runs | `results/` | need a CPU cluster (`scripts/launch_cluster.sh`); not included yet |
| Tuned comparison: every model with the same search budget (not in the article) | [docs/REPRODUCING.md](docs/REPRODUCING.md#the-tuned-comparison) | complete ([results/tuned_final](results/tuned_final/README.md): 1,121 of 1,130 runs, 9 failed (time); trials in [results/tuned_search](results/tuned_search/README.md)): tuning lowers n-HDP-GNN's mean by 3.37 points on average while every other model with all twelve cells gains, and APPNP and GCNII are above it at depth 30 on all four graphs |
| Accuracy, bytes and memory with the cut edges dropped or exchanged as a halo (not in the article) | [docs/REPRODUCING.md](docs/REPRODUCING.md#accuracy-against-communication-dropping-the-cut-edges-or-exchanging-the-halo) | complete ([results/comm_study](results/comm_study/README.md): 1,617 of 1,620 runs; one process: [results/comm_reference](results/comm_reference/README.md)): the halo keeps the one-process accuracy; dropping the cut edges costs GCN, GAT and GCNII 3.6 to 5.0 points under a random partition and at most 0.90 on average under METIS and community partitions |

[results/README.md](results/README.md) opens with a summary of what the trained runs show,
including where n-HDP-GNN is below the baselines under the shared hyper-parameters.

The numbers of stages A and B were produced by the command recorded in `artifacts/manifest.json`, at the code commit
recorded there. Those of `artifacts/tag/` follow from its run records, each of which names its commit, machine and versions.

## Tests

```bash
pytest -q
```

GitHub Actions runs the full suite, with PyTorch, on pull requests and on every push except to `reproduce/**` and
`results/**`, and the smoke check on pushes to `main`, on pull requests and on branches named `smoke/**`.

- Without PyTorch, the inference, gating, partitioning, metric, split, sweep and report tests still run; the model, trainer and DDP tests are skipped, and a skipped test is reported as skipped, not as passed.
- The n-HDP tests check that the ELBO is monotone, that planted clusters are recovered, and that sharded and multi-rank inference reproduce the single-process result.

## Related code

The models that this repository compares with, by their own authors:
[SGC](https://github.com/Tiiiger/SGC) · [APPNP](https://github.com/klicperajo/ppnp) · [GCNII](https://github.com/chennnM/GCNII) ·
[DropEdge](https://github.com/DropEdge/DropEdge) · [PairNorm](https://github.com/LingxiaoShawn/PairNorm). They are implemented
again in [`nhdp_gnn/baselines.py`](nhdp_gnn/baselines.py), so that every model runs under one protocol.

Libraries and data that it works with: [PyTorch Geometric](https://github.com/pyg-team/pytorch_geometric) (layers, transforms
and the format of the graphs) · [Open Graph Benchmark](https://github.com/snap-stanford/ogb) (ogbn-arxiv and
ogbn-products).

Graphs with real texts, for a comparison with the synthetic ones here:
[CS-TAG](https://github.com/sktsherlock/TAG-Benchmark) · [TAGLAS](https://github.com/JiaruiFeng/TAGLAS).

## Contributing

Questions, results from your own graphs and pull requests are welcome; [CONTRIBUTING.md](CONTRIBUTING.md) lists places to
start, and a graph on which the gate does not help is as interesting as one on which it does. If the code or the
graphs are useful to you, a star helps other people to find them.

## Repository history

`legacy/` holds the scripts of the first release (May 2025), kept unchanged for
provenance. All experiments use the `nhdp_gnn` package. See
[legacy/README.md](legacy/README.md).

## Citation

```bibtex
@article{khalilisadaghiani2025nhdpgnn,
  author  = {Khalili Sadaghiani, Abdolvahab and Nunez-Yanez, Jose},
  title   = {n-{HDP}-{GNN}: community-aware {B}ayesian clustering for over-smoothing-resilient,
             communication-efficient distributed {GNN}s},
  journal = {The Journal of Supercomputing},
  volume  = {81},
  pages   = {1560},
  year    = {2025},
  doi     = {10.1007/s11227-025-08017-9}
}
```

## License and funding

Code: MIT (see `LICENSE`). The article is open access under CC BY 4.0.
This research was funded by the Wallenberg AI, Autonomous Systems and Software
Program (WASP), funded by the Knut and Alice Wallenberg Foundation.
