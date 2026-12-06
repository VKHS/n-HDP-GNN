# DP, HDP and the three-level HDP of stage B: figures and numbers

`examples/bnp_demo.py` draws the three models, shows their priors, and runs demonstrations that compare them where
the truth is known. This folder holds its output: eleven figures and `results.json`, which has every number the
figures show and the README quotes (per seed, with means and 95 % t intervals).

```bash
python examples/bnp_demo.py                   # every part, 10 seeds: 535 s of computation on two cores
python examples/bnp_demo.py --seeds 3         # fewer seeds, for a quick look
python examples/bnp_demo.py --figures-only    # redraw the figures from results.json
```

The numbers in `results.json` were computed at commit `cd90c10` (recorded in its `provenance`, with the versions of
Python, NumPy, SciPy and scikit-learn); the figures were redrawn from it with `--figures-only` after changes to their
layout alone. The demonstrations use NumPy and scikit-learn and download nothing; part 8 reads the stage-B records of
the five real graphs from [`artifacts/stage_ab`](../../artifacts/stage_ab).

**The three fitted models.** All fits run `nhdp_gnn.nhdp.fit_nhdp`, the code of stage B. *n-HDP* is the three-level
HDP (communities nested in super-communities, `levels = 3`); *HDP* has the communities as groups (`levels = 2`);
*DP* puts every node in one group (J = 1): one restaurant whose tables take dishes from the global DP, which is a DP
mixture with a DP-distributed base measure, the nearest the shared code comes to a plain DP mixture. Unless a part
says otherwise: K = 64 atoms, T1 = 16 and T2 = 8 slots, γ = α1 = α0 = 1, at most 1,000 iterations, relative
tolerance 1e-6, start from k-means.

**The planted graphs** (parts 4 to 7 and 9) are hierarchical stochastic block models (`nhdp_gnn.synthetic`) with 960
nodes in six super-communities of 160 nodes, cut into communities of 4, 8, 16 or 40 nodes; three classes, the class
of super-community s being s mod 3, so that super-communities s and s + 3 share a class (drawn opposite each other);
90 % of the nodes keep their block's class; 16-dimensional features around one mean per class, reduced to 32
dimensions as in stage B. For a given seed the features and the classes do not depend on the community size, only the
tree and the edges do.

| Figure | Part | What it shows |
|---|---|---|
| [bnp_0_models.png](bnp_0_models.png) | models | the three models in plate notation |
| [bnp_0_franchise.png](bnp_0_franchise.png) | models | the slots through which every node reaches an atom |
| [bnp_1_priors.png](bnp_1_priors.png) | 1 | stick-breaking weights, the number of CRP tables, the truncation error |
| [bnp_2_sharing.png](bnp_2_sharing.png) | 2 | which atoms groups share a priori |
| [bnp_3_recovery.png](bnp_3_recovery.png) | 3 | data from each prior, each model fitted to each |
| [bnp_4_planted.png](bnp_4_planted.png) | 4 | what each model recovers on planted graphs |
| [bnp_5_iterations.png](bnp_5_iterations.png) | 5 | coordinate ascent, iteration by iteration |
| [bnp_6_depth.png](bnp_6_depth.png) | 6 | each model's gate, and P^L X at depth without training |
| [bnp_7_sensitivity.png](bnp_7_sensitivity.png) | 7 | dependence on K, the concentrations and the feature signal |
| [bnp_8_real_graphs.png](bnp_8_real_graphs.png) | 8 | stage B on Cora, CiteSeer, PubMed, Photo and Computers |
| [bnp_9_restarts.png](bnp_9_restarts.png) | 9 | the three-level HDP started from k-means, the DP fit and the planted classes |

## The models

![Plate diagrams of the DP mixture, the HDP and the three-level HDP](bnp_0_models.png)

Plate notation as in Teh et al. (2006): open circles are latent variables, the shaded circle is observed, dots are
fixed quantities and a plate repeats what it holds. (a) A DP mixture: stick weights β ~ GEM(α), atoms θ_k ~ H, node
labels z_i ~ β. (b) The HDP: every community j draws π_j ~ DP(α0, β) over the same atoms. (c) The three-level HDP
of stage B: every super-community s draws π_s ~ DP(α1, β) and each of its communities π_j ~ DP(α0, π_s); the tree
(which community holds each node, which super-community each community) comes from stage A.

![The three-level franchise of slots](bnp_0_franchise.png)

The representation the variational updates use, after the Chinese restaurant franchise of Teh et al. (2006): every
super-community has T1 slots, each pointing to a global atom (φ); every community has T2 slots, each pointing to a
slot of its super-community (ψ); every node points to a slot of its community (ζ). The atom of node i is
φ(ψ(ζ_i)). The drawing is a hand-made example with six atoms, two super-communities and four communities; the
updates hold one distribution over each pointer: φ is S × T1 × K, ψ is J × T2 × T1 and ζ is n × T2.

## 1. The DP prior

![Stick-breaking weights, CRP table counts and truncation error](bnp_1_priors.png)

(a) The first 25 of 200 stick-breaking weights of one GEM(α) draw for α = 1, 5 and 25 (bars) and their expectation
E[w_k] = (1/(1+α)) (α/(1+α))^(k−1) (dashed). (b) The expected number of occupied tables of a Chinese restaurant
process after n customers, Σ α/(α+i−1) (lines), and the 5-95 % range of 100 simulated runs (bands); the dots mark the
sizes of the five graphs at α = 1: 8.48 tables for Cora, 8.69 for CiteSeer, 10.47 for PubMed, 9.52 for Photo and
10.11 for Computers. (c) The expected weight beyond the first K sticks, (α/(1+α))^K: at K = 64 it is 5.4e-20 for
α = 1, 8.6e-06 for α = 5 and 8.1e-02 for α = 25.

## 2. Which atoms groups share

![Independent DPs, the HDP and the three-level prior](bnp_2_sharing.png)

(a) Four independent DP(3, N(0, 1)) draws, 15 sticks each: every group has its own atom locations. (b) Four HDP
groups, π_j ~ Dir(5 β) over one set of 15 atoms: the locations are shared, the weights differ. (c, d) The expected
cosine similarity between the atom weights of two of 48 communities (6 super-communities of 8), over 300 prior draws
with K = 64 and γ = α0 = 1: under the HDP prior it is 0.67 within a super-community and 0.67 between; under the
three-level prior with α1 = 1 it is 0.84 within and 0.57 between. (e) The same two averages against α1: at
α1 = 0.01 they are 1.00 and 0.51; at α1 = 100 they are 0.66 and 0.65, close to the HDP's (dashed).

## 3. Which model recovers which structure

![Data from each prior, each model fitted to each](bnp_3_recovery.png)

Labels drawn from each prior (K = 30, γ = 3, α1 = α0 = 1) on one tree of 6 super-communities × 10 communities × 12
nodes, 8-dimensional Gaussian features around atom means drawn from N(0, 3² I), standardised; each model fitted to
each dataset, 10 seeds, all fits converged. (a) Mean NMI between the fitted atoms (argmax) and the true ones, with the
95 % interval. (b) Atoms with at least one expected node, per seed (dots) and on average (bars); dashed: the number of
atoms the data hold.

| data drawn from | DP | HDP | n-HDP | atoms in the data | atoms fitted (DP / HDP / n-HDP) |
|---|---|---|---|---|---|
| DP prior | 0.98 ± 0.01 | 0.98 ± 0.01 | 0.74 ± 0.02 | 17.3 | 12.3 / 14.6 / 14.8 |
| HDP prior | 0.97 ± 0.02 | 1.00 ± 0.00 | 0.90 ± 0.02 | 13.5 | 10.0 / 12.6 / 14.6 |
| three-level HDP prior | 0.99 ± 0.02 | 0.99 ± 0.03 | 0.99 ± 0.01 | 6.7 | 6.2 / 6.9 / 6.8 |

## 4. Planted graphs

![What each model recovers on planted graphs](bnp_4_planted.png)

(a) The graph of seed 0 with 8 nodes per community, nodes coloured by class. (b-d) The atom (argmax) of every node
in the DP, HDP and three-level fits: the hue is the class that holds most of the atom's nodes, and every atom of one
class gets its own shade, so a class split into several atoms shows as several shades. (e-g) Against the community
size, 10 seeds, mean and 95 % interval: the NMI of the atoms with the planted classes; the number of atoms holding
at least 5 % of a class, averaged over the classes; the share of the nodes that lie in the main super-community of
their atom (0.5: atoms shared by the two super-communities of their class; 1: atoms confined to one).

| NMI with the planted classes | 4 | 8 | 16 | 40 | atoms per class (4 / 8 / 16 / 40) |
|---|---|---|---|---|---|
| DP | 0.93 ± 0.05 | 0.93 ± 0.05 | 0.93 ± 0.05 | 0.93 ± 0.05 | 1.10 / 1.10 / 1.10 / 1.10 |
| HDP | 0.89 ± 0.06 | 0.85 ± 0.07 | 0.83 ± 0.10 | 0.78 ± 0.10 | 1.30 / 1.63 / 1.87 / 2.20 |
| n-HDP | 0.75 ± 0.07 | 0.72 ± 0.07 | 0.70 ± 0.06 | 0.70 ± 0.07 | 1.67 / 1.93 / 2.13 / 2.33 |

The DP ignores the tree, so its row is the same at every size. All 120 fits converged within 1,000 iterations with
a monotone ELBO. At the pipeline's limit of 100 iterations, on the graphs with 8 nodes per community, 9 of 10 DP
fits, 2 of 10 HDP fits and 6 of 10 three-level fits converged.

## 5. Coordinate ascent, step by step

![Coordinate ascent, iteration by iteration](bnp_5_iterations.png)

The fits of seed 0 with 8 nodes per community, recorded after every iteration through the `callback` of
`fit_nhdp`. (a, b) The atom (argmax) of every node after iterations 1, 2, 5 and 15 and at convergence, coloured as in
part 4: the DP goes from 14 atoms to 3 in 93 iterations (NMI 0.85), the three-level HDP from 49 to 14 in 121
iterations (NMI 0.62). (c) Atoms with at least one expected node. (d) The distance of the ELBO per node from its
final value; it falls at every iteration (the bound rises monotonically).

## 6. The gate at depth

![Each model's gate and P^L X at depth](bnp_6_depth.png)

(a-c) The gate ⟨π_i, π_j⟩ of each fit (top-4 responsibilities, as stage C uses them) on every edge of the graph of
seed 0 (8 nodes per community; 71 % of its edges join nodes of one class); darker edges carry more weight. Mean gate
on same-class and cross-class edges: DP 0.89 and 0.06, HDP 0.86 and 0.05, three-level HDP 0.64 and 0.10 (panel e).
(d) The raw features propagated L times, P^L X, with no training, then a logistic-regression probe on 20 labels per
class (C chosen on a validation set), mean over 5 label splits. All operators start at 0.93 (L = 0). At L = 64: no
gate 0.33 (chance is 1/3), DP gate 0.92, HDP gate 0.94, three-level gate 0.39, and a hard gate on the planted
super-communities 0.91. The graph has 2 connected components and every soft gate leaves them as they are; the hard
gate cuts it into 8.

## 7. Sensitivity

![Dependence on K, the concentrations and the feature signal](bnp_7_sensitivity.png)

The three-level HDP on the planted graphs with 8 nodes per community, 10 seeds, one setting changed at a time from
K = 64, α0 = α1 = 1, γ = 1 and signal 1 (T1 and T2 shrink with K below 16). Rows: atoms with at least one expected
node; NMI with the classes; atoms per class (dashed: the planted truth). Atoms in use follow K up to K = 16 and stay
near 11 above it (3.8 at K = 4, 10.9 at K = 64); NMI falls from 0.93 at K = 4 to 0.72 at K = 64. Over γ from 0.01
to 100, atoms stay between 10.9 and 11.8 and NMI between 0.70 and 0.72. A stronger feature signal gives fewer atoms
(22.8 at 0.25, 6.4 at 4) and a higher NMI (0.46 to 0.87).

## 8. Five real graphs

![Stage B on five real graphs](bnp_8_real_graphs.png)

Read from `artifacts/stage_ab/*.json`, written by `python -m nhdp_gnn.artifacts` at commit `2a27f9437393`
(2026-11-14), with the pipeline's settings (K = 64, T1 = 16, T2 = 8, at most 100 iterations). (a) The distance of
the ELBO per node from its final value. (b) Atoms with at least one expected node (bars), the truncation (dashed)
and, for comparison, the number of atoms holding at least one node under the three-level prior on a balanced tree
with the graph's numbers of nodes, communities and super-communities (100 draws, γ = α1 = α0 = 1, K = 64; diamond:
mean, bar: 5-95 %). (c) Class purity of the Louvain super-communities and of the atoms (argmax). (d) Mean gate on
same-class and cross-class edges.

| graph | nodes | communities | super-communities | atoms in use | prior, mean (5-95 %) | iterations | purity, Louvain super-communities | purity, atoms | gate, same / cross class |
|---|---|---|---|---|---|---|---|---|---|
| Cora | 2,708 | 727 | 104 | 53 of 64 | 6.2 (3-10) | 44 | 0.76 | 0.56 | 0.31 / 0.20 |
| CiteSeer | 3,327 | 1,094 | 471 | 64 of 64 | 7.6 (4-12) | 52 | 0.75 | 0.61 | 0.37 / 0.32 |
| PubMed | 19,717 | 2,440 | 46 | 64 of 64 | 6.2 (3-10) | 40 | 0.74 | 0.74 | 0.32 / 0.27 |
| Photo | 7,650 | 245 | 151 | 51 of 64 | 6.5 (3-11) | 85 | 0.86 | 0.80 | 0.26 / 0.16 |
| Computers | 13,752 | 497 | 331 | 55 of 64 | 7.1 (3-11) | 92 | 0.74 | 0.64 | 0.19 / 0.15 |

All five fits converged with a monotone ELBO.

## 9. The same objective from three starting points

![The three-level HDP from three starts](bnp_9_restarts.png)

The three-level HDP with the same truncations (K = 64, T1 = 16, T2 = 8) on the same planted graphs, started from
k-means (stage B's start), from the clusters of the DP fit, or from the planted classes (`init_labels` of
`fit_nhdp`). (a, b) For seed 0 with 8 nodes per community, the nodes of every atom (rows, strip: majority class) in
every super-community (columns, grouped in the pairs that share a class): from k-means, 14 atoms, several tied to
one super-community; from the DP fit, 3 atoms, each spanning both super-communities of its class. (c) The ELBO per
node minus that of the k-means start of the same graph: every dot is one graph; the means and 95 % intervals are
above zero at every size. (d-f) NMI, atoms per class and atoms in use, by start.

| nodes per community | 4 | 8 | 16 | 40 |
|---|---|---|---|---|
| NMI, k-means start | 0.75 ± 0.07 | 0.72 ± 0.07 | 0.70 ± 0.06 | 0.70 ± 0.07 |
| NMI, start from the DP fit | 0.97 ± 0.02 | 0.96 ± 0.03 | 0.96 ± 0.03 | 0.97 ± 0.02 |
| NMI, start from the planted classes | 0.97 ± 0.02 | 0.97 ± 0.02 | 0.97 ± 0.02 | 0.97 ± 0.02 |
| atoms per class, k-means start | 1.67 | 1.93 | 2.13 | 2.33 |
| atoms per class, start from the DP fit | 1.00 | 1.03 | 1.00 | 1.00 |
| ELBO per node gained, start from the DP fit | 0.42 ± 0.10 | 0.55 ± 0.12 | 0.71 ± 0.14 | 0.65 ± 0.17 |
| ELBO per node gained, start from the planted classes | 0.57 ± 0.11 | 0.70 ± 0.13 | 0.86 ± 0.15 | 0.80 ± 0.19 |

The gain is positive in all 40 graphs for both starts (smallest: 0.26 nats per node from the DP fit, 0.37 from the
planted classes). All 120 fits converged with a monotone ELBO.
