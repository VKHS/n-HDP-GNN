# Large synthetic text-attributed graphs (TAG)

A text-attributed graph is a graph whose nodes carry text. This page describes the synthetic ones of this repository
([nhdp_gnn/tag.py](../nhdp_gnn/tag.py)), the study that runs n-HDP-GNN and its competitors on them, and the rules that
were fixed before the final runs. **All documents and labels on these graphs are invented by a random generator.** The
accuracies are measured, but on synthetic data: they show how the design behaves when its assumptions hold and how it
fails when they do not. They are not a claim about real corpora; section 7 names the check on four real graphs.

## 1. How a graph is drawn

The generator follows the order that the nested HDP assumes ([METHOD.md](METHOD.md)), with words in place of Gaussian
features. Everything that is hidden in real data is known here: topic, community, super-community, and which edges are
noise.

![From the topic tree to the checks: what the generator draws and hides, what the model sees, stages A and B, the networks, and the checks](diagrams/tag.svg)

| step | what is drawn |
|---|---|
| topics | 10 classes with 4 topics each; the largest class is 3 times the smallest |
| super-community | its shares of the 40 topics, a Dirichlet draw around the global shares |
| community | its shares, a Dirichlet draw around those of its super-community (about 100 nodes, nearly one topic) |
| node | a topic from its community's shares; the topic decides the class |
| document | about 50 words, 30% of them from the lexicons of the topic and its class, a quarter of these from a wrong topic |
| edges | 3 per node, heavy-tailed; 10% join two random nodes, 13.5% two communities of one super-community |

The model sees the TF-IDF features of the documents (500 words) and the edges, nothing else. The reference graph `tag`
has 20,000 nodes and 60,000 edges. A name says what differs from it: `tag+noise=0.4` has 40% random edges,
`tag+nodes=500000` half a million documents. A name and a seed always give the same graph, and every run records the
graph's SHA-256.

![The reference graph: edges between its 200 communities, the topics of the communities, the three kinds of edges, and two documents](images/tag_anatomy.png)

*The reference graph, seed 0. **a** The communities sit in 20 super-communities (blocks on the diagonal); the scattered dots are random
edges. **b** Most communities hold one or two of the 40 topics. **c** Three quarters of the edges stay inside a community, but not all of
those join one class; almost no random edge does. **d** The text is noisy on purpose: only the blue words point to the topic.*

```bash
python -m nhdp_gnn.tag tag+noise=0.4 --seed 0          # draw it: sizes, homophily, fingerprint
python -m nhdp_gnn.train --dataset tag+noise=0.4 --model nhdp --regime semi --seed 0
```

## 2. How difficult the reference graph is, and who decided

The strength of the topics in the documents was set so that two models that do not contain the method land where they
do on the three citation graphs with 20 labels per class. The targets are the means over CiteSeer, Cora and PubMed in
Table 3 of Kipf and Welling (ICLR 2017): 57.7% for a perceptron on the text alone and 76.9% for a 2-layer GCN. n-HDP-GNN
was not run for this choice. The runs are in `configs/tag_calibration.toml`, on graphs that are used nowhere else.

## 3. What was known before the protocol was fixed

Two graphs (seeds 900 and 901) served for development. Three findings shaped the study:

- **The gate works, the network around it hides it.** The n-HDP gate raised the share of same-class messages from 0.61
  to 0.91 without seeing a label, yet the published 2-layer network was less accurate than a 2-layer GCN. So the study
  also puts the article's operator, P_ij = Â_ij⟨π_i, π_j⟩, into four established networks (SGC, APPNP, GCN, GCNII),
  which separates the gate from the network.
- **Depth is where the gate matters.** Plain propagation loses most of its accuracy after 64 steps, the gated operator
  hardly any.
- **The gate is too strict at full strength.** It also removes about half of the useful edges. A leaky gate,
  w_ij = (1 − b) + b⟨π_i, π_j⟩, keeps a little of every edge. b = 1 is the published gate and the default; b is one more
  setting (`gate_strength`) that the hyper-parameter search may choose. This is an extension, not part of the article.

## 4. The scenarios

Each scenario changes one thing. The levels were fixed before the final runs.

| artifact | what changes | levels (reference in bold) |
|---|---|---|
| `probe` | nothing is trained: the gate alone, 1 to 64 steps, strength 0 to 1 | all graphs below |
| `reference` | nothing | **the reference graph** |
| `depth` | layers | 2, 4, 8, 16, 32 |
| `noise` | share of random edges | 0, **0.1**, 0.2, 0.4, 0.6, 0.8 |
| `mixing` | topics inside a community (concentration a0) | **0.3**, 1, 3, 10 |
| `labels` | labels per class | 1, 5, **20**, 100, 500 |
| `text` | words per document | 10, 25, **50**, 100, 200 |
| `imbalance` | largest / smallest class, 1% of the nodes labelled at random | 1, 10, 30, 100 |
| `communities` | nodes per community | 10, 30, **100**, 300, 1000 |
| `topics` | planted topics, against 64 atoms in stage B | 10, 20, **40**, 80, 160 |
| `scale` | nodes | **20,000**, 50,000, 100,000, 200,000, 500,000 |
| `machines` | parts of the graph, one per machine | 2, 4, 8, 14 |
| `design` | one part of the published design at a time (22 variants) | reference graph, 40% random edges |

## 5. The models and their settings

Twelve models were planned for every scenario, and two more where depth is the question. A control, described below, added
four:

- **the design**: n-HDP-GNN as published, n-HDP-GNN tuned, and SGC, APPNP, GCN and GCNII with the n-HDP gate;
- **the baselines**: the same four networks without the gate, GAT, and a perceptron on the text alone; for depth also
  DropEdge and PairNorm.

Every model except the published one gets the same search: 24 trials on two tuning graphs, the same values of the
settings it shares with the others, each depth of 2, 4, 8 and 16 six times. The trial with the best mean validation
accuracy is kept for all scenarios; nothing is tuned again when the graph changes. The test accuracy plays no part.
`configs/tag_study.toml` holds the whole protocol, and `scripts/tag_study.py` writes every sweep from it.

**A control, added later.** After the scenario sweeps had been started, and before any of their results were looked at, the
study got one more competitor: the same four networks with the simplest gate that needs no labels, the cosine similarity of
the 32 text features that stage B clusters. It answers the question whether the Bayesian model is needed at all. On the two
development graphs it came close to the n-HDP gate at the best depth (better with 40% random edges, worse on the reference
graph) and clearly below it after 64 steps. These networks do not use the n-HDP gate, so they count as baselines and make
"the best baseline" stricter.

## 6. Questions and rules fixed in advance

Every level has ten graphs (seeds 0 to 9; three for `scale`, five for `machines`), which were not drawn before the
final runs. One thing was amended before any run of that scenario: `scale` also trains the published design on 8 parts of
the graph, one after the other, and runs a reduced set of models from 200,000 nodes on, because a graph of 500,000 nodes in
one piece needs more memory than a 16 GB machine has. A seed fixes the graph, the split and the initial weights, so two models are compared on the same ten
graphs.

- Reported: the mean and its 95% t-interval; for a comparison the mean paired difference in points with its interval,
  and a paired t-test, Holm-adjusted over all comparisons of the same table.
- "Better" or "worse" is said only when the adjusted p-value is below 0.05. Everything else is "no clear difference".
- When the text speaks of the best design or the best baseline at a level, the validation accuracy picks it.
- Failed runs are listed by reason, never filled in. Results that go against the design are reported like the others.

| | question | decided by |
|---|---|---|
| Q1 | Does the gate clean the messages without seeing labels? | same-class share of the messages, with and without the gate |
| Q2 | Does it stop over-smoothing? | accuracy from 2 to 32 layers (networks) and to 64 steps (probe), published gate against none |
| Q3 | Does it improve established networks? | each of SGC, APPNP, GCN, GCNII: tuned with the gate minus tuned without, at every level |
| Q4 | Does the design beat the best baseline? | best design minus best baseline at every level, both picked by validation accuracy |
| Q5 | Is the Bayesian gate better than a simpler one? | n-HDP against a cosine gate (the control), a hard Louvain gate, a random gate and a two-level HDP |
| Q6 | Which part of the published network should change? | the 22 variants against the published design |
| Q7 | What does it cost to split the graph over machines? | accuracy against one machine; bytes per step against exchanging the cut edges |
| Q8 | Does it scale? | accuracy, seconds per epoch and memory up to 500,000 nodes |

## 7. Results

Running. Each scenario gets a folder in `artifacts/tag/` with its data, every run, the tables and a figure.

The last check leaves the synthetic world. `configs/tag_real.toml` puts the same gate into the same four networks on Cora,
CiteSeer, PubMed and Photo, `configs/tag_real_probe.toml` looks at the gate alone there with eleven settings of stage B
(exploratory), and `configs/tag_real_noise.toml` asks whether the gate helps real documents when 20% to 60% of the edges are
random.
