# Large synthetic text-attributed graphs (TAG)

A text-attributed graph is a graph whose nodes carry text. This page describes the synthetic ones of this repository
([nhdp_gnn/tag.py](../nhdp_gnn/tag.py)), the study that runs n-HDP-GNN and its competitors on them, and the rules that
were fixed before the final runs. **All documents and labels on these graphs are invented by a random generator.** The
accuracies are measured, but on synthetic data: they show how the design behaves when its assumptions hold and how it
fails when they do not. They are not a claim about real corpora; the end of section 7 shows the same gate on four real graphs.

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
| `machines` | parts of the graph, one per machine | 1 (the baseline, added later), 2, 4, 8, 14 |
| `design` | one part of the published design at a time (22 variants) | reference graph, 40% random edges |
| `auxiliary` | the published design without its auxiliary task (added later) | the same two graphs; 50,000 to 500,000 nodes in 8 parts |

The last check leaves the synthetic world. `configs/tag_real.toml` puts the same gate into the same four networks on Cora,
CiteSeer, PubMed and Photo, `configs/tag_real_probe.toml` looks at the gate alone there with eleven settings of stage B
(exploratory), and `configs/tag_real_noise.toml` asks whether the gate helps real documents when 20% to 60% of the edges are
random.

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
- The runs of SGC and of the published n-HDP-GNN on the larger graphs were made twice. The first version of the code used
  more memory than it needed, and n-HDP-GNN on 8 parts of 500,000 nodes had failed for that reason. After changes that only
  save memory, all of these runs were made again, whatever their first result was; the second ones are reported, and
  [results/repeated](../results/repeated/README.md) puts both next to each other.
- Two things were added on 24 December 2026, after the first results and before their own runs. `machines` got a baseline of
  its own on one machine: its runs use layer normalisation and leave out the auxiliary task of n-HDP-GNN, because of the
  small parts, so the n-HDP-GNN of `reference` is not the same network. And `auxiliary` asks what that task, the prediction of
  every node's community, costs and what it is worth: its cost grows with the square of the graph's size.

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

[artifacts/tag](../artifacts/tag/README.md) has a folder for every scenario with its runs, tables and a figure. The answers below are
written from these records by `scripts/tag_artifacts.py build`. *Better* and *worse* mean a Holm-adjusted p below 0.05.

![The gate alone over 64 steps, and every comparison of the study](../artifacts/tag/overview.png)

<!-- results of artifacts/tag, written by scripts/tag_artifacts.py build -->
### Q1. Does the gate clean the messages without seeing labels?

On the reference graph the published gate raises the share of the message weight that stays inside a class from 60% to 90%, with 80% random edges from 22% to 38%. The chance that an edge inside a class has a larger weight than an edge between classes is 0.85 on the reference graph; over the 25 kinds of graph it lies between 0.54 (10 words per document) and 0.92 (200 words per document). 0.5 would be guessing.

### Q2. Does it stop over-smoothing?

Without a network ([probe](../artifacts/tag/probe/README.md)): after 64 steps the accuracy is 30.9% without a gate and 84.1% with it. Over the 25 kinds of graph the gate is better in 24 of 25 cases, worse in 0 (+1.2 to +66.6 points).

In trained networks ([depth](../artifacts/tag/depth/README.md)): From 2 to 32 layers the accuracy changes by −44.8 points in SGC (+9.7 with the published gate), +0.9 points in APPNP (+5.4 with the published gate), −69.0 points in GCN (−66.8 with the published gate) and +5.3 points in GCNII (+4.9 with the published gate). At 32 layers the published gate changes the accuracy of SGC by +51.3 points, APPNP by −0.5 points, GCN by +0.4 points (no clear difference) and GCNII by −5.2 points. SGC has no trained layers between its steps, so it shows what the messages are worth: with the gate they still give 82.1% after 32 steps. A GCN of that depth gets the same messages and reaches 13.2%: what fails there is the training of many layers, and the gate does not change that. The published n-HDP-GNN changes by +1.8 points from 2 to 32 layers.

### Q3. Does it improve established networks?

Each network was tuned twice with the same search, with and without the gate. Over all levels of all scenarios the network with the gate is better in 117 of 148 comparisons, worse in 8.

| network | better | no clear difference | worse | mean difference, points | range |
|---|---|---|---|---|---|
| SGC | 33 | 4 | 1 | +6.4 | −7.3 to +37.8 |
| APPNP | 30 | 7 | 1 | +1.9 | −0.6 to +5.5 |
| GCN | 30 | 4 | 2 | +3.3 | −13.6 to +10.2 |
| GCNII | 24 | 8 | 4 | +1.0 | −6.2 to +4.7 |

The largest gain is +37.8 points (SGC, depth: 32 layers), the largest loss −13.6 (GCN, short texts: 10 words).

### Q4. Does the design beat the best baseline?

Against the best of all models without the n-HDP gate, the cosine-gated ones included, picked by validation accuracy at every level:

|  | better | no clear difference | worse | mean difference, points | range |
|---|---|---|---|---|---|
| best model with the gate | 33 | 3 | 2 | +1.0 | −4.5 to +4.9 |
| n-HDP-GNN, tuned | 0 | 0 | 36 | −7.6 | −26.3 to −1.0 |
| n-HDP-GNN as published | 0 | 0 | 37 | −9.0 | −38.0 to −1.8 |

The best model with the gate is worse at: noisy edges, 60% (−1.1); short texts, 10 words (−4.5).

### Q5. Is the Bayesian gate better than a simpler one?

Without a network, the n-HDP gate against each other gate over the kinds of graph ([probe](../artifacts/tag/probe/README.md); better / no clear difference / worse, and the mean difference in points):

| other gate | best number of steps | points | 64 steps | points |
|---|---|---|---|---|
| two-level HDP | 0 / 19 / 6 | −0.6 | 5 / 10 / 10 | −1.8 |
| cosine gate | 12 / 10 / 3 | +0.8 | 24 / 0 / 1 | +12.1 |
| hard Louvain gate | 23 / 1 / 1 | +6.7 | 24 / 1 / 0 | +38.8 |
| random gate | 23 / 2 / 0 | +5.0 | 22 / 2 / 1 | +17.6 |

In the tuned networks, against the cosine gate, it is better in 119 of 144 comparisons, worse in 8; on average SGC +2.5, APPNP +1.1, GCN +1.4, GCNII +1.0 points.

Inside the published network ([design](../artifacts/tag/design/README.md)) a hard Louvain gate changes the accuracy by **−3.4 ± 0.9** points on the reference graph and **−7.7 ± 2.1** with 40% random edges, a random gate by **−27.5 ± 1.3** and **−18.6 ± 1.6**, and leaving out the super-communities by **−2.5 ± 1.0** and +1.3 ± 1.1.

### Q6. Which part of the published network should change?

Better than the published design on both graphs ([design](../artifacts/tag/design/README.md); points on the reference graph and with 40% random edges): leaky gate (strength 0.9) (+3.8 and +2.9) and 8 layers (+2.5 and +2.5). Worse on both: hard Louvain gate (−3.4 and −7.7), random gate (control) (−27.5 and −18.6) and gated GCN instead of attention (−12.1 and −16.3).

### Q7. What does it cost to split the graph over machines?

[machines](../artifacts/tag/machines/README.md):

- **The split decides.** On 14 machines the community-aware split cuts 10% of the edges, a random split 93%.
- **Dropping the cut edges** on 14 machines (community-aware split) changes the accuracy, against the same code on one machine, by +0.4 points in n-HDP-GNN, as published, −0.6 points in APPNP + n-HDP gate, +0.3 points in GCNII + n-HDP gate, −0.1 points in GCN + n-HDP gate, 0.0 points in APPNP, 0.0 points in GCNII and +0.2 points in GCN. None of these differences is clear.
- **Traffic.** GCNII that exchanges the cut edges sends 3,337 KiB per machine and step on 14 machines; GCNII with the gate, which drops them, sends 713 KiB (5 times less).
- **Gate and no exchange against exchange and no gate** on 14 machines: GCN +2.9 points and GCNII +1.4 points (no clear difference).

### Q8. Does it scale?

From 20,000 to 500,000 nodes (25 times as many) the preparation of the gate, which runs once, takes 20 times as long (23 s to 446 s on one core), a training epoch of APPNP with the gate 31 times (0.31 s to 9.7 s), and the memory grows from 0.8 to 5.6 GB. The published n-HDP-GNN in one piece needs 10.2 GB at 200,000 nodes and more than the 13 GB that a run may use at 500,000; in 8 parts it needs 8.8 GB there. An epoch takes 55 s there, 5 times as long as on 200,000 nodes, because the network also scores every node against every community of the graph; without this [auxiliary task](../artifacts/tag/auxiliary/README.md) it takes 10 s.

At 500,000 nodes the gate changes the accuracy of SGC by +4.5 ± 2.3 and APPNP by **+1.4 ± 0.3** points ([scale](../artifacts/tag/scale/README.md)).

### Real graphs

The same gate, not tuned, on Cora, CiteSeer, PubMed and Photo ([real](../artifacts/tag/real/README.md)):

- **The gate hardly separates these classes.** The chance that an edge inside a class has a larger gate than an edge between two classes is 0.54 to 0.66, where 0.5 is guessing ([synthetic reference graph](../artifacts/tag/reference/README.md): 0.85). These graphs are also clean: 81% of the edges of Cora, 74% of the edges of CiteSeer, 80% of the edges of PubMed and 83% of the edges of Photo stay inside a class.
- **So the gate alone changes little** at its best strength and depth: −0.5 points on Cora, +0.1 points on CiteSeer, +0.2 points on PubMed and +0.2 points on Photo. After 64 steps at full strength: −5.1 on Cora, −1.0 on CiteSeer, −3.3 on PubMed and +21.5 on Photo.
- **In trained networks, strength 0.9,** the gate is better than no gate in 1 of 48 comparisons, worse in 8, not clearly different in 39. Mean difference in points: −2.8 at 2 layers, −0.3 at 10 layers and +2.1 at 30 layers.
- **In trained networks, strength 1 (as published),** the gate is better than no gate in 0 of 48 comparisons, worse in 18, not clearly different in 30. Mean difference in points: −7.5 at 2 layers, −8.5 at 10 layers and −4.6 at 30 layers.
- **Real documents, noisy edges.** When random edges are added, the gate (strength 0.8, not tuned) is better than no gate in 0 of 48 comparisons and worse in 0. Mean difference in points: +0.8 at 20%, +2.5 at 40% and +3.1 at 60% random edges. Against the cosine gate it is better in 0 and worse in 2 of 48.
<!-- end of these results -->
