# n-HDP-GNN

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

**Contents:** [Pipeline](#pipeline) · [The 14-node testbed](#the-14-node-testbed) · [Install](#install) ·
[Quick start](#quick-start) · [Smoke check and demo](#smoke-check-and-demo) · [Reproducing the article](#reproducing-the-article) ·
[Results and artifacts](#results-and-artifacts) · [Tests](#tests) · [Citation](#citation)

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

## The 14-node testbed

The distributed experiments of the article (Tables 9-12) ran on the small CPU cluster in the photo at the top of
this page. This section explains what the photo shows, how the machines are wired, what a training run sends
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
its own, so the scaling study is five runs, one after another. An example addressing plan for a cluster of this
shape (example values, not the original addresses), the node preparation and the checks to run before the long
runs are in [docs/CLUSTER.md](docs/CLUSTER.md#5-a-reference-addressing-plan-example-values).

### What a run sends through the switch

The design keeps the graph off the network. Every host reads the dataset from its own disk (the article replicates
the datasets on every node, to avoid contention on shared storage), so the only message whose size grows with the
graph is stage A's partition: rank 0 computes the p-way edge cut and broadcasts one part number, 8 bytes, per node.
After that the ranks exchange statistics and gradients, never node features or edges:

![What the p ranks send each other through the switch, and how often](docs/diagrams/traffic.svg)

- **Stage B**, the nested-HDP inference, runs on every rank over its own nodes. Once per iteration the ranks
  all-reduce the global sufficient statistics, the stick counts and the Normal-Gamma moments of the atoms: a few
  kilobytes, whatever the number of nodes. Every rank therefore sees the same global atoms while it updates the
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

# or the whole campaign in one resumable file: inventory, cluster check, every scaling run, two zip files
HOSTFILE=hosts.txt scripts/cluster_campaign.sh    # follow it with: tail -f logs/campaign.out
python scripts/campaign_outputs.py ingest outputs/minimal.zip   # tables in results/cluster_campaign/
```

[docs/CLUSTER.md](docs/CLUSTER.md) gives everything the article states about the platform and what it leaves out,
the example addressing plan, the preparation of the nodes, the checks to run before the long runs and the commands
for Tables 9-12. `scripts/make_testbed_figures.py` draws the two figures of this section from the photo and from
the measured partition study.

## Install

Python ≥ 3.11.

```bash
pip install -e ".[test,figures]"   # stages A and B, artifacts, CPU-only tests: numpy, scipy, scikit-learn, networkx
pip install torch --index-url https://download.pytorch.org/whl/cpu   # training: PyTorch (or a CUDA build)
pip install torch_geometric
pip install ogb pymetis igraph     # optional: OGB datasets, METIS partitions, fast Louvain
```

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

## Reproducing the article

`configs/` holds one sweep per table and figure, and [docs/REPRODUCING.md](docs/REPRODUCING.md) gives the commands:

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
| Trained models: Tables 1-8 and Fig. 11 (Cora, CiteSeer, PubMed, Photo; ogbn-arxiv in Table 5 and Fig. 11) | [`results/`](results/README.md) | Table 1 (400 runs), Table 2 (2248 of 2400 runs completed, 152 failed), Table 3 (2241 of 2400, 159 failed), Table 4 (2248 of 2400, 152 failed), Table 5 (190 of 200, 10 out of memory) and Fig. 11 (210 of 250, 40 out of memory or time) complete |
| Multi-node scaling (Tables 9-12) and OGB-scale depth runs | `results/` | need a CPU cluster (`scripts/launch_cluster.sh`); not included yet |
| Tuned comparison: every model with the same search budget (not in the article) | [docs/REPRODUCING.md](docs/REPRODUCING.md#the-tuned-comparison) | the trial sweep is running on GitHub's runners; no results yet |
| Accuracy, bytes and memory with the cut edges dropped or exchanged as a halo (not in the article) | [docs/REPRODUCING.md](docs/REPRODUCING.md#accuracy-against-communication-dropping-the-cut-edges-or-exchanging-the-halo) | a pilot is running on GitHub's runners; no results yet |

[results/README.md](results/README.md) opens with a summary of what the trained runs show,
including where n-HDP-GNN is below the baselines under the shared hyper-parameters.

Every number under `artifacts/` was produced by the command recorded in
`artifacts/manifest.json`, at the code commit recorded there.

## Tests

```bash
pytest -q
```

GitHub Actions runs the full suite, with PyTorch, on pull requests and on every push except to `reproduce/**` and
`results/**`, and the smoke check on pushes to `main`, on pull requests and on branches named `smoke/**`.

- Without PyTorch, the inference, gating, partitioning, metric, split, sweep and report tests still run; the model, trainer and DDP tests are skipped, and a skipped test is reported as skipped, not as passed.
- The n-HDP tests check that the ELBO is monotone, that planted clusters are recovered, and that sharded and multi-rank inference reproduce the single-process result.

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
