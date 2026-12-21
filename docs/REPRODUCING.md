# Reproducing the article's tables and figures

Every experiment is one `RunConfig` (see `nhdp_gnn/config.py`). A sweep file
expands into many runs. Each run writes `runs/<sweep>/<key>.json`, and runs whose
JSON exists are skipped, so sweeps can be resumed and split across jobs.

The configs ship generic hyper-parameters. Set the `[base]` tables to the values
used for the article before regenerating its numbers.

## Commands

| Article | Sweep | Aggregate |
|---|---|---|
| Table 1 (ablation) | `python -m nhdp_gnn.sweep configs/table1_ablation.toml` | `python -m nhdp_gnn.report runs/table1_ablation --rows tag --cols dataset --by "" --value test` |
| Table 2 (fully supervised, depth) | `python -m nhdp_gnn.sweep configs/table2_full.toml` | `python -m nhdp_gnn.report runs/table2_full --reference nhdp` |
| Table 3 (semi-supervised) | `... configs/table3_semi.toml` | `... runs/table3_semi --reference nhdp` |
| Table 4 (label-scarce) | `... configs/table4_scarce.toml` | `... runs/table4_scarce --reference nhdp` |
| Table 5 (clustering) | `... configs/table5_clustering.toml` | `--value embedding.nmi` and `--value embedding.ari` with `--cols dataset --by ""` |
| Tables 6-8 (MADGap vs depth) | the runs of Tables 2-4 plus `configs/ogb_depth.toml` | `--value embedding.centroid_gap` (Eq. 28) and `--value embedding.madgap` (Chen et al.) with `--scale 1` |
| Tables 9-12 (scaling, communication) | `HOSTFILE=hosts.txt scripts/launch_cluster.sh configs/hpc_products.toml` (and `hpc_proteins.toml`, depth 10 and 30, each competitor) | `python -m nhdp_gnn.report runs/hpc --scaling` |
| Fig. 11 (heads) | `... configs/fig11_heads.toml` | `--rows tag --cols dataset --by ""` |
| Figs. 13-15, released embeddings | any sweep with `--set save_embeddings=true` | per-layer `.npy` files next to each run's JSON |
| Tuned comparison (not in the article) | `python scripts/tune.py plan configs/tuned.toml`, the trial sweep, then `scripts/tune.py select` and the final sweep | `scripts/make_tables.py configs/tuned_final.toml` (see [The tuned comparison](#the-tuned-comparison)) |
| Memory of one rank before the cluster runs (not in the article) | `python -m nhdp_gnn.sweep configs/part_memory.toml --workers 1` | `scripts/make_tables.py configs/part_memory.toml` (see [CLUSTER.md](CLUSTER.md#9-reproducing-tables-9-12)) |
| Accuracy against communication (not in the article) | `python -m nhdp_gnn.sweep configs/comm_study.toml --workers 1` and `configs/comm_reference.toml` | `scripts/make_tables.py configs/comm_study.toml` (see [below](#accuracy-against-communication-dropping-the-cut-edges-or-exchanging-the-halo)) |

Useful options:

* `--dry-run` lists what would run; `--count` prints the size of the selection.
* `--only model=nhdp,dataset=cora` filters the grid.
* `--set key=value` overrides a field for every run.
* `--shard i/n` runs every n-th configuration. For example, as a SLURM array:

  ```bash
  #SBATCH --array=0-63
  python -m nhdp_gnn.sweep configs/table2_full.toml --shard ${SLURM_ARRAY_TASK_ID}/64
  ```

* `--workers N --memory-gb G` runs every configuration in a process of its own, N at a
  time, and keeps their total memory under G GB (Linux). When the budget is exceeded, the
  largest run is stopped and repeated later on its own, with the whole budget.
* `--run-minutes M` stops training as soon as it provably cannot finish within M minutes
  (early stopping cannot end it before epoch best + patience, and no later epoch is assumed
  faster than the fastest so far). With `--workers`, a run is also stopped after
  `--kill-minutes` in total (default 1.5 M + 30).
* `--deadline-minutes D` stops the whole invocation after D minutes; runs in progress are
  then not recorded and remain to be run.

A run that fails leaves `runs/<sweep>/<key>.failed.json` with the configuration, the
reason and the measurements behind it:

| Reason | Meaning |
|---|---|
| `memory` | the run needed more than the budget while running alone (or the kernel's out-of-memory killer stopped it while it ran alone) |
| `time` | training provably needed more than `--run-minutes` (the record gives the epochs run, the fastest epoch and the minimum number of remaining epochs), or the run exceeded `--kill-minutes` |
| `diverged` | the selected model gives non-finite outputs (NaN or infinity), so the run has no valid metrics |
| `error` | the run raised an exception (the record holds the traceback) |

Later invocations skip runs that failed for memory, time or divergence (`--retry-failed`
repeats them, e.g. on a machine with more memory) and repeat runs that failed with an error. Results of
runs that had their own process include `peak_rss_mb`, the peak resident memory of that
process.

`scripts/make_tables.py CONFIG --out results/<name>` writes a sweep's tables in the
article's layout (`README.md`), one CSV per reported value, all run results
(`runs.jsonl.gz`), all failure records (`failures.jsonl.gz`) and the number of expected,
completed, failed and missing runs. Cells are computed from completed runs only; failed runs
are counted per cell by reason, and failed and missing runs are listed, never imputed.
`scripts/unpack_results.py results/<name> DIR` turns such a directory back into per-run
records, which `nhdp_gnn.sweep --previous DIR` and `make_tables.py --runs DIR` read.

## Running sweeps on GitHub Actions

`.github/workflows/reproduce.yml` runs one sweep on GitHub-hosted CPU runners (4 vCPUs
and 16 GB of memory each). Every job runs its share of the sweep with
`nhdp_gnn.sweep --workers 4 --memory-gb 13 --run-minutes 150 --deadline-minutes 330`
(one thread per run, swap off). Start it from the Actions tab ("Run workflow"), or:

```bash
gh workflow run reproduce.yml -f config=configs/table1_ablation.toml
gh workflow run reproduce.yml -f config=configs/table2_full.toml -f jobs=64 -f only="seed=0|1|2"
git push origin HEAD:reproduce/table2_full      # a push to reproduce/<sweep> runs configs/<sweep>.toml
```

An optional `[actions]` table in the sweep file sets the selection and the resources:

```toml
[actions]
only = "dataset=cora|citeseer|pubmed|photo|ogbn-arxiv"   # default: the whole grid
runs_per_job = 16                                       # default 16 (at most 256 jobs)
workers = 4                                             # default 4; 1 for sweeps of distributed runs
pip = "igraph"                                          # extra packages for this sweep alone (default: none)
max_parallel = 16                                       # jobs at once (default 16, leaving room for tests)
memory_gb = 13                                          # default 13
run_minutes = 150                                       # default 150
note = "why the selection leaves runs out (printed in the results README)"
```

With `publish` (default), every job merges its records into the branch `results/<name>`
when it finishes (`scripts/publish_results.py` fetches the branch, adds the job's records,
rebuilds the tables with `scripts/make_tables.py` and pushes a new commit, starting over
if another job pushed first), so the branch shows the tables of all finished jobs while
the sweep runs. The aggregate job repeats the merge with every artifact at the end, shows
the tables in the run summary and uploads them as an artifact. Running the workflow again
for the same sweep continues it: runs recorded on `results/<name>` (completed, or failed
for memory, time or divergence) are not repeated. A run started with a narrower `only` (for
example to repeat a few runs) still publishes the tables of the whole sweep. Start it with `fresh` (or delete the branch) to
repeat everything, e.g. after a change to the code. Runs that a job's deadline stopped
are listed as missing and are run by the next invocation. OGB-scale and multi-node runs
need a cluster.

The aggregate job also writes the artifact `outputs-<name>`: `minimal.zip` (the records and the tables) and, when the
runs saved predictions or weights, `full.zip` (those files too), each with a manifest of SHA-256 hashes, checked with
`python -m nhdp_gnn.verify` before the upload (see [Saved predictions and weights](#saved-predictions-and-weights-and-their-verification)).

## Checking that a run repeats

`python scripts/check_reproducibility.py --dataset cora --seeds 0 1 --repeats 2` trains one
configuration repeatedly, each time in a process of its own with a cache directory of its own,
with the default kernel selection and with the instruction set pinned
(`ATEN_CPU_CAPABILITY=avx2`, `MKL_CBWR=AVX2`, `OPENBLAS_CORETYPE=HASWELL`,
`ONEDNN_MAX_CPU_ISA=AVX2`); `--variants` also offers each of these settings on its own, numpy's
SIMD dispatch limited to AVX2 (`numpy`) and everything together (`all`). It prints one `RESULT`
line per run (metrics, best epoch, fingerprints of the n-HDP objective trace and of the trained
model's outputs, the CPU model, the numpy SIMD targets and the OpenBLAS kernel family) and says
which repeats and which variants agree. A run that dies, for example with a segmentation fault, is
reported as crashed and the script goes on. The `determinism` workflow (Actions tab, "Run
workflow") runs it on eight GitHub runners, so that the lines of runners with different CPUs can
be compared.

What it showed on GitHub's runners (details in [results/README.md](../results/README.md)): repeats
on one CPU model are bit-identical; different CPU models give different results, and none of the
kernel selections above made the four CPU models seen (AMD EPYC 7763 and 9V45, Intel Xeon Platinum
8573C and Xeon 6975P-C) agree. `OPENBLAS_CORETYPE=HASWELL` (`openblas`, `pinned` and `all`) crashes
with a segmentation fault on AMD EPYC 9V45, and the `pinned` selection of the first execution also
on EPYC 9V74, so do not pin it on such machines. To reproduce a run bit for bit, use the same CPU
model; the `environment` of every run records it.

## Smoke runs and the demo

Before a long sweep, `python scripts/smoke.py` checks that the whole chain runs on a small planted graph
([configs/smoke.toml](../configs/smoke.toml): 270 nodes, no download). `--level numpy` (seconds, no PyTorch) covers
stages A and B, the gate, the partitioner, the training-free depth study and the `nhdp_gnn.artifacts` command.
`--level full` (a missing PyTorch fails it) adds `nhdp_gnn.train`, every model through `nhdp_gnn.sweep` (which also
exercises the worker pool, resuming and `scripts/make_tables.py`), a two-part run, two-rank DistributedDataParallel
training on one machine and the time-limit failure record; `--real` adds Cora. `--only graph,stage_b` selects checks and
`--list` names them. A check that cannot run is reported as skipped, never as passed. The report
(`runs/smoke-check/report.md` and `report.json`) holds the measured value of every check; the numeric floors are sanity
bounds well below what the graph gives, so they catch a broken pipeline and say nothing about accuracy. The `smoke`
workflow runs the full level on a GitHub runner (pushes to `main`, pull requests, branches named `smoke/**`, by hand)
and shows the report in the run summary. `make smoke` and `make smoke-full` are the same commands.

For a cluster, `configs/cluster_check.toml` is the equivalent of this check on the real machines
([CLUSTER.md](CLUSTER.md), section 7).

`examples/demo.py` is not a check but a demonstration: one planted graph, every stage against the known truth, and the
depth with and without training. See [examples/README.md](../examples/README.md); the copy in `examples/output/` comes
from the `demo` workflow. Its NumPy sections (1 to 4) came out the same on three different CPU models, its training
section did not: the two AMD EPYC runs agree in all 90 training runs and the Intel run differs from both in 27 of them,
as the runs on Cora differ between CPU models (above). `examples/cpu_comparison.json` holds the values.

## Measured artifacts without training

`python -m nhdp_gnn.artifacts` (numpy only) measures stages A and B, the partition
study and the training-free depth study on the five small graphs; `scripts/make_figures.py`
draws the figures and `artifacts/SUMMARY.md`. See [artifacts/README.md](../artifacts/README.md).

## Saved predictions and weights, and their verification

`save_predictions = true` makes a run write `pred_<key>.npz` next to its record: the predicted class of every node
(the logits, for multi-label data). `checkpoint_seeds = N` makes the runs whose seed is below N also write the
selected weights (`ckpt_<key>.pt`), the logits of every node (in the same `pred_<key>.npz`) and the stage outputs the
model was trained on (`stages_<key>.npz`; the n-HDP stage's floating-point results differ in the last bits between
CPU models, so a model is evaluated again on the inputs it saw). Neither field changes a run's key. The record lists
every file with its size and SHA-256 under `files`, and the published records keep that list, so a results branch
pins the files. Both fields are for single-process runs; a distributed run with either refuses to start. The files
are read back with `allow_pickle=False` (numpy) and `weights_only=True` (PyTorch), so reading them runs no code
from the file.

`python scripts/bundle_outputs.py CONFIG --runs DIR [--tables results/<name>] --out outputs` gathers a sweep's
records into `minimal.zip` (records, tables, README, `MANIFEST.json`, `SHA256SUMS`) and `full.zip` (also the saved
files). Entries are sorted and their time stamps fixed, so the same inputs give the same zip contents. A file that a
record lists and that cannot be found, or whose hash differs from the record, is not bundled but listed in the
manifest as missing; nothing is filled in.

`python -m nhdp_gnn.verify full.zip` (or a run directory) checks three levels:

| Level | What must hold | Needs |
|---|---|---|
| `files` | every record's configuration hashes to the record's key; every file has the size and SHA-256 that the manifest and its record give | nothing |
| `scores` | the validation and test scores computed again from the saved predictions, the dataset's labels and the run's split equal the recorded ones | the datasets |
| `model` | the saved weights, loaded into the model built from the record's configuration and evaluated on the saved stage outputs, give the saved logits to within `--rtol` (default 1e-4) of their scale | PyTorch |

`--level files,scores` leaves PyTorch out, `--only dataset=cora` and `--limit N` narrow the selection, `--report
FILE` writes every measured difference as JSON. A check that cannot run (no predictions in a minimal bundle, no
PyTorch) is reported as skipped, never as passed, and the exit status is 0 only when at least one check ran and
every check that ran passed. The tests and the `outputs` smoke check reload models on the machine that trained them
and get identical logits; on another CPU model the logits may differ in the last bits (see [Checking that a run
repeats](#checking-that-a-run-repeats)), which the tolerance allows and the report shows, with the number of
predictions that changed. The `verify` workflow runs these checks on GitHub's runners: by hand on a release tag or a
reproduce run's artifact, and on every published release.

## Settings the article does not state

The article gives the depths (2, 4, 8, 10, 20 and 30), head counts per dataset (Section 8: 4-6 for Cora and
Citeseer, 8-12 for PubMed and ogbn-arxiv, 10-16 for ogbn-products, 8-12 for ogbn-proteins) and k-means with k equal
to the number of classes (Section 8). It gives no value for the settings below; Section 10 says that the methods share
depth, hidden size, heads, dropout, optimiser and early stopping. The shared-settings sweeps (`configs/table*.toml`)
give every model the values of the middle column; the tuned comparison searches the right-hand column for every
model with the same budget.

| Setting | Shared-settings sweeps | Tuned comparison |
|---|---|---|
| optimiser | AdamW | AdamW |
| learning rate | 0.005 | log-uniform on [0.001, 0.03] |
| weight decay | 5e-4 | log-uniform on [1e-6, 0.01] |
| epochs, early-stopping patience | 500, 100 | 500, 100 |
| hidden size | 64 | 32, 64 or 128 |
| dropout | 0.5 | uniform on [0, 0.7] |
| heads (GAT, n-HDP-GNN) | 4 (Fig. 11: 1 to 18) | 1, 2, 4 or 8 |
| attention dropout (n-HDP-GNN) | 0.2 | uniform on [0, 0.5] |
| residual (n-HDP-GNN) | `res` | `res` or `initial` |
| alpha: APPNP's teleport probability, GCNII's and n-HDP-GNN's initial residual | 0.1 | uniform on [0.05, 0.5] |
| theta (GCNII) | 0.5 | uniform on [0.1, 1.5] |
| top-k of the responsibilities | 4 | 2, 4 or 8 |
| normalisation | BatchNorm (LayerNorm in the communication study) | BatchNorm |
| weight of the Louvain auxiliary loss (n-HDP-GNN) | 0.01 | 0.01 |
| Louvain resolution | 1.0 | 1.0 |
| n-HDP truncation K, T1, T2 and concentrations γ, α0, α1 | 64, 16, 8 and 1, 1, 1 | the same |
| seeds | 10 (Tables 1-4), 5 (Table 5, Fig. 11) | 1 per trial, 10 in the final runs |

## The tuned comparison

Under shared generic settings a model can come out ahead because the values suit it, not because it is better. The
tuned comparison gives every model the same search budget instead (`scripts/tune.py`; protocol in
`configs/tuned.toml`):

1. `python scripts/tune.py plan configs/tuned.toml` draws 20 settings from the search space above (seed 2026; trial k
   comes from a random stream of its own, so a larger budget adds trials and keeps the first ones) and writes
   `configs/tuned_search.toml`: the 20 trials on every cell of Table 2's ten models, its four datasets and depths 2,
   10 and 30, with seed 0 (2,400 runs). Every model gets the same 20 settings and reads only the knobs it uses.
2. `python scripts/tune.py select configs/tuned.toml --runs <trial results> --report choices.json` picks, for every
   cell, the trial with the highest validation accuracy (ties: the lower trial number) and writes
   `configs/tuned_final.toml`: the chosen setting of every cell with seeds 0 to 9. The test accuracy plays no part in
   the selection. A cell whose trials all failed gets no setting and is listed as such; nothing is imputed.
3. The final runs report the test accuracy over ten seeds. Their seed-0 run repeats the chosen trial run (the same
   key); on another CPU model it can come out differently (see [Checking that a run repeats](#checking-that-a-run-repeats)).
   The final runs save their predictions, and seed 0 of every cell its weights, logits and stage outputs.

On GitHub: `git push origin HEAD:reproduce/tuned_search`; after the selection, commit `configs/tuned_final.toml` and
push `reproduce/tuned_final`. The shared-settings tables and the tuned tables answer different questions, and both are
kept.

**Measured** (trials: run [47678570167](https://github.com/VKHS/n-HDP-GNN/actions/runs/47678570167), 2,240 of 2,400 runs; final: run [47764238097](https://github.com/VKHS/n-HDP-GNN/actions/runs/47764238097), dispatched on `main` with `config=configs/tuned_final.toml`, 1,121 of 1,130 runs, 9 failed for time). Tuning moves the models' means by these amounts, tuned minus shared settings, averaged over the twelve cells: ARMA +28.29, SGC +19.95, DropEdge +13.44, GAT +12.91, GCN +11.49, PairNorm +4.09, GCNII +3.08, APPNP +1.47, Graph U-Net -0.41 (5 cells), n-HDP-GNN -3.37. At depth 30 APPNP and GCNII are above n-HDP-GNN on all four graphs (p = 0.002 each). [results/README.md](../results/README.md#tuned-comparison-one-search-budget-for-every-model-full-supervision-depths-2-10-and-30) has the tables, the cells without a setting and the failures.

## Accuracy against communication: dropping the cut edges or exchanging the halo

n-HDP-GNN trains every part on its induced subgraph: the edges that the partition cuts are dropped, and the ranks
exchange gradients (and, in stage B, a few kilobytes of n-HDP statistics). A conventional distributed GNN keeps the
cut edges and exchanges the states of the boundary nodes at every layer. `cut_edges = "halo"` (GCN, GAT and GCNII;
`nhdp_gnn/halo.py`) adds that conventional mode, so that the two can be compared in accuracy and in bytes:

* every rank holds its own nodes and, after them, a copy of each remote neighbour (its halo), grouped by owner; the
  rows to send and to receive follow from the partition alone, so the ranks agree on them without exchanging indices;
* before every layer but the first, each rank sends the current states of its boundary rows to the ranks that need
  them and receives its halo; in the backward pass the gradients of the halo rows go back to their owners and are
  added there;
* the GCN normalisation of a halo node uses its degree in the whole graph.

`scripts/check_halo.py` compares one training step on every rank with message passing on the whole graph in one
process: the logits are equal and the gradients agree to float32 rounding (the test allows 1e-4). Every distributed
result records `systems.halo` (boundary rows, halo nodes, bytes sent per training step, exchanges per step),
`systems.bytes_per_step_sent_per_rank` (the gradient all-reduce as a ring estimate, plus the halo) and
`systems.peak_rss_mb` (the peak memory of every rank).

`configs/comm_study.toml` (1,620 runs) crosses five graphs, 2, 4, 8 and 14 parts, three partitions (random, METIS,
community) and three seeds with nine arms: GCN, GAT and GCNII with and without the halo, n-HDP-GNN, n-HDP-GNN without
the gate, and n-HDP-GNN with a hard Louvain gate in place of the n-HDP one. `configs/comm_reference.toml` (90 runs)
trains the same models in one process. Every run is a distributed run of `num_parts` processes on one machine
(`nhdp_gnn.distributed:sweep_run`), so it measures what does not depend on the network: accuracy, bytes and memory.
Its timings come from processes that share one machine's cores and are not network timings; a time on the 14-node
testbed needs the cluster ([CLUSTER.md](CLUSTER.md)).

**Measured.** [results/comm_study](../results/comm_study/README.md) holds 1,617 of the 1,620 runs (workflow run
[47685500236](https://github.com/VKHS/n-HDP-GNN/actions/runs/47685500236); the runs of seed 0 on Cora and Computers
come from the pilot, [47678017125](https://github.com/VKHS/n-HDP-GNN/actions/runs/47678017125)). The three that
failed are n-HDP-GNN with the Louvain gate on PubMed at 14 random parts, over the 13 GB memory budget.
[results/comm_reference](../results/comm_reference/README.md) holds all 90 one-process runs. Test accuracy at 14
parts minus the same model's accuracy in one process, in points, averaged over the five graphs (three seeds each),
with the lowest and highest graph in brackets:

| arm | random partition | METIS | community |
|---|---|---|---|
| GCN, cut edges dropped | -3.56 (-10.00 to -0.81) | +0.16 (-1.11 to +2.27) | -0.30 (-2.04 to +1.79) |
| GCN, halo exchanged | +0.04 (-0.30 to +0.37) | -0.18 (-0.55 to +0.15) | +0.03 (-0.15 to +0.12) |
| GAT, cut edges dropped | -4.93 (-11.42 to -0.20) | -0.48 (-1.48 to +0.68) | -0.90 (-2.41 to +0.28) |
| GAT, halo exchanged | -0.06 (-0.55 to +0.38) | +0.00 (-0.80 to +0.47) | +0.23 (-0.20 to +0.68) |
| GCNII, cut edges dropped | -5.03 (-10.25 to -1.71) | +0.20 (-0.61 to +2.08) | -0.03 (-0.86 to +1.70) |
| GCNII, halo exchanged | +0.19 (-0.20 to +0.62) | +0.33 (-0.35 to +0.99) | +0.15 (-0.35 to +1.17) |
| n-HDP-GNN (gate from the n-HDP) | -2.32 (-3.89 to -0.85) | +1.05 (+0.09 to +2.47) | +0.59 (+0.04 to +0.90) |
| n-HDP-GNN without the gate | -4.77 (-10.43 to -0.87) | -0.74 (-1.46 to +0.05) | -1.20 (-2.47 to -0.35) |
| n-HDP-GNN with a hard Louvain gate | -4.95 (-8.09 to -2.77), 4 graphs | -0.91 (-1.81 to +0.29) | -0.75 (-1.30 to -0.08) |

Exchanging the halo keeps the accuracy of one process: -0.18 to +0.33 points on average, within 1.2 points on every
graph. Dropping the cut edges costs GCN, GAT and GCNII 3.6 to 5.0 points on average under a random partition (up to
11.4 on one graph), and -0.90 to +0.20 on average under METIS and community partitions. n-HDP-GNN, which always
drops them, loses 2.32 points under a random partition and ends above its one-process accuracy under METIS (+1.05)
and community (+0.59) partitions; without the gate or with the hard Louvain gate it ends below it on average under
every partition.

Bytes each rank sends per training step at 14 parts: GCN with the cut edges dropped sends only the gradient
all-reduce, which grows with the number of input features; the halo arms of GCN, GAT and GCNII send this many times
as much:

| graph | KiB, GCN with cut edges dropped (METIS) | halo / dropped, random | halo / dropped, METIS | halo / dropped, community |
|---|---|---|---|---|
| Cora | 669 | 1.39-1.43 | 1.05-1.06 | 1.06-1.06 |
| CiteSeer | 1,723 | 1.14-1.15 | 1.01-1.01 | 1.01-1.01 |
| PubMed | 234 | 7.85-9.59 | 2.09-2.36 | 2.31-2.64 |
| Photo | 350 | 7.05-8.07 | 2.15-2.34 | 2.12-2.31 |
| Computers | 361 | 11.65-13.40 | 3.68-4.12 | 3.74-4.19 |

On Cora and CiteSeer the halo adds 1 to 43 % to the all-reduce; on PubMed, Photo and Computers it multiplies the
bytes by 2.1 to 4.2 under METIS and community partitions and by 7 to 13 under a random one.

![Test accuracy against the KiB each rank sends per training step at 14 parts, for every arm, graph and partition, with the one-process accuracy as ticks on the right edge](images/comm_tradeoff.png)

![Test accuracy against the number of parts under the METIS partition, for every arm and graph, from one process to 14 parts](images/comm_parts.png)

## Protocol

* **Regimes** (`nhdp_gnn/splits.py`):
  * *full*: stratified 60/20/20 per seed; the official split on OGB.
  * *semi*: the public Planetoid split (20 labels per class, 500 validation, 1000 test); 20 labels per class on Amazon Photo.
  * *scarce*: 5% of the nodes, stratified, drawn from the full-regime training pool.
  * Validation and test nodes are those of the full regime for the same seed, except under the public Planetoid split.
* **Model selection**: early stopping on the validation metric. The selected state is restored before the single test evaluation.
* **Statistics**: mean ± 95% t-interval over seeds. `--reference ROW` compares every row with ROW over the seeds both completed: the mean difference with its 95% t-interval, Cohen's d_z, the seeds above, equal and below, the paired t-test p-value Holm-adjusted over all comparisons of the table, and the raw two-sided Wilcoxon p-value (with n pairs its smallest possible value is 2^(1-n): 0.002 for 10 seeds, 0.0625 for 5). A seed that one of the two rows lost to a failed or missing run is left out of the pair; the table lists such comparisons with how far the paired seeds' means lie from the means over all completed seeds, since a failure that removes the hard seeds flatters a model. `scripts/make_tables.py` writes the comparisons to `paired_<value>.csv`.
* **Where the variance comes from**: the seed drives the split (full and scarce regimes), the stage-B randomness and the initialisation together. `split_seed` (default: the seed) separates the split; `configs/variance.toml` crosses five split seeds with five seeds on Cora and CiteSeer for four models at depths 2 and 10 (400 runs), and `python -m nhdp_gnn.report runs/variance --variance` (or the sweep's tables) gives the ANOVA estimates of the split part, the seed part and the residual, and the share of the residual that lines up with the CPU model of the runner. Measured ([results/variance](../results/variance/README.md), 400 runs): the split seed accounts for 84-98 % of the test-accuracy variance of APPNP and GAT, 48-97 % of GCN's and 11-70 % of n-HDP-GNN's, whose residual is 27-89 %; the CPU model lines up with no share of the residual at p < 0.05.
* **Repeated runs**: two executions of the same configuration and seed are not always bit-identical
  (the measured cases are in [results/README.md](../results/README.md)): the floating-point results of
  the n-HDP stage differ in the last bits between some executions, and the trained models differ with
  them. On one CPU model repeats are identical; across CPU models they are not (up to 2.96 points of
  test accuracy for one seed of n-HDP-GNN on Cora in the `determinism` runs), and the kernel
  selections tried did not remove the difference. Each run records its `environment` (CPU model and
  instruction sets, library versions, thread and BLAS variables) so that such differences can be
  traced; compare means over seeds, not single runs. The sweeps of Tables 1-5 and Fig. 11 recorded no
  `environment`.
* **Same partition for every method** in multi-part and distributed runs: the partition depends only on the data, the method and the seed.
* **Depth** is the number of propagation steps; each JSON records it as `propagation_depth`. Graph U-Net maps depth L to max(1, ⌊L/2⌋) pooling levels, i.e. 2·levels + 1 GCN layers, so every depth row is a different network.
* **Embedding diagnostics** (Tables 5-8: centroid gap, MADGap, k-means NMI/ARI) are computed on the logits, the one representation every model has. `embedding.centroid_gap_per_layer` profiles the hidden layers of the models that have a layer-wise hidden stack (n-HDP-GNN, GCN, GAT, ARMA, GCNII, PairNorm, DropEdge).
* **BatchNorm with several parts**: every part is normalised with its own statistics, in training and in evaluation (running averages would mix the parts). In DDP each rank keeps its own buffers.
* **Baseline settings**: `alpha` is APPNP's teleport probability and GCNII's initial-residual weight; `theta` is GCNII's identity-mapping strength. ARMA uses one ARMA₁ filter per layer with the activation between layers only.

## Baselines

Included (PyTorch Geometric implementations, arbitrary depth): GCN, GAT, SGC,
APPNP, ARMA, GCNII, PairNorm-GCN, DropEdge-GCN, Graph U-Net.

Not included: EM-GCN, MVPool, H-GCN and GRAND. To report them under this
protocol, run their authors' code with the same splits and seeds; the split masks
come from `nhdp_gnn.splits.regime_split`.

## Environment

`requirements/lock-cpu.txt` pins every package of the environment in which this repository's GitHub Actions runs
train and test (Python 3.12, the CPU build of PyTorch). The `environment` workflow installs what the reproduce workflow
installs, writes `pip freeze` (artifact `environment-lock`; the committed file is a copy of one, and the run summary
says whether it is still current), builds `Dockerfile.cpu` and `apptainer.def` with it, and runs the full smoke check
inside each image. Every run records its own environment in its result (CPU model, instruction sets, library
versions), so a result made elsewhere can still be traced. The article's environment is not recorded beyond Python
3.12 and the CPU build of PyTorch, so there is no lock for it. In an image, which has no `.git`, the code commit of a
run comes from `NHDP_CODE_COMMIT` (a build argument of both images).

## Releases

`python scripts/prepare_release.py set 2.2.0` writes the version into `pyproject.toml` and `CITATION.cff` and names
the changelog's "Unreleased" section; commit it, then push an annotated tag (`git tag -a v2.2.0 -m 2.2.0 && git push
origin main v2.2.0`). The `release` workflow then checks that the tag, the two files and the changelog agree, builds the
wheel and the sdist and runs the smoke check with the installed wheel, zips `results/` as it is at the tag, attaches the
newest `minimal.zip` and `full.zip` of the sweeps it lists (`RELEASE_SWEEPS`) that the reproduce workflow still holds
(artifacts are kept 90 days; a bundle it cannot find is named in the notes), writes `SHA256SUMS` and notes made from
the changelog section, publishes the release, and starts the `verify` workflow on its bundles. `.zenodo.json` holds
the metadata for archiving releases on Zenodo (the software's one author, the article as the publication it
supplements); archiving starts once the repository is switched on in the Zenodo account of its owner, before the tag
is pushed.

## Hardware notes

* The platform of Tables 9-12 (14 worker nodes, a master host, a 1 GbE switch), the addressing plan and the tool
  that records the inventory of the machines are in [CLUSTER.md](CLUSTER.md); the network study in
  [NETWORK.md](NETWORK.md).
* `pip install pymetis` enables METIS partitions (otherwise BFS chunks are used).
* `pip install igraph` makes Louvain fast enough for ogbn-products.
* `ogb_depth.toml` trains ogbn-products in 16 parts on one node. The distributed
  configs use one part per worker.
* Datasets are downloaded to `data/` on first use. Stage A/B outputs are cached in
  `cache/` and shared across depths and models; cache files are written
  atomically, so sweep shards can share the directory.
* OGB: `ogb` 1.3.6 (the latest release) loads its processed files with `torch.load`
  defaults that fail on torch ≥ 2.6; `load_dataset` works around this. ogbn-products
  is a 1.4 GB download: without a terminal (batch or torchrun jobs) it proceeds
  without OGB's confirmation prompt. Downloading once before a sweep avoids
  repeating it per job:

  ```bash
  python -c "from nhdp_gnn.data import load_dataset; load_dataset('ogbn-products')"
  ```

  In distributed runs rank 0 loads the dataset first and the other ranks wait.
* Requirements: torch ≥ 2.3 and torch_geometric ≥ 2.6 (older combinations fail to
  load the processed datasets under current torch).
