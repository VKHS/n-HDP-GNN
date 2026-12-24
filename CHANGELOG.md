# Changelog

## Unreleased

- Large synthetic text-attributed graphs ([docs/TAG.md](docs/TAG.md)): `nhdp_gnn/tag.py` draws graphs of 20,000 to
  500,000 synthetic documents from the tree the nested HDP assumes, with one knob per scenario (`tag+noise=0.4`); every
  run on them records the graph's SHA-256, the macro-F1 and what the gate does against the planted truth. The protocol
  of a study on them (`configs/tag_study.toml`, `scripts/tag_study.py`): the same hyper-parameter search for every
  model, twelve scenarios, and the questions and tests fixed before the final runs. The results: `artifacts/tag/`, one
  folder per scenario with every run, its tables, the comparisons, a figure and a stored graph, built from the records
  by `scripts/tag_artifacts.py`; the README and docs/TAG.md quote them, losses included.
- What the network's auxiliary task, the prediction of every node's community, costs and is worth
  ([artifacts/tag/auxiliary](artifacts/tag/auxiliary/README.md)): its cost grows with the square of the graph's size, and
  `aux_weight = 0` leaves it out. The study of several machines has a baseline of its own on one machine, with the same
  code and settings.
- The article's operator P_ij = A_ij <pi_i, pi_j> inside GCN, PairNorm-GCN, SGC, APPNP, ARMA and GCNII
  (`edge_gate = true`); a leaky gate (`gate_strength`, 1 as published); stage B started from a DP fit
  (`nhdp_init = "dp"`); a perceptron on the features alone (`mlp`); the gate without a trained network
  (`nhdp_gnn/tagprobe.py`). All are off by default, and the keys of all earlier runs are unchanged.
- The gate as a plug-in for any graph neural network (`nhdp_gnn/plugin.py`): `NHDPGate` is a transform for PyTorch
  Geometric that adds `edge_weight` without looking at a label, `edge_weights` does the same for numpy arrays and torch
  tensors, and `NHDPGate.separation` tells from the edges with two labelled ends, with a 95% interval, whether the gate
  suits a graph.
  `NHDPGate(kind="cosine")` is the simplest gate to compare with: the similarity of the features without clusters.
- A control for it: `assign = "cosine"` weights the edges by the cosine similarity of the features that stage B clusters.
  Real graphs with planted noise: `cora+noise=0.4` is Cora with random edges added until they make up 40% of all edges.
- Reproducibility, from the outside ([docs/REPRODUCING.md](docs/REPRODUCING.md)): `scripts/reproduce.py tables` builds every
  published table and quoted number again from the run records and compares the files; `runs` (`nhdp_gnn/repeat.py`) trains
  a random sample of published runs again and puts the scores next to their records, and with `--against` it compares a sweep
  that has run already; `studies` measures again what needs no
  training and compares value by value, `figures` draws every chart again. The `reproducibility` workflow repeats another sample every Monday. The sweeps
  install the pinned environment, the raw dataset files are checked against their SHA-256, and earlier locks are kept with
  the results they belong to. A repeated run must be identical in every digit on the same CPU with the same instruction
  sets; the model name alone is not enough, because a cloud may hide some of them (AVX-512 on an AMD EPYC 9V74).
- The implementation of Louvain no longer depends on what is installed when a published run is repeated: networkx and igraph
  find different communities, and `louvain_backend = "auto"` took igraph whenever it was there. The published runs with
  `"auto"` used networkx; their sweep files say so (`env`), `$NHDP_LOUVAIN` decides elsewhere, and every run records its choice.
  `nhdp_gnn.artifacts` uses networkx by default, as its committed files did.
- First steps for visitors: a new first screen of the README, `examples/quickstart.ipynb` (the gate in five minutes, on a
  CPU or on Colab; written and run by `scripts/make_notebook.py`), animations of 64 steps of message passing on fourteen
  graphs, three of them graphs where the gate does not help (`scripts/make_hero.py`; their numbers are in
  `docs/images/oversmoothing.json` and in the records of the study), a contributing guide and issue forms.
- Every commit on `main` keeps its own test run. Before, quick pushes cancelled each other's runs, and GitHub's badge shows a
  cancelled run as failing although no test had failed.
- SGC keeps its propagated features after the first pass instead of propagating them again in every epoch, and propagates
  them in blocks of columns: the same digits, a much shorter epoch, and less than half the memory on large graphs (the
  times and the memory of SGC in earlier results are those of the earlier code).
- Splitting a graph into parts takes memory and time in proportion to the graph. The visiting order kept an array of full
  length for every connected component, so 200,000 nodes took 2 GB and a minute, and 500,000 nodes did not fit into 13 GB.
  The order, and with it every split, is the same.
- n-HDP-GNN releases the scores of its auxiliary task (nodes x communities) before the backward pass: the same digits
  with less memory.
- The testbed's network, studied (`docs/NETWORK.md`, a README section): the stack and the TCP connections of a run;
  what a training step sends, counted from the partitions and the models and checked against all 1,617 runs of the
  communication study (`scripts/net_traffic.py`, `results/net_traffic/`); what the wire adds to every message; what
  gloo's collectives cost and which algorithms it uses, read from the bytes on every rank's wire; the speed-up the
  network allows at 2 to 14 ranks; stage B's five all-reduces against one packed buffer; incast into one port. New:
  `nhdp_gnn.netmodel` (the wire and the latency-bandwidth costs of the collectives), `nhdp_gnn.netbench` (collectives
  from 8 B to 16 MiB with the median's confidence interval and every rank's interface counters),
  `nhdp_gnn.netreplay` (the network traffic of every arm of the study without its computation),
  `nhdp_gnn.netcounters`, `scripts/net_matrix.py` (ping, every link, all links at once, incast; concurrent flows start
  at one moment and every receiver counts them over one window), `scripts/emulate_star.py` (the 14-node star in
  network namespaces with the plan's addresses, 1 Gbit/s shapers with Ethernet's framing overhead),
  `scripts/emulated_campaign.sh` (every emulated measurement in one file, two zip files; `results/net_emulated/`),
  `scripts/make_net_figures.py` (seven figures), `scripts/net_numbers.py` (every quoted number from the records;
  `tests/test_network_results.py` checks the documents against it) and three diagrams. The cluster campaign gains
  steps 02-05 (the matrix, the collectives and the replay on the testbed, and a slowed link with `netem`), and every
  distributed run records what each rank's interface and TCP stack counted during training (`systems.wire`).
- A network smoke test (`./scripts/net_smoke.sh`, `scripts/net_smoke_check.py`, the `net-smoke` workflow,
  `results/net_smoke/`): every networking part end to end on the emulated star, from the shapers to distributed
  training with a halo and with n-HDP-GNN, a slow link, a killed rank and a pulled cable (`scripts/net_fault.py`), and
  four networks broken on purpose that its checks must catch. It starts as an ordinary user and asks for sudo, finds the
  Python in which the repository is installed, which sudo hides, says what is missing before it builds anything, needs
  no dataset, and gives every file back to the user. `scripts/emulated_campaign.sh` starts the same way
  (`scripts/net_common.sh`). 886 of 886 checks passed in 16 runs on three machines.
- Every byte of a distributed run accounted for, without a tolerance: `nhdp_gnn.netcounters.own_tcp` reads from the
  kernel what a process wrote into its own TCP connections, `nhdp_gnn.netmodel.WireLedger` works out what gloo's
  algorithms make of its calls, and the two are equal in every window of `nhdp_gnn.netbench`, `nhdp_gnn.netreplay` and
  `nhdp_gnn.distributed` (`systems.wire.per_rank[].window`; `tests/test_wire_ledger.py`). It includes two broadcasts that
  DistributedDataParallel makes by itself before its second step. A distributed run also records a hash of the trained
  parameters and whether it is the same on every rank (`parameters`).
- A rank of `nhdp_gnn.distributed`, `nhdp_gnn.netbench` or `nhdp_gnn.netreplay` that fails, for example because another
  rank has died, prints its traceback and ends with status 1 (`utils.run_program`). Before, one in twenty aborted
  instead (SIGABRT), because gloo threw once more while the interpreter shut down: 6 of 123 ranks before, none of 180
  after.
- `nhdp_gnn.distributed --net_timeout_min` sets the time limit of both process groups of a run; the default is
  PyTorch's 30 minutes, as before. Measured with it: after a cable is pulled, ranks with data under way stop when TCP
  gives up, after about 15 minutes, and a rank that only waits stops after 30.
- `scripts/emulate_star.py`: the switch has a network namespace of its own, so that a firewall of the machine, such as
  Docker's, no longer drops the star's frames; IPv6 is off in it; `--congestion` works for an algorithm that the machine
  does not allow as a default; `link` slows one node's link or pulls its cable; `run --user` runs the ranks as a user and
  `run --timeout` limits the whole run; a second star can stand beside the first (`NHDP_STAR`).
- `tests/conftest.py` names the installed versions in the test report and stops the session with the reason when the
  installed PyTorch cannot import PyTorch Geometric.
- PyTorch below 2.16 in every workflow, the install instructions and the `gnn` extra: PyTorch 2.16 removed
  `torch.jit.script`, which PyTorch Geometric 2.8.1 calls when it is imported, so every workflow that installed the
  newest PyTorch failed at its first import of PyTorch Geometric.
- The addressing plan of the testbed: the repository assigns the master and the 14 workers internal addresses,
  `192.168.100.10` and `192.168.100.11` to `.24` (`docs/CLUSTER.md`, section 5), which the emulated star uses too.

- The statistical model, studied: a README section on the DP mixture, the HDP and the three-level HDP of stage B
  (plate diagrams, the franchise of slots behind the updates, two block diagrams, the priors and what they share),
  with demonstrations where the truth is known (`examples/bnp_demo.py`, outputs and figure notes in `examples/bnp/`):
  data from each prior with each model fitted, planted graphs with small communities, coordinate ascent step by step,
  the gate of each model at depth, sensitivity to K, the concentrations and the feature signal, the five real graphs
  against the prior, and the three-level HDP at the same truncation started from k-means, from the DP fit and from
  the planted classes. `nhdp_gnn/bnp.py` draws from the three priors; `fit_nhdp` takes an iteration `callback` and
  `init_labels` to start from given clusters. `tests/test_bnp_study.py` checks the READMEs' numbers against
  `examples/bnp/results.json`.
- Saved outputs and their verification. `save_predictions = true` writes the predicted class of every node next to a
  run's record; `checkpoint_seeds = N` also writes, for the seeds below N, the selected weights, the logits and the
  stage outputs the model was trained on (`nhdp_gnn/outputs.py`). Neither changes a run's key; the record lists every
  file with its size and SHA-256. `scripts/bundle_outputs.py` gathers a sweep into `minimal.zip` and `full.zip` with a
  manifest (a file that cannot be found is listed as missing, never filled in), and `python -m nhdp_gnn.verify`
  checks a bundle at three levels: files against their hashes and records against their keys, the recorded scores
  against the saved predictions, and the saved weights against the saved logits. A check that cannot run is reported
  as skipped. The reproduce workflow bundles every sweep (artifact `outputs-<sweep>`) and checks the bundle; the new
  `verify` workflow checks a release's bundles; the smoke check gains an `outputs` check (17 checks at the full
  level). The final runs of the tuned comparison save their predictions, and seed 0 of every cell its weights.
- Memory of one rank before the cluster runs: `nhdp_gnn.distributed:part_footprint` measures, in one process, what a
  rank of a 4-, 8- or 14-rank run holds (the whole dataset, the largest part's stage outputs and batch, with the halo
  where the cut edges are kept, the model, three training steps), and `configs/part_memory.toml` runs it for
  ogbn-products and ogbn-proteins on GitHub's runners. The configurations for Tables 9-12 now name METIS explicitly
  (`partition = "metis"`), so a node without `pymetis` fails instead of falling back to the breadth-first split. A
  sweep's `[actions] pip` installs extra packages for that sweep alone.
- Releases: `scripts/prepare_release.py` sets one version in `pyproject.toml`, `CITATION.cff` and the changelog. The author
  publishes the release, so it carries the author's name; no workflow creates one. The `release` workflow then checks that
  the versions agree, builds the wheel and the sdist, runs the smoke check with the installed wheel, and adds them,
  `results/` and the newest bundles with their SHA-256 and the notes to the release. A pushed tag alone starts nothing.
  `.zenodo.json` names the software's one author and the article as the publication it supplements.
- A pinned environment and two container images: the `environment` workflow captures `pip freeze` of the CI
  environment (artifact `environment-lock`, copied to `requirements/lock-cpu.txt`), builds `Dockerfile.cpu` and
  `apptainer.def` from it and runs the full smoke check inside both. Outside a git checkout the code commit of a run
  comes from `NHDP_CODE_COMMIT`. The `tests` workflow now cancels a superseded run on the same branch.
- The cluster campaign of Tables 9-12 in one resumable file, `scripts/cluster_campaign.sh`: the inventory of the
  machines, the cluster check at every world size, then every scaling run (ogbn-products and ogbn-proteins, depths 10
  and 30, n-HDP-GNN and GCN and GCNII with the cut edges dropped or exchanged as a halo, METIS and community
  partitions named explicitly, 1 to 14 workers, three seeds; each model's one-rank run made once), and at the end
  `outputs/minimal.zip` (records, inventory, step list, scaling table) and `outputs/full.zip` (also every log). Logs
  go to `logs/campaign.out`, `logs/campaign.err` and one `.out`/`.err` pair per step (`tail -f`); a failed step is
  recorded and retried by the next invocation; a finished step is never repeated. `scripts/campaign_outputs.py
  ingest` checks a zip against its manifest and writes the scaling tables to `results/cluster_campaign/`.
  `LAUNCHER=local` with `configs/campaign_rehearsal.toml` rehearses everything on one machine, and
  `tests/test_campaign.py` runs that rehearsal in CI. The campaign has not been run on the cluster.
- The tuned comparison (`scripts/tune.py`, `configs/tuned.toml`): every model gets the same random-search budget, 20
  trials drawn from one search space, on Table 2's ten models and four datasets at depths 2, 10 and 30; selection on
  the validation accuracy of seed 0, then ten seeds of the chosen setting. `docs/REPRODUCING.md` gives the protocol
  and a table of the settings the article does not state, with the values each kind of sweep uses. The trial sweep
  (`configs/tuned_search.toml`, 2,400 runs) is running on GitHub's runners; its results, and those of the final
  sweep, will be added when they are in.
- Distributed runs: `cut_edges = "halo"` keeps the edges the partition cuts and exchanges the boundary states at every
  layer (GCN, GAT, GCNII; `nhdp_gnn/halo.py`), the conventional design that n-HDP-GNN's dropping of cut edges is
  compared against; `scripts/check_halo.py` shows the logits equal to message passing on the whole graph and the
  gradients equal to float32 rounding. Every distributed result now records the bytes each rank sends per step and
  the peak memory of every rank, and a sweep file can run distributed runs (`runner =
  "nhdp_gnn.distributed:sweep_run"`; `[actions] workers` in the reproduce workflow). `configs/comm_study.toml` (1,620
  runs) and `configs/comm_reference.toml` (90 runs) measure accuracy, bytes and memory with and without the cut edges;
  they run on one machine per run, so they give no network timings. Results will be added when the runs are in.
- `CITATION.cff` and `pyproject.toml` list Abdolvahab Khalili Sadaghiani as the author of the software; the article
  citation keeps the article's authors.
- Statistics: tables with a reference row now give, for every row, the paired difference with its 95% t-interval,
  Cohen's d_z, the seeds above, equal and below, the paired t-test p-value Holm-adjusted over all comparisons of the
  table and the raw Wilcoxon p-value, and list the comparisons that lost seeds to failed runs with how much that
  moves each mean (`nhdp_gnn.report.paired_comparisons`, `paired_<value>.csv`). The tables of Tables 1-4 under
  `results/` were rebuilt from their published records with these comparisons (the records are unchanged); of the
  comparisons with a raw Wilcoxon p-value below 0.05, 10 of 16, 110 of 172, 142 of 177 and 111 of 177 keep a
  Holm-adjusted p-value below 0.05. `split_seed` separates the data split from the other randomness of a run
  (default: the seed, so earlier keys are unchanged), `configs/variance.toml` crosses split seeds with seeds, and
  `nhdp_gnn.report --variance` splits the variance into split, seed and residual parts, with the share of the
  residual that lines up with the CPU model.
- `score` moved to `nhdp_gnn.metrics` (torch-free; `nhdp_gnn.train.score` still works), and `nhdp_gnn.splits.split_for`
  builds a run's split for the trainer, the distributed worker and the verifier alike.
- README: a photo of the 14-node testbed at the top of the page and a section, "The 14-node testbed", that explains
  it: what the photo shows next to what the article states (no model numbers, memory sizes or addresses, since
  neither gives any), how the machines are wired, what a training run sends through the switch, why the split
  matters on 14 machines and what one worker runs. New figures: `docs/images/testbed_annotated.png` (the photo with
  its parts marked, and the same parts drawn as a network) and `docs/images/testbed_partition.svg` (the share of
  edges cut, measured in `artifacts/stage_ab/partition_study.csv`, against the number of machines and at 14),
  both drawn by `scripts/make_testbed_figures.py`; new block diagrams `docs/diagrams/traffic.svg` (what the ranks
  send each other, and how often) and `docs/diagrams/worker-node.svg` (the layers of one worker). The photo is
  published without metadata (no location or camera data). The section points out that the configurations for
  Tables 9-12 use `partition = "auto"`, which falls back to the breadth-first split when `pymetis` is missing, and
  that this split cuts 55% to 82% of the edges of the five measured graphs at 14 parts, against 6% to 36% for the
  community-aware split. `tests/test_testbed_figures.py` checks the figures, the photo's metadata and the numbers
  the README quotes.
- Smoke check: `scripts/smoke.py` and `configs/smoke.toml` run the whole pipeline on a 270-node planted hierarchical
  graph and report the measured value of every check. `--level numpy` (7 checks, no PyTorch, seconds) and `--level
  full` (16 checks at the time: trainer, every model through the sweep runner, worker pool, resuming, tables, two
  parts, two-rank DDP, time limit); `--real` adds Cora. A check that cannot run is reported as skipped, and a missing PyTorch fails
  the full level. The `smoke` workflow runs the full level on GitHub's runners.
- Demo: `examples/demo.py` runs the stages on one planted graph against its known truth (stage A, stage B and the
  gate, the training-free depth study with a linear probe and the centroid gap, six models trained at several depths)
  and writes a report, figures and JSON. The `demo` workflow runs it with training on a runner and publishes the output
  to the branch `results/demo`. `make smoke`, `make smoke-full`, `make demo`, `make demo-quick`, `make diagrams`.
- Block diagrams in `docs/diagrams/` (Mermaid sources and SVGs rendered by `scripts/make_diagrams.py`) shown in
  `docs/ARCHITECTURE.md`: the pipeline, one layer, the modules and their layers (checked against the imports by a
  test), the experiments, the cluster, a distributed run and the checks.
- `docs/CLUSTER.md`: what the article states about the 14-node platform and what it leaves out, an example addressing
  plan (marked as an example), the preparation and checks of a new cluster, and `scripts/cluster_inventory.py`, which
  records the inventory the machines report about themselves. `configs/cluster_check.toml` and `configs/hosts.example.txt`.
- `scripts/launch_cluster.sh` ignores comments and blank lines in the host file, tolerates CRLF line ends, can pin
  gloo's network interface (`GLOO_SOCKET_IFNAME`), fails when nothing ran, and is tested with a stand-in `ssh`.
- The `tests` workflow installs the `figures` extra, so the tests of the demo's figures run on CI.
- `nhdp_gnn.distributed`: a run in which every process succeeded could still end with one of them killed by SIGABRT
  ("terminate called without an active exception") while the interpreter shut down, after the result file was written;
  it showed up as a failed four-rank test of the `tests` workflow. Core files of such processes give the cause: the
  worker threads of the gloo process group are still alive after `destroy_process_group()` (a probe counted 1 thread
  before `init_process_group` and 4 after `destroy_process_group`), and the one that has just finished a collective
  drops the tensors of that work, which needs the GIL. The main thread is by then shutting the interpreter down, so
  Python ends the worker thread inside a destructor that must not throw, and the process aborts. Now every rank waits
  at a barrier before it leaves the process group (`run_and_leave`) and then ends its process with `os._exit` after
  flushing the standard streams (`leave_process`, used by `spawn_local` and by `python -m nhdp_gnn.distributed`). The
  package registers no `atexit` handler and the result is written before the barrier, so nothing is lost.
  Measured on GitHub runners (torch 2.15.0, Python 3.12.16; throwaway workflow runs
  [44330801025](https://github.com/VKHS/n-HDP-GNN/actions/runs/44330801025),
  [44332940231](https://github.com/VKHS/n-HDP-GNN/actions/runs/44332940231),
  [44335278607](https://github.com/VKHS/n-HDP-GNN/actions/runs/44335278607) and
  [44339044832](https://github.com/VKHS/n-HDP-GNN/actions/runs/44339044832)): with four processes on one machine
  (`spawn_local`), the previous exit aborted in 32 of 800 runs (4.0%), the barrier alone in 9 of 800 (1.1%) and the
  barrier with `os._exit` in 0 of 400 (the 95% upper bound of its rate is 0.9%); a half-second sleep before the
  process ended instead of `os._exit` also gave 0 of 400. With the launch path of the cluster (`torchrun`, four
  processes on one machine) the previous module ended with exit status 1 (SIGABRT, result file written) in 2 of 192
  runs and the new one in 0 of 192, too few to tell them apart by themselves (p = 0.5). Not measured: other PyTorch
  or Python versions, and processes on several machines. `scripts/check_distributed_exit.py` repeats the first
  measurement; the counts depend on the machine and the versions.
- `examples/output/` holds the output of run 44330815122 of the `demo` workflow, copied unchanged (code commit c9540fe,
  AMD EPYC 9V74 runner, 90 of 90 training runs, 9.9 minutes). `tests/test_committed_outputs.py` checks that it records a
  workflow run on a clean checkout of a commit in the history and that its tables follow from its JSON and run records;
  `tests/test_docs_links.py` checks the links of the documents. The `tests` workflow checks out the full history.
- Demo results on three CPU models: the NumPy sections are identical, the training differs between the two AMD EPYC
  runs and the Intel Xeon run in 27 of 90 runs (three by more than 20 points), and the two AMD runs agree in all 90.
  `examples/cpu_comparison.json` holds the per-run values, `scripts/compare_demo_runs.py` makes it, and
  `examples/README.md` says how to read the demo with this in mind.

## 2.1.0

- `nhdp_gnn.sweep --workers N`: every run executes in a process of its own, N at a time, within a
  memory budget (`--memory-gb`). A run that does not fit next to the others is repeated on its own;
  a run that needs more than the budget alone, or whose training provably needs more than
  `--run-minutes`, leaves a failure record (`<key>.failed.json`, reason memory, time or error)
  instead of a result. Results of runs in their own process include `peak_rss_mb`.
- A run whose selected model gives non-finite outputs is recorded as failed with reason
  `diverged` instead of failing later in the embedding diagnostics (Graph U-Net with 10 or 15
  pooling levels on Cora and CiteSeer).
- `max_train_minutes` (not part of the run key): training stops as soon as early stopping cannot
  end it within the limit.
- `scripts/make_tables.py` reports failed runs per cell and by reason, and lists them;
  `failures.jsonl.gz` holds the records. Tables 2-4 also report seconds per epoch and peak memory.
- The reproduce workflow uses the worker pool (13 GB of a runner's 16 GB, swap off), reads an
  optional `[actions]` table from the sweep file (selection, runs per job, memory, time limit) and
  continues a sweep from its results branch (`scripts/unpack_results.py`) unless started with
  `fresh`. Every job merges its records into the results branch when it finishes
  (`scripts/publish_results.py`, retried when another job pushed first), so results appear while
  a sweep runs instead of after its last job.
- Every run records its `environment` (CPU model and instruction sets, Python and library versions,
  thread and BLAS variables, numpy's SIMD targets and the kernel family OpenBLAS selected), because
  executions of the same configuration are not always bit-identical (`results/README.md`).
- `scripts/check_reproducibility.py` and the manual `determinism` workflow repeat one configuration
  in separate processes under different kernel selections (default, pinned instruction sets, each
  setting on its own, numpy's SIMD dispatch), fingerprint the n-HDP objective trace and the trained
  model's outputs, report a run that crashes and go on, and compare the results. Two executions on
  GitHub's runners (`results/README.md`) found repeats bit-identical on one CPU model, different
  results across CPU models whatever kernel selection was used, and a segmentation fault with
  `OPENBLAS_CORETYPE=HASWELL` on AMD EPYC 9V45 (and, in the first execution, 9V74).
- Tables are byte-identical for the same records, whatever order the records are read in, and
  order labels naturally (heads-2 before heads-10).
- Table 5 and Fig. 11 run on GitHub-hosted runners for Cora, CiteSeer, PubMed, Photo and
  ogbn-arxiv; ogbn-products and ogbn-proteins are left to a cluster.
- The first launch of Tables 2-5 and Fig. 11 (commit 4f00db1) was cancelled. The runners of the
  jobs that reached an OGB graph, or ran four Graph U-Nets with four or more pooling levels at once,
  shut down mid-job (most likely out of memory), which discarded the finished runs of those jobs.

## 2.0.0

The repository now implements the pipeline described in the article.

- `nhdp_gnn` package:
  - stage A: one-time edge cut (METIS, community packing, BFS, random) and nested Louvain communities;
  - stage B: nested-HDP inference (coordinate ascent with an exact, monotone ELBO), sharded across parts;
  - stage C: π-gated node attention with community- and global-level attention; residual variants;
  - single-process and DistributedDataParallel training with communication accounting;
  - baselines at any depth (GCN, GAT, SGC, APPNP, ARMA, GCNII, PairNorm, DropEdge, Graph U-Net);
  - metrics (centroid gap of Eq. 28, topological MADGap, k-means NMI/ARI, ρ, ρ_g, r_E, purity).
- Train/validation/test protocol for the three regimes (full, semi, scarce) with early stopping
  that restores the selected state; results written per run as JSON.
- One sweep file per table and figure (`configs/`), resumable and shardable; `nhdp_gnn.report`
  and `scripts/make_tables.py` aggregate seeds into mean ± 95% CI with paired Wilcoxon tests.
- Planetoid and Amazon graphs are read from the original raw files, so stages A and B run without
  PyTorch; equality with PyTorch Geometric's processing is tested.
- Measured artifacts (`artifacts/`): stage A/B diagnostics, partition study and a training-free
  depth study on five graphs, with figures and a provenance manifest.
- GitHub Actions: tests on every push; a manual workflow that runs a sweep on CPU runners and
  publishes its tables.
- Documentation: `docs/METHOD.md` (equations, symbol map, depth-limit proposition, open choices),
  `docs/REPRODUCING.md` (commands per table, protocol, cluster and Actions runs).

## 1.0 (May 2025)

First release: `MAIN-CORA.py`, `MAIN-CITESEER.py`, `MAIN-NETWORKX.py` and `MAIN-PHOTOS.py`.
They are kept in `legacy/` (MAIN-PHOTOS.py in the git history); `legacy/README.md` describes
what they implement.
