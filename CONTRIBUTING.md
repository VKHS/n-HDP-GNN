# Contributing

Questions, results from your own graphs, corrections and new code are all welcome. You do not need to ask before you
open an issue or a pull request, and a small pull request is better than none.

## Four ways to take part

1. **Try the gate on your graph and tell what happened.** Use the issue form
   [*Result on my graph*](https://github.com/VKHS/n-HDP-GNN/issues/new?template=my-graph.yml). A graph on which the gate
   does not help is as useful as one on which it does.
2. **Repeat eight published runs on your machine** (ten minutes) and send the report with the form
   [*Runs repeated on my machine*](https://github.com/VKHS/n-HDP-GNN/issues/new?template=repeated.yml):
   `python scripts/reproduce.py runs --seed <any number> --out runs/again`. Every other CPU makes the picture in
   [results/repeated](results/repeated/README.md) more complete.
3. **Report a problem** with the form [*Something does not work*](https://github.com/VKHS/n-HDP-GNN/issues/new?template=problem.yml).
4. **Fork and change the code.** The list below has places to start.

## Good first contributions

| what | where to start | size |
|---|---|---|
| The gate as a transform for DGL | `nhdp_gnn/plugin.py`: only `__call__` knows PyTorch Geometric | small |
| A new knob for the synthetic text graphs, for example edges that depend on the topic | `TagSpec` in `nhdp_gnn/tag.py`, one scenario in `configs/tag_study.toml` | small |
| Another baseline (GPR-GNN, GRAND, H2GCN, ...) | a class in `nhdp_gnn/baselines.py` with the interface `forward(batch) -> (logits, hidden, aux)` | small |
| A loader for text graphs with real documents, such as those of [CS-TAG](https://github.com/sktsherlock/TAG-Benchmark) | `load_dataset` in `nhdp_gnn/data.py` | medium |
| Stage B on a GPU | the updates in `Shard.update` of `nhdp_gnn/nhdp.py` are matrix products | medium |
| Merge moves for stage B, which the [statistical study](README.md#what-the-study-shows-and-what-it-indicates) asks for | `fit_nhdp` in `nhdp_gnn/nhdp.py`; a merge is kept only if the ELBO rises | medium |
| A gate that works on short texts | the [`text` scenario](artifacts/tag/text/README.md) shows the limit | research |
| A model that beats the best one of a scenario | the tables in [artifacts/tag](artifacts/tag/README.md); `configs/tag_<scenario>.toml` holds the graphs and settings | research |

## Set up

```bash
git clone --depth 1 https://github.com/VKHS/n-HDP-GNN     # about 25 MB; without --depth 1 you also get every run record
cd n-HDP-GNN
pip install -e ".[test,figures]"
pip install "torch<2.16" --index-url https://download.pytorch.org/whl/cpu && pip install torch_geometric
pytest -q                                                 # about 7 minutes; tests that need a missing package are skipped
```

`python -m nhdp_gnn.train --dataset tag+nodes=2000 --model nhdp --epochs 20` trains on a small synthetic graph without a
download. [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) shows how the modules depend on one another; a test keeps that
diagram true, so a new module needs a place in it.

## Rules for results

- Every number in a document comes from a run whose record is in the repository, and a test recomputes it
  (`python scripts/reproduce.py tables` runs all of these checks in under a minute).
- Nothing is filled in: a run that failed is listed with its reason, and a check that cannot run is reported as skipped,
  never as passed.
- A comparison names its number of seeds or graphs. "Better" needs a test that accounts for how many comparisons were made.
- Results that speak against the method stay in.
- A new setting keeps the published value as its default, so that the keys of earlier runs stay the same
  (`_KEY_IF_NOT` in `nhdp_gnn/config.py`).

## Pull requests

Keep one topic per pull request, add a test for what you change, and say in one or two sentences why. GitHub runs the
whole test suite on it. By contributing you agree that your code is published under the repository's [MIT licence](LICENSE).

Please be friendly and stick to the matter; there is a person on the other side.
