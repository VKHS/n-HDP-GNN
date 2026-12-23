# Pinned environments

`lock-cpu.txt` pins every package of the CPU environment in which this repository's GitHub Actions runs train
(Python 3.12 on `ubuntu-latest`, the CPU build of PyTorch from `download.pytorch.org/whl/cpu`). It is not
written by hand: the `environment` workflow installs the newest compatible versions, writes `pip freeze`
(artifact `environment-lock`), builds `Dockerfile.cpu` and `apptainer.def` with it and runs the full smoke check
inside both. The file here is a copy of such an output; its header says when and where it was captured.

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install --no-deps --extra-index-url https://download.pytorch.org/whl/cpu -r requirements/lock-cpu.txt
pip install --no-deps -e .
```

The workflows that produce results (`reproduce`, `reproducibility`, `demo`, `determinism`, `verify`) install the lock, so a
sweep started next year trains with the versions of today. `tests` and `smoke` install the newest versions instead, to
notice early when one of them breaks something. When the lock is renewed, the old one stays, under its date:

| lock | captured | results made with these versions |
|---|---|---|
| [lock-cpu.txt](lock-cpu.txt) | 23 December 2026 | the study on synthetic text graphs, `artifacts/tag` |
| [lock-cpu-2026-12-06.txt](lock-cpu-2026-12-06.txt) | 6 December 2026 | `results/comm_study`, `results/comm_reference`, `results/tuned_search`, `results/tuned_final`, `results/variance`, `results/part_memory`, `examples/output` |

A test compares the versions in every run record with the lock of its folder. Tables 1 to 5 and Fig. 11 (`table1_ablation` to
`table5_clustering`, `fig11_heads`) ran in November 2026, before runs recorded their versions, so no lock is named for them.

This is the environment of this repository's runs, not the article's: the article names Python 3.12 and the CPU
build of PyTorch, without versions, and its environment was not recorded. Runs record their own environment (CPU
model, instruction sets, library versions) in every result.
