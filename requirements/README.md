# Pinned environments

`lock-cpu.txt` pins every package of the CPU environment in which this repository's GitHub Actions runs train and
test (Python 3.12 on `ubuntu-latest`, the CPU build of PyTorch from `download.pytorch.org/whl/cpu`). It is not
written by hand: the `environment` workflow installs what the `reproduce` workflow installs, writes `pip freeze`
(artifact `environment-lock`), builds `Dockerfile.cpu` and `apptainer.def` with it and runs the full smoke check
inside both. The file here is a copy of such an artifact; its header says when and where it was captured.

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install --no-deps --extra-index-url https://download.pytorch.org/whl/cpu -r requirements/lock-cpu.txt
pip install --no-deps -e .
```

This is the environment of this repository's runs, not the article's: the article names Python 3.12 and the CPU
build of PyTorch, without versions, and its environment was not recorded. Runs record their own environment (CPU
model, instruction sets, library versions) in every result.
