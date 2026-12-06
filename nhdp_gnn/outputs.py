"""What a run saves besides its JSON record (torch-free at import): predictions, the selected weights, the stage
outputs the model was trained on, and the size and SHA-256 of each file.

A run with ``save_predictions`` writes ``pred_<key>.npz`` next to its record, holding ``pred``, the predicted class of
every node, or, on multi-label data, ``scores``, the logits of every node.  A run whose seed is below
``checkpoint_seeds`` also writes

* ``ckpt_<key>.pt``: the selected weights (``state_dict``), the run's configuration and key, the input and output
  sizes and the number of auxiliary classes the model was built with, the selected epoch and the recorded
  validation and test scores;
* ``logits``, the float32 logits of every node, in the same ``pred_<key>.npz``, so that a model evaluated again can
  be compared with the outputs it gave and not only with their argmax;
* ``stages_<key>.npz``: the stage outputs (partition, communities, assignments) the model was trained on.  The
  floating-point results of the n-HDP stage differ in the last bits between CPU models (docs/REPRODUCING.md), so a
  model is evaluated again on the inputs it saw, not on stages computed again elsewhere.

Each file is recorded in the run's JSON under ``files`` (name, bytes, sha256), so a copy downloaded from anywhere
can be checked against the published record.  The files are read back with ``allow_pickle=False`` (numpy) and
``weights_only=True`` (PyTorch): reading them runs no code from the file.

``scripts/bundle_outputs.py`` gathers the records and files of a sweep into ``minimal.zip`` and ``full.zip`` with a
``MANIFEST.json``; ``python -m nhdp_gnn.verify`` checks either.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np

from .pipeline import save_stages

CHECKPOINT_FORMAT = 1
KINDS = ("predictions", "checkpoint", "stages")      # the entries of a record's ``files``


def sha256_file(path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def describe(path) -> dict:
    """{"name", "bytes", "sha256"} of a saved file; the name is relative to the directory of the run's record."""
    path = Path(path)
    return {"name": path.name, "bytes": path.stat().st_size, "sha256": sha256_file(path)}


def _write_atomic(path: Path, write) -> None:
    """Write through a temporary file in the same directory, then rename: nobody sees a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as fh:
        write(fh)
    os.replace(tmp, path)


def save_predictions(out_dir, key: str, logits: np.ndarray, multilabel: bool, keep_logits: bool = False) -> dict:
    """``pred_<key>.npz``: the predicted classes (or, multi-label, the logits), and the logits if ``keep_logits``."""
    logits = np.asarray(logits, dtype=np.float32)
    if multilabel:
        arrays = {"scores": logits}
    else:
        pred = logits.argmax(1)
        arrays = {"pred": pred.astype(np.int16 if logits.shape[1] <= np.iinfo(np.int16).max else np.int32)}
        if keep_logits:
            arrays["logits"] = logits
    path = Path(out_dir) / f"pred_{key}.npz"
    _write_atomic(path, lambda fh: np.savez_compressed(fh, **arrays))
    return describe(path)


def load_predictions(path) -> dict:
    """The arrays of a ``pred_<key>.npz`` file."""
    with np.load(path, allow_pickle=False) as z:
        return {name: z[name] for name in z.files}


def save_checkpoint(out_dir, key: str, config: dict, model, stages, info: dict) -> dict:
    """``ckpt_<key>.pt`` and ``stages_<key>.npz``; returns their ``files`` entries."""
    import torch

    out_dir = Path(out_dir)
    payload = {"format": CHECKPOINT_FORMAT, "key": key, "config": config,
               "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
               "torch_version": str(torch.__version__), **info}
    ckpt = out_dir / f"ckpt_{key}.pt"
    _write_atomic(ckpt, lambda fh: torch.save(payload, fh))
    stage_file = out_dir / f"stages_{key}.npz"
    save_stages(stage_file, stages)
    return {"checkpoint": describe(ckpt), "stages": describe(stage_file)}


def load_checkpoint(path) -> dict:
    """A checkpoint written by ``save_checkpoint``, read without unpickling arbitrary objects."""
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path}: not a checkpoint of format {CHECKPOINT_FORMAT}")
    return payload
