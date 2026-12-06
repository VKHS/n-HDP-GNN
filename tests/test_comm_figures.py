"""scripts/make_comm_figures.py draws both figures from records of the communication study and its reference."""
import gzip
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(importlib.util.find_spec("matplotlib") is None,
                                reason="needs matplotlib (pip install -e '.[figures]')")


def _load():
    spec = importlib.util.spec_from_file_location("make_comm_figures", ROOT / "scripts" / "make_comm_figures.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _write(path: Path, records):
    path.mkdir(parents=True)
    with gzip.open(path / "runs.jsonl.gz", "wt") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")


def test_both_figures_are_drawn_and_the_cells_hold_every_seed(tmp_path):
    mcf = _load()
    study, ref = [], []
    for d in ("cora", "computers"):
        for tag in ("gcn-drop", "gcn-halo", "nhdp"):
            for p in (2, 14):
                for seed in (0, 1, 2):
                    halo = tag.endswith("halo")
                    study.append({"config": {"dataset": d, "partition": "metis", "num_parts": p, "tag": tag,
                                             "seed": seed},
                                  "test": 0.8 + 0.01 * seed - (0.02 if p == 14 and not halo else 0.0),
                                  "systems": {"bytes_per_step_sent_per_rank": (5000.0 if halo else 700.0) * 1024}})
        for tag in ("gcn", "nhdp"):
            ref.append({"config": {"dataset": d, "tag": tag, "seed": 0}, "test": 0.81})
    _write(tmp_path / "study", study)
    _write(tmp_path / "ref", ref)
    cells = mcf.table(mcf.load(tmp_path / "study"))
    assert len(cells[("cora", "metis", 14, "gcn-halo")]) == 3
    assert mcf.reference(mcf.load(tmp_path / "ref"))[("cora", "gcn")] == pytest.approx([81.0])
    assert mcf.main(["--study", str(tmp_path / "study"), "--reference", str(tmp_path / "ref"),
                     "--out", str(tmp_path / "out")]) == 0
    for name in ("comm_tradeoff.png", "comm_parts.png"):
        assert (tmp_path / "out" / name).stat().st_size > 10_000
