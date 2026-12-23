"""Which implementation of Louvain a run uses must not depend on what happens to be installed when it is repeated."""
import gzip
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from nhdp_gnn import repeat, sweep
from nhdp_gnn.communities import nested_communities, resolve_backend
from nhdp_gnn.config import RunConfig
from nhdp_gnn.data import load_dataset
from nhdp_gnn.pipeline import load_stages, run_stages

ROOT = Path(__file__).resolve().parents[1]
needs_igraph = pytest.mark.skipif(importlib.util.find_spec("igraph") is None, reason="igraph is not installed")


def test_auto_is_what_the_environment_says_and_a_named_choice_stays(monkeypatch):
    monkeypatch.setenv("NHDP_LOUVAIN", "networkx")
    assert resolve_backend("auto") == "networkx" and resolve_backend("igraph") == "igraph"
    monkeypatch.delenv("NHDP_LOUVAIN")
    assert resolve_backend("auto") == ("igraph" if importlib.util.find_spec("igraph") else "networkx")
    with pytest.raises(ValueError, match="unknown Louvain"):
        resolve_backend("leiden")


@needs_igraph
def test_a_run_records_its_choice_and_a_shared_cache_keeps_the_two_apart(tmp_path, monkeypatch):
    g = load_dataset("synthetic")
    cfg = RunConfig(dataset="synthetic", nhdp_K=16, nhdp_T1=8, nhdp_T2=4, nhdp_max_iter=5).pipeline()
    out = {}
    for name in ("networkx", "igraph"):
        monkeypatch.setenv("NHDP_LOUVAIN", name)
        out[name] = run_stages(g, cfg, cache_dir=str(tmp_path))
        assert out[name].diagnostics["louvain_backend"] == name
        assert np.array_equal(out[name].community, nested_communities(g.edge_index, g.num_nodes, 0, 1.0, name).community)
    files = sorted(tmp_path.glob("stages_*.npz"))
    assert len(files) == 2 and {load_stages(f).diagnostics["louvain_backend"] for f in files} == {"networkx", "igraph"}


def test_a_sweep_file_sets_what_is_not_set_yet(tmp_path, monkeypatch, capsys):
    f = tmp_path / "s.toml"
    f.write_text('name = "s"\nenv = { NHDP_LOUVAIN = "networkx", NHDP_TEST_ONLY = 1 }\n[base]\ndataset = "synthetic"\n[grid]\nseed = [0]\n')
    monkeypatch.setenv("NHDP_LOUVAIN", "igraph")
    monkeypatch.setenv("NHDP_TEST_ONLY", "")
    monkeypatch.delenv("NHDP_TEST_ONLY")
    sweep.main([str(f), "--dry-run"])
    import os

    assert os.environ["NHDP_LOUVAIN"] == "igraph" and os.environ.pop("NHDP_TEST_ONLY") == "1"      # the caller's choice wins
    assert "1 runs" in capsys.readouterr().out


def test_every_published_run_with_auto_has_an_answer():
    for path in sorted((ROOT / "results").glob("*/runs.jsonl.gz")):
        for line in gzip.open(path, "rt"):
            r = json.loads(line)
            if r["config"]["model"] == "nhdp":
                r["sweep"] = path.parent.name
                want = "networkx" if r["config"]["louvain_backend"] == "auto" else r["config"]["louvain_backend"]
                assert repeat.louvain_of(r) == want and repeat._sweep_file(r["sweep"]), path
                break
    assert repeat.louvain_of({"config": {"louvain_backend": "igraph"}, "sweep": "table3_semi"}) == "igraph"
    assert repeat.louvain_of({"config": {}, "sweep": "x", "stages": {"louvain_backend": "igraph"}}) == "igraph"


def test_the_published_demonstration_used_networkx():
    """The number of communities in the committed records is that of networkx, not of igraph."""
    records = [json.loads(line) for line in gzip.open(ROOT / "examples" / "output" / "runs.jsonl.gz", "rt")]
    r = next(r for r in records if r["config"]["model"] == "nhdp")
    g = load_dataset("synthetic", synthetic=r["config"]["synthetic"])
    nc = nested_communities(g.edge_index, g.num_nodes, r["config"]["seed"], 1.0, "networkx")
    assert (nc.num_communities, nc.num_super) == (r["stages"]["num_communities"], r["stages"]["num_super_communities"])
