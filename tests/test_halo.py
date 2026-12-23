"""The halo exchange (nhdp_gnn.halo): the plan every rank derives on its own, the batch, exact equivalence with
one-machine message passing, and a distributed run that keeps the cut edges."""
import importlib.util
import json
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from nhdp_gnn.halo import HALO_MODELS, plan_halo

ROOT = Path(__file__).resolve().parents[1]
HAS_TORCH = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("torch_geometric") is not None
needs_torch = pytest.mark.skipif(not HAS_TORCH, reason="needs PyTorch and PyTorch Geometric")


def _graph(n=90, m=260, seed=3):
    rng = np.random.default_rng(seed)
    a, b = rng.integers(0, n, m), rng.integers(0, n, m)
    keep = a != b
    pairs = np.unique(np.sort(np.stack([a[keep], b[keep]]), axis=0), axis=1)
    return np.concatenate([pairs, pairs[::-1]], axis=1), rng


@pytest.mark.parametrize("world", [2, 3, 5])
def test_every_rank_derives_the_same_lists_as_its_peers(world):
    edge_index, rng = _graph()
    parts = rng.integers(0, world, 90)
    plans = {r: plan_halo(edge_index, parts, r) for r in range(world)}
    for r, (owned, halo, edges, loop_weight, plan) in plans.items():
        assert plan.n_owned == owned.size == int((parts == r).sum()) and plan.n_halo == halo.size
        assert np.all(parts[halo] != r)
        for q in range(world):
            if q == r:
                continue
            q_owned, q_halo, *_, q_plan = plans[q]
            sent = owned[plan.send[q]] if q in plan.send else np.array([], dtype=np.int64)
            a, b = q_plan.recv.get(r, (0, 0))
            received = q_halo[a - q_plan.n_owned:b - q_plan.n_owned] if b > a else np.array([], dtype=np.int64)
            assert np.array_equal(sent, received), (r, q)       # same rows, same order: nothing has to be agreed
        assert np.all(edges[1] < plan.n_owned)                  # every edge points into an owned node
        indeg = np.bincount(edge_index[1], minlength=90)
        assert np.array_equal(loop_weight, indeg[halo] + 1.0)   # the full-graph GCN degree of each halo node


def test_every_edge_into_an_owned_node_is_kept_and_no_other():
    edge_index, rng = _graph()
    parts = rng.integers(0, 4, 90)
    for r in range(4):
        owned, halo, edges, _, _ = plan_halo(edge_index, parts, r)
        rows = np.concatenate([owned, halo])
        kept = {(int(rows[s]), int(rows[d])) for s, d in edges.T}
        expected = {(int(s), int(d)) for s, d in edge_index.T if parts[d] == r}
        assert kept == expected


def test_one_part_has_no_halo():
    edge_index, _ = _graph()
    owned, halo, edges, _, plan = plan_halo(edge_index, np.zeros(90, dtype=int), 0)
    assert halo.size == 0 and plan.send == {} and plan.recv == {} and edges.shape[1] == edge_index.shape[1]


@needs_torch
def test_the_halo_batch_masks_only_owned_rows_and_weights_the_halo_loops():
    from nhdp_gnn.halo import build_halo_batch

    edge_index, rng = _graph()
    parts = rng.integers(0, 3, 90)

    class Data:
        pass

    data = Data()
    data.edge_index, data.num_nodes, data.multilabel = edge_index, 90, False
    data.x, data.y = rng.normal(size=(90, 5)).astype(np.float32), rng.integers(0, 3, 90)
    split = [np.ones(90, bool), np.ones(90, bool), np.ones(90, bool)]
    batch, plan = build_halo_batch(data, parts, 1, split)
    n_own = batch.n_owned
    assert n_own == plan.n_owned and batch.num_nodes == n_own + plan.n_halo
    for m in (batch.train_mask, batch.val_mask, batch.test_mask):
        assert bool(m[:n_own].all()) and not bool(m[n_own:].any())
    loops = batch.edge_index[0] == batch.edge_index[1]
    assert bool((batch.edge_index[0][loops] >= n_own).all())    # the only self-loops are the halo's
    assert int(loops.sum()) == plan.n_halo and bool((batch.edge_weight[~loops] == 1).all())


@needs_torch
def test_only_the_supported_models_take_a_halo():
    from nhdp_gnn.halo import HaloPlan, attach_halo

    with pytest.raises(ValueError, match="supports gcn, gat, gcnii"):
        attach_halo(object(), HaloPlan(rank=0, n_owned=1, n_halo=0), "nhdp")
    assert HALO_MODELS == ("gcn", "gat", "gcnii")


@needs_torch
def test_the_halo_reproduces_one_machine_logits_and_gradients():
    done = subprocess.run([sys.executable, str(ROOT / "scripts" / "check_halo.py"), "--world", "3"], cwd=ROOT,
                          capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stdout + done.stderr[-2000:]
    for name in HALO_MODELS:
        assert f"{name}" in done.stdout
    assert "tolerance 1e-04: ok" in done.stdout


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@needs_torch
@pytest.mark.parametrize("model", ["gcn", "gat"])
def test_a_distributed_run_with_a_halo_counts_its_bytes_exactly(tmp_path, model):
    from nhdp_gnn.config import RunConfig
    from nhdp_gnn.distributed import spawn_local

    syn = {"num_super": 3, "comm_per_super": 3, "nodes_per_comm": 30, "seed": 0, "class_alignment": 0.9}
    common = dict(dataset="synthetic", synthetic=syn, regime="full", model=model, depth=3, hidden=16, heads=2,
                  epochs=3, patience=50, partition="bfs", threads=1, out_dir=str(tmp_path / "runs"),
                  cache_dir=str(tmp_path / "cache"), madgap_sources=64)
    spawn_local(RunConfig(**common, cut_edges="halo"), world=2, port=_free_port())
    spawn_local(RunConfig(**common), world=2, port=_free_port())
    results = {json.loads(f.read_text())["config"]["cut_edges"]: json.loads(f.read_text())
               for f in (tmp_path / "runs").glob("*-ddp2.json")}
    assert set(results) == {"halo", "drop"}
    halo, drop = results["halo"]["systems"], results["drop"]["systems"]
    assert drop["halo"] is None and drop["cut_edges"] == "drop"
    h = halo["halo"]
    assert h["exchanges_per_step"] == 2 and h["boundary_rows"] > 0
    # forward and backward, before layers 2 and 3, one float32 row of width `hidden` per boundary row
    assert h["bytes_per_step_sent_total"] == 2 * 2 * h["boundary_rows"] * 16 * 4
    assert halo["bytes_per_step_sent_per_rank"] == pytest.approx(halo["bytes_per_step_wire"]
                                                               + h["bytes_per_step_sent_mean"])
    assert results["halo"]["key"] != results["drop"]["key"]
    for s in (halo, drop):
        assert len(s["peak_rss_mb"]["per_rank"]) == 2 and s["peak_rss_mb"]["max"] > 0
        w = s["wire"]
        assert w["steps"] == 3 and len(w["per_rank"]) == 2 and w["ranks_per_counter_group"] == 2
        if w["interface"] and "tx_bytes" in w["per_rank"][0]:     # Linux: both ranks share loopback's counters
            # every rank's payload went through the shared interface during the three steps
            assert w["per_rank"][0]["tx_bytes"] >= 3 * s["bytes_per_step_sent_per_rank"]


def test_the_default_keeps_the_keys_of_earlier_configurations():
    from nhdp_gnn.config import RunConfig

    cfg = RunConfig(dataset="cora", model="gat", depth=8)
    assert cfg.key() == RunConfig(dataset="cora", model="gat", depth=8, cut_edges="drop").key()
    assert cfg.key() != RunConfig(dataset="cora", model="gat", depth=8, cut_edges="halo").key()
    import dataclasses
    import json as _json

    from nhdp_gnn.utils import config_hash

    old = {k: v for k, v in dataclasses.asdict(cfg).items()
           if k not in RunConfig._NOT_IN_KEY and k not in RunConfig._KEY_IF_NOT}
    assert cfg.key() == config_hash(_json.loads(_json.dumps(old)))     # the key the code before those fields computed
    assert set(RunConfig._KEY_IF_NOT) == {"cut_edges", "split_seed", "edge_gate", "nhdp_init", "gate_strength"}


@needs_torch
def test_a_sweep_file_can_run_distributed_runs_and_records_them_under_its_keys(tmp_path):
    import tomllib

    from nhdp_gnn.sweep import expand, result_path, select

    syn = '{num_super = 3, comm_per_super = 3, nodes_per_comm = 30, seed = 0, class_alignment = 0.9}'
    spec_text = f'''name = "t"
runner = "nhdp_gnn.distributed:sweep_run"
out_dir = "{tmp_path / 'runs'}"
[base]
dataset = "synthetic"
synthetic = {syn}
regime = "full"
depth = 2
hidden = 16
heads = 2
epochs = 2
aux_weight = 0.0
partition = "bfs"
cache_dir = "{tmp_path / 'cache'}"
[grid]
num_parts = [2]
seed = [0]
[[variant]]
name = "gat-halo"
model = "gat"
cut_edges = "halo"
'''
    spec_file = tmp_path / "t.toml"
    spec_file.write_text(spec_text)
    done = subprocess.run([sys.executable, "-m", "nhdp_gnn.sweep", str(spec_file), "--set", "threads=1"], cwd=ROOT,
                          capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    (cfg,) = select(expand(tomllib.loads(spec_text)), overrides={"threads": 1})
    res = json.loads(result_path(cfg).read_text())
    assert res["key"] == cfg.key() and res["world_size"] == 2 and res["config"]["tag"] == "gat-halo"
    assert res["systems"]["halo"]["bytes_per_step_sent_total"] > 0
    assert sorted(p.name for p in (tmp_path / "runs").glob("*.json")) == [f"{cfg.key()}.json"]


@needs_torch
@pytest.mark.parametrize("model,cut", [("gcn", "halo"), ("nhdp", "drop")])
def test_the_part_footprint_measures_the_largest_part_in_one_process(tmp_path, model, cut):
    from nhdp_gnn.config import RunConfig
    from nhdp_gnn.distributed import part_footprint

    syn = {"num_super": 3, "comm_per_super": 3, "nodes_per_comm": 30, "seed": 0, "class_alignment": 0.9}
    cfg = RunConfig(dataset="synthetic", synthetic=syn, regime="full", model=model, depth=3, hidden=16, heads=2,
                    epochs=3, num_parts=4, partition="bfs", cut_edges=cut, threads=1, nhdp_K=12, nhdp_T1=4,
                    nhdp_T2=3, nhdp_max_iter=20, out_dir=str(tmp_path / "runs"), cache_dir=str(tmp_path / "cache"))
    res = part_footprint(cfg)
    f = res["footprint"]
    assert f["world_size"] == 4 and f["part_nodes"] == f["part_sizes"]["max"] and f["graph_nodes"] == 270
    assert (f["halo_nodes"] > 0) == (cut == "halo") and f["part_edges"] > 0 and f["steps"] == 3
    rss = f["peak_rss_mb"]
    assert rss["start"] <= rss["after_load"] <= rss["after_stages"] <= rss["after_batch"] <= rss["after_training"]
    assert (tmp_path / "cache" / "parts_synthetic_bfs_4_0.npy").exists()       # computed once, in a child process
    assert json.loads((tmp_path / "runs" / f"{res['key']}.json").read_text())["footprint"] == f


@needs_torch
def test_a_time_limit_reaches_every_process_group_of_a_run(tmp_path):
    # a group made without a limit gets PyTorch's default of 30 minutes, whatever limit the first group has
    code = """
import sys
from dataclasses import asdict
import torch.distributed as dist
from nhdp_gnn import distributed
from nhdp_gnn.config import parse_args
for name in ("init_process_group", "new_group"):
    def spy(*a, _real=getattr(dist, name), _name=name, **k):
        print("GROUP", _name, k.get("timeout"), flush=True)
        return _real(*a, **k)
    setattr(dist, name, spy)
distributed._local_entry(0, 1, int(sys.argv[1]), asdict(parse_args(sys.argv[2:])))
"""
    run = ["--dataset", "synthetic", "--num_parts", "1", "--model", "gcn", "--cut_edges", "halo", "--norm", "layer",
           "--epochs", "1", "--threads", "1", "--diagnostics", "false", "--layer_profile", "false", "--save_curves",
           "false", "--out_dir", str(tmp_path)]
    for option, limit in ((["--net_timeout_min", "0.5"], "0:00:30"), ([], "None")):
        r = subprocess.run([sys.executable, "-W", "ignore", "-c", code, str(_free_port()), *run, *option],
                           cwd=ROOT, capture_output=True, text=True, timeout=300)
        assert r.returncode == 0, r.stderr[-2000:]
        groups = [line.split()[1:] for line in r.stdout.splitlines() if line.startswith("GROUP")]
        assert groups == [["init_process_group", limit], ["new_group", limit]]
