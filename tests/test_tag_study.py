"""The study on synthetic text-attributed graphs: the plug-in gate, the probe, and the protocol behind the sweeps."""
import json
import sys
import tomllib
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest

from nhdp_gnn.config import RunConfig
from nhdp_gnn.data import load_dataset
from nhdp_gnn.gating import normalized_adjacency
from nhdp_gnn.metrics import class_scores, planted_report
from nhdp_gnn.pipeline import build_batches, run_stages
from nhdp_gnn.splits import split_for
from nhdp_gnn.sweep import expand, select

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import tag_study  # noqa: E402

SMALL = "tag+nodes=800+community_size=40"


# ----------------------------------------------------------------------------- settings
def test_new_settings_keep_the_keys_of_earlier_runs():
    base = RunConfig()
    assert base.key() == replace(base, edge_gate=False, nhdp_init="kmeans", gate_strength=1.0).key()
    keys = {base.key(), replace(base, edge_gate=True).key(), replace(base, nhdp_init="dp").key(),
            replace(base, gate_strength=0.9).key()}
    assert len(keys) == 4


def test_metrics_against_a_count_by_hand():
    y = np.array([0, 0, 0, 0, 1, 1, 2, 2])
    pred = np.array([0, 0, 0, 1, 1, 0, 2, 0])
    s = class_scores(pred, y, np.ones(8, dtype=bool))
    assert s["balanced_acc"] == pytest.approx((3 / 4 + 1 / 2 + 1 / 2) / 3)
    assert s["macro_f1"] == pytest.approx((2 * 3 / (4 + 5) + 2 * 1 / (2 + 2) + 2 * 1 / (2 + 1)) / 3)
    ei = np.array([[0, 1, 4, 0], [1, 0, 5, 4]])
    R = np.eye(3)[[0, 0, 0, 0, 1, 0, 2, 2]]
    r = planted_report(ei, y, y, R)
    assert r["homophily"] == 0.75 and r["homophily_gated"] == 1.0 and r["gate_cross_class"] == 0.0
    assert r["gate_same_class"] == pytest.approx(2 / 3) and r["gate_auc"] == pytest.approx((2 + 0.5) / 3)
    assert planted_report(ei, y, y, None) == {"homophily": 0.75}
    real = planted_report(ei, y, None, R)                              # a real graph has no planted topics
    assert "nmi_topic" not in real and {k: v for k, v in r.items() if k in real} == real


# ----------------------------------------------------------------------------- the gate in the baselines
def _batch(**kw):
    cfg = RunConfig(dataset=SMALL, seed=1, nhdp_max_iter=15, **kw)
    d = load_dataset(cfg.dataset, seed=1)
    stages = run_stages(d, cfg.pipeline(), cache_dir=None)
    return cfg, d, stages, build_batches(d, stages, split_for(cfg, d), gate=cfg.gate, edge_gate=cfg.edge_gate,
                                         gate_strength=cfg.gate_strength)[0]


def test_stages_run_only_for_models_that_use_them():
    pytest.importorskip("torch")
    assert RunConfig(model="gcn").pipeline().assign == "none" and not RunConfig(model="gcn").pipeline().communities
    p = RunConfig(model="gcn", edge_gate=True).pipeline()
    assert p.assign == "nhdp" and p.communities


@pytest.mark.parametrize("model", ["gcn", "pairnorm", "sgc", "appnp", "arma", "gcnii"])
def test_plug_in_gate(model):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    from nhdp_gnn.train import build_model

    cfg, d, stages, gated = _batch(model=model, edge_gate=True, depth=3)
    _, _, _, plain = _batch(model=model, depth=3)
    e = gated.edge_index.numpy()
    want = (stages.R[e[0]] * stages.R[e[1]]).sum(1)
    assert np.allclose(gated.edge_weight.numpy(), want, atol=1e-6) and plain.edge_weight is None
    torch.manual_seed(0)
    net = build_model(cfg, d.x.shape[1], d.num_classes).eval()
    with torch.no_grad():
        a, b = net(gated)[0], net(plain)[0]
        gated.edge_weight = torch.ones_like(gated.edge_weight)       # a gate of 1 everywhere is no gate
        gated.sgc_features = None
        c = net(gated)[0]
    assert float((a - b).abs().max()) > 1e-3 and torch.allclose(b, c, atol=1e-5)


def test_models_without_edge_weights_refuse_the_gate():
    pytest.importorskip("torch_geometric")
    from nhdp_gnn.train import build_model

    for model in ("gat", "mlp", "dropedge", "graphunet"):
        with pytest.raises(ValueError, match="edge_gate works with"):
            build_model(RunConfig(model=model, edge_gate=True), 10, 3)


def test_gate_strength_runs_from_no_gate_to_the_published_gate():
    pytest.importorskip("torch")
    full, half, none = (_batch(gate_strength=b)[3].gate_sl.numpy() for b in (1.0, 0.5, 0.0))
    assert np.allclose(half, 0.5 + 0.5 * full, atol=1e-6) and np.all(none == 1.0)
    assert np.all(_batch(gate=False)[3].gate_sl.numpy() == 1.0)
    with pytest.raises(ValueError, match="gate_strength"):
        _batch(gate_strength=1.5)


def test_cosine_control():
    """The control gate: cosine similarity of the features that stage B clusters, no communities, no clusters."""
    pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    from nhdp_gnn.nhdp import reduce_features
    from nhdp_gnn.train import build_model

    cfg, d, stages, b = _batch(model="gcn", edge_gate=True, assign="cosine")
    Z = reduce_features(np.asarray(d.x, dtype=np.float64), cfg.feature_dim, seed=cfg.seed)
    Z /= np.linalg.norm(Z, axis=1, keepdims=True)
    e = b.edge_index.numpy()
    assert np.allclose(b.edge_weight.numpy(), np.clip((Z[e[0]] * Z[e[1]]).sum(1), 0, 1), atol=1e-5)
    assert not cfg.pipeline().communities and stages.diagnostics["louvain_levels"] == 0
    report = planted_report(d.edge_index, d.y, d.topic, stages.R)
    assert report["gate_auc"] > 0.55 and "atoms" not in report
    with pytest.raises(ValueError, match="no clusters"):
        build_model(RunConfig(model="nhdp", assign="cosine"), 10, 3)


def test_real_graph_with_random_edges(monkeypatch):
    from nhdp_gnn import data as D

    rng = np.random.default_rng(0)
    x, y = rng.random((300, 8)).astype(np.float32), rng.integers(3, size=300)
    ei = D.undirected(rng.integers(300, size=(2, 600)), 300)
    monkeypatch.setattr(D, "read_planetoid", lambda root, name: (x, y, ei, (y == 0, y == 1, y == 2)))
    clean, noisy, again, other = (load_dataset(n, seed=s) for n, s in (("cora", 0), ("cora+noise=0.4", 0), ("cora+noise=0.4", 0),
                                                                       ("cora+noise=0.4", 1)))
    key = lambda g: set(map(tuple, g.edge_index.T.tolist()))  # noqa: E731
    assert key(clean) < key(noisy) == key(again) != key(other) and noisy.name == "cora+noise=0.4"
    assert 1 - len(key(clean)) / len(key(noisy)) == pytest.approx(0.4, abs=0.002)
    assert (noisy.edge_index[0] != noisy.edge_index[1]).all() and noisy.public_split is not None
    for bad in ("cora+words=3", "synthetic+noise=0.1"):
        with pytest.raises(ValueError, match="one knob"):
            load_dataset(bad)


def test_mlp_sees_no_edge_and_sgc_keeps_its_features():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    from nhdp_gnn.baselines import build_baseline

    _, d, _, b = _batch(model="gcn")
    torch.manual_seed(0)
    mlp, sgc = build_baseline("mlp", 500, 16, 10, 2).eval(), build_baseline("sgc", 500, 16, 10, 4)
    with torch.no_grad():
        before = mlp(b)[0]
        reference = sgc.conv(b.x, b.edge_index)                       # PyTorch Geometric's own forward pass
        assert torch.equal(sgc(b)[0], reference) and torch.equal(sgc(b)[0], reference)
        b.edge_index = b.edge_index[:, :10]
        assert torch.equal(mlp(b)[0], before)
        assert torch.equal(sgc(b)[0], reference), "the kept features are used"
        assert not torch.equal(build_baseline("sgc", 500, 16, 10, 2)(b)[0], reference)
    assert mlp.propagation_depth == 0 and sgc.propagation_depth == 4


def test_start_from_a_dp_fit():
    d = load_dataset(SMALL, seed=1)
    a, b = (run_stages(d, RunConfig(nhdp_init=i, nhdp_max_iter=15).pipeline(), cache_dir=None) for i in ("kmeans", "dp"))
    assert not np.array_equal(a.R.argmax(1), b.R.argmax(1)) and np.allclose(b.R.sum(1), 1, atol=1e-5)
    parts = run_stages(d, RunConfig(nhdp_init="dp", nhdp_max_iter=10, num_parts=2, partition="community").pipeline(),
                       cache_dir=None)
    assert np.allclose(parts.R.sum(1), 1, atol=1e-5)
    with pytest.raises(ValueError, match="unknown start"):
        run_stages(d, RunConfig(nhdp_init="magic").pipeline(), cache_dir=None)


def test_run_records_the_planted_truth(tmp_path):
    pytest.importorskip("torch_geometric")
    from nhdp_gnn.train import run

    cfg = RunConfig(dataset=SMALL, model="appnp", edge_gate=True, gate_strength=0.9, depth=2, epochs=3, seed=2,
                    nhdp_max_iter=10, out_dir=str(tmp_path), cache_dir=str(tmp_path / "c"), diagnostics=False,
                    layer_profile=False)
    r = run(cfg, verbose=False)
    assert r["planted"]["sha256"] == load_dataset(SMALL, seed=2).sha256
    assert 0 < r["planted"]["homophily"] < 1 and 0 <= r["test_macro_f1"] <= 1 and 0 <= r["test_balanced_acc"] <= 1
    assert "atoms" in r["planted"]


# ----------------------------------------------------------------------------- the probe
def test_probe_operator_is_the_normalised_adjacency():
    from nhdp_gnn.tagprobe import operator

    d = load_dataset(SMALL, seed=1)
    P = operator(d.edge_index, d.num_nodes, np.ones(d.edge_index.shape[1]))
    assert abs(P - normalized_adjacency(d.edge_index, d.num_nodes)).max() < 1e-6


def test_linear_probe_both_forms():
    from nhdp_gnn.tagprobe import linear_probe

    rng = np.random.default_rng(0)
    y = rng.integers(3, size=600)
    X = (np.eye(3, 40)[y] * 3 + rng.normal(size=(600, 40))).astype(np.float32)
    val, test = np.arange(600) % 3 == 1, np.arange(600) % 3 == 2
    few, many = np.zeros(600, bool), np.arange(600) % 3 == 0
    few[np.flatnonzero(many)[:30]] = True                             # fewer rows than columns, and more
    assert linear_probe(X, y, few, val, test, 3)[1] > 0.8 and linear_probe(X, y, many, val, test, 3)[1] > 0.93
    noise = rng.normal(size=(600, 40)).astype(np.float32)
    assert linear_probe(noise, y, many, val, test, 3)[1] < 0.5


def test_probe_run(tmp_path):
    from nhdp_gnn import tagprobe

    cfg = RunConfig(dataset=SMALL, model="probe", edge_gate=True, seed=1, nhdp_max_iter=20, out_dir=str(tmp_path),
                    cache_dir=str(tmp_path / "c"))
    r = tagprobe.run(cfg, verbose=False)
    p = r["probe"]
    test = np.array(p["test"])
    assert test.shape == (len(p["strengths"]), len(p["steps"])) and np.array(p["oracle_test"]).max() > 0.8
    i, j = p["strengths"].index(p["gated"]["strength"]), p["steps"].index(p["gated"]["steps"])
    assert i > 0 and r["test"] == p["gated"]["test"] == test[i, j] and p["gated"]["val"] == np.array(p["val"])[1:].max()
    assert json.loads((tmp_path / f"{cfg.key()}.json").read_text())["planted"]["sha256"] == r["planted"]["sha256"]
    with pytest.raises(ValueError, match="probe needs"):
        tagprobe.run(replace(cfg, model="gcn"))
    syn = dict(num_super=3, comm_per_super=2, nodes_per_comm=45, num_classes=3, feature_dim=12, seed=1)
    r = tagprobe.run(replace(cfg, dataset="synthetic", synthetic=syn, assign="louvain"), verbose=False)
    assert "planted" not in r and r["by_class"]["gate_auc"] > 0.5 and len(r["probe"]["oracle_test"]) == len(p["steps"])


# ----------------------------------------------------------------------------- the protocol
@pytest.fixture(scope="module")
def protocol():
    return tag_study.protocol()


def test_committed_sweeps_are_the_protocol(protocol):
    assert tag_study.check(protocol) == []


def test_final_graphs_were_never_used_before(protocol):
    s = protocol["seeds"]
    assert not set(s["final"]) & (set(s["tuning"]) | set(s["calibration"])) and not set(s["tuning"]) & set(s["calibration"])
    used = [x.get("seeds", s["final"]) for x in protocol["scenario"]] + [protocol["machines"]["seeds"]]
    assert all(set(u) <= set(s["final"]) for u in used)


def test_every_arm_gets_the_same_search(protocol):
    tuned = [a for a in protocol["arm"] if a.get("knobs")]
    trials = protocol["tuning"]["trials"]
    for k in range(trials):
        drawn = {a["name"]: tag_study.draw(protocol, a, k) for a in tuned}
        for knob in ("lr", "weight_decay", "dropout", "gate_strength", "alpha"):
            assert len({d[knob] for d in drawn.values() if knob in d}) == 1, (k, knob)
        assert len({d["depth"] for d in drawn.values() if "depth" in d}) == 1
    depths = [tag_study.draw(protocol, tuned[0], k)["depth"] for k in range(trials)]
    assert {depths.count(d) for d in protocol["tuning"]["depth"]} == {trials // len(protocol["tuning"]["depth"])}
    spec = tomllib.loads((ROOT / "configs" / "tag_tuning.toml").read_text())
    per_arm = {}
    for c in select(expand(spec)):
        per_arm.setdefault(c.tag.rsplit(" trial ", 1)[0], set()).add(c.key())
    assert {len(v) for v in per_arm.values()} == {trials * len(protocol["seeds"]["tuning"])} and len(per_arm) == len(tuned)


def _records(protocol, value):
    spec = tomllib.loads((ROOT / "configs" / "tag_tuning.toml").read_text())
    return [{"config": asdict(c), "val": value(c), "test": 0.0} for c in select(expand(spec))]


def test_choice_uses_the_mean_validation_accuracy_only(protocol):
    def value(c):
        k = int(c.tag[-2:])
        return {3: (0.9, 0.5), 7: (0.8, 0.8), 9: (0.8, 0.8)}.get(k, (0.6, 0.6))[c.seed - 900]

    records = _records(protocol, value)
    for r in records:
        r["test"] = 1.0 if r["config"]["tag"].endswith("03") else 0.0
    chosen = tag_study.select(protocol, records)
    assert {c["trial"] for c in chosen.values()} == {7} and all(c["val"] == 0.8 for c in chosen.values())
    lost = [r for r in records if not (r["config"]["tag"].endswith("07") and r["config"]["seed"] == 901)]
    assert {c["trial"] for c in tag_study.select(protocol, lost).values()} == {9}      # one graph missing: no choice


def test_scenarios_from_a_choice(protocol):
    a = tag_study.arm(protocol, "sgc+gate")
    leaky = next(k for k in range(24) if tag_study.draw(protocol, a, k)["gate_strength"] < 1)
    full = next(k for k in range(24) if tag_study.draw(protocol, a, k)["gate_strength"] == 1)
    at_full = tag_study.select(protocol, _records(protocol, lambda c: float(c.tag.endswith(f"{full + 1:02d}"))))
    spec = tomllib.loads(tag_study.scenario_files(protocol, at_full)["tag_depth.toml"])
    assert not any(v["name"].endswith("b=1") for v in spec["variant"])        # the arm is the published gate already
    chosen = tag_study.select(protocol, _records(protocol, lambda c: float(c.tag.endswith(f"{leaky + 1:02d}"))))
    files = tag_study.scenario_files(protocol, chosen)
    for name, text in files.items():
        spec = tomllib.loads(text)
        cfgs = select(expand(spec))
        assert len({c.key() for c in cfgs}) == len(cfgs), name
        assert all(c.louvain_backend == "igraph" for c in cfgs)
        for c in cfgs:
            base = c.tag.split(" ")[0]
            if base == "nhdp-published" and "machines" not in name:
                assert (c.gate_strength, c.nhdp_init, c.heads, c.topk, c.lr) == (1.0, "kmeans", 4, 4, 0.005)
            assert c.edge_gate == base.endswith(("+gate", "+cosine")), (name, c.tag)
            assert (c.assign == "cosine") == base.endswith("+cosine")
    depth = select(expand(tomllib.loads(files["tag_depth.toml"])))
    assert {c.depth for c in depth} == {2, 4, 8, 16, 32} and "mlp" not in {c.tag for c in depth}
    assert {c.gate_strength for c in depth if c.tag.endswith("b=1")} == {1.0}
    noise = select(expand(tomllib.loads(files["tag_noise.toml"])))
    assert {c.dataset for c in noise} == {f"tag+noise={x}" for x in ("0", "0.2", "0.4", "0.6", "0.8")}
    halo = [c for c in select(expand(tomllib.loads(files["tag_machines.toml"]))) if c.cut_edges == "halo"]
    assert halo and not any(c.edge_gate for c in halo) and all(c.norm == "layer" and c.aux_weight == 0 for c in halo)


def test_design_variants_change_what_they_say(protocol):
    base = asdict(RunConfig())
    for v in protocol["design"]["variant"]:
        change = {k: x for k, x in v.items() if k not in ("name", "label")}
        assert set(change) <= set(base) and all(base[k] != x for k, x in change.items()), v["name"]
        assert (change == {}) == (v["name"] == "full")
