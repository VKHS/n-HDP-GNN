"""The gate as a plug-in (nhdp_gnn/plugin.py): the same gate as the pipeline's, for any graph and any array type."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from nhdp_gnn import NHDPGate, edge_weights
from nhdp_gnn.config import RunConfig
from nhdp_gnn.data import load_dataset
from nhdp_gnn.gating import gate_weights
from nhdp_gnn.pipeline import run_stages

ROOT = Path(__file__).resolve().parents[1]
FAST = dict(max_iter=15, backend="networkx")


@pytest.fixture(scope="module")
def graph():
    return load_dataset("tag+nodes=800+community_size=40", seed=1)


@pytest.fixture(scope="module")
def weights(graph):
    return edge_weights(graph.x, graph.edge_index, strength=1.0, **FAST)


def test_it_is_the_gate_of_the_pipeline(graph, weights):
    cfg = RunConfig(nhdp_max_iter=15, louvain_backend="networkx").pipeline()
    R = run_stages(graph, cfg, cache_dir=None).R
    assert np.allclose(weights, gate_weights(graph.edge_index, R), atol=1e-6)
    assert weights.dtype == np.float32 and weights.min() >= 0 and weights.max() <= 1


def test_it_separates_edges_inside_and_between_classes(graph, weights):
    s, d = graph.edge_index
    same = graph.y[s] == graph.y[d]
    assert weights[same].mean() > 1.5 * weights[~same].mean()


def test_strength_and_order(graph, weights):
    e = graph.edge_index
    leaky = edge_weights(graph.x, e, strength=0.8, **FAST)
    assert np.allclose(leaky, 0.2 + 0.8 * weights, atol=1e-6)
    assert np.all(edge_weights(graph.x, e, strength=0.0, **FAST) == 1.0)
    order = np.random.default_rng(0).permutation(e.shape[1])          # the weights follow the columns
    assert np.allclose(edge_weights(graph.x, e[:, order], strength=1.0, **FAST), weights[order], atol=1e-6)
    with pytest.raises(ValueError, match="strength"):
        NHDPGate(1.2)


def test_directed_edges_duplicates_and_self_loops(graph, weights):
    e = graph.edge_index
    one_way = e[:, e[0] < e[1]]
    messy = np.concatenate([one_way, one_way[:, :5], np.stack([np.arange(7)] * 2)], axis=1)
    w = edge_weights(graph.x, messy, strength=1.0, **FAST)
    m = one_way.shape[1]
    assert np.allclose(w[:m], weights[e[0] < e[1]], atol=1e-6) and np.allclose(w[m:m + 5], w[:5]) and np.all(w[-7:] == 1.0)


def test_input_is_checked(graph):
    e = graph.edge_index
    for x, edges, message in ((graph.x[0], e, "expected features"), (graph.x, e.T, "expected features"),
                              (graph.x[:10], e, "outside 0..9"), (graph.x * np.nan, e, "NaN")):
        with pytest.raises(ValueError, match=message):
            edge_weights(x, edges, **FAST)
    with pytest.raises(RuntimeError, match="fit first"):
        NHDPGate().weights(e)


def test_a_graph_smaller_than_the_number_of_atoms():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(0, 1, (12, 5)), rng.normal(8, 1, (12, 5))])
    ring = [(i, (i + 1) % 12) for i in range(12)]
    e = np.array(ring + [(a + 12, b + 12) for a, b in ring] + [(0, 12), (5, 17)]).T
    w = edge_weights(x, e, strength=1.0, **FAST)
    assert w.shape == (26,) and w[:24].mean() > w[24:].mean()


def test_the_cosine_gate_is_the_similarity_of_the_reduced_features(graph):
    from nhdp_gnn.pipeline import reduce_features

    gate = NHDPGate(1.0, kind="cosine").fit(graph.x, graph.edge_index)
    z = reduce_features(np.asarray(graph.x, dtype=np.float64), 32, seed=0)
    z /= np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
    want = np.clip((z[graph.edge_index[0]] * z[graph.edge_index[1]]).sum(1), 0, 1)
    assert gate.weights(graph.edge_index) == pytest.approx(want, abs=1e-6)
    assert gate.communities is None and "cosine" in repr(gate) and 0.5 < gate.separation(graph.edge_index, graph.y)["auc"] < 1
    with pytest.raises(ValueError, match="unknown kind of gate"):
        NHDPGate(kind="dot")


def test_transform_for_pytorch_geometric(graph):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    from torch_geometric.data import Data
    from torch_geometric.nn import GCNConv

    data = Data(x=torch.from_numpy(graph.x), edge_index=torch.from_numpy(graph.edge_index))
    gate = NHDPGate(0.9, **FAST)
    out = gate(data)
    assert isinstance(out.edge_weight, torch.Tensor) and out.edge_weight.shape == (graph.edge_index.shape[1],)
    assert data.edge_weight is None, "the input is not changed"
    assert np.allclose(out.edge_weight.numpy(), edge_weights(graph.x, graph.edge_index, 0.9, **FAST))
    twice = gate(out)                                                 # weights that are there are multiplied
    assert torch.allclose(twice.edge_weight, out.edge_weight ** 2, atol=1e-6)
    h = GCNConv(graph.x.shape[1], 4)(out.x, out.edge_index, out.edge_weight)
    assert h.shape == (graph.num_nodes, 4) and torch.isfinite(h).all()
    assert gate.responsibilities.shape[0] == graph.num_nodes and gate.diagnostics["num_communities"] > 1
    assert "strength=0.9" in repr(gate)
    with pytest.raises(ValueError, match="no x"):
        gate(Data(edge_index=out.edge_index))


def test_separation_tells_whether_the_gate_suits_a_graph(graph):
    gate = NHDPGate(1.0, **FAST).fit(graph.x, graph.edge_index)
    good = gate.separation(graph.edge_index, graph.y)
    shuffled = gate.separation(graph.edge_index, np.random.default_rng(0).permutation(graph.y))
    assert good["inside"] > good["between"] and good["auc"] > 0.6 > 0.55 > shuffled["auc"]
    mask = np.arange(graph.num_nodes) < 400
    some = gate.separation(graph.edge_index, graph.y, mask)
    s, d = graph.edge_index
    assert some["edges"] == int((mask[s] & mask[d]).sum()) < good["edges"]
    with pytest.raises(ValueError, match="both kinds of edges are needed, but .* and 0 between classes; add the validation labels"):
        gate.separation(graph.edge_index, np.zeros(graph.num_nodes))


def test_separation_says_how_much_a_few_labelled_edges_can_tell(graph):
    gate = NHDPGate(1.0, **FAST).fit(graph.x, graph.edge_index)
    every = gate.separation(graph.edge_index, graph.y)
    assert every["auc_low"] < every["auc"] < every["auc_high"] and every["auc_high"] - every["auc_low"] < 0.3
    s, d = graph.edge_index
    once = gate.separation(graph.edge_index[:, s < d], graph.y)     # an edge in both directions is one edge
    assert (once["auc_low"], once["auc_high"]) == pytest.approx((every["auc_low"], every["auc_high"])) and 2 * once["edges"] == every["edges"]
    rng, inside = np.random.default_rng(1), []
    for _ in range(60):
        try:
            part = gate.separation(graph.edge_index, graph.y, rng.random(graph.num_nodes) < 0.2)
        except ValueError:                                          # no labelled edge of one kind
            continue
        assert part["auc_high"] - part["auc_low"] > every["auc_high"] - every["auc_low"]
        inside.append(part["auc_low"] <= every["auc"] <= part["auc_high"])
    assert len(inside) > 30 and np.mean(inside) >= 0.95
    from nhdp_gnn.plugin import _wilson

    low, high = _wilson(1.0, 3)                                     # three edges in the right order prove little
    assert low == pytest.approx(0.4385, abs=1e-3) and high == 1.0 and _wilson(0.0, 3)[0] == pytest.approx(0.0, abs=1e-12)


def test_importing_the_package_stays_light():
    code = "import sys, nhdp_gnn; assert 'numpy' not in sys.modules and 'torch' not in sys.modules; nhdp_gnn.edge_weights; assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)
    import nhdp_gnn

    with pytest.raises(AttributeError):
        nhdp_gnn.nothing
