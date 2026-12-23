"""The synthetic text-attributed graphs (nhdp_gnn/tag.py): what a name draws, and that it is always the same graph."""
import json

import numpy as np
import pytest

from nhdp_gnn import tag
from nhdp_gnn.data import load_dataset, undirected

SMALL = "tag+nodes=1500"


@pytest.fixture(scope="module")
def graph():
    return tag.generate(SMALL, seed=3)


def test_the_same_name_and_seed_give_the_same_graph(graph):
    again, other = tag.generate(SMALL, seed=3), tag.generate(SMALL, seed=4)
    assert graph.sha256() == again.sha256() != other.sha256()
    assert np.array_equal(graph.features(), again.features())


def test_known_fingerprint():
    # changes only when the generator does; then every published number of the study belongs to other graphs
    assert tag.generate("tag+nodes=500", seed=0).sha256()[:16] == "d25d517bb8bafff0"


def test_names_and_specifications_agree():
    assert tag.spec_name(tag.TagSpec()) == "tag" and tag.parse_name("tag") == tag.TagSpec()
    spec = tag.parse_name("tag+noise=0.4+words=10")
    assert (spec.noise, spec.words) == (0.4, 10.0) and tag.parse_name(tag.spec_name(spec)) == spec
    assert tag.parse_name("tag+nodes=2e4") == tag.TagSpec() and isinstance(tag.parse_name("tag+nodes=2e4").nodes, int)
    for bad in ("tag+color=1", "tag+noise", "cora"):
        with pytest.raises(ValueError):
            tag.parse_name(bad)
    assert not tag.is_tag("tagging") and not tag.is_tag("cora") and tag.is_tag("tag+noise=0")


def test_edges(graph):
    e, n = graph.edges, graph.num_nodes
    assert e.shape == (graph.spec.edges, 2) and (e[:, 0] < e[:, 1]).all() and e.min() >= 0 and e.max() < n
    assert np.unique(e[:, 0].astype(np.int64) * n + e[:, 1]).size == len(e)
    c = graph.community
    a, b = e.T
    inside = c[a] == c[b]
    one_super = graph.super_of[c[a]] == graph.super_of[c[b]]
    assert inside[graph.kind == 0].all() and (one_super & ~inside)[graph.kind == 1].all()
    share = [(graph.kind == k).mean() for k in range(3)]
    want = [(1 - 0.1) * (1 - 0.15), (1 - 0.1) * 0.15, 0.1]
    assert np.abs(np.array(share) - want).max() < 0.05
    assert np.array_equal(graph.edge_index(), undirected(e.T, n))


def test_noise_changes_the_kind_of_the_edges_and_not_their_number():
    graphs = [tag.generate(f"{SMALL}+noise={x}", seed=0) for x in (0.0, 0.4, 0.8)]
    assert len({g.edges.shape[0] for g in graphs}) == 1
    random = [(g.kind == 2).mean() for g in graphs]
    assert random[0] == 0 and abs(random[1] - 0.4) < 0.05 and abs(random[2] - 0.8) < 0.05
    homophily = [g.summary()["edge_homophily"] for g in graphs]
    assert homophily[0] > homophily[1] > homophily[2]


def test_classes_topics_and_communities(graph):
    s = graph.spec
    assert np.array_equal(graph.y, graph.topic // s.topics_per_class) and set(np.unique(graph.topic)) == set(range(s.topics))
    assert np.bincount(graph.community).size == s.communities and graph.super_of.max() + 1 == s.supers
    big = tag.generate("tag+imbalance=10", seed=1)
    n = np.bincount(big.y)
    assert abs(n.max() / n.min() - 10) < 1.5
    assert (np.diff(n) < 0).mean() > 0.6          # class 0 is the largest
    pure, mixed = (tag.generate(f"tag+a0={a}", seed=1).summary()["community_class_purity"] for a in (0.3, 10.0))
    assert pure > mixed + 0.2


def test_documents_and_features(graph):
    length = np.diff(graph.doc_ptr)
    assert length.min() >= 3 and abs(length.mean() - graph.spec.words) < 5 and graph.doc_word.max() < graph.spec.vocab
    x = graph.features()
    assert x.dtype == np.float32 and x.shape == (graph.num_nodes, graph.spec.vocab)
    assert np.allclose(np.linalg.norm(x, axis=1), 1.0, atol=1e-5)
    c = graph.counts()
    assert c.sum() == length.sum() and np.array_equal(x > 0, c.toarray() > 0)
    words = graph.text(5).split()
    assert len(words) == length[5] and set(words) <= set(tag.vocabulary(graph.spec.vocab))
    vocabulary = tag.vocabulary(500)
    assert len(set(vocabulary)) == 500 and vocabulary[:100] == tag.vocabulary(100)


def test_words_of_a_topic_are_more_common_in_it(graph):
    # a nearest-centroid classifier on the text beats chance by far, and topics of one class share words
    x, y = graph.features(), graph.y
    half = np.arange(graph.num_nodes) % 2 == 0
    centre = np.stack([x[half & (y == c)].mean(0) for c in range(graph.spec.classes)])
    assert ((x[~half] @ centre.T).argmax(1) == y[~half]).mean() > 0.4


def test_file_round_trip_and_check(graph, tmp_path, capsys):
    path = tmp_path / "graph.npz"
    tag.save(graph, path)
    back = tag.load(path)
    assert back.sha256() == graph.sha256() and back.spec == graph.spec and back.seed == 3
    assert tag.main(["--check", str(path)]) == 0 and "identical" in capsys.readouterr().out
    with np.load(path) as z:
        arrays = {k: z[k] for k in z.files}
    arrays["y"] = arrays["y"].copy()
    arrays["y"][0] += 1
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="SHA-256"):
        tag.load(path)


def test_command_line(tmp_path, capsys):
    assert tag.main([SMALL, "--seed", "3", "--out", str(tmp_path / "g.npz")]) == 0
    out = capsys.readouterr().out
    info = json.loads(out[: out.rindex("}") + 1])
    assert info["nodes"] == 1500 and info["edges"] == 4500 and len(info["sha256"]) == 64
    assert abs(sum(info["edge_share_by_kind"].values()) - 1) < 1e-9


def test_loader_draws_one_graph_per_seed(graph):
    d = load_dataset(SMALL, seed=3)
    assert d.sha256 == graph.sha256() and d.name == SMALL and d.num_classes == 10 and d.metric == "acc"
    assert np.array_equal(d.y, graph.y) and np.array_equal(d.topic, graph.topic)
    assert load_dataset(SMALL, seed=4).sha256 != d.sha256
    assert load_dataset(SMALL, synthetic={"seed": 3}, seed=9).sha256 == d.sha256      # a fixed graph on request
    with pytest.raises(ValueError, match="knobs in the name"):
        load_dataset(SMALL, synthetic={"noise": 0.4})


def test_too_many_edges_are_refused():
    with pytest.raises(ValueError, match="do not fit"):
        tag.generate("tag+nodes=60+degree=58+noise=0+community_size=30", seed=0)
