"""artifacts/tag: the builder's rules on made-up records, and the committed files against the committed records."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import tag_artifacts as ta  # noqa: E402
import tag_study  # noqa: E402
import tag_text  # noqa: E402

BUILT = (ta.OUT / "README.md").exists()
needs_artifacts = pytest.mark.skipif(not BUILT, reason="artifacts/tag is not built yet")


# ----------------------------------------------------------------------------- rules, on made-up numbers
def _rows(means, sd=0.5, n=10, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for m in means:
        base = rng.normal(80, 2, n) / 100
        out.append(ta.compare(dict(enumerate(base + (m + rng.normal(0, sd, n)) / 100)), dict(enumerate(base))))
    return ta.adjust(out)


def test_verdict_needs_the_adjusted_p_value():
    rows = _rows([3.0, -3.0, 0.05])
    assert [r["verdict"] for r in rows] == ["better", "worse", "no clear difference"]
    assert rows[0]["mean"] == pytest.approx(3.0, abs=0.7) and all(r["n"] == 10 for r in rows)
    # one borderline difference is a finding alone and none among fifty comparisons
    alone = _rows([0.45], sd=0.5, seed=3)[0]
    assert alone["p_t"] < 0.05 and alone["verdict"] == "better"
    many = ta.adjust([dict(alone)] + [dict(r) for r in _rows([0.0] * 49, seed=4)])
    assert many[0]["p_holm"] > many[0]["p_t"] and many[0]["verdict"] == "no clear difference"


def test_comparison_uses_only_seeds_that_both_have():
    d = ta.compare({0: 0.8, 1: 0.9, 2: 0.7}, {1: 0.8, 2: 0.65, 5: 0.1})
    assert d["n"] == 2 and d["mean"] == pytest.approx(7.5)
    lonely = ta.adjust([ta.compare({0: 0.8}, {0: 0.7})])[0]
    assert lonely["n"] == 1 and lonely["verdict"] == "no clear difference"      # one graph proves nothing


def test_losses_are_written_like_gains():
    rows = [{**r, "network": n, "level": x} for r, n, x in zip(_rows([3.0, -4.0]), ("sgc", "gcn"), (0.2, 0.4))]
    text = tag_text._gain_sentence("noise", {"gain": rows})
    assert "better in 1 of 2 comparisons, worse in 1" in text
    assert "largest gain is +" in text and "largest loss is −" in text and "GCN at 40% random edges" in text
    p = tag_study.protocol()
    versus = [{**r, "who": "nhdp", "level": x} for r, x in zip(_rows([3.0, -4.0, 0.0]), (0.0, 0.2, 0.4))]
    text = tag_text._versus_sentence(p, "noise", {"versus": versus}, "nhdp", "It")
    assert "above the best baseline at 0% random edges" in text and "below the best baseline at 20% random edges" in text
    assert "not clearly different at 40% random edges" in text


def test_levels_in_sentences():
    assert tag_text.say("noise", [0.0, 0.2, 0.4]) == "at 0%, 20% and 40% random edges"
    assert tag_text.say("labels", 1) == "with 1 label per class" and tag_text.say("labels", [1, 5]) == "with 1 and 5 labels per class"
    assert tag_text.say("topics", 16) == "with 160 topics" and tag_text.say("scale", 500000) == "at 500,000 nodes"
    assert tag_text.say("reference", "tag") == "on the reference graph" and tag_text.say("mixing", 3.0) == "at a0 = 3"
    assert tag_text.signed(-0.04) == "0.0" and tag_text.signed(-1.26) == "−1.3" and tag_text.signed(2) == "+2.0"


def _record(tag, seed, val, test, dataset="tag", **config):
    return {"key": f"{tag}-{dataset}-{seed}", "sweep": "t", "val": val, "test": test, "test_macro_f1": test,
            "config": {"tag": tag, "seed": seed, "dataset": dataset, "semi_per_class": 20, "depth": 2, **config}}


def test_scenario_takes_the_reference_runs_and_picks_by_validation(monkeypatch):
    p = tag_study.protocol()
    s = tag_study.scenario(p, "noise")
    rng = np.random.default_rng(0)
    runs = {"noise": [], "reference": []}
    # sgc+gate has the best validation accuracy, appnp+gate the best test accuracy: the choice must follow validation
    level = {"sgc+gate": (0.90, 0.85), "appnp+gate": (0.80, 0.95), "sgc": (0.70, 0.80), "appnp": (0.75, 0.70)}
    for tag, (val, test) in level.items():
        for seed in range(10):
            e = rng.normal(0, 0.002)
            runs["reference"].append(_record(tag, seed, val, test + e))
            runs["noise"].append(_record(tag, seed, val, test + e, dataset="tag+noise=0.4"))
    monkeypatch.setattr(ta, "runs_of", lambda name: tuple(runs.get(name, ())))
    chosen = {n: {"settings": {"gate_strength": 0.9}} for n in tag_study.GATED_NETWORKS}
    a = ta.analyse(p, chosen, s)
    assert {(r["arm"], r["level"]) for r in a["accuracy"]} == {(t, x) for t in level for x in (0.1, 0.4)}
    best = [r for r in a["versus"] if r["who"] == "best design"]
    assert {r["arm"] for r in best} == {"sgc+gate"} and {r["baseline"] for r in best} == {"appnp"}
    assert all(r["mean"] == pytest.approx(15, abs=0.3) and r["verdict"] == "better" for r in best)
    gain = {(r["network"], r["level"]): r["mean"] for r in a["gain"]}
    assert gain["sgc", 0.4] == pytest.approx(5, abs=0.3) and gain["appnp", 0.1] == pytest.approx(25, abs=0.3)


def test_the_control_is_compared_with_the_gate_in_the_same_network(monkeypatch):
    p, runs = tag_study.protocol(), {"noise": [], "reference": []}
    for tag, test in {"sgc+gate": 0.85, "sgc+cosine": 0.83, "sgc": 0.80, "gcn+gate": 0.80, "gcn+cosine": 0.84, "gcn": 0.79}.items():
        for seed in range(10):
            runs["noise"].append(_record(tag, seed, test, test + 1e-4 * (seed % 3), dataset="tag+noise=0.4"))
    monkeypatch.setattr(ta, "runs_of", lambda name: tuple(runs.get(name, ())))
    a = ta.analyse(p, {n: {"settings": {"gate_strength": 0.9}} for n in tag_study.GATED_NETWORKS}, tag_study.scenario(p, "noise"))
    assert {r["network"]: round(r["mean"], 1) for r in a["control"]} == {"sgc": 2.0, "gcn": -4.0}
    # the cosine gate is not the design: it belongs to the baselines and can be the best of them
    best = next(r for r in a["versus"] if r["who"] == "best design")
    assert best["arm"] == "sgc+gate" and best["baseline"] == "gcn+cosine" and best["mean"] == pytest.approx(1.0, abs=0.05)
    text = tag_text._control_sentence("noise", a)
    assert "better than the cosine similarity of the texts in" in text and "worse in" in text


def test_the_reference_graph_counts_once_in_the_totals():
    p = tag_study.protocol()
    row = lambda level: {"network": "sgc", "level": level, "mean": 1.0, "verdict": "better", "who": "best design"}  # noqa: E731
    a = lambda *levels: {k: [row(x) for x in levels] for k in ("gain", "control", "versus")}  # noqa: E731
    pool = tag_text.pooled(p, {"reference": a("tag"), "noise": a(0.0, 0.1, 0.4), "text": a(10.0, 50.0)})
    assert [(r["scenario"], r["level"]) for r in pool["gain"]] == [("reference", "tag"), ("noise", 0.0), ("noise", 0.4), ("text", 10.0)]


def test_a_result_section_replaces_only_what_lies_between_its_markers():
    doc = f"before\n{tag_text.START}\nold\n{tag_text.END}\nafter\n"
    assert tag_text.replace_section(doc, "new\n") == f"before\n{tag_text.START}\nnew\n{tag_text.END}\nafter\n"
    with pytest.raises(ValueError):
        tag_text.replace_section("a document without markers", "new")


def test_one_graph_cannot_have_two_fingerprints(monkeypatch):
    a, b = _record("x", 0, 1, 1), _record("y", 0, 1, 1)
    a["planted"], b["planted"] = {"sha256": "1" * 64}, {"sha256": "2" * 64}
    monkeypatch.setattr(ta, "runs_of", lambda name: (a, b))
    with pytest.raises(ValueError, match="different graphs"):
        ta.fingerprints("noise")


def test_csv_keeps_the_single_graphs():
    text = ta.to_csv([{"arm": "x", "mean": 80.123456789, "seeds": {0: 0.8, 3: 0.81}}, {"arm": "y", "mean": 1.0, "seeds": {0: 0.5}}])
    assert text.splitlines() == ["arm,mean,seed_0,seed_3", "x,80.1235,0.8,0.81", "y,1,0.5,"]


# ----------------------------------------------------------------------------- the committed artifacts
@pytest.fixture(scope="module")
def protocol():
    return tag_study.protocol()


@pytest.fixture(scope="module")
def chosen():
    return json.loads(tag_study.CHOSEN.read_text())["arms"]


@needs_artifacts
def test_committed_files_are_what_the_records_give(protocol, chosen):
    for name, text in ta.files(protocol, chosen).items():
        assert (ta.OUT / name).read_text() == text, name


@needs_artifacts
def test_the_results_in_the_documents_are_what_the_records_give(protocol, chosen):
    for name, text in ta.documents(protocol, chosen).items():
        assert (ROOT / name).read_text() == text, name


@needs_artifacts
def test_what_the_document_says_about_development_is_in_the_records():
    text = re.sub(r"\s+", " ", (ROOT / "docs" / "TAG.md").read_text())
    said = re.search(r"raised the share of same-class messages from (0\.\d\d) to (0\.\d\d)", text).groups()
    rows = [r["planted"] for r in ta.runs_of("development") if (r["config"]["tag"], r["config"]["dataset"]) == ("n-HDP", "tag")]
    assert len(rows) == 2
    assert said == tuple(f"{np.mean([r[k] for r in rows]):.2f}" for k in ("homophily", "homophily_gated"))


@needs_artifacts
def test_every_expected_run_is_there_or_listed_as_failed(protocol):
    import tomllib

    from nhdp_gnn.config import config_from_dict
    from nhdp_gnn.sweep import expand, select

    for name, sweeps in ta.sweeps_of(protocol).items():
        have = {(r["sweep"], r["key"]) for r in ta.runs_of(name) + ta.failures_of(name)}
        want = {(w, c.key()) for w in sweeps for c in
                select(expand(tomllib.loads((ROOT / "configs" / f"{w}.toml").read_text())))}
        assert have == want, name
        for r in ta.runs_of(name)[:: max(1, len(ta.runs_of(name)) // 20)]:
            assert config_from_dict(r["config"]).key() == r["key"]


@needs_artifacts
def test_records_carry_no_machine_path_and_the_same_graph_everywhere(protocol):
    seen = {}
    for name in ta.sweeps_of(protocol):
        for r in ta.runs_of(name):
            assert not re.search(r"/home/|/root|/tmp/", json.dumps(r)), (name, r["key"])
            sha = (r.get("planted") or {}).get("sha256")
            if sha:
                assert seen.setdefault((r["config"]["dataset"], r["config"]["seed"]), sha) == sha


@needs_artifacts
def test_stored_graphs_belong_to_the_runs(protocol):
    from nhdp_gnn.tag import generate, load

    for name, graph in ta.STORED.items():
        g = load(ta.OUT / name / f"{graph}-seed0.npz")
        assert g.seed == 0 and g.name == graph
        shas = {r["planted"]["sha256"] for r in ta.runs_of(name) if r["config"]["dataset"] == graph and r["config"]["seed"] == 0}
        assert shas == {g.sha256()}, name
    again = generate("tag+noise=0.4", 0)
    assert again.sha256() == load(ta.OUT / "noise" / "tag+noise=0.4-seed0.npz").sha256()


@needs_artifacts
def test_every_artifact_has_its_figure(protocol):
    for name in ta.sweeps_of(protocol):
        assert (ta.OUT / name / "README.md").exists(), name
        if name not in ("calibration", "development"):      # a table each
            assert (ta.OUT / name / "figure.png").stat().st_size > 20_000, name
