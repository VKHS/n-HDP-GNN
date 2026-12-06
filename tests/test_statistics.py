"""Statistics of the tables (nhdp_gnn.metrics, nhdp_gnn.report): paired differences, Holm adjustment, the seeds a
failure removes from a pair, and the split of the variance between split seeds and initialisation seeds."""
import math

import numpy as np
import pytest
from scipy import stats

from nhdp_gnn.metrics import holm, paired_difference, variance_components
from nhdp_gnn.report import aggregate, aggregate_failures, markdown_tables, paired_comparisons, variance_table


def test_paired_difference_by_hand():
    r = paired_difference([1.0, 2.0, 3.0, 4.0], [0.0, 0.0, 0.0, 0.0])
    sd = np.std([1, 2, 3, 4], ddof=1)
    assert r["n"] == 4 and r["mean"] == 2.5 and (r["wins"], r["ties"], r["losses"]) == (4, 0, 0)
    assert r["ci95"] == pytest.approx(stats.t.ppf(0.975, 3) * sd / 2)
    assert r["dz"] == pytest.approx(2.5 / sd)
    assert r["p_t"] == pytest.approx(stats.ttest_rel([1, 2, 3, 4], [0, 0, 0, 0]).pvalue)
    assert r["p_wilcoxon"] == pytest.approx(stats.wilcoxon([1, 2, 3, 4], [0, 0, 0, 0]).pvalue)


def test_paired_difference_leaves_undefined_quantities_undefined():
    same = paired_difference([1.0, 2.0], [0.0, 1.0])               # the differences do not vary
    assert same["mean"] == 1.0 and math.isnan(same["dz"]) and math.isnan(same["p_t"]) and same["wins"] == 2
    one = paired_difference([1.0], [0.5])
    assert one["mean"] == 0.5 and math.isnan(one["ci95"]) and math.isnan(one["p_t"])
    none = paired_difference([], [])
    assert none["n"] == 0 and math.isnan(none["mean"])


def test_holm_by_hand_keeps_order_and_skips_nan():
    adj = holm([0.01, 0.04, 0.03, float("nan"), 0.005])
    # m = 4: 4 x 0.005 = 0.02; 3 x 0.01 = 0.03; 2 x 0.03 = 0.06; 1 x 0.04 = 0.04, raised to 0.06 (monotone)
    assert adj[:3] == pytest.approx([0.03, 0.06, 0.06]) and math.isnan(adj[3]) and adj[4] == pytest.approx(0.02)
    assert holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])
    assert holm([]) == []


def test_variance_components_recover_a_planted_design():
    rng = np.random.default_rng(7)
    a, b = rng.normal(0, 2.0, 60), rng.normal(0, 1.0, 60)
    values = {(i, j): 10 + a[i] + b[j] + rng.normal(0, 0.5) for i in range(60) for j in range(60)}
    vc = variance_components(values)
    assert vc["n_split"] == vc["n_init"] == 60 and not vc["truncated"]
    assert vc["split"] == pytest.approx(np.var(a, ddof=1), rel=0.05)
    assert vc["init"] == pytest.approx(np.var(b, ddof=1), rel=0.05)
    assert vc["residual"] == pytest.approx(0.25, rel=0.1)
    assert sum(vc["shares"].values()) == pytest.approx(1.0)


def test_variance_components_use_a_complete_grid_and_say_what_they_dropped():
    values = {(i, j): float(i + 2 * j) for i in range(4) for j in range(5)}
    del values[(2, 3)]
    vc = variance_components(values)
    assert (vc["n_split"], vc["n_init"]) == (4, 4) and vc["dropped"] == {"split": [], "init": [3]}
    flat = variance_components({(i, j): 1.0 + 0.01 * ((i * 7 + j * 3) % 5) for i in range(5) for j in range(5)})
    assert all(flat[k] >= 0 for k in ("split", "init", "residual"))


def _records(values, failed=()):
    out = [{"config": {"dataset": "cora", "model": m, "depth": d, "seed": s}, "test": v}
           for (m, d, s), v in values.items()]
    fails = [{"config": {"dataset": "cora", "model": m, "depth": d, "seed": s}, "failure": {"reason": r}}
             for m, d, s, r in failed]
    return out, fails


def test_paired_comparisons_pair_by_seed_adjust_over_the_table_and_list_lost_seeds():
    vals = {}
    for s in range(10):
        vals[("nhdp", 2, s)] = 0.80 + 0.01 * s
        vals[("gcn", 2, s)] = 0.78 + 0.01 * s + 0.001 * (s % 3)
        vals[("nhdp", 30, s)] = 0.70 + 0.01 * s
        if s < 7:                                           # GCN lost three seeds at depth 30
            vals[("gcn", 30, s)] = 0.60 + 0.012 * s
    results, fails = _records(vals, [("gcn", 30, s, "memory") for s in (7, 8, 9)])
    table = aggregate(results, ["model"], ["depth"], ["dataset"], "test")
    bad = aggregate_failures(fails, ["model"], ["depth"], ["dataset"])
    comps = paired_comparisons(table, "nhdp", 100.0, bad)
    assert [(c["row"], c["col"]) for c in comps] == [(("gcn",), (2,)), (("gcn",), (30,))]
    shallow, deep = comps
    # gcn - nhdp = -0.02 + 0.001 (s mod 3), whose mean over seeds 0-9 is -0.0191
    assert shallow["n"] == 10 and shallow["mean"] == pytest.approx(-1.91) and shallow["losses"] == 10
    assert deep["n"] == 7 and deep["only_ref"] == 3 and deep["failed_row"] == {"memory": 3}
    # nhdp's mean over the 7 paired seeds (0.73) against all 10 (0.745): -1.5 points
    assert deep["shift_ref"] == pytest.approx(-1.5) and deep["shift_row"] == 0.0
    raw = [c["p_t"] for c in comps]
    assert [c["p_holm"] for c in comps] == pytest.approx(holm(raw))
    text = markdown_tables(table, ["model"], ["depth"], ["dataset"], "test", "nhdp", 100.0, bad)
    assert "Paired comparison with nhdp" in text and "Holm-adjusted over the 2 comparisons" in text
    assert "‡" in text and "| cora | gcn | 30 | 7 | 0 | 3 | 3 memory; - | +0.00 | -1.50 |" in text


def test_variance_table_reads_split_seed_and_cpu_model():
    rng = np.random.default_rng(3)
    results = []
    for split in range(4):
        for seed in range(4):
            cpu = "CPU A" if (split + seed) % 2 else "CPU B"
            results.append({"config": {"dataset": "cora", "model": "gcn", "depth": 2, "seed": seed, "split_seed": split},
                            "test": 0.8 + 0.02 * split + 0.005 * seed + rng.normal(0, 0.002),
                            "environment": {"cpu_model": cpu}})
    text = variance_table(results, "test", ("dataset", "model", "depth"))
    row = next(line for line in text.splitlines() if line.startswith("| cora / gcn / 2"))
    cells = [c.strip() for c in row.strip("|").split("|")]
    assert cells[1] == "4 x 4" and cells[6] == "2" and cells[7]
    assert int(cells[3].rstrip("%")) > int(cells[4].rstrip("%"))          # the split dominates the planted design


def test_split_seed_changes_only_the_split_and_keeps_earlier_keys():
    from nhdp_gnn.config import RunConfig
    from nhdp_gnn.splits import split_for

    class Data:
        y = np.repeat(np.arange(3), 20)
        official_split = public_split = None

    a = split_for(RunConfig(regime="full", seed=1), Data)
    b = split_for(RunConfig(regime="full", seed=1, split_seed=1), Data)
    c = split_for(RunConfig(regime="full", seed=1, split_seed=2), Data)
    assert all(np.array_equal(x, y) for x, y in zip(a, b)) and not np.array_equal(a[0], c[0])
    assert RunConfig(seed=1).key() == RunConfig(seed=1, split_seed=-1).key() != RunConfig(seed=1, split_seed=2).key()


def test_the_variance_sweep_gets_its_own_table(tmp_path):
    import importlib.util
    import json
    import sys
    import tomllib
    from dataclasses import asdict
    from pathlib import Path

    from nhdp_gnn.sweep import expand, select

    root = Path(__file__).resolve().parents[1]
    spec_text = (root / "configs" / "variance.toml").read_text()
    spec = tomllib.loads(spec_text)
    runs = tmp_path / "runs"
    runs.mkdir()
    rng = np.random.default_rng(0)
    for cfg in select(expand(spec)):
        rec = {"key": cfg.key(), "config": asdict(cfg), "environment": {"cpu_model": "CPU A"},
               "test": 0.8 + 0.01 * cfg.split_seed + 0.002 * cfg.seed + rng.normal(0, 0.001)}
        (runs / f"{cfg.key()}.json").write_text(json.dumps(rec))
    module_spec = importlib.util.spec_from_file_location("make_tables", root / "scripts" / "make_tables.py")
    make_tables = importlib.util.module_from_spec(module_spec)
    sys.modules["make_tables"] = make_tables
    module_spec.loader.exec_module(make_tables)
    make_tables.main([str(root / "configs" / "variance.toml"), "--runs", str(runs), "--out", str(tmp_path / "out")])
    readme = (tmp_path / "out" / "README.md").read_text()
    assert "400 runs expected, 400 completed" in readme and "where the variance comes from" in readme
    assert readme.count("| 5 x 5 |") == 16                       # 2 datasets x 4 models x 2 depths
