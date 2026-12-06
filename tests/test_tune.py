"""scripts/tune.py: the draws, the trial sweep, the selection on validation and the final sweep."""
import importlib.util
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("tune", ROOT / "scripts" / "tune.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


tune = _load()
PROTOCOL = tomllib.loads((ROOT / "configs" / "tuned.toml").read_text())


def test_a_trial_does_not_depend_on_the_budget_and_stays_in_its_space():
    space = PROTOCOL["space"]
    for k in range(5):
        assert tune.draw(space, 2026, k) == tune.draw(space, 2026, k)
    assert tune.draw(space, 2026, 0) != tune.draw(space, 2026, 1)
    for k in range(40):
        v = tune.draw(space, 2026, k)
        assert 0.001 <= v["lr"] <= 0.03 and 1e-6 <= v["weight_decay"] <= 0.01
        assert v["hidden"] in (32, 64, 128) and v["heads"] in (1, 2, 4, 8) and v["hidden"] % v["heads"] == 0
        assert 0 <= v["dropout"] <= 0.7 and v["residual"] in ("res", "initial") and v["topk"] in (2, 4, 8)


def test_the_committed_trial_sweep_is_the_plan_of_the_protocol(tmp_path):
    out = tmp_path / "search.toml"
    assert tune.main(["plan", str(ROOT / "configs" / "tuned.toml"), "--out", str(out)]) == 0
    committed = (ROOT / "configs" / "tuned_search.toml").read_text()
    assert out.read_text().split("\n", 2)[2] == committed.split("\n", 2)[2]   # the same apart from the header
    from nhdp_gnn.sweep import expand

    runs = expand(tomllib.loads(committed))
    grid = PROTOCOL["grid"]
    cells = len(grid["dataset"]) * len(grid["model"]) * len(grid["depth"])
    assert len(runs) == cells * PROTOCOL["trials"] and {r["seed"] for r in runs} == {0}
    per_model = {}
    for r in runs:
        per_model.setdefault(r["model"], set()).add(r["tag"])
    assert all(len(tags) == PROTOCOL["trials"] for tags in per_model.values())   # the same budget for every model


def _record(dataset, model, depth, trial, val, test, seed=0):
    return {"config": {"dataset": dataset, "model": model, "depth": depth, "tag": f"trial-{trial:02d}", "seed": seed},
            "val": val, "test": test}


def test_the_selection_uses_validation_only_breaks_ties_by_trial_and_lists_empty_cells():
    protocol = {**PROTOCOL, "trials": 3,
                "grid": {"dataset": ["cora"], "model": ["gat", "gcn"], "depth": [2]}}
    records = [_record("cora", "gat", 2, 1, 0.80, 0.99), _record("cora", "gat", 2, 2, 0.85, 0.10),
               _record("cora", "gat", 2, 3, 0.85, 0.95),                   # a tie with trial 2: the lower number wins
               _record("cora", "gat", 2, 1, 0.99, 0.99, seed=1),           # not a trial run: ignored
               _record("cora", "gat", 2, 9, 0.99, 0.99)]                   # not one of the 3 trials: ignored
    failures = [{"config": {"dataset": "cora", "model": "gcn", "depth": 2, "tag": "trial-01"},
                 "failure": {"reason": "memory"}}]
    chosen, missing, counts = tune.select(protocol, records, failures)
    assert chosen[("cora", "gat", 2)][0] == "trial-02" and chosen[("cora", "gat", 2)][2] == 0.85
    assert missing == [("cora", "gcn", 2)] and counts["failed"] == {("cora", "gcn", 2): 1}
    text = tune.final(protocol, chosen, "# header")
    from nhdp_gnn.sweep import expand

    runs = expand(tomllib.loads(text))
    assert len(runs) == len(PROTOCOL["final_seeds"]) and {r["model"] for r in runs} == {"gat"}
    values = tune.draw(protocol["space"], int(protocol["seed"]), 1)              # trial-02 is draw number 1
    assert all(r["lr"] == values["lr"] and r["tag"] == "tuned" for r in runs)
    # every final run saves its predictions; seed 0 also its weights, logits and stage outputs
    assert all(r["save_predictions"] is True and r["checkpoint_seeds"] == 1 for r in runs)


def test_the_final_seed_zero_run_is_the_chosen_trial_run():
    from nhdp_gnn.config import config_from_dict
    from nhdp_gnn.sweep import expand

    protocol = {**PROTOCOL, "trials": 2, "grid": {"dataset": ["cora"], "model": ["appnp"], "depth": [10]}}
    trial_runs = expand(tomllib.loads(tune.plan(protocol, "# h")))
    chosen, _, _ = tune.select(protocol, [_record("cora", "appnp", 10, 2, 0.7, 0.7)], [])
    final_runs = expand(tomllib.loads(tune.final(protocol, chosen, "# h")))
    trial = next(r for r in trial_runs if r["tag"] == "trial-02")
    zero = next(r for r in final_runs if r["seed"] == 0)
    for r in (trial, zero):
        r.pop("out_dir", None)
    assert config_from_dict(trial).key() == config_from_dict(zero).key()        # the tag is not part of the key
