"""The tuned comparison: the numbers results/README.md, README.md and docs/REPRODUCING.md quote, recomputed from the
committed records (results/tuned_final, results/tuned_search, results/table2_full)."""
import collections
import csv
import gzip
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
DATASETS = [("cora", "Cora"), ("citeseer", "CiteSeer"), ("pubmed", "PubMed"), ("photo", "Photo")]
DEPTHS = (2, 10, 30)
NAMES = {"appnp": "APPNP", "arma": "ARMA", "dropedge": "DropEdge", "gat": "GAT", "gcn": "GCN", "gcnii": "GCNII",
         "graphunet": "Graph U-Net", "nhdp": "n-HDP-GNN", "pairnorm": "PairNorm", "sgc": "SGC"}

pytestmark = pytest.mark.skipif(not (RES / "tuned_final" / "runs.jsonl.gz").exists(), reason="tuned_final not committed")


def _load(path):
    with gzip.open(path, "rt") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _cells(runs, key="test"):
    out = collections.defaultdict(dict)
    for r in runs:
        c = r["config"]
        out[(c["dataset"], c["model"], int(c["depth"]))][int(c["seed"])] = 100 * r[key]
    return out


def _mean(d):
    return sum(d.values()) / len(d)


def facts() -> dict:
    tuned_runs = _load(RES / "tuned_final" / "runs.jsonl.gz")
    tuned, val = _cells(tuned_runs), _cells(tuned_runs, "val")
    shared = _cells(_load(RES / "table2_full" / "runs.jsonl.gz"))
    choices = json.loads((RES / "tuned_search" / "choices.json").read_text())
    models = sorted({k[1] for k in tuned})
    out = {"rows": []}
    for d, name in DATASETS:
        t, s, rank = [], [], []
        for dep in DEPTHS:
            common = [m for m in models if tuned.get((d, m, dep)) and shared.get((d, m, dep))]

            def place(cells):
                return 1 + sum(_mean(cells[(d, m, dep)]) > _mean(cells[(d, "nhdp", dep)]) for m in common if m != "nhdp")

            t.append(f"{_mean(tuned[(d, 'nhdp', dep)]):.2f}")
            s.append(f"{_mean(shared[(d, 'nhdp', dep)]):.2f}")
            rank.append(f"{place(tuned)} / {place(shared)} of {len(common)}")
        best = sorted(((_mean(tuned[(d, m, 30)]), m) for m in models if m != "nhdp" and tuned.get((d, m, 30))),
                      reverse=True)[:2]
        out["rows"].append(f"| {name} | {' / '.join(t)} | {' / '.join(s)} | {', '.join(rank)} | "
                           + ", ".join(f"{NAMES[m]} {v:.2f}" for v, m in best) + " |")
    gain = collections.defaultdict(list)
    for key, cells in tuned.items():
        if shared.get(key):
            gain[key[1]].append(_mean(cells) - _mean(shared[key]))
    order = sorted(gain, key=lambda m: -sum(gain[m]) / len(gain[m]))
    out["gain"] = ", ".join(f"{NAMES[m]} {sum(gain[m]) / len(gain[m]):+.2f}"
                            + ("" if len(gain[m]) == 12 else f" ({len(gain[m])} cells)") for m in order)
    paired = {(r["dataset"], r["model"], int(r["depth"])): r
              for r in csv.DictReader(open(RES / "tuned_final" / "paired_test.csv"))}
    out["depth30"] = "; ".join(
        f"{name} {float(paired[(d, 'appnp', 30)]['mean']):.2f} and {float(paired[(d, 'gcnii', 30)]['mean']):.2f}"
        for d, name in DATASETS)
    out["depth30_p"] = {float(paired[(d, m, 30)]["p_wilcoxon"]) for d, _ in DATASETS for m in ("appnp", "gcnii")}
    trials = [r for r in _load(RES / "tuned_search" / "runs.jsonl.gz")
              if r["config"]["dataset"] == "photo" and r["config"]["model"] == "nhdp" and int(r["config"]["depth"]) == 30]
    out["photo30_trials"] = (len(trials), f"{max(100 * r['val'] for r in trials):.2f}")
    out["photo30_final"] = sorted({f"{v:.2f}" for v in tuned[("photo", "nhdp", 30)].values()})
    same, diffs = 0, []
    for c in choices["chosen"]:
        v0 = val.get((c["dataset"], c["model"], c["depth"]), {}).get(0)
        if v0 is None:
            continue
        if abs(100 * c["val"] - v0) < 1e-9:
            same += 1
        else:
            diffs.append((abs(100 * c["val"] - v0), c, v0))
    worst = max(diffs, key=lambda x: x[0])
    out["repeat"] = (same, same + len(diffs), len(diffs), f"{worst[0]:.2f}", f"{100 * worst[1]['val']:.2f}", f"{worst[2]:.2f}",
                     worst[1]["dataset"], worst[1]["model"], worst[1]["depth"])
    summary = json.loads((RES / "tuned_final" / "summary.json").read_text())
    out["summary"] = (summary["expected"], summary["completed"], summary["failed"], summary["failed_by_reason"],
                      summary["missing"], len(choices["without_setting"]))
    return out


@pytest.fixture(scope="module")
def f():
    return facts()


def _flat(path):
    return " ".join(path.read_text(encoding="utf-8").split())


def test_results_readme_quotes_the_tuned_tables(f):
    text = (RES / "README.md").read_text(encoding="utf-8")
    missing = [row for row in f["rows"] if row not in text]
    assert not missing, f"results/README.md lacks or misquotes: {missing}"


def test_the_quoted_numbers_are_the_measured_ones(f):
    results, readme, repro = _flat(RES / "README.md"), _flat(ROOT / "README.md"), _flat(ROOT / "docs" / "REPRODUCING.md")
    assert f["gain"] in results and f["gain"] in repro
    assert f["depth30"] in results
    assert f["depth30_p"] == {0.001953125}
    assert f["photo30_trials"] == (20, "25.36") and f["photo30_final"] == ["25.38"]
    same, total, differ, worst, trial, final, *_ = f["repeat"]
    assert f"in {same} of the {total} cells" in results and f"{differ} it differs, by up to {worst} points" in results
    assert f"{trial} in the trial, {final} in the final run" in results
    expected, completed, failed, reasons, missing, without = f["summary"]
    assert (expected, completed, failed, missing, without) == (1130, 1121, 9, 0, 7) and reasons == {"time": 9}
    for text in (readme, repro):
        assert f"{completed:,} of {expected:,} runs" in text
