"""The accuracy-communication study: the numbers docs/REPRODUCING.md quotes, recomputed from the committed records."""
import collections
import gzip
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
STUDY, REFERENCE = ROOT / "results" / "comm_study", ROOT / "results" / "comm_reference"
GRAPHS = ["cora", "citeseer", "pubmed", "photo", "computers"]
NAMES = ["Cora", "CiteSeer", "PubMed", "Photo", "Computers"]
PARTITIONS = ("random", "metis", "community")
ARMS = [("gcn-drop", "GCN, cut edges dropped"), ("gcn-halo", "GCN, halo exchanged"),
        ("gat-drop", "GAT, cut edges dropped"), ("gat-halo", "GAT, halo exchanged"),
        ("gcnii-drop", "GCNII, cut edges dropped"), ("gcnii-halo", "GCNII, halo exchanged"),
        ("nhdp", "n-HDP-GNN (gate from the n-HDP)"), ("nhdp-nogate", "n-HDP-GNN without the gate"),
        ("nhdp-louvain", "n-HDP-GNN with a hard Louvain gate")]

pytestmark = pytest.mark.skipif(not (STUDY / "runs.jsonl.gz").exists(), reason="comm_study not committed")


def _load(path):
    with gzip.open(path, "rt") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _mean(values):
    return sum(values) / len(values)


@pytest.fixture(scope="module")
def tables():
    acc, kib, ref = collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(list)
    for r in _load(STUDY / "runs.jsonl.gz"):
        c = r["config"]
        key = (c["dataset"], c["partition"], c["num_parts"], c["tag"])
        acc[key].append(100 * r["test"])
        kib[key].append(r["systems"]["bytes_per_step_sent_per_rank"] / 1024)
    for r in _load(REFERENCE / "runs.jsonl.gz"):
        ref[(r["config"]["dataset"], r["config"]["tag"])].append(100 * r["test"])

    def reftag(arm):
        return arm.split("-")[0] if arm.split("-")[0] in ("gcn", "gat", "gcnii") else arm

    def cell(arm, part):
        diffs = [_mean(acc[(d, part, 14, arm)]) - _mean(ref[(d, reftag(arm))]) for d in GRAPHS
                 if acc.get((d, part, 14, arm))]
        text = f"{_mean(diffs):+.2f} ({min(diffs):+.2f} to {max(diffs):+.2f})"
        return text if len(diffs) == len(GRAPHS) else text + f", {len(diffs)} graphs"

    rows = [f"| {label} | " + " | ".join(cell(arm, p) for p in PARTITIONS) + " |" for arm, label in ARMS]
    for d, name in zip(GRAPHS, NAMES):
        ratios = {p: [_mean(kib[(d, p, 14, m + "-halo")]) / _mean(kib[(d, p, 14, m + "-drop")])
                      for m in ("gcn", "gat", "gcnii")] for p in PARTITIONS}
        rows.append(f"| {name} | {_mean(kib[(d, 'metis', 14, 'gcn-drop')]):,.0f} | " +
                    " | ".join(f"{min(ratios[p]):.2f}-{max(ratios[p]):.2f}" for p in PARTITIONS) + " |")
    return rows


def test_the_records_are_complete_but_for_the_failures_they_list():
    study = json.loads((STUDY / "summary.json").read_text())
    reference = json.loads((REFERENCE / "summary.json").read_text())
    assert study["completed"] + study["failed"] == study["expected"] and study["missing"] == 0
    assert reference["completed"] == reference["expected"] == 90
    failed = _load(STUDY / "failures.jsonl.gz")
    assert len(failed) == study["failed"]


def test_reproducing_quotes_the_measured_tables(tables):
    text = (ROOT / "docs" / "REPRODUCING.md").read_text(encoding="utf-8")
    missing = [row for row in tables if row not in text]
    assert not missing, f"docs/REPRODUCING.md lacks or misquotes: {missing}"
