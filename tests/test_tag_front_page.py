"""The numbers of the README's table on the synthetic graphs, computed a second time from the raw records.

Nothing of scripts/tag_artifacts.py is used here: records, SciPy's paired t-test and a Holm correction of a few lines.
"""
import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
TAG = ROOT / "artifacts" / "tag"
NETWORKS = ("sgc", "appnp", "gcn", "gcnii")
SCENARIOS = ("noise", "mixing", "labels", "text", "imbalance", "communities", "topics", "depth", "scale")
pytestmark = pytest.mark.skipif(not (TAG / "README.md").exists(), reason="artifacts/tag is not built yet")
pytest.importorskip("scipy")


def records(name):
    with gzip.open(TAG / name / "runs.jsonl.gz", "rt") as f:
        return [json.loads(line) for line in f]


def verdicts(pairs):
    """'better', 'worse' or '' for each pair of samples, Holm-corrected over all of them."""
    from scipy.stats import ttest_rel

    p = np.array([ttest_rel(a, b).pvalue for a, b in pairs])
    out, open_ = [""] * len(pairs), True
    for rank, i in enumerate(np.argsort(p)):
        open_ = open_ and (len(p) - rank) * p[i] < 0.05
        if open_:
            out[i] = "better" if np.mean(pairs[i][0]) > np.mean(pairs[i][1]) else "worse"
    return out


def compare(other):
    """Every tuned network with the n-HDP gate against ``other``: (scenario, verdict), the reference graph once."""
    def level(r):
        c = r["config"]
        return c["dataset"], c["semi_per_class"], c["depth"] if r["scenario"] == "depth" else None

    reference = [{**r, "scenario": "reference"} for r in records("reference")]
    found = []
    for name in ("reference", *SCENARIOS):
        own = reference if name == "reference" else [{**r, "scenario": name} for r in records(name)]
        seeds = {r["config"]["seed"] for r in own}
        shared = [r for r in reference if r["config"]["seed"] in seeds] if name not in ("reference", "imbalance", "depth") else []
        cell = defaultdict(dict)
        for r in own + shared:
            score = r["test_macro_f1"] if name == "imbalance" else r["test"]      # as the plan says
            cell[level(r), r["config"]["tag"]][r["config"]["seed"]] = score
        keys, pairs = [], []
        for where in dict.fromkeys(k[0] for k in cell):
            for n in NETWORKS:
                a, b = cell.get((where, f"{n}+gate"), {}), cell.get((where, f"{n}{other}"), {})
                both = sorted(set(a) & set(b))
                if len(both) > 1:
                    keys.append(where)
                    pairs.append(([a[s] for s in both], [b[s] for s in both]))
        repeated = name != "reference" and ("tag", 20, None)
        found += [v for k, v in zip(keys, verdicts(pairs)) if k != repeated]
    return found


@pytest.mark.parametrize("other,row", [("", r"the gate added to a tuned SGC"), ("+cosine", r"the gate against the simplest alternative")])
def test_the_counts_for_the_tuned_networks_follow_from_the_records(other, row):
    line = next(x for x in (ROOT / "README.md").read_text(encoding="utf-8").splitlines() if re.match(rf"\| {row}", x))
    better, total, worse = map(int, re.search(r"better in (\d+) of (\d+) comparisons, worse in (\d+)", line).groups())
    found = Counter(compare(other))
    assert (found["better"], sum(found.values()), found["worse"]) == (better, total, worse)


def test_the_first_row_follows_from_the_records():
    cell = defaultdict(list)
    for r in records("probe"):
        c, p = r["config"], r["probe"]
        if c["tag"] == "n-HDP":
            cell[c["dataset"], c["semi_per_class"]].append((p["test"][-1][-1], p["test"][0][-1], p["gated"]["test"], p["plain"]["test"]))
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    gated, plain, best, best_plain = 100 * np.mean(cell["tag", 20], axis=0)
    assert f"**{plain:.0f}% without a gate, {gated:.0f}% with it**" in readme and f"| {best_plain:.1f}% without, {best:.1f}% with it;" in readme
    for column, row in ((0, "64 steps of message passing, no network"), (2, "the same at the best number of steps")):
        found = Counter(verdicts([(np.array(v)[:, column], np.array(v)[:, column + 1]) for v in cell.values()]))
        line = next(x for x in readme.splitlines() if x.startswith(f"| {row}"))
        assert f"better in {found['better']} of {len(cell)} kinds of graph, worse in {found['worse']}" in line


def test_the_counts_for_the_real_graphs_follow_from_the_records():
    cell = defaultdict(dict)
    for r in records("real"):
        c = r["config"]
        if c["model"] in NETWORKS:
            cell[r["sweep"], c["dataset"], c["depth"], c["tag"]][c["seed"]] = r["test"]

    def pairs(sweep, gate, other):
        found = []
        for (s, graph, depth, tag), a in cell.items():
            if s == sweep and tag.endswith(gate):
                b = cell[s, graph, depth, tag[:-len(gate)] + other]
                both = sorted(set(a) & set(b))
                found.append(([a[x] for x in both], [b[x] for x in both]))
        return found

    readme = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()
    clean = next(x for x in readme if x.startswith("| real graphs as they are"))
    noisy = next(x for x in readme if x.startswith("| the same real graphs with"))
    part, full = pairs("tag_real", "+gate 0.9", ""), pairs("tag_real", "+gate 1", "")
    v = verdicts(part + full)                                       # both strengths are one table
    a, b = Counter(v[:len(part)]), Counter(v[len(part):])
    assert f"better in {a['better']} of {len(part)} comparisons, worse in {a['worse']}, on average" in clean
    assert f"at full strength, as published, better in {b['better']}, worse in {b['worse']}" in clean
    none, cosine = pairs("tag_real_noise", "+gate", ""), pairs("tag_real_noise", "+gate", "+cosine")
    third = pairs("tag_real_noise", "+cosine", "")                  # the three tables of the noisy graphs are one family
    v = verdicts(none + cosine + third)
    a, b = Counter(v[:len(none)]), Counter(v[len(none):len(none) + len(cosine)])
    assert f"better in {a['better']} of {len(none)} comparisons, worse in {a['worse']}; on average" in noisy
    assert f"against the cosine gate better in {b['better']} of {len(cosine)} comparisons, worse in {b['worse']}" in noisy
