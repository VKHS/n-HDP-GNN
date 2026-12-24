#!/usr/bin/env python
"""The artifacts of the study on synthetic text-attributed graphs (artifacts/tag/), built from the run records.

    python scripts/tag_artifacts.py collect --from DIR    # records of the sweeps -> artifacts/tag/<scenario>/runs.jsonl.gz
    python scripts/tag_artifacts.py graphs                # one graph per scenario and the fingerprints of all graphs
    python scripts/tag_artifacts.py build                 # tables, comparisons, numbers.json and the READMEs
    python scripts/tag_artifacts.py check                 # the committed files are what the records give

``DIR`` holds one folder per sweep with ``runs.jsonl.gz`` and ``failures.jsonl.gz``, as the reproduce workflow writes
them (``results/tag_noise/``, ...).  Everything after ``collect`` reads only what is committed, so anyone can rebuild
the tables and texts, and the tests do.  No number in a README is typed by hand: the sentences are filled from the
comparisons, and "better" or "worse" needs a Holm-adjusted p-value below 0.05 (docs/TAG.md, section 6).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import tag_study  # noqa: E402
from nhdp_gnn.metrics import holm, mean_ci, paired_difference  # noqa: E402
from nhdp_gnn.tag import parse_name  # noqa: E402

OUT = ROOT / "artifacts" / "tag"
NETWORKS = {"sgc": "SGC", "appnp": "APPNP", "gcn": "GCN", "gcnii": "GCNII"}
ALPHA = 0.05
# the sweeps behind every artifact; the first one gives the folder its name
SWEEPS = {"calibration": ["tag_calibration"], "tuning": ["tag_tuning"], "development": ["tag_development"],
          "probe": ["tag_probe", "tag_probe_labels"], "design": ["tag_design"],
          "auxiliary": ["tag_auxiliary", "tag_auxiliary_large"],
          "machines": ["tag_machines", "tag_machines_random", "tag_machines_one"],
          "real": ["tag_real", "tag_real_probe", "tag_real_noise", "tag_real_noise_probe"]}
# the graph of a scenario that is stored as a file (seed 0); the others are drawn again by their name
STORED = {"reference": "tag", "noise": "tag+noise=0.4", "mixing": "tag+a0=3", "text": "tag+words=10",
          "imbalance": "tag+imbalance=30", "communities": "tag+community_size=1000",
          "topics": "tag+topics_per_class=16", "scale": "tag+nodes=200000"}


def sweeps_of(p: dict) -> dict[str, list[str]]:
    return {**{s["name"]: [f"tag_{s['name']}"] + ([f"tag_{s['name']}_large"] if "large" in s else [])
               for s in p["scenario"]}, **SWEEPS}


# ----------------------------------------------------------------------------- records
def read_lines(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with gzip.open(path, "rt") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_lines(path: Path, records) -> None:
    """One JSON object per line, sorted by key; no timestamp in the gzip header, so equal records give equal bytes."""
    text = "".join(json.dumps(r, sort_keys=True) + "\n" for r in sorted(records, key=lambda r: (r["key"], r["sweep"])))
    with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as fh:
        fh.write(text.encode())


def collect(p: dict, source: Path) -> None:
    for name, sweeps in sweeps_of(p).items():
        runs, failures = [], []
        for sweep in sweeps:
            folder = next((d for d in (source / sweep, source / "results" / sweep) if d.exists()), None)
            if folder is None:
                print(f"{name}: no records of {sweep}")
                continue
            runs += [{**r, "sweep": sweep} for r in read_lines(folder / "runs.jsonl.gz")]
            failures += [{**r, "sweep": sweep} for r in read_lines(folder / "failures.jsonl.gz")]
        if runs or failures:
            (OUT / name).mkdir(parents=True, exist_ok=True)
            write_lines(OUT / name / "runs.jsonl.gz", runs)
            if failures:
                write_lines(OUT / name / "failures.jsonl.gz", failures)
            print(f"{name}: {len(runs)} runs, {len(failures)} failures, "
                  f"{(OUT / name / 'runs.jsonl.gz').stat().st_size / 1e3:.0f} kB")


@lru_cache(maxsize=None)
def runs_of(name: str) -> tuple:
    return tuple(read_lines(OUT / name / "runs.jsonl.gz"))


@lru_cache(maxsize=None)
def failures_of(name: str) -> tuple:
    return tuple(read_lines(OUT / name / "failures.jsonl.gz"))


# ----------------------------------------------------------------------------- cells
def value(r: dict, metric: str) -> float:
    for part in metric.split("."):
        r = r[part]
    return float(r)


def level_of(s: dict, config: dict):
    if s["field"] != "dataset":
        return config[s["field"]]
    return getattr(parse_name(config["dataset"]), s["knob"]) if "knob" in s else config["dataset"]


def levels(s: dict) -> list:
    out = list(s["levels"])
    if "reference" in s:
        out = sorted(out + [s["reference"]])
    return out


def scenario_cells(p: dict, chosen: dict, s: dict) -> dict:
    """{(arm, level): {seed: record}} of a scenario, with the reference runs at the reference level."""
    cells = defaultdict(dict)
    seeds = set(s.get("seeds", p["seeds"]["final"]))
    for r in runs_of(s["name"]):
        cells[r["config"]["tag"], level_of(s, r["config"])][r["config"]["seed"]] = r
    if "reference" in s:
        for r in runs_of("reference"):
            if r["config"]["seed"] in seeds and "only" not in tag_study.arm(p, r["config"]["tag"]):
                cells[r["config"]["tag"], s["reference"]][r["config"]["seed"]] = r
    if s.get("full_strength"):                   # an arm whose chosen strength is 1 is its own full-strength version
        for n in tag_study.GATED_NETWORKS:
            if chosen[n]["settings"]["gate_strength"] == 1.0:
                for lv in levels(s):
                    cells[f"{n} b=1", lv] = cells[n, lv]
    return cells


def series(cell: dict, metric: str) -> dict:
    return {seed: value(r, metric) for seed, r in cell.items()}


def compare(a: dict, b: dict) -> dict:
    """a - b in points over the seeds both have."""
    seeds = sorted(set(a) & set(b))
    d = paired_difference([a[s] for s in seeds], [b[s] for s in seeds])
    for k in ("mean", "ci95"):
        d[k] *= 100.0
    return d


def adjust(rows: list[dict]) -> list[dict]:
    for row, q in zip(rows, holm([r["p_t"] for r in rows])):
        row["p_holm"] = q
        row["verdict"] = ("better" if row["mean"] > 0 else "worse") if q < ALPHA else "no clear difference"
    return rows


def label(p: dict, name: str) -> str:
    if name.endswith(" parts"):
        return tag_study.arm(p, name.split(" ")[0])["label"] + f", in {name.split(' ')[1]} parts"
    base, _, rest = name.partition(" b=1")
    return tag_study.arm(p, base)["label"] + (" (published strength)" if name.endswith("b=1") else "")


# ----------------------------------------------------------------------------- one scenario
def analyse(p: dict, chosen: dict, s: dict) -> dict:
    """Every table of a scenario as lists of rows (plain dictionaries)."""
    metric = s.get("metric", "test")
    cells = scenario_cells(p, chosen, s)
    lv = levels(s)
    arms = [n for n in dict.fromkeys(a["name"] for a in p["arm"]) if any((n, x) in cells for x in lv)]
    arms += [f"{n} b=1" for n in tag_study.GATED_NETWORKS if any((f"{n} b=1", x) in cells for x in lv)]
    if "parts" in s and any((s["parts"]["name"], x) in cells for x in lv):
        arms.insert(arms.index(s["parts"]["arm"]) + 1, s["parts"]["name"])
    accuracy = []
    for a in arms:
        for x in lv:
            c = cells.get((a, x), {})
            if c:
                m, h = mean_ci([value(r, metric) for r in c.values()])
                v, _ = mean_ci([r["val"] for r in c.values()])
                accuracy.append({"arm": a, "level": x, "n": len(c), "mean": 100 * m, "ci95": 100 * h, "val": 100 * v,
                                 "seeds": {k: value(c[k], metric) for k in sorted(c)}})
    gain = adjust([{"network": n, "level": x, **compare(series(cells[f"{n}+gate", x], metric),
                                                        series(cells[n, x], metric))}
                   for n in NETWORKS for x in lv if cells.get((f"{n}+gate", x)) and cells.get((n, x))])
    control = adjust([{"network": n, "level": x, **compare(series(cells[f"{n}+gate", x], metric),
                                                           series(cells[f"{n}+cosine", x], metric))}
                      for n in NETWORKS for x in lv if cells.get((f"{n}+gate", x)) and cells.get((f"{n}+cosine", x))])
    group = {a["name"]: a["group"] for a in p["arm"]}
    best = {}
    for x in lv:
        for g in ("design", "baseline"):
            rows = [r for r in accuracy if r["level"] == x and group.get(r["arm"]) == g]
            if rows:
                best[g, x] = max(rows, key=lambda r: r["val"])["arm"]
    versus = []
    for x in lv:
        if ("baseline", x) not in best:
            continue
        b = best["baseline", x]
        for who in ("best design", "nhdp", "nhdp-published"):
            a = best.get(("design", x)) if who == "best design" else who
            if cells.get((a, x)):
                versus.append({"who": who, "level": x, "arm": a, "baseline": b,
                               **compare(series(cells[a, x], metric), series(cells[b, x], metric))})
    adjust(versus)
    gate = []
    for x in lv:
        c = cells.get(("nhdp-published", x), {})
        if c:
            row = {"level": x, "n": len(c)}
            for k in ("homophily", "homophily_gated", "gate_same_class", "gate_cross_class", "gate_auc", "atoms_90",
                      "nmi_topic", "purity_class"):
                row[k] = mean_ci([r["planted"][k] for r in c.values()])[0]
            gate.append(row)
    out = {"metric": metric, "levels": lv, "arms": arms, "accuracy": accuracy, "gain": gain, "control": control,
           "versus": versus, "gate": gate}
    if s.get("full_strength"):
        out["smoothing"] = smoothing(p, cells, arms, lv, metric)
    if s["name"] == "scale":
        out["cost"] = cost(cells, arms, lv)
    return out


def smoothing(p, cells, arms, lv, metric) -> dict:
    """Accuracy lost from the shallowest to the deepest network, and what the published gate changes in that loss."""
    lo, hi = min(lv), max(lv)
    loss = []
    for a in arms:
        if cells.get((a, lo)) and cells.get((a, hi)):
            loss.append({"arm": a, **compare(series(cells[a, hi], metric), series(cells[a, lo], metric))})
    adjust(loss)
    rescue = []
    for n in NETWORKS:
        for x in lv:
            a, b = cells.get((f"{n}+gate b=1", x)), cells.get((n, x))
            if a and b:
                rescue.append({"network": n, "level": x, **compare(series(a, metric), series(b, metric))})
    return {"from": lo, "to": hi, "loss": loss, "rescue": adjust(rescue)}


def cost(cells, arms, lv) -> list[dict]:
    rows = []
    for a in arms:
        for x in lv:
            c = cells.get((a, x), {})
            if c:
                rows.append({"arm": a, "level": x, "n": len(c),
                             "epoch_s": mean_ci([r["timings"]["epoch_s_mean"] for r in c.values()])[0],
                             "train_s": mean_ci([r["timings"]["train_s"] for r in c.values()])[0],
                             "stages_s": mean_ci([r["timings"]["stages_s"] for r in c.values()])[0],
                             "peak_rss_mb": mean_ci([r["peak_rss_mb"] for r in c.values()])[0]})
    return rows


# ----------------------------------------------------------------------------- the gate alone
def analyse_probe(p: dict) -> dict:
    """The probe sweeps: per graph, labels and assignment the accuracy grid (strength x steps) and its summary."""
    import numpy as np

    cells = defaultdict(dict)
    for r in runs_of("probe"):
        c = r["config"]
        cells[c["dataset"], c["semi_per_class"], c["tag"]][c["seed"]] = r
    grids, rows = [], []
    order = {v["name"]: i for i, v in enumerate(p["probe"]["variant"])}
    for (d, k, tag), c in sorted(cells.items(), key=lambda t: (t[0][0], t[0][1], order.get(t[0][2], 99))):
        seeds = sorted(c)
        first = c[seeds[0]]["probe"]
        grid = np.array([c[s]["probe"]["test"] for s in seeds])
        grids.append({"dataset": d, "labels": k, "gate": tag, "n": len(seeds), "steps": first["steps"],
                      "strengths": first["strengths"], "test": (100 * grid.mean(0)).round(4).tolist(),
                      "oracle": (100 * np.mean([c[s]["probe"]["oracle_test"] for s in seeds], 0)).round(4).tolist(),
                      "text": round(100 * float(np.mean([c[s]["probe"]["text_test"] for s in seeds])), 4)})
        gated = {s: c[s]["probe"]["gated"]["test"] for s in seeds}
        plain = {s: c[s]["probe"]["plain"]["test"] for s in seeds}
        deep_gate = {s: c[s]["probe"]["test"][-1][-1] for s in seeds}
        deep_plain = {s: c[s]["probe"]["test"][0][-1] for s in seeds}
        base = {"dataset": d, "labels": k, "gate": tag}
        for what, a, b in (("best", gated, plain), ("64 steps", deep_gate, deep_plain)):
            rows.append({**base, "what": what, "with": 100 * mean_ci(list(a.values()))[0],
                         "without": 100 * mean_ci(list(b.values()))[0], **compare(a, b)})
        planted = [c[s]["planted"] for s in seeds]
        rows[-2].update({m: mean_ci([q[m] for q in planted])[0] for m in ("homophily", "homophily_gated", "gate_auc")})
    adjust(rows)
    against = []                                 # the n-HDP gate against the other gates, on the same graphs
    for (d, k, tag), c in sorted(cells.items()):
        full = cells.get((d, k, "n-HDP"))
        if tag == "n-HDP" or not full:
            continue
        for what, pick in (("best", lambda r: r["probe"]["gated"]["test"]), ("64 steps", lambda r: r["probe"]["test"][-1][-1])):
            against.append({"dataset": d, "labels": k, "other": tag, "what": what,
                            **compare({s: pick(r) for s, r in full.items()}, {s: pick(r) for s, r in c.items()})})
    return {"grids": grids, "gain": rows, "against": adjust(against)}


# ----------------------------------------------------------------------------- the search: the gate at equal settings
def analyse_tuning(p: dict) -> dict:
    """Every trial of the four networks with the gate minus the trial of the same network without it.  The two share
    every setting, so the pairs show whether what the gate does depends on the setting.  Validation accuracy, the
    mean over the tuning graphs."""
    val = defaultdict(dict)
    for r in runs_of("tuning"):
        val[r["config"]["tag"]][r["config"]["seed"]] = r
    seeds = p["seeds"]["tuning"]
    rows = []
    for n in NETWORKS:
        a, b = tag_study.arm(p, f"{n}+gate"), tag_study.arm(p, n)
        for k in range(int(p["tuning"]["trials"])):
            x, y = val.get(tag_study.trial_name(a, k), {}), val.get(tag_study.trial_name(b, k), {})
            if set(x) == set(y) == set(seeds):
                c = x[seeds[0]]["config"]
                with_, without = (100 * float(sum(t[s]["val"] for s in seeds)) / len(seeds) for t in (x, y))
                rows.append({"network": n, "trial": k + 1, "depth": c["depth"], "gate_strength": c["gate_strength"],
                             "lr": c["lr"], "with": with_, "without": without, "mean": with_ - without})
    groups = []
    for n in NETWORKS:
        for d in p["tuning"]["depth"]:
            v = [r for r in rows if r["network"] == n and r["depth"] == d]
            if v:
                groups.append({"network": n, "depth": d, "trials": len(v), "higher": sum(r["mean"] > 0 for r in v),
                               "median": float(sorted(r["mean"] for r in v)[len(v) // 2] if len(v) % 2 else
                                               sum(sorted(r["mean"] for r in v)[len(v) // 2 - 1: len(v) // 2 + 1]) / 2)})
    return {"rows": rows, "groups": groups}


# ----------------------------------------------------------------------------- the design, the machines, real graphs
def analyse_design(p: dict) -> dict:
    cells = defaultdict(dict)
    for r in runs_of("design"):
        cells[r["config"]["tag"], r["config"]["dataset"]][r["config"]["seed"]] = r
    rows, accuracy = [], []
    for d in p["design"]["graphs"]:
        full = series(cells["full", d], "test")
        for v in p["design"]["variant"]:
            c = cells.get((v["name"], d), {})
            if not c:
                continue
            m, h = mean_ci([r["test"] for r in c.values()])
            accuracy.append({"variant": v["name"], "label": v["label"], "dataset": d, "n": len(c), "mean": 100 * m,
                             "ci95": 100 * h})
            if v["name"] != "full":
                rows.append({"variant": v["name"], "label": v["label"], "dataset": d,
                             **compare(series(c, "test"), full)})
    return {"accuracy": accuracy, "against": adjust(rows)}


def analyse_machines(p: dict, chosen: dict) -> dict:
    cells = defaultdict(dict)
    for r in runs_of("machines"):
        c = r["config"]
        cells[c["tag"], c["partition"], c["num_parts"]][c["seed"]] = r
    # one machine: the same code and settings; it has no cut edges to exchange, so the runs that drop them serve both
    order, base = [a["name"] for a in p["machines"]["arms"]], p["machines"]["baseline"]
    one = {n: cells.get((n.rsplit(" ", 1)[0] + " drop", "community", base), {}) for n in order}
    rows = []
    for (tag, partition, parts), c in sorted(cells.items(), key=lambda t: (t[0][1], order.index(t[0][0]), t[0][2])):
        m, h = mean_ci([r["test"] for r in c.values()])
        sysm = [r["systems"] for r in c.values()]
        rows.append({"arm": tag, "partition": partition, "parts": parts, "n": len(c), "test": 100 * m, "ci95": 100 * h,
                     "cut_share": mean_ci([x["rho"] for x in sysm])[0],
                     "kib_per_step": mean_ci([x["bytes_per_step_sent_per_rank"] / 1024 for x in sysm])[0],
                     **({f"vs_one_{k}": v for k, v in compare(series(c, "test"), series(one[tag], "test")).items()
                         if k in ("mean", "ci95", "p_t", "n")} if parts != base else {})})
    against = [r for r in rows if r["parts"] != base]
    for row, q in zip(against, holm([r["vs_one_p_t"] for r in against])):
        row["vs_one_p_holm"] = q
        row["vs_one_verdict"] = "no clear difference" if q >= ALPHA else "better" if row["vs_one_mean"] > 0 else "worse"
    drop_halo = []
    for net in ("gcn", "gcnii"):
        for parts in p["machines"]["parts"]:
            for other in (f"{net} drop", f"{net}+gate drop"):
                a, b = cells.get((other, "community", parts)), cells.get((f"{net} halo", "community", parts))
                if a and b:
                    drop_halo.append({"network": net, "parts": parts, "arm": other,
                                      **compare(series(a, "test"), series(b, "test"))})
    return {"rows": rows, "drop_vs_halo": adjust(drop_halo)}


def analyse_auxiliary(p: dict) -> dict:
    """The published network without its auxiliary task against the same network with it: on the graphs of `design` in one
    piece, and on large graphs in 8 parts, where the runs with the task are those of `scale`."""
    parts = next(s for s in p["scenario"] if s["name"] == "scale")["parts"]["name"]
    cells = {"with": defaultdict(dict), "without": defaultdict(dict)}
    for name, tag, task in (("design", "full", "with"), ("scale", parts, "with"), ("auxiliary", "no auxiliary task", "without")):
        for r in runs_of(name):
            if r["config"]["tag"] == tag:
                cells[task][r["config"]["dataset"]][r["config"]["seed"]] = r
    rows, cost = [], []
    for d in [*p["design"]["graphs"], *(f"tag+nodes={n}" for n in p["auxiliary"]["sizes"])]:
        a, b = cells["without"].get(d), cells["with"].get(d)
        for task, c in (("with", b), ("without", a)):
            if c:
                mean = lambda f: mean_ci([f(r) for r in c.values()])[0]  # noqa: B023, E731
                cost.append({"dataset": d, "task": task, "n": len(c), "test": 100 * mean(lambda r: r["test"]),
                             "epoch_s": mean(lambda r: r["timings"]["epoch_s_mean"]), "train_s": mean(lambda r: r["timings"]["train_s"]),
                             "peak_rss_mb": mean(lambda r: r["peak_rss_mb"])})
        if a and b and len(set(a) & set(b)) > 1:
            rows.append({"dataset": d, **compare(series(a, "test"), series(b, "test"))})
    return {"against": adjust(rows), "cost": cost}


def analyse_real(p: dict) -> dict:
    """The gate on the four real graphs: in trained networks, alone, and with random edges added."""
    by_sweep = defaultdict(list)
    for r in runs_of("real"):
        by_sweep[r["sweep"]].append(r)
    cells = defaultdict(dict)
    for r in by_sweep["tag_real"]:
        c = r["config"]
        cells[c["tag"], c["dataset"], c["depth"]][c["seed"]] = r
    accuracy, rows = [], []
    for d in p["real"]["datasets"]:
        for depth in p["real"]["depths"]:
            for m in p["real"]["models"]:
                plain = cells.get((m, d, depth))
                for tag in [m] + [f"{m}+gate {b:g}" for b in p["real"]["strengths"]]:
                    c = cells.get((tag, d, depth))
                    if not c:
                        continue
                    mean, h = mean_ci([r["test"] for r in c.values()])
                    accuracy.append({"arm": tag, "dataset": d, "depth": depth, "n": len(c), "mean": 100 * mean,
                                     "ci95": 100 * h})
                    if tag != m and plain:
                        rows.append({"network": m, "strength": float(tag.rsplit(" ", 1)[1]), "dataset": d,
                                     "depth": depth, **compare(series(c, "test"), series(plain, "test"))})
    return {"accuracy": accuracy, "gain": adjust(rows), "alone": _alone(p, by_sweep["tag_real_probe"]),
            "noise": _noise(p, by_sweep["tag_real_noise"]), "noise_alone": _alone(p, by_sweep["tag_real_noise_probe"])}


def _alone(p: dict, records) -> list[dict]:
    """The probe on real graphs: per graph and gate, the gate against no gate at the best depth and after 64 steps."""
    cells = defaultdict(dict)
    for r in records:
        cells[r["config"]["dataset"], r["config"]["tag"]][r["config"]["seed"]] = r
    order = [v["name"] for v in p["real"]["probe"]["variant"]]
    rows = []
    for (d, tag), c in sorted(cells.items(), key=lambda t: (p["real"]["datasets"].index(t[0][0].split("+")[0]), t[0][0], order.index(t[0][1]))):
        for what, a, b in (("best", lambda r: r["probe"]["gated"]["test"], lambda r: r["probe"]["plain"]["test"]),
                           ("64 steps", lambda r: r["probe"]["test"][-1][-1], lambda r: r["probe"]["test"][0][-1])):
            x, y = {s: a(r) for s, r in c.items()}, {s: b(r) for s, r in c.items()}
            rows.append({"dataset": d, "gate": tag, "what": what, "with": 100 * mean_ci(list(x.values()))[0],
                         "without": 100 * mean_ci(list(y.values()))[0], **compare(x, y),
                         **{k: mean_ci([r["by_class"][k] for r in c.values()])[0]
                            for k in ("homophily", "homophily_gated", "gate_same_class", "gate_cross_class", "gate_auc")}})
    return adjust(rows)


def _noise(p: dict, records) -> list[dict]:
    """Trained networks on real graphs with random edges: the n-HDP gate against no gate and against the control."""
    cells = defaultdict(dict)
    for r in records:
        cells[r["config"]["tag"], r["config"]["dataset"]][r["config"]["seed"]] = r
    rows = []
    for d in p["real"]["datasets"]:
        for x in p["real"]["noise"]["shares"]:
            for m in p["real"]["models"]:
                c = {k: cells.get((f"{m}{suffix}", f"{d}+noise={x:g}")) for k, suffix in
                     (("none", ""), ("gate", "+gate"), ("cosine", "+cosine"))}
                if not all(c.values()):
                    continue
                for a, b in (("gate", "none"), ("cosine", "none"), ("gate", "cosine")):
                    rows.append({"dataset": d, "share": x, "network": m, "pair": f"{a} - {b}",
                                 "with": 100 * mean_ci([r["test"] for r in c[a].values()])[0],
                                 "without": 100 * mean_ci([r["test"] for r in c[b].values()])[0],
                                 **compare(series(c[a], "test"), series(c[b], "test"))})
    return adjust(rows)


# ----------------------------------------------------------------------------- writing
def to_csv(rows: list[dict]) -> str:
    """Rows as CSV; a dictionary of seeds becomes one column per seed."""
    flat = []
    for r in rows:
        r = dict(r)
        seeds = r.pop("seeds", None)
        r = {k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()}
        if seeds is not None:
            r.update({f"seed_{k}": f"{v:.6g}" for k, v in seeds.items()})
        flat.append(r)
    names = list(dict.fromkeys(k for r in flat for k in r))
    buf = io.StringIO()
    w = csv.DictWriter(buf, names, lineterminator="\n")
    w.writeheader()
    w.writerows(flat)
    return buf.getvalue()


def everything(p: dict, chosen: dict) -> dict:
    """All analyses of the scenarios that have records."""
    out = {s["name"]: analyse(p, chosen, s) for s in p["scenario"] if runs_of(s["name"])}
    for name, f in (("probe", lambda: analyse_probe(p)), ("tuning", lambda: analyse_tuning(p)), ("design", lambda: analyse_design(p)),
                    ("auxiliary", lambda: analyse_auxiliary(p)), ("machines", lambda: analyse_machines(p, chosen)),
                    ("real", lambda: analyse_real(p))):
        if runs_of(name):
            out[name] = f()
    if "scale" in out and "auxiliary" in out:
        out["scale"]["auxiliary"] = out["auxiliary"]         # its cost explains the time of an epoch on large graphs
    return out


def tables(name: str, a: dict) -> dict[str, str]:
    """{file name: CSV text} of one analysis."""
    if name == "probe":
        grid = [{"dataset": g["dataset"], "labels": g["labels"], "gate": g["gate"], "n": g["n"], "strength": b,
                 "steps": L, "test": g["test"][i][j]}
                for g in a["grids"] for i, b in enumerate(g["strengths"]) for j, L in enumerate(g["steps"])]
        return {"accuracy.csv": to_csv(grid), "gain.csv": to_csv(a["gain"]), "against.csv": to_csv(a["against"])}
    names = {"accuracy": "accuracy.csv", "gain": "gain.csv", "versus": "versus.csv", "gate": "gate.csv",
             "cost": "cost.csv", "against": "against.csv", "rows": "accuracy.csv", "drop_vs_halo": "drop_vs_halo.csv",
             "groups": "by_depth.csv", "control": "control.csv", "alone": "alone.csv", "noise": "noise.csv",
             "noise_alone": "noise_alone.csv"}
    out = {names[k]: to_csv(v) for k, v in a.items() if k in names and v}
    if "smoothing" in a:
        out["loss.csv"], out["rescue.csv"] = to_csv(a["smoothing"]["loss"]), to_csv(a["smoothing"]["rescue"])
    return out


def fingerprints(name: str) -> str | None:
    """graphs.csv: the graphs behind a folder's runs with their SHA-256, as the runs recorded them."""
    seen = {}
    for r in runs_of(name):
        sha = (r.get("planted") or {}).get("sha256")
        if sha:
            k = (r["config"]["dataset"], r["config"]["seed"])
            if seen.setdefault(k, sha) != sha:
                raise ValueError(f"{name}: two runs drew different graphs for {k}")
    if not seen:
        return None
    return to_csv([{"graph": d, "seed": s, "sha256": h} for (d, s), h in sorted(seen.items())])


def store_graphs(p: dict) -> None:
    from nhdp_gnn.tag import generate, save

    for name, graph in STORED.items():
        path = OUT / name / f"{graph}-seed0.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        save(generate(graph, 0), path)
        print(f"{path.relative_to(ROOT)}: {path.stat().st_size / 1e6:.2f} MB")


def files(p: dict, chosen: dict) -> dict[str, str]:
    """{path below artifacts/tag: text} of every generated text file."""
    from tag_text import calibration_readme, development_readme, index, readme

    done = everything(p, chosen)
    out = {}
    for name in sweeps_of(p):
        if name in done:
            for f, text in tables(name, done[name]).items():
                out[f"{name}/{f}"] = text
        g = fingerprints(name) if runs_of(name) else None
        if g:
            out[f"{name}/graphs.csv"] = g
    for name in done:
        out[f"{name}/README.md"] = readme(p, chosen, name, done)
    for name, text in (("calibration", calibration_readme), ("development", development_readme)):
        if runs_of(name):
            out[f"{name}/README.md"] = text(p, runs_of(name))
    out["README.md"] = index(p, chosen, done)
    return out


def documents(p: dict, chosen: dict) -> dict[str, str]:
    """{document: its whole text} for README.md and docs/TAG.md, with their result sections as the records give them."""
    from tag_text import replace_section, sections

    return {name: replace_section((ROOT / name).read_text(), text) for name, text in sections(p, chosen, everything(p, chosen)).items()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect", help="take the records of the sweeps into artifacts/tag")
    c.add_argument("--from", dest="source", type=Path, required=True)
    sub.add_parser("graphs", help="store one graph per scenario")
    sub.add_parser("build", help="write the tables, the READMEs and the result sections of README.md and docs/TAG.md")
    sub.add_parser("check", help="compare the committed tables and texts with the records")
    args = ap.parse_args(argv)
    p = tag_study.protocol()
    if args.cmd == "collect":
        collect(p, args.source)
        return 0
    if args.cmd == "graphs":
        store_graphs(p)
        return 0
    chosen = json.loads(tag_study.CHOSEN.read_text())["arms"]
    bad = 0
    expected = {OUT / name: text for name, text in files(p, chosen).items()}
    expected |= {ROOT / name: text for name, text in documents(p, chosen).items()}
    for path, text in expected.items():
        if args.cmd == "build":
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        elif not path.exists() or path.read_text() != text:
            print(f"{path.relative_to(ROOT)} is not what the records give")
            bad += 1
    print("built" if args.cmd == "build" else f"{bad} files differ")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
