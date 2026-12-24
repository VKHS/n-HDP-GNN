#!/usr/bin/env python
"""The study on large synthetic text-attributed graphs: from the protocol to the sweeps, and from the runs to the
artifacts (docs/TAG.md).

    python scripts/tag_study.py plan                                 # configs/tag_tuning.toml, tag_probe*.toml, ...
    python scripts/tag_study.py select --runs DIR                    # the chosen settings and the scenario sweeps
    python scripts/tag_study.py check                                # the committed files are what the protocol gives

``plan`` writes the sweeps that do not depend on the hyper-parameter search: the calibration of the reference graph
(``tag_calibration``), the search itself, the gate on its own (``tag_development``, ``tag_probe``,
``tag_probe_labels``), the published design taken apart (``tag_design``) and the real graphs (``tag_real*``).  ``select`` takes, for every arm, the trial with the highest validation accuracy averaged over the
tuning graphs (ties: the lower number), writes the choice to ``configs/tag_chosen.json`` and from it the sweeps of the
scenarios.  The test accuracy plays no part in the choice, and no tuning graph is used again.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tomllib
import zlib
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from tune import _table, _toml_value  # noqa: E402

PROTOCOL = ROOT / "configs" / "tag_study.toml"
CHOSEN = ROOT / "configs" / "tag_chosen.json"
SETTINGS = ("model", "edge_gate", "assign")      # what an arm sets besides its knobs and its depth
GATED_NETWORKS = ("appnp+gate", "gcnii+gate", "sgc+gate", "gcn+gate")


def protocol(path=PROTOCOL) -> dict:
    p = tomllib.loads(Path(path).read_text())
    names = [a["name"] for a in p["arm"]]
    if len(set(names)) != len(names):
        raise ValueError("two arms have the same name")
    unknown = {k for a in p["arm"] for k in a.get("knobs", [])} - set(p["tuning"]["space"])
    if unknown:
        raise ValueError(f"knobs without a search space: {sorted(unknown)}")
    return p


def arm(p: dict, name: str) -> dict:
    return next(a for a in p["arm"] if a["name"] == name)


# ----------------------------------------------------------------------------- the search
def draw(p: dict, a: dict, trial: int) -> dict:
    """The settings of trial ``trial`` (0-based) of one arm.  Every knob has its own random stream, so a trial gives
    all arms the same value of a knob they share, whatever other knobs they have."""
    import numpy as np

    out = {}
    if not a.get("no_depth"):
        out["depth"] = int(p["tuning"]["depth"][trial % len(p["tuning"]["depth"])])
    for name in a["knobs"]:
        rng = np.random.default_rng([int(p["tuning"]["seed"]), trial, zlib.crc32(name.encode())])
        spec = p["tuning"]["space"][name]
        if "log_uniform" in spec:
            lo, hi = spec["log_uniform"]
            v = float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
        elif "uniform" in spec:
            v = float(rng.uniform(*spec["uniform"]))
        else:
            v = spec["choice"][int(rng.integers(len(spec["choice"])))]
        out[name] = float(f"{v:.4g}") if isinstance(v, float) else v      # short, exact in the file and in the key
    return out


def trial_name(a: dict, trial: int) -> str:
    return f"{a['name']} trial {trial + 1:02d}"


def _variant(name: str, values: dict) -> list[str]:
    return ["[[variant]]", f"name = {json.dumps(name)}"] + [f"{k} = {_toml_value(v)}" for k, v in values.items()] + [""]


def _sweep(name: str, note: str, base: dict, grid: dict, variants, actions: dict, runner: str | None = None) -> str:
    head = [f"# {line}" if line else "#" for line in note.splitlines()]
    lines = head + ["# Written by `python scripts/tag_study.py` from configs/tag_study.toml. Do not edit.",
                    f'name = "{name}"'] + ([f'runner = "{runner}"'] if runner else []) + [""]
    lines += _table("base", base) + _table("grid", grid)
    for n, values in variants:
        lines += _variant(n, values)
    lines += _table("actions", actions)
    return "\n".join(lines)


def _settings(a: dict) -> dict:
    return {k: a[k] for k in SETTINGS if k in a}


def plan(p: dict) -> dict[str, str]:
    """{file name: text} of the sweeps that need no chosen settings."""
    files, base, actions = {}, p["base"], p["actions"]
    tuned = [a for a in p["arm"] if a.get("knobs")]
    trials = int(p["tuning"]["trials"])
    files["tag_tuning.toml"] = _sweep(
        "tag_tuning", f"The hyper-parameter search: {trials} trials for each of {len(tuned)} arms on "
                      f"{len(p['seeds']['tuning'])} tuning graphs.",
        {**base, "dataset": "tag"}, {"seed": p["seeds"]["tuning"]},
        [(trial_name(a, k), {**_settings(a), **draw(p, a, k)}) for a in tuned for k in range(trials)], actions)

    c = p["calibration"]
    files["tag_calibration.toml"] = _sweep(
        "tag_calibration", "How strong the topics are in the documents (on_topic): chosen so that a text-only model and "
                           "a 2-layer GCN\nland where they do on the citation graphs. No run of the method.",
        {**base, "depth": 2}, {"dataset": c["datasets"], "model": c["models"], "seed": p["seeds"]["calibration"]}, [],
        actions)

    probe_base = {"model": "probe", "edge_gate": True, "regime": base["regime"], "louvain_backend": "igraph"}
    variants = [(v["name"], {k: x for k, x in v.items() if k != "name"}) for v in p["probe"]["variant"]]
    files["tag_development.toml"] = _sweep(
        "tag_development", "The gate on its own on the tuning graphs: what was known before the protocol was fixed.",
        probe_base, {"dataset": p["design"]["graphs"], "seed": p["seeds"]["tuning"]}, variants, actions,
        "nhdp_gnn.tagprobe:run")
    graphs = ["tag"] + [d for s in p["scenario"] if s["field"] == "dataset" and s["name"] not in ("reference", "scale")
                        and not s.get("set") for d in level_datasets(s)]
    files["tag_probe.toml"] = _sweep(
        "tag_probe", "The gate on its own (nhdp_gnn/tagprobe.py): every scenario's graphs, no trained network.",
        probe_base, {"dataset": graphs, "seed": p["seeds"]["final"]}, variants, actions, "nhdp_gnn.tagprobe:run")
    labels = scenario(p, "labels")
    files["tag_probe_labels.toml"] = _sweep(
        "tag_probe_labels", "The gate on its own with fewer and with more labels.",
        {**probe_base, "dataset": "tag"}, {"semi_per_class": labels["levels"], "seed": p["seeds"]["final"]}, variants,
        actions, "nhdp_gnn.tagprobe:run")

    files["tag_design.toml"] = _sweep(
        "tag_design", "The published design taken apart: one change at a time, all else as published.",
        {**base, "model": "nhdp", "depth": 2}, {"dataset": p["design"]["graphs"], "seed": p["seeds"]["final"]},
        [(v["name"], {k: x for k, x in v.items() if k not in ("name", "label")}) for v in p["design"]["variant"]],
        actions)

    x, big = p["auxiliary"], scenario(p, "scale")
    published = {**base, "model": "nhdp", "depth": 2, "aux_weight": 0.0}
    files["tag_auxiliary.toml"] = _sweep(
        "tag_auxiliary", "The published network without its auxiliary task (added after the first results): the accuracy.",
        published, {"dataset": p["design"]["graphs"], "seed": p["seeds"]["final"]}, [("no auxiliary task", {})],
        {**actions, **x["actions"]})
    files["tag_auxiliary_large.toml"] = _sweep(
        "tag_auxiliary_large", "The published network without its auxiliary task (added after the first results): time and "
                               "memory on large graphs.",
        {**published, **{k: big["parts"][k] for k in ("num_parts", "partition")}},
        {"dataset": [f"tag+nodes={n}" for n in x["sizes"]], "seed": big["seeds"]}, [("no auxiliary task", {})],
        {**actions, **x["large_actions"]})

    r = p["real"]
    files["tag_real.toml"] = _sweep(
        "tag_real", "The plug-in gate on the four real graphs, everything else as in configs/table3_semi.toml.",
        {"regime": "semi", "hidden": 64, "epochs": 500, "patience": 100, "diagnostics": False,
         "layer_profile": False, "save_curves": False},
        {"dataset": r["datasets"], "depth": r["depths"], "seed": r["seeds"]},
        [(f"{m}{suffix}", {"model": m, **extra}) for m in r["models"] for suffix, extra in
         [("", {})] + [(f"+gate {b:g}", {"edge_gate": True, "gate_strength": float(b)}) for b in r["strengths"]]],
        {k: v for k, v in actions.items() if k != "pip"})
    files["tag_real_probe.toml"] = _sweep(
        "tag_real_probe", "Exploratory: the gate on its own on the four real graphs, with other settings of stage B.",
        {"model": "probe", "edge_gate": True, "regime": "semi"},
        {"dataset": r["datasets"], "seed": r["probe"]["seeds"]},
        [(v["name"], {k: x for k, x in v.items() if k != "name"}) for v in r["probe"]["variant"]],
        {k: v for k, v in actions.items() if k != "pip"}, "nhdp_gnn.tagprobe:run")
    noisy = [f"{d}+noise={x:g}" for d in r["datasets"] for x in r["noise"]["shares"]]
    gates = {v["name"]: {k: x for k, x in v.items() if k != "name"} for v in r["probe"]["variant"]}
    files["tag_real_noise_probe.toml"] = _sweep(
        "tag_real_noise_probe", "Real documents, noisy edges: the gate on its own.",
        {"model": "probe", "edge_gate": True, "regime": "semi"},
        {"dataset": noisy, "seed": r["noise"]["probe_seeds"]}, [(g, gates[g]) for g in r["noise"]["probe_gates"]],
        {k: v for k, v in actions.items() if k != "pip"}, "nhdp_gnn.tagprobe:run")
    b = {"edge_gate": True, "gate_strength": float(r["noise"]["strength"])}
    files["tag_real_noise.toml"] = _sweep(
        "tag_real_noise", "Real documents, noisy edges: four networks without a gate, with the n-HDP gate and with the control.",
        {"regime": "semi", "hidden": 64, "epochs": 500, "patience": 100, "diagnostics": False, "layer_profile": False,
         "save_curves": False, "depth": r["noise"]["depth"]},
        {"dataset": noisy, "seed": r["noise"]["seeds"]},
        [(f"{m}{suffix}", {"model": m, **extra}) for m in r["models"] for suffix, extra in
         (("", {}), ("+gate", b), ("+cosine", {**b, "assign": "cosine"}))],
        {k: v for k, v in actions.items() if k != "pip"})
    return files


# ----------------------------------------------------------------------------- the choice
def select(p: dict, records) -> dict:
    """{arm: {trial, val, settings}} from the records of the search."""
    seeds = set(p["seeds"]["tuning"])
    val = defaultdict(dict)
    for r in records:
        c = r["config"]
        if c["seed"] in seeds and r.get("val") is not None and math.isfinite(r["val"]):
            val[c["tag"]][c["seed"]] = float(r["val"])
    out = {}
    for a in p["arm"]:
        if not a.get("knobs"):
            continue
        scores = {k: sum(v.values()) / len(v) for k in range(int(p["tuning"]["trials"]))
                  if set(v := val.get(trial_name(a, k), {})) == seeds}
        if not scores:
            raise ValueError(f"{a['name']}: no trial was completed on every tuning graph")
        best = max(scores, key=lambda k: (scores[k], -k))
        out[a["name"]] = {"trial": best + 1, "val": round(scores[best], 6), "completed_trials": len(scores),
                          "settings": draw(p, a, best)}
    return out


# ----------------------------------------------------------------------------- the scenarios
def scenario(p: dict, name: str) -> dict:
    return next(s for s in p["scenario"] if s["name"] == name)


def _level(v) -> str:
    return f"{v:g}" if isinstance(v, float) else str(v)


def level_datasets(s: dict) -> list[str]:
    """The graph of every level of a scenario that varies the graph."""
    return s["levels"] if "knob" not in s else [f"tag+{s['knob']}={_level(v)}" for v in s["levels"]]


def arm_settings(p: dict, chosen: dict, name: str) -> dict:
    """Everything an arm sets: the published settings, or the ones the search chose."""
    a = arm(p, name)
    return {**_settings(a), **({"depth": a["depth"]} if "depth" in a else {}),
            **(chosen[name]["settings"] if a.get("knobs") else {})}


def scenario_arms(p: dict, chosen: dict, s: dict) -> list[tuple[str, dict]]:
    # an arm whose search has not run yet is left out until ``select`` has chosen its settings
    out = [(a["name"], arm_settings(p, chosen, a["name"])) for a in p["arm"]
           if ("only" not in a or s["name"] in a["only"]) and (not a.get("knobs") or a["name"] in chosen)]
    if s.get("full_strength"):                   # where the search chose strength 1, the arm itself is this one
        out += [(f"{n} b=1", {**d, "gate_strength": 1.0}) for n, d in list(out)
                if n in GATED_NETWORKS and d["gate_strength"] != 1.0]
    if "parts" in s:                             # an arm on a graph cut into parts, trained one after the other
        extra = {k: v for k, v in s["parts"].items() if k not in ("name", "arm")}
        out.append((s["parts"]["name"], {**arm_settings(p, chosen, s["parts"]["arm"]), **extra}))
    if s["field"] == "depth":                    # the depth comes from the grid; the MLP has none
        out = [(n, {k: v for k, v in d.items() if k != "depth"}) for n, d in out if n != "mlp"]
    return out


def scenario_sweeps(p: dict, chosen: dict, s: dict) -> dict[str, str]:
    """{file name: text}: one sweep, or two when the largest graphs need a machine of their own."""
    base = {**p["base"], **s.get("set", {})}
    if s["field"] != "dataset":
        base["dataset"] = "tag"
    arms, note = scenario_arms(p, chosen, s), f"{s['title']}: {s['question']}"

    def one(name, values, variants, actions):
        grid = {s["field"]: level_datasets({**s, "levels": values}) if s["field"] == "dataset" else values,
                "seed": s.get("seeds", p["seeds"]["final"])}
        return _sweep(name, note, base, grid, variants, {**p["actions"], **actions})

    large = s.get("large", [])
    out = {f"tag_{s['name']}.toml": one(f"tag_{s['name']}", [v for v in s["levels"] if v not in large], arms,
                                        s.get("actions", {}))}
    if large:
        out[f"tag_{s['name']}_large.toml"] = one(f"tag_{s['name']}_large", large,
                                                 [(n, d) for n, d in arms if n in s["large_arms"]], s["large_actions"])
    return out


def machine_sweeps(p: dict, chosen: dict) -> dict[str, str]:
    m, out = p["machines"], {}
    variants = [(v["name"], {**arm_settings(p, chosen, v["arm"]), "cut_edges": v["cut_edges"]}) for v in m["arms"]]
    # parts of a few nodes would make batch statistics meaningless, and the distributed worker turns the auxiliary
    # loss off, so the key must say so (as in configs/comm_study.toml)
    base = {**p["base"], "dataset": "tag", "norm": "layer", "aux_weight": 0.0}
    variants = [(n, {k: v for k, v in d.items() if k != "norm"}) for n, d in variants]
    actions = {**p["actions"], **m["actions"]}
    dropped = [(n, d) for n, d in variants if d["cut_edges"] == "drop"]            # one machine has nothing to exchange
    for name, note, partition, parts, which in (
            ("tag_machines", "Several machines, the graph split by its communities.", "community", m["parts"], variants),
            ("tag_machines_random", "Several machines, the graph split at random.", "random", [max(m["parts"])], variants),
            ("tag_machines_one", "The same code and settings on one machine: the baseline (added after the first results).",
             "community", [m["baseline"]], dropped)):
        out[f"{name}.toml"] = _sweep(name, note, {**base, "partition": partition},
                                     {"num_parts": parts, "seed": m["seeds"]}, which, actions,
                                     "nhdp_gnn.distributed:sweep_run")
    return out


def scenario_files(p: dict, chosen: dict) -> dict[str, str]:
    return {**{k: v for s in p["scenario"] for k, v in scenario_sweeps(p, chosen, s).items()},
            **machine_sweeps(p, chosen)}


def write(files: dict[str, str], folder=ROOT / "configs") -> None:
    from nhdp_gnn.sweep import expand

    for name, text in files.items():
        (Path(folder) / name).write_text(text)
        print(f"wrote configs/{name}: {len(expand(tomllib.loads(text)))} runs")


def check(p: dict) -> list[str]:
    """Differences between the committed sweep files and what the protocol (and the chosen settings) give."""
    want = plan(p)
    if CHOSEN.exists():
        want.update(scenario_files(p, json.loads(CHOSEN.read_text())["arms"]))
    bad = []
    for name, text in want.items():
        path = ROOT / "configs" / name
        if not path.exists():
            bad.append(f"configs/{name} is missing")
        elif path.read_text() != text:
            bad.append(f"configs/{name} is not what the protocol gives")
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan", help="write the sweeps that need no chosen settings")
    s = sub.add_parser("select", help="choose the settings and write the scenario sweeps")
    s.add_argument("--runs", action="append", required=True, help="directory of the search's records (may repeat)")
    sub.add_parser("check", help="compare the committed sweep files with the protocol")
    args = ap.parse_args(argv)
    p = protocol()
    if args.cmd == "plan":
        write(plan(p))
    elif args.cmd == "select":
        from nhdp_gnn.report import load_results

        records = [r for d in args.runs for r in load_results(d)]
        chosen = select(p, records)
        CHOSEN.write_text(json.dumps({"from": "the records of configs/tag_tuning.toml, by validation accuracy",
                                      "records": len(records), "arms": chosen}, indent=1) + "\n")
        for name, c in chosen.items():
            print(f"{name:12s} trial {c['trial']:2d}  val {100 * c['val']:.2f}  {c['settings']}")
        write(scenario_files(p, chosen))
    else:
        bad = check(p)
        print("\n".join(bad) if bad else "the sweep files match the protocol")
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
