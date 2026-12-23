#!/usr/bin/env python
"""The tuned comparison: the same random-search budget for every model, selection on validation, then 10 seeds.

    python scripts/tune.py plan configs/tuned.toml                          # writes the trial sweep
    python scripts/tune.py select configs/tuned.toml --runs runs/tuned_search  # writes the final sweep

The protocol file (``configs/tuned.toml``) holds the cells to tune (``[grid]``: datasets, models, depths), the
settings every run shares (``[base]``), the search space (``[space]``), the number of trials, the seeds of the
final runs and what the final runs save (``[final]``: predictions, and the weights of seed 0). ``plan`` draws
``trials`` settings from the space and writes them as the variants of one sweep file, run
with seed 0 on every cell: every model gets the same number of trials, drawn from the same space, and the same
values of the knobs it shares with the others. A model reads only the knobs it uses (SGC, for instance, uses the
learning rate and the weight decay), so a knob that a model ignores changes nothing for it. Trial k is drawn from
its own random stream, so a larger budget adds trials and keeps the first ones.

``select`` reads the trial results, picks for every cell (dataset, model, depth) the trial with the highest
validation accuracy (ties: the lower trial number), and writes the final sweep: the chosen setting of each cell, with
every seed of ``final_seeds``. A cell whose trials all failed (memory, time, divergence, error) gets no setting and
is listed as such; nothing is imputed. The test accuracy plays no part in the selection.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tomllib
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def draw(space: dict, seed: int, trial: int) -> dict:
    """The values of trial ``trial`` (0-based): one random stream per trial, so trials do not depend on the budget."""
    import numpy as np

    rng = np.random.default_rng([seed, trial])
    out = {}
    for name in sorted(space):
        spec = space[name]
        if "log_uniform" in spec:
            lo, hi = spec["log_uniform"]
            out[name] = float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
        elif "uniform" in spec:
            lo, hi = spec["uniform"]
            out[name] = float(rng.uniform(lo, hi))
        elif "choice" in spec:
            values = list(spec["choice"])
            out[name] = values[int(rng.integers(len(values)))]
        else:
            raise ValueError(f"{name}: a space entry needs log_uniform, uniform or choice")
        if isinstance(out[name], float):
            out[name] = float(f"{out[name]:.4g}")        # short, exact in the TOML file and in the run's key
    return out


def _toml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v)
    if isinstance(v, list):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{k} = {_toml_value(x)}" for k, x in v.items()) + "}"
    raise TypeError(type(v))


def _table(name: str, d: dict) -> list[str]:
    return [f"[{name}]"] + [f"{k} = {_toml_value(v)}" for k, v in d.items()] + [""]


def _env(protocol: dict) -> list[str]:
    return [f"env = {_toml_value(protocol['env'])}"] if "env" in protocol else []


def plan(protocol: dict, header: str) -> str:
    """The trial sweep file."""
    trials = int(protocol["trials"])
    lines = [header, f'name = "{protocol["name"]}_search"', *_env(protocol), ""]
    lines += _table("base", protocol.get("base", {}))
    lines += _table("grid", {**protocol["grid"], "seed": [0]})
    for k in range(trials):
        values = draw(protocol["space"], int(protocol["seed"]), k)
        lines += ["[[variant]]", f'name = "trial-{k + 1:02d}"'] + [f"{n} = {_toml_value(v)}" for n, v in values.items()]
        lines += [""]
    if "actions" in protocol:
        lines += _table("actions", protocol["actions"])
    return "\n".join(lines)


def select(protocol: dict, records: list[dict], failures: list[dict]):
    """(chosen {cell: (trial name, values, validation accuracy)}, cells without a completed trial, counts)."""
    cells = {(d, m, int(depth)) for d in protocol["grid"]["dataset"] for m in protocol["grid"]["model"]
             for depth in protocol["grid"]["depth"]}
    names = {f"trial-{k + 1:02d}": draw(protocol["space"], int(protocol["seed"]), k)
             for k in range(int(protocol["trials"]))}
    best = {}
    completed = defaultdict(int)
    for r in records:
        c = r["config"]
        cell, tag = (c["dataset"], c["model"], int(c["depth"])), c.get("tag", "")
        if cell not in cells or tag not in names or int(c.get("seed", -1)) != 0:
            continue
        val = r.get("val")
        if val is None or not math.isfinite(val):
            continue
        completed[cell] += 1
        if cell not in best or (val, -int(tag[6:])) > (best[cell][2], -int(best[cell][0][6:])):
            best[cell] = (tag, names[tag], float(val))
    failed = defaultdict(int)
    for f in failures:
        c = f["config"]
        cell = (c["dataset"], c["model"], int(c["depth"]))
        if cell in cells and c.get("tag", "") in names:
            failed[cell] += 1
    missing = sorted(cells - set(best))
    return best, missing, {"completed": dict(completed), "failed": dict(failed)}


def final(protocol: dict, chosen: dict, header: str) -> str:
    """The final sweep file: one variant per cell with its chosen setting, every final seed; ``[final]`` adds to
    the shared settings (what the runs save, which changes no result and no key)."""
    lines = [header, f'name = "{protocol["name"]}_final"', *_env(protocol), ""]
    lines += _table("base", {**protocol.get("base", {}), **protocol.get("final", {})})
    lines += _table("grid", {"seed": list(protocol["final_seeds"])})
    for (dataset, model, depth), (tag, values, val) in sorted(chosen.items()):
        lines += ["[[variant]]", 'name = "tuned"', f'dataset = "{dataset}"', f'model = "{model}"', f"depth = {depth}"]
        lines += [f"{n} = {_toml_value(v)}" for n, v in values.items()]
        lines += [f"# chosen: {tag}, validation accuracy {100 * val:.2f}% (seed 0)", ""]
    if "actions" in protocol:
        lines += _table("actions", protocol["actions"])
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="write the trial sweep")
    p.add_argument("protocol", type=Path)
    p.add_argument("--out", type=Path, help="default: configs/<name>_search.toml")
    s = sub.add_parser("select", help="write the final sweep from the trial results")
    s.add_argument("protocol", type=Path)
    s.add_argument("--runs", action="append", required=True, help="directory of trial results (may repeat)")
    s.add_argument("--out", type=Path, help="default: configs/<name>_final.toml")
    s.add_argument("--report", type=Path, help="also write the choices as JSON")
    args = ap.parse_args(argv)
    protocol = tomllib.loads(args.protocol.read_text())
    name = protocol["name"]
    if args.cmd == "plan":
        out = args.out or ROOT / "configs" / f"{name}_search.toml"
        header = (f"# Generated by `python scripts/tune.py plan {args.protocol}`: {protocol['trials']} trials drawn from "
                  f"[space] with seed {protocol['seed']}.\n# Do not edit; change the protocol file and plan again.")
        out.write_text(plan(protocol, header) + "\n")
        print(f"wrote {out}: {protocol['trials']} trials")
        return 0
    from nhdp_gnn.report import load_failures, load_results

    records = [r for d in args.runs for r in load_results(d)]
    failures = [f for d in args.runs for f in load_failures(d)]
    chosen, missing, counts = select(protocol, records, failures)
    out = args.out or ROOT / "configs" / f"{name}_final.toml"
    header = (f"# Generated by `python scripts/tune.py select {args.protocol}` from {len(records)} trial results: "
              f"for every cell the trial with the highest validation accuracy (seed 0).\n"
              f"# Cells without a completed trial: {len(missing)}" + ("" if not missing else " (" + "; ".join(
                  f"{d} {m} depth {dp}" for d, m, dp in missing) + ")") + ".\n# Do not edit.")
    out.write_text(final(protocol, chosen, header) + "\n")
    print(f"wrote {out}: {len(chosen)} cells with a setting, {len(missing)} without")
    if args.report:
        args.report.write_text(json.dumps({
            "chosen": [{"dataset": d, "model": m, "depth": dp, "trial": t, "val": v, "values": vals}
                       for (d, m, dp), (t, vals, v) in sorted(chosen.items())],
            "without_setting": [{"dataset": d, "model": m, "depth": dp} for d, m, dp in missing],
            "trials_completed": {f"{d}|{m}|{dp}": n for (d, m, dp), n in sorted(counts["completed"].items())},
            "trials_failed": {f"{d}|{m}|{dp}": n for (d, m, dp), n in sorted(counts["failed"].items())},
        }, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
