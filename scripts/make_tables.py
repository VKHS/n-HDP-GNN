"""Aggregate a sweep's run results into the article's table layouts.

    python scripts/make_tables.py configs/table2_full.toml --runs runs/table2_full --out results/table2_full

Writes to --out:
  README.md          every table of the sweep (mean ± 95% CI over seeds, n per cell, failed runs
                     per cell; for tables with a reference row, the paired comparison of every
                     row with it: difference with its interval, effect size, wins and losses,
                     Holm-adjusted paired t and raw Wilcoxon p-values, seeds lost to failures),
                     and the runs that failed or are missing
  <value>.csv        one CSV per reported value, with the per-seed values and failed runs
  paired_<value>.csv the paired comparisons, one line each
  runs.jsonl.gz      every run's result JSON, one per line (training curves dropped)
  failures.jsonl.gz  every failure record (runs stopped for memory or time, or that raised)
  summary.json       expected / completed / failed / missing run counts and the code commit of the runs

A cell is reported only from completed runs; nothing is imputed.  Failed and missing
runs are listed.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import tomllib
from collections import Counter
from pathlib import Path

from nhdp_gnn.config import RunConfig, _parse_value
from nhdp_gnn.report import (aggregate, aggregate_failures, load_failures, load_results, markdown_tables,
                             paired_comparisons, variance_table, write_csv, write_paired_csv)
from nhdp_gnn.sweep import expand, select

ACCURACY = dict(rows="model", cols="depth", by="dataset", value="test", reference="nhdp", scale=100.0)
DEPTH_EMBEDDING = [dict(rows="model", cols="depth", by="dataset", value="embedding.centroid_gap", scale=1.0),
                   dict(rows="model", cols="depth", by="dataset", value="embedding.madgap", scale=1.0)]
DEPTH_COST = [dict(rows="model", cols="depth", by="dataset", value="timings.epoch_s_mean", scale=1.0),
              dict(rows="model", cols="depth", by="dataset", value="peak_rss_mb", scale=1.0)]
LAYOUTS = {
    "table1_ablation": [dict(rows="tag", cols="dataset", by="", value="test", reference="full", scale=100.0)],
    "table2_full": [ACCURACY, *DEPTH_EMBEDDING, *DEPTH_COST],
    "table3_semi": [ACCURACY, *DEPTH_EMBEDDING, *DEPTH_COST],
    "table4_scarce": [ACCURACY, *DEPTH_EMBEDDING, *DEPTH_COST],
    "table5_clustering": [dict(rows="model", cols="dataset", by="", value="test", scale=100.0),
                          dict(rows="model", cols="dataset", by="", value="embedding.nmi", scale=1.0),
                          dict(rows="model", cols="dataset", by="", value="embedding.ari", scale=1.0)],
    "fig11_heads": [dict(rows="tag", cols="dataset", by="", value="test", scale=100.0)],
    "ogb_depth": [ACCURACY, *DEPTH_EMBEDDING],
    "comm_study": [dict(rows="tag", cols="num_parts", by="dataset,partition", value=v, scale=s) for v, s in (
        ("test", 100.0), ("systems.bytes_per_step_sent_per_rank", 1 / 1024), ("systems.rho", 1.0),
        ("systems.peak_rss_mb.max", 1.0))],
    "tuned_search": [dict(rows="model,tag", cols="depth", by="dataset", value="val", scale=100.0)],
    "tuned_final": [ACCURACY, dict(rows="model", cols="depth", by="dataset", value="val", scale=100.0),
                    *DEPTH_COST],
    "part_memory": [dict(rows="tag", cols="num_parts", by="dataset,depth", value=v, scale=1.0) for v in (
        "footprint.peak_rss_mb.after_load", "footprint.peak_rss_mb.after_training", "footprint.part_nodes",
        "footprint.halo_nodes", "footprint.part_edges", "footprint.time_per_step_s")],
    # runs that vary split_seed and seed: no mean table (several runs share a seed), the variance split instead
    "variance": [dict(kind="variance", value="test", by="dataset,model,depth", scale=100.0)],
    "comm_reference": [dict(rows="tag", cols="dataset", by="", value="test", scale=100.0),
                       dict(rows="tag", cols="dataset", by="", value="systems.peak_rss_mb.max", scale=1.0)],
}


def _tag(value="test", scale=100.0, cols="dataset", by="", **kw) -> dict:
    return dict(rows="tag", cols=cols, by=by, value=value, scale=scale, **kw)


# the study on synthetic text-attributed graphs (configs/tag_study.toml); its other sweeps have one column per graph
_PROBE = (("test", 100.0), ("probe.plain.test", 100.0), ("planted.gate_auc", 1.0), ("planted.homophily_gated", 1.0),
          ("planted.gate_same_class", 1.0), ("planted.gate_cross_class", 1.0))
TAG_LAYOUTS = {
    "tag_calibration": [dict(rows="model", cols="dataset", by="", value="test", scale=100.0)],
    "tag_tuning": [_tag("val")],
    **{n: [_tag(v, s) for v, s in _PROBE] for n in ("tag_development", "tag_probe")},
    **{n: [_tag(v.replace("planted.", "by_class."), s) for v, s in _PROBE] for n in ("tag_real_probe", "tag_real_noise_probe")},
    "tag_probe_labels": [_tag(v, s, cols="semi_per_class") for v, s in _PROBE[:2]],
    "tag_design": [_tag(reference="full"), _tag("test_macro_f1"), _tag("planted.gate_auc", 1.0)],
    "tag_real": [_tag(cols="depth", by="dataset")],
    "tag_depth": [_tag(cols="depth")],
    "tag_labels": [_tag(cols="semi_per_class")],
    "tag_imbalance": [_tag("test_macro_f1"), _tag()],
    **{n: [_tag(), _tag("timings.epoch_s_mean", 1.0), _tag("peak_rss_mb", 1.0)] for n in ("tag_scale", "tag_scale_large")},
    **{n: [_tag(v, s, cols="num_parts", by="partition") for v, s in (
        ("test", 100.0), ("systems.bytes_per_step_sent_per_rank", 1 / 1024), ("systems.rho", 1.0))]
       for n in ("tag_machines", "tag_machines_random")},
}


def layouts_for(name: str) -> list[dict]:
    if name in LAYOUTS:
        return LAYOUTS[name]
    if name.startswith("tag_"):
        return TAG_LAYOUTS.get(name, [_tag(), _tag("test_macro_f1")])
    return [ACCURACY]


UNITS = {"test": "accuracy in %", "test_macro_f1": "macro-F1 in %", "val": "validation accuracy in %",
         "probe.plain.test": "accuracy in %: the same probe without a gate",
         "planted.gate_auc": "chance that an edge inside a class has a larger gate than an edge between classes",
         "planted.homophily_gated": "share of the gated edge weight that stays inside a class",
         **{f"by_class.{k}": v for k, v in (
             ("gate_auc", "chance that an edge inside a class has a larger gate than an edge between classes"),
             ("homophily_gated", "share of the gated edge weight that stays inside a class"),
             ("gate_same_class", "mean gate of the edges inside a class"),
             ("gate_cross_class", "mean gate of the edges between classes"))},
         "planted.gate_same_class": "mean gate of the edges inside a class",
         "planted.gate_cross_class": "mean gate of the edges between classes", "timings.epoch_s_mean": "seconds per training epoch (one thread)",
         "peak_rss_mb": "peak resident memory of the run's process in MB",
         "systems.bytes_per_step_sent_per_rank": "KiB that a rank sends per training step: the gradient all-reduce "
                                                 "(ring estimate) plus, for the halo arms, the halo exchange",
         "systems.rho": "share of the edges that the partition cuts",
         "systems.peak_rss_mb.max": "peak resident memory of the largest rank in MB",
         "footprint.peak_rss_mb.after_load": "peak resident memory in MB once the whole dataset is loaded, as every "
                                             "rank loads it",
         "footprint.peak_rss_mb.after_training": "peak resident memory in MB of one rank on the largest part, after "
                                                 "its stage outputs, batch, model and three training steps",
         "footprint.part_nodes": "nodes of the largest part", "footprint.halo_nodes": "remote neighbours it copies "
                                                                                       "(halo arms)",
         "footprint.part_edges": "edges of the largest part's batch",
         "footprint.time_per_step_s": "seconds per training step on the largest part, one process"}
REASONS = {
    "memory": "the run needed more memory than the budget while running alone",
    "time": "training provably needed more than the time limit (or the run exceeded the wall-clock limit)",
    "diverged": "the selected model gave non-finite outputs (NaN or infinity)",
    "error": "the run raised an exception",
}


def _split(s: str) -> list[str]:
    return [x for x in s.split(",") if x]


def _summary_line(text: str, n: int = 160) -> str:
    """One line of a failure detail: for a traceback the exception line, otherwise the last line."""
    lines = [ln.strip() for ln in (text or "").strip().splitlines() if ln.strip()]
    exc = [ln for ln in lines if re.match(r"^[A-Za-z_][\w.]*(Error|Exception|Exceeded|Diverged)\b", ln)]
    line = exc[-1] if exc else (lines[-1] if lines else "")
    return (line[:n] + "...") if len(line) > n else line


def _write_jsonl_gz(path: Path, records) -> None:
    """One JSON object per line, sorted by key; the gzip header carries no timestamp, so the file
    changes only when its content does."""
    lines = [json.dumps(r, sort_keys=True) for r in sorted(records, key=lambda r: r.get("key", ""))]
    with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as fh:
        fh.write("".join(line + "\n" for line in lines).encode())


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", help="the sweep file the runs came from")
    ap.add_argument("--runs", action="append", default=None,
                    help="directory of run records (default: the sweep's out_dir); may be repeated, and for a run "
                         "recorded in several directories the first one given wins")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="", help="the same --only filter given to the sweep")
    ap.add_argument("--set", action="append", default=[], help="the same --set overrides given to the sweep")
    args = ap.parse_args(argv)
    spec = tomllib.loads(Path(args.config).read_text())
    name = spec.get("name", Path(args.config).stem)
    run_dirs = [Path(d) for d in (args.runs or [spec.get("out_dir", f"runs/{name}")])]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    only = dict(kv.split("=", 1) for kv in args.only.split(",") if kv)
    defaults = RunConfig()
    overrides = {k: _parse_value(v, getattr(defaults, k)) for k, v in (kv.split("=", 1) for kv in args.set)}
    expected = {c.key(): c for c in select(expand(spec), only, (0, 1), overrides)}
    found, recorded = {}, {}
    for d in run_dirs:
        for r in load_results(d):
            if r.get("key") in expected:
                found.setdefault(r["key"], r)
        for f in load_failures(d):
            if f.get("key") in expected:
                recorded.setdefault(f["key"], f)
    # sorted, so that the same records always give byte-identical tables
    results, done = [found[k] for k in sorted(found)], set(found)
    failed = {k: recorded[k] for k in sorted(recorded) if k not in done}
    failures = list(failed.values())
    missing = [expected[k] for k in expected if k not in done and k not in failed]
    commits = sorted({r.get("code_commit") for r in results + failures if r.get("code_commit")})
    by_reason = Counter(f["failure"]["reason"] for f in failures)

    selection = "".join(f" --only {args.only}" if args.only else "") + "".join(f" --set {s}" for s in args.set)
    failed_text = f"{len(failed)} failed" + (f" ({', '.join(f'{n} {r}' for r, n in sorted(by_reason.items()))})"
                                             if failed else "")
    lines = [f"# {name}", "",
             f"Sweep `{args.config}{selection}`: {len(expected)} runs expected, {len(done)} completed, "
             f"{failed_text}, {len(missing)} missing.", ""]
    note = spec.get("actions", {}).get("note")
    if note and args.only and args.only == spec.get("actions", {}).get("only"):
        lines += [f"Selection: {note}", ""]
    lines += ["Values are mean ± 95% t-interval over seeds; n is the number of completed seeds in the cell.", ""]
    if failed:
        lines += ["Failed runs are counted per cell by reason: "
                  + "; ".join(f"*{r}*: {REASONS.get(r, r)}" for r in sorted(by_reason)) + ".", ""]
    if commits:
        lines += [f"Code commit(s) of the runs: {', '.join(commits)}", ""]
    for lay in layouts_for(name):
        if lay.get("kind") == "variance":
            lines += [f"## {lay['value']}: where the variance comes from", "",
                      variance_table(results, lay["value"], tuple(_split(lay["by"])), lay["scale"])]
            continue
        rows, cols, by = _split(lay["rows"]), _split(lay["cols"]), _split(lay["by"])
        table = aggregate(results, rows, cols, by, lay["value"])
        bad = aggregate_failures(failures, rows, cols, by)
        unit = f" ({UNITS[lay['value']]})" if lay["value"] in UNITS else ""
        lines += [f"## {lay['value']}{unit}", "",
                  markdown_tables(table, rows, cols, by, lay["value"], lay.get("reference"), lay["scale"], bad)]
        write_csv(table, rows, cols, by, out / f"{lay['value'].replace('.', '_')}.csv", bad)
        if lay.get("reference") is not None:
            write_paired_csv(paired_comparisons(table, lay["reference"], lay["scale"], bad), rows, cols, by,
                             out / f"paired_{lay['value'].replace('.', '_')}.csv")
    if failed:
        lines += ["## Failed runs", "", "| key | dataset | model | tag | depth | seed | reason | detail |",
                  "|---|---|---|---|---|---|---|---|"]
        fields = ("dataset", "model", "tag", "depth", "seed")
        order = [tuple((0, v) if isinstance(v, (int, float)) else (1, str(v)) for v in
                       (f["config"].get(k, "") for k in fields)) for f in failures]
        for _, f in sorted(zip(order, failures), key=lambda t: t[0]):
            c, info = f["config"], f["failure"]
            lines.append(f"| {f['key']} | " + " | ".join(str(c.get(k, "")) for k in fields) + " | "
                         f"{info['reason']} | {_summary_line(info.get('detail', '')).replace('|', '/')} |")
        lines.append("")
    if missing:
        lines += ["## Missing runs", "", "Not attempted, or stopped by the job's deadline.", "",
                  "| key | dataset | model | tag | depth | seed |", "|---|---|---|---|---|---|"]
        lines += [f"| {c.key()} | {c.dataset} | {c.model} | {c.tag} | {c.depth} | {c.seed} |" for c in missing]
    (out / "README.md").write_text("\n".join(lines) + "\n")

    _write_jsonl_gz(out / "runs.jsonl.gz", ({k: v for k, v in r.items() if k != "curves"} for r in results))
    _write_jsonl_gz(out / "failures.jsonl.gz", failures)
    (out / "summary.json").write_text(json.dumps(
        {"sweep": args.config, "name": name, "only": only, "overrides": overrides, "expected": len(expected),
         "completed": len(done), "failed": len(failed), "failed_by_reason": dict(sorted(by_reason.items())),
         "missing": len(missing), "failed_keys": sorted(failed), "missing_keys": [c.key() for c in missing],
         "code_commits": commits, "base": spec.get("base", {}), "grid": spec.get("grid", {})},
        indent=2, default=str) + "\n")
    print(f"{name}: {len(done)}/{len(expected)} runs completed, {len(failed)} failed, {len(missing)} missing -> {out}")


if __name__ == "__main__":
    main()
