#!/usr/bin/env python
"""The outputs of scripts/cluster_campaign.sh: pack them into two zip files, and ingest a zip into tables.

    python scripts/campaign_outputs.py pack --runs runs/campaign --logs logs --out outputs --configs configs/hpc_*.toml
    python scripts/campaign_outputs.py ingest outputs/minimal.zip --out results/cluster_campaign

pack     outputs/minimal.zip (``campaign-minimal/``): every result record (``runs/``), the network records of steps
         02-05 (``net/``), the inventory of the machines, the list of steps with their last status (``steps.tsv``),
         the configurations, the scaling table, README.md, MANIFEST.json and SHA256SUMS.  outputs/full.zip
         (``campaign-full/``): the same and every log (``logs/``).
ingest   checks a zip against its manifest (``python -m nhdp_gnn.verify``, files level), then writes README.md (the
         steps that ran, failed or were skipped, and the scaling of every arm), scaling.csv, runs.jsonl.gz, the
         network records (``net/``) and the inventory to ``--out``.  A step that failed or did not run is listed,
         never filled in.

Speed-up and efficiency of a run are computed against the one-rank run of the same graph, depth, model and seed (one
rank has no partition and no cut edges, so the campaign makes that run once and it serves every arm of the model);
a run without such a one-rank run has neither.  All timings are those the runs measured on the machines the
inventory lists.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import sys
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from bundle_outputs import write_zip  # noqa: E402
from nhdp_gnn.metrics import mean_ci  # noqa: E402
from nhdp_gnn.utils import code_version  # noqa: E402


def read_steps(path: Path) -> dict:
    """{step id: its last line of steps.tsv} (a retried step keeps only its last attempt)."""
    steps = {}
    if path.exists():
        with open(path) as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                steps[row["id"]] = row
    return steps


def load_records(runs: Path) -> list[tuple[Path, dict]]:
    out = []
    for f in sorted(runs.rglob("*-ddp*.json")):
        try:
            rec = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(rec, dict) and "systems" in rec and "config" in rec:
            out.append((f, rec))
    return out


def group_key(rec: dict) -> tuple:
    c = rec["config"]
    return (c["dataset"], c["depth"], c["model"], c.get("cut_edges", "drop"), c.get("partition"), c["seed"])


def scaling_rows(records: list[dict]) -> list[dict]:
    """One row per (group, world size), with speed-up and efficiency against the model's one-rank run."""
    groups = defaultdict(dict)
    t1s = {}
    for rec in records:
        groups[group_key(rec)][rec["world_size"]] = rec
        if rec["world_size"] == 1:
            c = rec["config"]
            t1s[(c["dataset"], c["depth"], c["model"], c["seed"])] = rec["systems"]["time_per_epoch_s"]
    rows = []
    for g in sorted(groups, key=lambda k: tuple(str(x) for x in k)):
        by_p = groups[g]
        t1 = t1s.get((g[0], g[1], g[2], g[5]))
        for p in sorted(by_p):
            s, rec = by_p[p]["systems"], by_p[p]
            sp = t1 / s["time_per_epoch_s"] if t1 and s["time_per_epoch_s"] > 0 else float("nan")
            rows.append({"dataset": g[0], "depth": g[1], "model": g[2], "cut_edges": g[3], "partition": g[4],
                         "seed": g[5], "world_size": p, "time_per_epoch_s": s["time_per_epoch_s"], "speedup": sp,
                         "efficiency": sp / p, "comms_share": s["comms_share"],
                         "bytes_per_step_sent_per_rank": s.get("bytes_per_step_sent_per_rank"),
                         "peak_rss_mb_max": (s.get("peak_rss_mb") or {}).get("max"), "rho": s.get("rho"),
                         "test": rec["test"], "epochs_run": rec["epochs_run"],
                         "cpu_model": (rec.get("environment") or {}).get("cpu_model")})
    return rows


def _fmt(values, digits=3) -> str:
    vals = [v for v in values if v is not None and v == v]
    if not vals:
        return ""
    m, h = mean_ci(vals)
    return f"{m:.{digits}f}" + ("" if h != h else f" ± {h:.{digits}f}") + (f" (n={len(vals)})" if len(vals) > 1 else "")


def scaling_markdown(rows: list[dict]) -> str:
    """Mean ± 95% t-interval over seeds for every (graph, depth, model, cut edges, partition) and world size."""
    cells = defaultdict(lambda: defaultdict(list))
    for r in rows:
        cells[(r["dataset"], r["depth"], r["model"], r["cut_edges"], r["partition"])][r["world_size"]].append(r)
    lines = []
    for g in sorted(cells, key=lambda k: tuple(str(x) for x in k)):
        lines += [f"**{g[0]} -- depth {g[1]}, {g[2]}, cut edges {g[3]}, partition {g[4]}**", "",
                  "| p | time/epoch (s) | speed-up S(p) | efficiency E(p) | comms share | KiB sent per step per rank | "
                  "peak memory, largest rank (MB) | cut share rho | test |", "|---|---|---|---|---|---|---|---|---|"]
        for p in sorted(cells[g]):
            rs = cells[g][p]
            kib = [r["bytes_per_step_sent_per_rank"] / 1024 if r["bytes_per_step_sent_per_rank"] is not None else None
                   for r in rs]
            lines.append(f"| {p} | {_fmt([r['time_per_epoch_s'] for r in rs])} | {_fmt([r['speedup'] for r in rs], 2)} "
                         f"| {_fmt([r['efficiency'] for r in rs], 2)} | {_fmt([r['comms_share'] for r in rs], 3)} | "
                         f"{_fmt(kib, 1)} | {_fmt([r['peak_rss_mb_max'] for r in rs], 0)} | "
                         f"{_fmt([r['rho'] for r in rs], 3)} | {_fmt([r['test'] for r in rs], 4)} |")
        lines.append("")
    return "\n".join(lines)


def step_counts(steps: dict) -> dict:
    counts = defaultdict(int)
    for row in steps.values():
        counts[row["status"]] += 1
    return dict(counts)


# ----------------------------------------------------------------------------- pack
def pack(runs: Path, logs: Path, out: Path, configs: list[Path]) -> None:
    records = load_records(runs)
    steps = read_steps(logs / "steps.tsv")
    rows = scaling_rows([r for _, r in records])
    minimal: dict[str, Path | bytes] = {}
    for f, _ in records:
        minimal[f"runs/{f.relative_to(runs).as_posix()}"] = f
    net = sorted((runs / "net").rglob("*.json")) if (runs / "net").is_dir() else []
    for f in net:
        minimal[f"net/{f.relative_to(runs / 'net').as_posix()}"] = f
    for name in ("inventory.json", "inventory.md", "steps.tsv"):
        if (logs / name).exists():
            minimal[name] = logs / name
    for c in configs:
        if Path(c).exists():
            minimal[f"configs/{Path(c).name}"] = Path(c)
    minimal["scaling.md"] = ("# Scaling\n\n" + scaling_markdown(rows) + "\n").encode()
    counts = step_counts(steps)
    failed = sorted(k for k, v in steps.items() if v["status"] == "failed")
    extra = {f"logs/{f.relative_to(logs).as_posix()}": f for f in sorted(logs.rglob("*")) if f.is_file()}
    for archive, files in (("minimal", minimal), ("full", {**minimal, **extra})):
        files = dict(files)
        text = [f"# Cluster campaign: {archive} bundle", "",
                f"{len(records)} result records; steps by their last status: "
                + (", ".join(f"{n} {s}" for s, n in sorted(counts.items())) or "none recorded") + ".", ""]
        if failed:
            text += ["Steps whose last attempt failed (their logs are in the full bundle):", ""]
            text += [f"- `{k}` (exit {steps[k]['exit']})" for k in failed] + [""]
        text += ["`runs/` holds the records, `net/` the network measurements, `steps.tsv` every step's last "
                 "status, `inventory.md` the machines, `scaling.md` the scaling of every arm. `python scripts/campaign_outputs.py ingest` turns this zip "
                 "into tables; `python -m nhdp_gnn.verify` checks it against MANIFEST.json.", ""]
        files["README.md"] = "\n".join(text).encode()
        listing = []
        for arc in sorted(files):
            src = files[arc]
            data = src if isinstance(src, bytes) else src.read_bytes()
            listing.append({"path": arc, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
        manifest = {"format": 1, "sweep": "cluster_campaign", "archive": archive,
                    "created": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
                    "bundled_with": code_version(), "records": len(records), "steps": counts,
                    "files": listing, "missing": []}
        files["MANIFEST.json"] = (json.dumps(manifest, indent=1) + "\n").encode()
        sums = [f"{e['sha256']}  {e['path']}" for e in listing]
        sums.append(f"{hashlib.sha256(files['MANIFEST.json']).hexdigest()}  MANIFEST.json")
        files["SHA256SUMS"] = ("\n".join(sorted(sums, key=lambda s: s.split("  ", 1)[1])) + "\n").encode()
        write_zip(out / f"{archive}.zip", f"campaign-{archive}", files)
        print(f"wrote {out / f'{archive}.zip'}: {len(files)} files")


# ----------------------------------------------------------------------------- ingest
def ingest(source: Path, out: Path) -> int:
    from nhdp_gnn.verify import open_bundle, verify

    report = verify(source, levels=("files",))
    if not report["ok"]:
        print(json.dumps(report["levels"].get("files", {}).get("failed", [])[:20], indent=1))
        print(f"{source}: the files do not match the manifest; nothing ingested")
        return 1
    with tempfile.TemporaryDirectory() as tmp:
        base = open_bundle(source, tmp)
        records = [r for _, r in load_records(base / "runs")]
        steps = read_steps(base / "steps.tsv")
        rows = scaling_rows([r for r in records if not str(r["config"].get("out_dir", "")).endswith("cluster-check")])
        out.mkdir(parents=True, exist_ok=True)
        inventory = (base / "inventory.md").read_text() if (base / "inventory.md").exists() else None
        if inventory is not None:
            (out / "inventory.md").write_text(inventory)
        net_files = sorted((base / "net").rglob("*.json")) if (base / "net").is_dir() else []
        for f in net_files:
            dst = out / "net" / f.relative_to(base / "net")
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(f.read_bytes())
    counts = step_counts(steps)
    lines = ["# Cluster campaign", "",
             f"Ingested from `{source.name}` by `scripts/campaign_outputs.py`: {len(records)} result records; steps by "
             "their last status: " + (", ".join(f"{n} {s}" for s, n in sorted(counts.items())) or "none") + ".", "",
             "Every timing below was measured by the runs on the machines that "
             + ("[inventory.md](inventory.md) lists." if inventory is not None else "the campaign ran on (no inventory "
                                                                                   "was recorded)."), ""]
    if net_files:
        lines += [f"Network measurements (steps 02-05): {len(net_files)} records in `net/`; "
                  "`python scripts/make_net_figures.py --cluster " + str(out / "net") + "` draws them next to the "
                  "emulated ones ([docs/NETWORK.md](../../docs/NETWORK.md)).", ""]
    bad = sorted((k, v) for k, v in steps.items() if v["status"] in ("failed", "skipped"))
    if bad:
        lines += ["## Steps that failed or were skipped", "", "| step | status | exit | seconds |", "|---|---|---|---|"]
        lines += [f"| `{k}` | {v['status']} | {v['exit']} | {v['seconds']} |" for k, v in bad] + [""]
    lines += ["## Scaling", "", "Mean ± 95% t-interval over seeds. Speed-up and efficiency of a run come from the "
              "one-rank run of the same graph, depth, model and seed (one rank has no partition and no cut edges; "
              "its row appears under the first partition with the cut edges dropped); without it they are left "
              "empty.", "", scaling_markdown(rows)]
    (out / "README.md").write_text("\n".join(lines) + "\n")
    if rows:
        with open(out / "scaling.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    with gzip.open(out / "runs.jsonl.gz", "wt") as fh:
        for r in sorted(records, key=lambda r: r["key"]):
            fh.write(json.dumps({k: v for k, v in r.items() if k != "curves"}) + "\n")
    print(f"ingested {len(records)} records, {len(rows)} scaling rows -> {out}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack")
    p.add_argument("--runs", type=Path, default=Path("runs/campaign"))
    p.add_argument("--logs", type=Path, default=Path("logs"))
    p.add_argument("--out", type=Path, default=Path("outputs"))
    p.add_argument("--configs", nargs="*", type=Path, default=[])
    i = sub.add_parser("ingest")
    i.add_argument("source", type=Path)
    i.add_argument("--out", type=Path, default=Path("results/cluster_campaign"))
    args = ap.parse_args(argv)
    if args.cmd == "pack":
        pack(args.runs, args.logs, args.out, args.configs)
        return 0
    return ingest(args.source, args.out)


if __name__ == "__main__":
    sys.exit(main())
