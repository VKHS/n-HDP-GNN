"""Repeat published runs and put the new results next to their records.

    python -m nhdp_gnn.repeat results/table3_semi --sample 8
    python -m nhdp_gnn.repeat artifacts/tag/noise --only "tag=sgc+gate,seed=0|1"
    python -m nhdp_gnn.repeat results artifacts --sample 12 --seed 7 --max-minutes 5      # folders are searched
    python -m nhdp_gnn.repeat results/table3_semi --against runs/table3_semi              # compare a sweep that ran already

Every ``runs.jsonl.gz`` of this repository holds one record per run: the whole configuration, the seeds, the scores, the
code commit and, since December 2026, the machine and the library versions.  This command picks records (all that match
``--only`` and ``--key``, or a random sample of them), runs their configurations again, each in a process of its own and
with an empty cache, and compares.

What to expect.  The same code, library versions and CPU give the same numbers to the last digit.  Another CPU model rounds
differently, and so does the same model when a cloud machine hides some of its instruction sets (AVX-512, for example):
most runs of GCN, SGC or APPNP still give the same score, single runs of n-HDP-GNN can move by a few points, because its
clustering amplifies the last digits, and the means over seeds stay where they are (docs/REPRODUCING.md).  So

  * a run on the same CPU model with the same instruction sets and library versions must be identical, and
  * over all repeated runs the mean difference must not be clearly away from zero.

The command ends with status 1 if either fails, if a run gives no result, or if a configuration no longer means the same
run (its key changed).  A run that was not repeated is never counted as reproduced.  ``--out`` keeps the new records, a
report (``report.md``) and the comparison (``report.json``).

``--against`` trains nothing.  It takes runs that exist already, for example a sweep that ``python -m nhdp_gnn.sweep`` has
just made on another machine, and judges them in the same way.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import statistics
import sys
import tempfile
from collections import Counter
from pathlib import Path

from .config import config_from_dict
from .metrics import paired_difference
from .sweep import DEFAULT_RUNNER, _describe, result_path, run_pool, total_memory_gb

ROOT = Path(__file__).resolve().parent.parent
# what a run computes; times, memory and the machine are left out
RESULTS = ("metric", "val", "test", "test_macro_f1", "test_balanced_acc", "best_epoch", "epochs_run", "n_params", "n_train",
           "n_val", "n_test", "embedding", "probe", "planted", "by_class")
STAGES = ("nhdp_elbo_final", "nhdp_iters", "num_communities", "num_super_communities", "assign_k")
TOLERANCE = 0.5                                  # points: a mean difference below this is no failure, however small its interval


# ----------------------------------------------------------------------------- the records
def record_files(paths) -> list[Path]:
    """Every ``runs.jsonl.gz`` in or below the given files and folders."""
    out = []
    for p in map(Path, paths):
        if not p.exists():
            raise SystemExit(f"{p} does not exist")
        found = [p] if p.is_file() else sorted(p.rglob("runs.jsonl.gz"))
        if not found:
            print(f"{p}: no run records here", file=sys.stderr)
        out += [f for f in found if f not in out]
    if not out:
        raise SystemExit("no runs.jsonl.gz in " + ", ".join(map(str, paths)))
    return out


def read(path: Path) -> list[dict]:
    """The records of one file, each with where it comes from (``source``) and its sweep."""
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    name = path.parent.resolve()
    name = name.relative_to(ROOT).as_posix() if name.is_relative_to(ROOT) else name.name
    cells = {}                                   # the runs that differ only in their seed: how much do they scatter?
    for r in rows:
        try:                                     # the key of the same configuration with seed 0; the tag is not part of a key
            r["cell"] = config_from_dict({**r["config"], "seed": 0}).key() + r["config"].get("tag", "")
        except ValueError:                       # settings of another version
            r["cell"] = r["key"]
        if r.get("test") is not None:
            cells.setdefault(r["cell"], []).append(100.0 * r["test"])
    scatter = {k: statistics.stdev(v) if len(v) > 2 else None for k, v in cells.items()}
    return [{**r, "source": name, "sweep": r.get("sweep") or Path(r["config"].get("out_dir", "")).name, "seed_sd": scatter.get(r.pop("cell"))}
            for r in rows]


def _sweep_file(sweep: str) -> dict:
    import tomllib

    path = ROOT / "configs" / f"{sweep}.toml"
    return tomllib.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def runner_of(sweep: str) -> str:
    """The function that made the runs of a sweep, as its file in configs/ names it."""
    return _sweep_file(sweep).get("runner", DEFAULT_RUNNER)


def louvain_of(r: dict) -> str:
    """The implementation of Louvain that the run used.  Later records say so themselves; for the earlier ones the sweep
    file does (``env``); the demonstration has none, and it ran where igraph was not installed."""
    named = r["config"].get("louvain_backend", "auto")
    return ((r.get("stages") or {}).get("louvain_backend") or (named if named != "auto" else None)
            or _sweep_file(r["sweep"]).get("env", {}).get("NHDP_LOUVAIN") or "networkx")


def minutes(r: dict) -> float | None:
    """How long the run took when it was recorded, or None."""
    t = r.get("timings")
    if t:
        return (t.get("train_s", 0.0) + t.get("stages_s", 0.0)) / 60
    s = r.get("systems") or {}
    if "time_per_epoch_s" in s and r.get("epochs_run"):
        return (s["time_per_epoch_s"] * r["epochs_run"] + s.get("stages_s", 0.0)) / 60
    return None


def obstacle(r: dict, max_minutes: float, memory_gb: float, cores: int) -> str | None:
    """Why this record is left out of a random sample on this machine, or None."""
    import importlib.util

    c, t = r["config"], minutes(r)
    if "test" not in r or r.get("test") is None:
        return "without a score"                  # measurements of memory or traffic
    if t is None:
        return "without a recorded time"
    if t > max_minutes:
        return f"longer than {max_minutes:g} minutes"
    if (r.get("peak_rss_mb") or 0) / 1024 > memory_gb:
        return "for more memory than this machine has"
    if (r.get("world_size") or 1) > cores:
        return "for more processes than this machine has cores"
    if str(c.get("dataset", "")).startswith("ogbn") and importlib.util.find_spec("ogb") is None:
        return "for the package ogb"
    return None


def pick(files: list[Path], only: dict | None = None, keys=(), sample: int = 0, seed: int = 0, max_minutes: float = 10.0,
         memory_gb: float = 1e9, cores: int = 10**6) -> tuple[list[dict], Counter]:
    """The records to repeat, and why others were left out of the draw.  A sample takes the folders in turn, so that a
    folder with many runs does not crowd out the others; the same seed draws the same records."""
    allowed = {k: str(v).split("|") for k, v in (only or {}).items()}
    pools, left = [], Counter()
    for f in files:
        pool = []
        for r in read(f):
            if any(str(r["config"].get(k)) not in vs for k, vs in allowed.items()) or (keys and r["key"] not in keys):
                continue
            why = obstacle(r, max_minutes, memory_gb, cores) if sample else None
            if why:
                left[why] += 1
            else:
                pool.append(r)
        if pool:
            pools.append(sorted(pool, key=lambda r: r["key"]))
    if not sample:
        return [r for pool in pools for r in pool], left
    rng = random.Random(seed)
    rng.shuffle(pools)
    for pool in pools:
        rng.shuffle(pool)
    out = []
    while pools and len(out) < sample:
        for pool in pools:
            if pool and len(out) < sample:
                out.append(pool.pop())
        pools = [pool for pool in pools if pool]
    return out, left


# ----------------------------------------------------------------------------- the comparison
def _versions(r: dict) -> dict:
    e = r.get("environment") or {}
    return {"python": e.get("python"), **(e.get("packages") or {})} if e else {}


def compare(old: dict, new: dict) -> dict:
    """One line of the report: the two scores, whether everything that both runs computed is equal, and what differs
    between the two machines.  ``same_machine`` is None when a record does not say enough about its machine."""
    same = all(old[k] == new[k] for k in RESULTS if k in old and k in new)
    a, b = old.get("stages") or {}, new.get("stages") or {}
    same &= all(a[k] == b[k] for k in STAGES if k in a and k in b)
    cpu, simd = ([(r.get("environment") or {}).get(k) for r in (old, new)] for k in ("cpu_model", "cpu_simd"))
    va, vb = _versions(old), _versions(new)
    versions = {k: [va[k], vb.get(k)] for k in va if va[k] != vb.get(k)} if va else None
    instructions = None if None in simd else sorted(simd[0]) == sorted(simd[1])
    cpus = ("another CPU model" if cpu[0] != cpu[1] else "the same CPU model with other instruction sets" if instructions is False else "")
    other = " and ".join(x for x in (cpus, "other versions" if versions else "") if x)
    if None in cpu:
        comparable, why = None, "the record does not name its machine"
    elif other:
        comparable, why = False, other
    elif instructions is None:
        comparable, why = None, "the record does not name the instruction sets of its CPU"
    else:
        comparable, why = True, "although CPU, instruction sets and versions are the same"
    verdict = "identical in every digit" if same else ("same score; " if old["test"] == new["test"] else "other score; ") + why
    return {"source": old["source"], "key": old["key"], "run": _describe(config_from_dict(old["config"])),
            "recorded": old["test"], "repeated": new["test"], "points": 100.0 * (new["test"] - old["test"]),
            "seed_sd": old.get("seed_sd"), "same_score": old["test"] == new["test"], "identical": same, "verdict": verdict,
            "same_machine": comparable, "cpu_recorded": cpu[0], "cpu_repeated": cpu[1], "same_instructions": instructions,
            "versions": versions or {}, "commit_recorded": old.get("code_commit"), "commit_repeated": new.get("code_commit")}


def judge(rows: list[dict], failed: list[dict]) -> dict:
    """The summary and the reasons, if any, why the sample does not count as reproduced."""
    problems = [f"{len(failed)} of {len(failed) + len(rows)} runs gave no result"] if failed else []
    broken = [r for r in rows if r["same_machine"] and not r["identical"]]
    if broken:
        problems.append(f"{len(broken)} runs differ although CPU, instruction sets and versions are the same")
    out = {"runs": len(rows), "same_score": sum(r["same_score"] for r in rows), "identical": sum(r["identical"] for r in rows),
           "same_machine": sum(bool(r["same_machine"]) for r in rows)}
    if rows:
        d = paired_difference([r["repeated"] for r in rows], [r["recorded"] for r in rows])
        out.update(mean=100.0 * d["mean"], ci95=100.0 * d["ci95"] if len(rows) > 1 else None,
                   largest=max(rows, key=lambda r: abs(r["points"]))["points"])
        if len(rows) > 2 and abs(out["mean"]) > max(out["ci95"], TOLERANCE):
            problems.append(f"the mean difference of {out['mean']:+.2f} points is clearly away from zero")
    else:
        problems = problems or ["no run was repeated"]
    return {**out, "problems": problems, "reproduced": not problems}


def report(rows: list[dict], failed: list[dict], summary: dict, left: Counter) -> str:
    pct = lambda x: f"{100 * x:.2f}"  # noqa: E731
    lines = ["# Published runs, repeated", "",
             f"**{'Reproduced' if summary['reproduced'] else 'Not reproduced: ' + '; '.join(summary['problems'])}.** "
             f"Of {summary['runs']} repeated run{'s' if summary['runs'] != 1 else ''}, {summary['same_score']} gave exactly the recorded score "
             f"and {summary['identical']} agreed in every digit of everything they compute."]
    if rows:
        ci = f" (95% interval ± {summary['ci95']:.2f})" if summary["ci95"] is not None else ""
        lines[-1] += f" Mean difference {summary['mean']:+.2f} points{ci}, largest {summary['largest']:+.2f}."
        lines += ["", "*Scatter*: the standard deviation of the recorded scores over the seeds of the same configuration, in points.", "",
                  "| from | run | recorded, % | repeated, % | points | scatter | |", "|---|---|---|---|---|---|---|"]
        lines += [f"| {r['source']} | {r['run']} | {pct(r['recorded'])} | {pct(r['repeated'])} | "
                  f"{'0' if r['same_score'] else format(r['points'], '+.2f')} | {'' if r.get('seed_sd') is None else format(r['seed_sd'], '.1f')} | "
                  f"{r['verdict']} |" for r in rows]
        cpus = lambda k: ", ".join(f"{c or 'not recorded'} ({n})" for c, n in Counter(r[k] for r in rows).most_common())  # noqa: E731
        lines += ["", f"CPU models of the records: {cpus('cpu_recorded')}. Of the repeated runs: {cpus('cpu_repeated')}."]
        changed = {k: v for r in rows for k, v in r["versions"].items()}
        if changed:
            lines.append("Library versions that differ from the records: "
                         + ", ".join(f"{k} {a} there, {b} here" for k, (a, b) in sorted(changed.items())) + ".")
    for f in failed:
        lines += ["", f"No result: {f['source']} {f['key']} ({f['run']}): {f['reason']}"]
    if left:
        lines += ["", "Not in the draw: " + ", ".join(f"{n:,} run{'s' if n != 1 else ''} {why}" for why, n in left.most_common()) + "."]
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------- running
def repeat(records: list[dict], out: Path, root: str, workers: int, memory_gb: float, kill_minutes: float = 0.0) -> tuple:
    """Run the configurations of ``records`` again; returns the comparisons and the runs without a result."""
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"                   # as in every published run
    jobs, failed = {}, []
    for r in records:
        note = {"source": r["source"], "key": r["key"], "run": r["config"].get("dataset", "?")}
        try:
            cfg = config_from_dict({**r["config"], "root": root, "out_dir": str(out / "runs" / r["sweep"]),
                                    "cache_dir": str(out / "cache" / r["key"])})
        except ValueError as e:
            failed.append({**note, "reason": f"this version does not know its settings ({e})"})
            continue
        if cfg.key() != r["key"]:
            failed.append({**note, "reason": f"in this version its configuration is another run ({cfg.key()})"})
            continue
        jobs.setdefault((runner_of(r["sweep"]), louvain_of(r)), []).append((r, cfg))
    rows = []
    for (runner, louvain), todo in jobs.items():
        os.environ["NHDP_LOUVAIN"] = louvain     # what "auto" means; a configuration that names its own is not changed
        run_pool([cfg for _, cfg in todo], workers, memory_gb, kill_minutes, runner=runner)
        for r, cfg in todo:
            if result_path(cfg).exists():
                rows.append(compare(r, json.loads(result_path(cfg).read_text(encoding="utf-8"))))
            else:
                log = Path(cfg.out_dir) / f"{cfg.key()}.failed.json"
                why = json.loads(log.read_text(encoding="utf-8"))["failure"]["detail"].strip().splitlines()[-1] if log.exists() else "stopped"
                failed.append({"source": r["source"], "key": r["key"], "run": _describe(cfg), "reason": why})
    return rows, failed


def existing(path: Path) -> dict[str, dict]:
    """The runs with a score in a folder of ``nhdp_gnn.sweep`` (one JSON file per run), or in ``runs.jsonl.gz`` files, by key."""
    if not path.exists():
        raise SystemExit(f"{path} does not exist")
    packed = [path] if path.is_file() else sorted(path.rglob("runs.jsonl.gz"))
    rows = [r for f in packed for r in read(f)]
    if path.is_dir():
        rows += [json.loads(f.read_text(encoding="utf-8")) for f in sorted(path.rglob("*.json")) if not f.name.endswith(".failed.json")]
    return {r["key"]: r for r in rows if isinstance(r, dict) and "key" in r and "config" in r and r.get("test") is not None}


def with_scatter(rows: list[dict]) -> list[dict]:
    """The rows of an older report with the scatter of the seeds, looked up in the committed records."""
    known = {}
    for r in rows:
        if "seed_sd" not in r:
            path = ROOT / r["source"] / "runs.jsonl.gz"
            if path.exists() and r["source"] not in known:
                known[r["source"]] = {x["key"]: x["seed_sd"] for x in read(path)}
            r["seed_sd"] = known.get(r["source"], {}).get(r["key"])
    return rows


def conclude(rows: list[dict], failed: list[dict], left: Counter, out: Path | None, places=()) -> int:
    """Print the report, keep it in ``out``, and return the exit status.  ``places``: the folders that the runs came from."""
    summary = judge(rows, failed)
    text = report(rows, failed, summary, left)
    if out:
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.md").write_text(text, encoding="utf-8")
        (out / "report.json").write_text(json.dumps({**summary, "drawn_from": [str(x) for x in places], "not_drawn": left, "comparisons": rows,
                                                      "failed": failed}, indent=1) + "\n",
                                         encoding="utf-8")
    print("\n" + text)
    return 0 if summary["reproduced"] else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m nhdp_gnn.repeat", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("records", nargs="*", help="folders with runs.jsonl.gz, e.g. results/table3_semi or artifacts/tag")
    ap.add_argument("--only", default="", help="comma-separated key=value filters on the configuration; a value may be a|b|c")
    ap.add_argument("--key", action="append", default=[], help="repeat this run (its key; may be given several times)")
    ap.add_argument("--sample", type=int, default=0, help="repeat a random sample of this size (default: everything selected)")
    ap.add_argument("--seed", type=int, default=0, help="draws the sample")
    ap.add_argument("--shard", default="0/1", help="i/n: take every n-th of the drawn runs, starting at i")
    ap.add_argument("--max-minutes", type=float, default=10.0, help="a sample holds only runs that took at most this long (default 10)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2), help="runs at a time, one thread each")
    ap.add_argument("--memory-gb", type=float, default=None, help="memory for all of them together (default: 85%% of the machine)")
    ap.add_argument("--root", default="data", help="folder of the datasets")
    ap.add_argument("--out", type=Path, default=None, help="keep the new records and the report here (default: a temporary folder)")
    ap.add_argument("--dry-run", action="store_true", help="list the runs and their recorded time, and stop")
    ap.add_argument("--against", type=Path, default=None, metavar="RUNS",
                    help="train nothing: compare the records with the runs in this folder (e.g. runs/table3_semi) or runs.jsonl.gz")
    ap.add_argument("--combine", nargs="+", type=Path, metavar="REPORT", help="judge the report.json files of several machines together")
    args = ap.parse_args(argv)
    if args.combine:
        parts = [json.loads(p.read_text(encoding="utf-8")) for p in args.combine]
        # the parts of one draw left out the same runs; other folders are another draw
        left = sum((Counter(n) for n in {tuple(p.get("drawn_from") or ()): p.get("not_drawn") or {} for p in parts}.values()), Counter())
        return conclude(with_scatter([r for p in parts for r in p["comparisons"]]), [f for p in parts for f in p["failed"]], left, args.out,
                        sorted({x for p in parts for x in p.get("drawn_from") or ()}))
    if not args.records:
        ap.error("name a folder with run records, e.g. results/table3_semi")
    only = dict(kv.split("=", 1) for kv in args.only.split(",") if kv)
    if args.against:
        there, old = existing(args.against), [r for r in pick(record_files(args.records), only, args.key)[0] if r.get("test") is not None]
        rows = [compare(r, there[r["key"]]) for r in old if r["key"] in there]
        print(f"{len(rows)} of {len(old):,} published runs are in {args.against}")
        return conclude(rows, [], Counter({"that " + str(args.against) + " does not have": len(old) - len(rows)} if len(rows) < len(old) else {}), args.out, args.records)
    memory = args.memory_gb if args.memory_gb is not None else 0.85 * total_memory_gb()
    records, left = pick(record_files(args.records), only, args.key, args.sample, args.seed, args.max_minutes, memory, os.cpu_count() or 1)
    i, n = (int(x) for x in args.shard.split("/"))
    records = records[i::n]
    if not records:
        print("no record matches" + ("; left out: " + ", ".join(f"{v} runs {k}" for k, v in left.items()) if left else ""))
        return 1
    known = [m for m in map(minutes, records) if m is not None]
    print(f"{len(records)} runs, {sum(known):.0f} minutes of computing when they were recorded, {args.workers} at a time", flush=True)
    if args.dry_run:
        for r in records:
            m = minutes(r)
            print(f"  {r['source']}  {r['key']}  {_describe(config_from_dict(r['config']))}  test {100 * r['test']:.2f}%"
                  + (f"  {m:.1f} min" if m is not None else ""))
        return 0
    with tempfile.TemporaryDirectory(prefix="nhdp-repeat-") as tmp:
        rows, failed = repeat(records, args.out or Path(tmp), args.root, args.workers, memory)
    return conclude(rows, failed, left, args.out, args.records)


if __name__ == "__main__":
    sys.exit(main())
