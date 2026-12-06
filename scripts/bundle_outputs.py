#!/usr/bin/env python
"""Gather the records and saved files of a sweep into two zip files: minimal.zip and full.zip.

    python scripts/bundle_outputs.py configs/tuned_final.toml --runs runs/tuned_final --out outputs
    python scripts/bundle_outputs.py configs/tuned_final.toml --runs collected --runs merged \\
        --tables results/tuned_final --out outputs

minimal.zip  ``<name>-minimal/``: every result and failure record of the sweep (``runs/<key>.json``,
             ``runs/<key>.failed.json``), the tables (``tables/``, from ``--tables``), README.md,
             MANIFEST.json and SHA256SUMS.
full.zip     ``<name>-full/``: the same, plus the files the runs saved next to their records (nhdp_gnn/outputs.py):
             predictions, weights and stage outputs.  Written only when some record lists such files.

For a run recorded in several ``--runs`` directories the first one given wins; its files are looked up next to it
first, then in the other directories (a resumed sweep has its records on the results branch and its files in the
artifacts of the jobs that ran it).  A file that a record lists and that is not found, or whose SHA-256 differs
from the one in the record, is not bundled: MANIFEST.json lists it under ``missing``, the script says so, and
``python -m nhdp_gnn.verify`` fails on it.  Nothing is filled in.

MANIFEST.json gives the sweep, the code commit, the expected, recorded, failed and not-run counts and the path, size
and SHA-256 of every file of its zip; SHA256SUMS holds the same hashes for ``sha256sum -c``.  Entries are sorted and
their time stamps fixed, so the same inputs give byte-identical zip files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tomllib
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from nhdp_gnn.config import RunConfig, _parse_value  # noqa: E402
from nhdp_gnn.outputs import KINDS, sha256_file  # noqa: E402
from nhdp_gnn.sweep import expand, select  # noqa: E402
from nhdp_gnn.utils import code_version  # noqa: E402

ZIP_TIME = (1980, 1, 1, 0, 0, 0)


def collect(expected: set, run_dirs: list[Path]):
    """(records {key: (path, record)}, failures {key: (path, record)}) of the expected keys; first directory wins."""
    records, failures = {}, {}
    for d in run_dirs:
        for f in sorted(d.rglob("*.json")):
            try:
                rec = json.loads(f.read_text())
            except (OSError, ValueError):
                continue
            if not isinstance(rec, dict) or rec.get("key") not in expected or "config" not in rec:
                continue
            (failures if "failure" in rec else records).setdefault(rec["key"], (f, rec))
    for key in records:
        failures.pop(key, None)                           # a completed run supersedes an earlier failure
    return records, failures


def find_file(name: str, near: Path, run_dirs: list[Path], sha256: str):
    """The first copy of ``name`` with the recorded hash: next to its record, then anywhere under ``run_dirs``;
    (path or None, problem)."""
    candidates = [near / name] + [p for d in run_dirs for p in sorted(d.rglob(name))]
    seen, mismatch = set(), False
    for p in candidates:
        if p in seen or not p.is_file():
            continue
        seen.add(p)
        if sha256_file(p) == sha256:
            return p, ""
        mismatch = True
    return None, ("a copy was found, but its SHA-256 differs from the record" if mismatch else "not found")


def write_zip(path: Path, top: str, files: dict[str, Path | bytes]) -> None:
    """A zip with sorted entries under ``top/`` and fixed time stamps; values are source paths or contents."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as z:
        for arc in sorted(files):
            info = zipfile.ZipInfo(f"{top}/{arc}", date_time=ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            src = files[arc]
            with z.open(info, "w", force_zip64=True) as out:
                if isinstance(src, bytes):
                    out.write(src)
                else:
                    with open(src, "rb") as fh:
                        while block := fh.read(1 << 20):
                            out.write(block)
    tmp.replace(path)


def _readme(name: str, archive: str, config: str, counts: dict) -> str:
    lines = [f"# {name}: {archive} bundle", "",
             f"Records of the sweep `{config}`: {counts['expected']} runs expected, {counts['completed']} completed, "
             f"{counts['failed']} failed, {counts['not_run']} not run. A failed run has a `runs/<key>.failed.json` "
             "record that gives the reason; a run that did not run has no record. Nothing is imputed.", ""]
    if archive == "full":
        lines += ["`runs/` also holds what the runs saved next to their records (see `nhdp_gnn/outputs.py` in the "
                  "repository): `pred_<key>.npz` (predicted classes, and logits where the weights were saved), "
                  "`ckpt_<key>.pt` (the selected weights) and `stages_<key>.npz` (the stage outputs the model was "
                  "trained on).", ""]
    else:
        lines += ["Predictions, weights and stage outputs are in the full bundle.", ""]
    lines += ["Check it with the repository's code:", "", "```",
              f"python -m nhdp_gnn.verify {archive}.zip            # files, scores and models, as far as the bundle allows",
              "sha256sum -c SHA256SUMS                       # the hashes alone, in the unpacked directory", "```", "",
              "`MANIFEST.json` lists every file with its size and SHA-256; every record lists the files of its run with "
              "theirs. `tables/` holds the tables built from these records.", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--runs", action="append", required=True, help="directory of records and files (may repeat)")
    ap.add_argument("--tables", default=None, help="the sweep's tables (scripts/make_tables.py --out)")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--only", default="")
    ap.add_argument("--set", action="append", default=[])
    args = ap.parse_args(argv)

    spec = tomllib.loads(Path(args.config).read_text())
    name = spec.get("name", Path(args.config).stem)
    defaults = RunConfig()
    only = dict(kv.split("=", 1) for kv in args.only.split(",") if kv)
    overrides = {k: _parse_value(v, getattr(defaults, k)) for k, v in (kv.split("=", 1) for kv in args.set)}
    expected = {c.key() for c in select(expand(spec), only, (0, 1), overrides)}
    run_dirs = [Path(d) for d in args.runs if Path(d).exists()]
    records, failures = collect(expected, run_dirs)

    minimal: dict[str, Path | bytes] = {}
    extra: dict[str, Path] = {}
    missing = []
    for key, (path, rec) in sorted(records.items()):
        minimal[f"runs/{key}.json"] = path
        for kind, entry in sorted(rec.get("files", {}).items()):
            if kind not in KINDS:
                continue
            found, problem = find_file(entry["name"], path.parent, run_dirs, entry["sha256"])
            if found is None:
                missing.append({"key": key, "kind": kind, "name": entry["name"], "problem": problem})
            else:
                extra[f"runs/{entry['name']}"] = found
    for key, (path, _) in sorted(failures.items()):
        minimal[f"runs/{key}.failed.json"] = path
    if args.tables and Path(args.tables).is_dir():
        for f in sorted(Path(args.tables).rglob("*")):
            if f.is_file() and f.name not in ("runs.jsonl.gz", "failures.jsonl.gz"):
                minimal[f"tables/{f.relative_to(args.tables).as_posix()}"] = f

    counts = {"expected": len(expected), "completed": len(records), "failed": len(failures),
              "not_run": len(expected - set(records) - set(failures))}
    left_out = {k: sum(1 for _, (_, r) in records.items() if k in r.get("files", {})) for k in KINDS}
    out = Path(args.out)
    archives = [("minimal", minimal)] + ([("full", {**minimal, **extra})] if extra or missing else [])
    for archive, files in archives:
        files = dict(files)
        files["README.md"] = _readme(name, archive, args.config, counts).encode()
        listing = []
        for arc in sorted(files):
            src = files[arc]
            data_len = len(src) if isinstance(src, bytes) else src.stat().st_size
            digest = hashlib.sha256(src).hexdigest() if isinstance(src, bytes) else sha256_file(src)
            listing.append({"path": arc, "bytes": data_len, "sha256": digest})
        manifest = {"format": 1, "sweep": name, "config": args.config, "archive": archive,
                    "selection": {"only": args.only, "set": args.set},
                    "created": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
                    "bundled_with": code_version(), **counts,
                    "code_commits_of_runs": sorted({r.get("code_commit") for _, r in records.values()
                                                    if r.get("code_commit")}),
                    "files": listing, "missing": missing if archive == "full" else [],
                    "left_out": left_out if archive == "minimal" else {}}
        files["MANIFEST.json"] = (json.dumps(manifest, indent=1) + "\n").encode()
        sums = [f"{e['sha256']}  {e['path']}" for e in listing]
        sums.append(f"{hashlib.sha256(files['MANIFEST.json']).hexdigest()}  MANIFEST.json")
        files["SHA256SUMS"] = ("\n".join(sorted(sums, key=lambda s: s.split('  ', 1)[1])) + "\n").encode()
        write_zip(out / f"{archive}.zip", f"{name}-{archive}", files)
        size = (out / f"{archive}.zip").stat().st_size
        print(f"wrote {out / f'{archive}.zip'}: {len(files)} files, {size / 1e6:.1f} MB")
    print(f"{name}: {counts['expected']} runs expected, {counts['completed']} completed, {counts['failed']} failed, "
          f"{counts['not_run']} not run; {len(extra)} saved files bundled, {len(missing)} missing")
    for m in missing[:20]:
        print(f"  missing: {m['name']} (run {m['key']}): {m['problem']}")
    if missing:
        print(f"::warning::{len(missing)} files listed by their records are not in the full bundle "
              "(see MANIFEST.json, 'missing')")
    return 0


if __name__ == "__main__":
    sys.exit(main())
