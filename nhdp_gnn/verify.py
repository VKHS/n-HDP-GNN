"""Check the saved outputs of a sweep: files against their hashes, scores against the predictions, models against
the outputs they gave.

    python -m nhdp_gnn.verify outputs/full.zip                          # every check the bundle allows
    python -m nhdp_gnn.verify outputs/full.zip --level files,scores     # no PyTorch needed
    python -m nhdp_gnn.verify runs/tuned_final --only dataset=cora --limit 5 --report verify.json

The argument is a bundle written by scripts/bundle_outputs.py (``minimal.zip``, ``full.zip`` or the directory one
unpacks to) or a run directory (``runs/<sweep>``) whose records list their files (see nhdp_gnn/outputs.py).  Three
levels of checks:

files   every record's configuration hashes to the record's key; every file of the manifest has the size and
        SHA-256 the manifest gives; every file a record lists has the size and SHA-256 the record gives (the record
        carries the hash, so the published JSON pins the downloaded file).  A file a record lists that is missing
        fails, except the predictions, weights and stage files a minimal bundle leaves out by design.
scores  for every run with saved predictions, the validation and test scores computed again from the predictions,
        the dataset's labels and the run's split equal the recorded ones.  Needs the datasets (downloaded to
        ``--root`` on first use), not PyTorch.
model   for every run with saved weights, the model is built from the run's configuration, loaded with the weights
        and evaluated on the saved stage outputs; its logits must agree with the saved logits to within ``--rtol``
        times their scale (the largest absolute saved logit, at least 1).  The report gives the largest difference,
        the predictions that changed and the scores obtained.  Repeats on one CPU model are bit-identical; on another
        CPU model floating-point results can differ in the last bits (docs/REPRODUCING.md).  Needs PyTorch.

A check that cannot run (no predictions in a minimal bundle, PyTorch not installed) is reported as skipped, never
as passed.  The exit status is 0 when at least one check ran, every check that ran passed and no listed file is
missing; 1 otherwise.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from .config import config_from_dict
from .outputs import load_predictions, sha256_file

LEVELS = ("files", "scores", "model")
LEFT_OUT_OF_MINIMAL = ("predictions", "checkpoint", "stages")


# ----------------------------------------------------------------------------- reading a bundle
def open_bundle(path, tmp) -> Path:
    """The directory holding the bundle or the runs: ``path`` itself, or a zip file unpacked into ``tmp``."""
    path = Path(path)
    if path.is_dir():
        return path
    if not zipfile.is_zipfile(path):
        raise ValueError(f"{path}: neither a directory nor a zip file")
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            parts = Path(name).parts
            if name.startswith(("/", "\\")) or ".." in parts or (parts and ":" in parts[0]):
                raise ValueError(f"{path}: refusing a member with an unsafe name: {name!r}")
        z.extractall(tmp)
    entries = [p for p in Path(tmp).iterdir()]
    return entries[0] if len(entries) == 1 and entries[0].is_dir() else Path(tmp)


def read_bundle(root: Path):
    """(manifest or None, [(record path, record)], [(failure path, record)])."""
    manifest = json.loads((root / "MANIFEST.json").read_text()) if (root / "MANIFEST.json").exists() else None
    records, failures = [], []
    for f in sorted(root.rglob("*.json")):
        if f.name == "MANIFEST.json":
            continue
        try:
            d = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(d, dict) and "config" in d and "key" in d:
            (failures if "failure" in d else records).append((f, d))
    return manifest, records, failures


def _matches(record: dict, only: dict) -> bool:
    cfg = record["config"]
    return all(str(cfg.get(k, record.get(k))) in values for k, values in only.items())


def _sample(items: list, limit: int | None) -> list:
    """At most ``limit`` items, the first by key: keys are hashes, so this is a fixed, unbiased subset."""
    items = sorted(items, key=lambda item: item[1]["key"])
    return items if not limit or limit <= 0 else items[:limit]


# ----------------------------------------------------------------------------- the checks
def check_files(root: Path, manifest, records, archive: str) -> dict:
    failed, checked, not_in_bundle = [], 0, 0
    for entry in (manifest or {}).get("files", []):
        checked += 1
        path = root / entry["path"]
        if not path.exists():
            failed.append({"file": entry["path"], "problem": "listed in the manifest, missing"})
        elif path.stat().st_size != entry["bytes"] or sha256_file(path) != entry["sha256"]:
            failed.append({"file": entry["path"], "problem": "size or SHA-256 differs from the manifest"})
    for entry in (manifest or {}).get("missing", []):
        failed.append({"file": entry["name"], "key": entry["key"],
                       "problem": "listed by its record, not collected into the bundle"})
    for path, rec in records:
        checked += 1
        try:
            key = config_from_dict(rec["config"]).key()
        except (TypeError, ValueError) as e:
            failed.append({"key": rec["key"], "problem": f"configuration does not load: {e}"})
            continue
        expected = rec["key"]
        suffix = f"-ddp{rec.get('world_size')}"
        if rec.get("world_size") and expected.endswith(suffix):    # a distributed run's own record
            expected = expected[: -len(suffix)]
        if key != expected:
            failed.append({"key": rec["key"], "problem": f"configuration hashes to {key}, not to the record's key"})
        for kind, entry in rec.get("files", {}).items():
            f = path.parent / entry["name"]
            if not f.exists():
                if archive == "minimal" and kind in LEFT_OUT_OF_MINIMAL:
                    not_in_bundle += 1
                elif not any(m["name"] == entry["name"] for m in (manifest or {}).get("missing", [])):
                    failed.append({"key": rec["key"], "file": entry["name"], "problem": "listed by its record, missing"})
                continue
            checked += 1
            if f.stat().st_size != entry["bytes"] or sha256_file(f) != entry["sha256"]:
                failed.append({"key": rec["key"], "file": entry["name"],
                               "problem": "size or SHA-256 differs from the record"})
    return {"ran": True, "checked": checked, "failed": failed, "left_out_of_minimal": not_in_bundle}


class _Datasets:
    """Each dataset loaded once."""

    def __init__(self, root: str):
        self.root, self.cache = root, {}

    def get(self, cfg):
        from .data import load_dataset
        from .tag import is_tag

        # a synthetic text-attributed graph is another one for every seed, the other datasets do not depend on it
        k = (cfg.dataset, json.dumps(cfg.synthetic, sort_keys=True), cfg.seed if "+" in cfg.dataset or is_tag(cfg.dataset) else 0)
        if k not in self.cache:
            self.cache[k] = load_dataset(cfg.dataset, self.root, cfg.synthetic, cfg.seed)
        return self.cache[k]


def _num(v) -> float:
    return float("nan") if v is None else float(v)


def _same(a: float, b: float) -> bool:
    return (math.isnan(a) and math.isnan(b)) or a == b


def check_scores(runs, datasets: _Datasets) -> dict:
    from .metrics import score
    from .splits import split_for

    failed, results = [], {}
    for path, rec in runs:
        cfg = config_from_dict(rec["config"])
        data = datasets.get(cfg)
        split = split_for(cfg, data)
        saved = load_predictions(path.parent / rec["files"]["predictions"]["name"])
        outputs = saved["scores"] if data.multilabel else saved["pred"]
        if outputs.shape[0] != data.num_nodes:
            failed.append({"key": rec["key"], "problem": f"{outputs.shape[0]} predictions for {data.num_nodes} nodes"})
            continue
        y = np.asarray(data.y)
        val, test = score(outputs, y, split[1], data.multilabel), score(outputs, y, split[2], data.multilabel)
        results[rec["key"]] = {"val": val, "test": test, "recorded_val": rec["val"], "recorded_test": rec["test"]}
        if not (_same(val, _num(rec["val"])) and _same(test, _num(rec["test"]))):
            failed.append({"key": rec["key"], "problem": f"scores from the predictions (val {val!r}, test {test!r}) "
                                                         f"differ from the record (val {rec['val']!r}, test {rec['test']!r})"})
    return {"ran": True, "checked": len(runs), "failed": failed, "runs": results}


def check_models(runs, datasets: _Datasets, rtol: float, threads: int = 0) -> dict:
    import torch

    from .metrics import score
    from .outputs import load_checkpoint
    from .pipeline import build_batches, load_stages
    from .splits import split_for
    from .train import build_model, predict

    if threads:
        torch.set_num_threads(threads)
    failed, results = [], {}
    for path, rec in runs:
        files = rec["files"]
        cfg = config_from_dict(rec["config"])
        ck = load_checkpoint(path.parent / files["checkpoint"]["name"])
        if ck["key"] != rec["key"]:
            failed.append({"key": rec["key"], "problem": f"the checkpoint belongs to run {ck['key']}"})
            continue
        data = datasets.get(cfg)
        split = split_for(cfg, data)
        stages = load_stages(path.parent / files["stages"]["name"])
        batches = build_batches(data, stages, split, gate=cfg.gate, device="cpu", edge_gate=cfg.edge_gate,
                                gate_strength=cfg.gate_strength)
        model = build_model(cfg, ck["in_dim"], ck["out_dim"], ck["aux_classes"])
        model.load_state_dict(ck["state_dict"])
        logits, _ = predict(model, batches, data.num_nodes)
        saved = load_predictions(path.parent / files["predictions"]["name"])
        ref = saved["scores"] if data.multilabel else saved.get("logits")
        if ref is None:
            failed.append({"key": rec["key"], "problem": "the predictions file holds no logits"})
            continue
        diff = float(np.abs(logits.astype(np.float64) - ref).max()) if ref.size else 0.0
        scale = max(1.0, float(np.abs(ref).max())) if ref.size else 1.0
        y = np.asarray(data.y)
        out = {"max_abs_diff": diff, "scale": scale, "relative": diff / scale, "identical": diff == 0.0,
               "val": score(logits, y, split[1], data.multilabel), "test": score(logits, y, split[2], data.multilabel),
               "recorded_val": rec["val"], "recorded_test": rec["test"]}
        if not data.multilabel:
            changed = logits.argmax(1) != saved["pred"]
            out.update({"changed_predictions": int(changed.sum()), "changed_val": int((changed & split[1]).sum()),
                        "changed_test": int((changed & split[2]).sum())})
        results[rec["key"]] = out
        if not diff <= rtol * scale:
            failed.append({"key": rec["key"], "problem": f"logits differ from the saved ones by {diff:.3g} "
                                                         f"({diff / scale:.3g} of their scale; tolerance {rtol:g})"})
    return {"ran": True, "checked": len(runs), "failed": failed, "runs": results}


# ----------------------------------------------------------------------------- driver
def verify(path, levels=LEVELS, only: dict | None = None, limit: int | None = None, root: str = "data",
           rtol: float = 1e-4, threads: int = 0) -> dict:
    """Run the checks; returns the report (``report["ok"]`` is the verdict)."""
    only = {k: str(v).split("|") for k, v in (only or {}).items()}
    with tempfile.TemporaryDirectory() as tmp:
        base = open_bundle(path, tmp)
        manifest, records, failures = read_bundle(base)
        archive = (manifest or {}).get("archive", "runs")
        records = [(p, r) for p, r in records if _matches(r, only)]
        report = {"bundle": str(path), "archive": archive, "records": len(records), "failure_records": len(failures),
                  "levels": {}, "skipped": []}
        datasets = _Datasets(root)

        def present(rec_path, rec, kinds):
            return all(k in rec.get("files", {}) and (rec_path.parent / rec["files"][k]["name"]).exists()
                       for k in kinds)

        if "files" in levels:
            report["levels"]["files"] = check_files(base, manifest, records, archive)
        if "scores" in levels:
            runs = _sample([(p, r) for p, r in records if present(p, r, ["predictions"])], limit)
            if runs:
                report["levels"]["scores"] = check_scores(runs, datasets)
            else:
                report["skipped"].append({"level": "scores", "why": "no run of the selection has its predictions here"})
        if "model" in levels:
            runs = _sample([(p, r) for p, r in records if present(p, r, ["checkpoint", "stages", "predictions"])],
                           limit)
            if not runs:
                report["skipped"].append({"level": "model", "why": "no run of the selection has its weights here"})
            elif importlib.util.find_spec("torch") is None or importlib.util.find_spec("torch_geometric") is None:
                report["skipped"].append({"level": "model", "why": "needs PyTorch and PyTorch Geometric"})
            else:
                report["levels"]["model"] = check_models(runs, datasets, rtol, threads)
    ran = report["levels"]
    report["ok"] = bool(ran) and not any(level["failed"] for level in ran.values())
    return report


def summary(report: dict) -> str:
    lines = [f"{report['bundle']}: {report['archive']} bundle, {report['records']} run records selected"]
    for name, level in report["levels"].items():
        text = f"{name:<7}{level['checked']} checked, {len(level['failed'])} failed"
        if name == "files" and level.get("left_out_of_minimal"):
            text += f"; {level['left_out_of_minimal']} predictions, weights and stage files left out of the minimal bundle"
        if name == "model" and level["runs"]:
            runs = level["runs"].values()
            text += (f"; identical outputs in {sum(r['identical'] for r in runs)} of {len(level['runs'])}, largest "
                     f"difference {max(r['relative'] for r in runs):.3g} of the logit scale")
            if any("changed_predictions" in r for r in runs):
                text += f", {sum(r.get('changed_predictions', 0) for r in runs)} predictions changed"
        lines.append(text)
        lines += [f"  FAILED {json.dumps(f)}" for f in level["failed"][:50]]
        if len(level["failed"]) > 50:
            lines.append(f"  ... and {len(level['failed']) - 50} more (see --report)")
    lines += [f"{s['level']:<7}skipped: {s['why']}" for s in report["skipped"]]
    lines.append("verdict: " + ("every check that ran passed" if report["ok"] else
                                "FAILED" if report["levels"] else "nothing was checked"))
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", help="a bundle (.zip or directory) or a run directory")
    ap.add_argument("--level", default="files,scores,model", help="comma-separated subset of files,scores,model")
    ap.add_argument("--only", default="", help="e.g. dataset=cora,model=gcn|gat")
    ap.add_argument("--limit", type=int, default=0, help="check at most this many runs at the scores and model levels")
    ap.add_argument("--root", default="data", help="dataset directory")
    ap.add_argument("--rtol", type=float, default=1e-4)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--report", default=None, help="write the full report as JSON")
    args = ap.parse_args(argv)
    levels = [x for x in args.level.split(",") if x]
    unknown = set(levels) - set(LEVELS)
    if unknown:
        ap.error(f"unknown levels: {sorted(unknown)}")
    only = dict(kv.split("=", 1) for kv in args.only.split(",") if kv)
    report = verify(args.path, levels, only, args.limit, args.root, args.rtol, args.threads)
    print(summary(report))
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=1, default=str) + "\n")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
