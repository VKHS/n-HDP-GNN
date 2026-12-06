"""Saved outputs (nhdp_gnn/outputs.py), bundles (scripts/bundle_outputs.py) and their verification
(nhdp_gnn/verify.py): the chain from a run to a published, checkable file, and the tampering it catches."""
import importlib.util
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from nhdp_gnn.config import RunConfig
from nhdp_gnn.outputs import describe, load_predictions, save_predictions, sha256_file

ROOT = Path(__file__).resolve().parents[1]
HAS_TORCH = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("torch_geometric") is not None
needs_torch = pytest.mark.skipif(not HAS_TORCH, reason="needs PyTorch and PyTorch Geometric")
SYNTHETIC = "{num_super = 3, comm_per_super = 3, nodes_per_comm = 30, seed = 0, class_alignment = 0.9}"


def test_what_a_run_saves_does_not_change_its_key():
    base = RunConfig(dataset="cora", model="gcn", depth=10, seed=3)
    assert base.key() == RunConfig(dataset="cora", model="gcn", depth=10, seed=3, save_predictions=True,
                                   checkpoint_seeds=5).key()


def test_predictions_round_trip_with_their_hash(tmp_path):
    logits = np.random.default_rng(0).normal(size=(50, 4)).astype(np.float32)
    entry = save_predictions(tmp_path, "abc", logits, multilabel=False, keep_logits=True)
    path = tmp_path / "pred_abc.npz"
    assert entry == describe(path) and entry["sha256"] == sha256_file(path) and entry["name"] == "pred_abc.npz"
    saved = load_predictions(path)
    assert saved["pred"].dtype == np.int16 and np.array_equal(saved["pred"], logits.argmax(1))
    assert np.array_equal(saved["logits"], logits)
    save_predictions(tmp_path, "ml", logits, multilabel=True)
    assert set(load_predictions(tmp_path / "pred_ml.npz")) == {"scores"}


def _sweep(tmp_path, models=("nhdp", "gcn")) -> Path:
    spec = tmp_path / "t.toml"
    spec.write_text(f'''name = "t"
out_dir = "{(tmp_path / 'runs' / 't').as_posix()}"

[base]
dataset = "synthetic"
synthetic = {SYNTHETIC}
regime = "full"
hidden = 16
heads = 2
epochs = 6
patience = 50
depth = 2
nhdp_K = 12
nhdp_T1 = 4
nhdp_T2 = 3
nhdp_max_iter = 20
madgap_sources = 64
cache_dir = "{(tmp_path / 'cache').as_posix()}"
save_predictions = true
checkpoint_seeds = 1

[grid]
model = {json.dumps(list(models))}
seed = [0, 1]
''')
    done = subprocess.run([sys.executable, "-m", "nhdp_gnn.sweep", str(spec), "--set", "threads=1"], cwd=ROOT,
                          capture_output=True, text=True, timeout=900)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    return spec


def _bundle(spec: Path, tmp_path: Path) -> Path:
    out = tmp_path / "outputs"
    done = subprocess.run([sys.executable, str(ROOT / "scripts" / "bundle_outputs.py"), str(spec),
                           "--runs", str(tmp_path / "runs" / "t"), "--out", str(out)], cwd=ROOT,
                          capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout + done.stderr
    return out


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    if not HAS_TORCH:
        pytest.skip("needs PyTorch and PyTorch Geometric")
    tmp = tmp_path_factory.mktemp("outputs")
    spec = _sweep(tmp)
    return spec, tmp, _bundle(spec, tmp)


@needs_torch
def test_runs_record_their_files_and_only_seed_zero_keeps_its_weights(bundle):
    _, tmp, _ = bundle
    records = [json.loads(f.read_text()) for f in (tmp / "runs" / "t").glob("*.json")]
    assert len(records) == 4
    for r in records:
        kinds = set(r["files"])
        assert kinds == ({"predictions", "checkpoint", "stages"} if r["config"]["seed"] == 0 else {"predictions"})
        for entry in r["files"].values():
            assert sha256_file(tmp / "runs" / "t" / entry["name"]) == entry["sha256"]


@needs_torch
def test_the_bundles_hold_what_their_manifests_say(bundle):
    _, _, out = bundle
    with zipfile.ZipFile(out / "minimal.zip") as z:
        names = z.namelist()
        manifest = json.loads(z.read("t-minimal/MANIFEST.json"))
    assert manifest["archive"] == "minimal" and manifest["completed"] == 4 and manifest["not_run"] == 0
    assert not any(n.endswith((".npz", ".pt")) for n in names)
    assert manifest["left_out"] == {"predictions": 4, "checkpoint": 2, "stages": 2}
    with zipfile.ZipFile(out / "full.zip") as z:
        full = json.loads(z.read("t-full/MANIFEST.json"))
        sums = z.read("t-full/SHA256SUMS").decode()
    assert full["missing"] == [] and sum(e["path"].endswith(".pt") for e in full["files"]) == 2
    assert all(f"{e['sha256']}  {e['path']}" in sums for e in full["files"])


@needs_torch
def test_verify_passes_every_level_on_the_full_bundle_and_says_what_the_minimal_one_cannot_check(bundle):
    from nhdp_gnn.verify import verify

    _, _, out = bundle
    report = verify(out / "full.zip")
    assert report["ok"], report
    assert set(report["levels"]) == {"files", "scores", "model"} and not report["skipped"]
    assert report["levels"]["scores"]["checked"] == 4 and report["levels"]["model"]["checked"] == 2
    for r in report["levels"]["model"]["runs"].values():            # the same machine: identical outputs
        assert r["identical"] and r["changed_predictions"] == 0 and r["test"] == r["recorded_test"]
    minimal = verify(out / "minimal.zip")
    assert minimal["ok"] and set(minimal["levels"]) == {"files"}
    assert {s["level"] for s in minimal["skipped"]} == {"scores", "model"}


@needs_torch
def test_verify_catches_a_changed_file_a_changed_score_and_changed_predictions(bundle, tmp_path):
    from nhdp_gnn.verify import verify

    _, _, out = bundle
    with zipfile.ZipFile(out / "full.zip") as z:
        z.extractall(tmp_path)
    base = tmp_path / "t-full"
    pristine = tmp_path / "pristine"
    shutil.copytree(base, pristine)

    # 1. a flipped byte in the weights: the hash no longer matches
    ckpt = next((base / "runs").glob("ckpt_*.pt"))
    blob = bytearray(ckpt.read_bytes())
    blob[len(blob) // 2] ^= 0xFF
    ckpt.write_bytes(bytes(blob))
    report = verify(base, levels=("files",))
    assert not report["ok"] and any(f.get("file") == ckpt.name for f in report["levels"]["files"]["failed"])

    # 2. a recorded test accuracy edited by hand: the predictions give another value
    shutil.rmtree(base)
    shutil.copytree(pristine, base)
    rec_path = next(p for p in (base / "runs").glob("*.json") if json.loads(p.read_text())["config"]["seed"] == 1)
    rec = json.loads(rec_path.read_text())
    rec["test"] = rec["test"] - 0.05 if rec["test"] >= 0.05 else rec["test"] + 0.05
    rec_path.write_text(json.dumps(rec))
    report = verify(base, levels=("files", "scores"))
    assert not report["ok"] and [f["key"] for f in report["levels"]["scores"]["failed"]] == [rec["key"]]

    # 3. predictions replaced and the record's hash updated to match: the files pass, the scores do not
    shutil.rmtree(base)
    shutil.copytree(pristine, base)
    rec_path = next(p for p in (base / "runs").glob("*.json") if json.loads(p.read_text())["config"]["seed"] == 1)
    rec = json.loads(rec_path.read_text())
    pred_path = base / "runs" / rec["files"]["predictions"]["name"]
    saved = load_predictions(pred_path)
    np.savez_compressed(pred_path, pred=np.zeros_like(saved["pred"]))
    rec["files"]["predictions"].update(bytes=pred_path.stat().st_size, sha256=sha256_file(pred_path))
    rec_path.write_text(json.dumps(rec))
    report = verify(base, levels=("files", "scores"), only={"seed": "1"})
    assert not report["ok"] and [f["key"] for f in report["levels"]["scores"]["failed"]] == [rec["key"]]
    # the record agrees with the new file; only the manifest still knows the old file (and the old record)
    assert {(f.get("file"), "manifest" in f["problem"]) for f in report["levels"]["files"]["failed"]} == {
        (f"runs/{pred_path.name}", True), (f"runs/{rec_path.name}", True)}

    # 4. an edited configuration no longer hashes to the record's key
    shutil.rmtree(base)
    shutil.copytree(pristine, base)
    rec_path = next((base / "runs").glob("*.json"))
    rec = json.loads(rec_path.read_text())
    rec["config"]["lr"] = 0.5
    rec_path.write_text(json.dumps(rec))
    report = verify(base, levels=("files",))
    assert not report["ok"] and any("hashes to" in f["problem"] for f in report["levels"]["files"]["failed"])


@needs_torch
def test_a_file_the_bundle_could_not_collect_is_listed_and_fails_verification(bundle, tmp_path):
    from nhdp_gnn.verify import verify

    spec, tmp, _ = bundle
    runs = tmp_path / "runs"
    shutil.copytree(tmp / "runs" / "t", runs)
    gone = next(runs.glob("stages_*.npz"))
    gone.unlink()
    out = tmp_path / "outputs"
    done = subprocess.run([sys.executable, str(ROOT / "scripts" / "bundle_outputs.py"), str(spec), "--runs", str(runs),
                           "--out", str(out)], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0 and "1 missing" in done.stdout, done.stdout + done.stderr
    with zipfile.ZipFile(out / "full.zip") as z:
        manifest = json.loads(z.read("t-full/MANIFEST.json"))
    assert [m["name"] for m in manifest["missing"]] == [gone.name]
    report = verify(out / "full.zip", levels=("files",))
    assert not report["ok"] and any(f.get("file") == gone.name for f in report["levels"]["files"]["failed"])


@needs_torch
def test_the_same_inputs_give_byte_identical_bundles(bundle, tmp_path):
    spec, tmp, out = bundle
    again = tmp_path / "again"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "bundle_outputs.py"), str(spec), "--runs",
                    str(tmp / "runs" / "t"), "--out", str(again)], cwd=ROOT, check=True, capture_output=True)

    def entries(path):
        with zipfile.ZipFile(path) as z:
            return {n: z.read(n) for n in z.namelist() if not n.endswith(("MANIFEST.json", "SHA256SUMS"))}

    assert entries(out / "full.zip") == entries(again / "full.zip")   # the manifest carries a creation time


@needs_torch
def test_distributed_runs_refuse_to_save_outputs(tmp_path):
    import socket

    from nhdp_gnn.distributed import spawn_local

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    cfg = RunConfig(dataset="synthetic", synthetic={"num_super": 3, "comm_per_super": 3, "nodes_per_comm": 30,
                                                    "seed": 0, "class_alignment": 0.9},
                    model="gcn", epochs=2, partition="bfs", threads=1, save_predictions=True,
                    out_dir=str(tmp_path / "runs"), cache_dir=str(tmp_path / "cache"))
    with pytest.raises(Exception):
        spawn_local(cfg, world=2, port=port)
    assert not list((tmp_path / "runs").glob("pred_*"))
