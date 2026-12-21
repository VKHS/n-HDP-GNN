"""scripts/cluster_campaign.sh in miniature (LAUNCHER=local, configs/campaign_rehearsal.toml): every step in order,
the logs, a failed step that does not stop the campaign, resuming, the two zip files, and their ingest
(scripts/campaign_outputs.py), which refuses a zip that does not match its manifest."""
import csv
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "cluster_campaign.sh"
HAS_TORCH = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("torch_geometric") is not None
needs_torch = pytest.mark.skipif(not HAS_TORCH, reason="needs PyTorch and PyTorch Geometric")


def _env(tmp: Path, **extra) -> dict:
    env = dict(os.environ, LAUNCHER="local", PYTHON=sys.executable, PYTHONPATH=str(ROOT),
               CONFIGS="configs/campaign_rehearsal.toml", DEPTHS="2", WORLD_SIZES="1 2", PARTITIONS="community random",
               ARMS="nhdp:drop gcn:drop gcn:halo nhdp:halo", SEEDS="0", EPOCHS="4", EVAL_EVERY="2", THREADS="1",
               OUT=str(tmp / "runs"), LOGS=str(tmp / "logs"), OUTPUTS=str(tmp / "outputs"), NET="no")
    env.update(extra)
    return env


def _run(tmp: Path, *args, **extra) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(SCRIPT), *args], cwd=ROOT, env=_env(tmp, **extra), capture_output=True,
                          text=True, timeout=1200)


def _steps(tmp: Path) -> list[dict]:
    with open(tmp / "logs" / "steps.tsv") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def test_the_script_parses_and_plans_without_running_anything(tmp_path):
    assert subprocess.run(["bash", "-n", str(SCRIPT)]).returncode == 0
    done = _run(tmp_path, "--plan")
    assert done.returncode == 0, done.stderr
    lines = done.stdout.splitlines()
    runs = [ln for ln in lines if " 10-" in ln]
    # one-rank runs once per model (nhdp, gcn); two ranks: nhdp drop and halo, gcn drop and halo, two partitions each
    assert sum("-p1-" in ln for ln in runs) == 2 and sum("-p2-" in ln for ln in runs) == 8
    assert all(ln.startswith("to run") for ln in runs) and "99-outputs" in lines[-1]
    assert not (tmp_path / "runs").exists() or not list((tmp_path / "runs").rglob("*.json"))


@pytest.fixture(scope="module")
def campaign(tmp_path_factory):
    if not HAS_TORCH:
        pytest.skip("needs PyTorch and PyTorch Geometric")
    tmp = tmp_path_factory.mktemp("campaign")
    first = _run(tmp)
    return tmp, first


@needs_torch
def test_every_step_runs_in_order_and_a_failed_step_does_not_stop_the_campaign(campaign):
    tmp, first = campaign
    assert first.returncode == 1, first.stdout[-3000:] + first.stderr[-3000:]     # nhdp with a halo must fail
    steps = _steps(tmp)
    status = {s["id"]: s["status"] for s in steps}
    failed = sorted(k for k, v in status.items() if v == "failed")
    assert failed == ["10-campaign_rehearsal-d2-nhdp-halo-community-p2-s0", "10-campaign_rehearsal-d2-nhdp-halo-random-p2-s0"]
    assert sum(v == "ok" for v in status.values()) == 1 + 2 + 2 + 6        # inventory, 2 checks, 2 one-rank, 6 runs
    assert "supports gcn, gat, gcnii" in (tmp / "logs" / f"{failed[0]}.err").read_text()
    out = (tmp / "logs" / "campaign.out").read_text()
    assert "start 01-check-p1" in out and out.index("start 01-check-p2") < out.index("start 10-")
    halo = [json.loads(f.read_text()) for f in (tmp / "runs").glob("*-ddp2.json")]
    assert any(r["systems"]["halo"] and r["systems"]["halo"]["bytes_per_step_sent_total"] > 0 for r in halo)


@needs_torch
def test_a_second_invocation_runs_only_what_failed(campaign):
    tmp, _ = campaign
    before = len(_steps(tmp))
    again = _run(tmp)
    assert again.returncode == 1
    new = _steps(tmp)[before:]
    assert sorted(s["id"] for s in new) == sorted(
        ["10-campaign_rehearsal-d2-nhdp-halo-community-p2-s0", "10-campaign_rehearsal-d2-nhdp-halo-random-p2-s0"])
    assert again.stdout.count("done already") == 1 + 2 + 2 + 6


@needs_torch
def test_the_zips_hold_the_records_and_the_logs_and_ingest_checks_them(campaign, tmp_path):
    tmp, _ = campaign
    with zipfile.ZipFile(tmp / "outputs" / "minimal.zip") as z:
        names = z.namelist()
        readme = z.read("campaign-minimal/README.md").decode()
    assert sum(n.startswith("campaign-minimal/runs/") for n in names) == 2 + 2 + 6
    assert "campaign-minimal/steps.tsv" in names and "campaign-minimal/inventory.md" in names
    assert not any("/logs/" in n for n in names) and "2 failed" in readme and "nhdp-halo" in readme
    with zipfile.ZipFile(tmp / "outputs" / "full.zip") as z:
        assert any(n.startswith("campaign-full/logs/") and n.endswith(".err") for n in z.namelist())
    out = tmp_path / "ingested"
    done = subprocess.run([sys.executable, str(ROOT / "scripts" / "campaign_outputs.py"), "ingest",
                           str(tmp / "outputs" / "minimal.zip"), "--out", str(out)], cwd=ROOT, capture_output=True,
                          text=True, timeout=300)
    assert done.returncode == 0, done.stdout + done.stderr
    text = (out / "README.md").read_text()
    assert "cut edges halo, partition random" in text and "| 2 |" in text and "nhdp-halo" in text
    rows = list(csv.DictReader(open(out / "scaling.csv")))
    halo2 = [r for r in rows if r["cut_edges"] == "halo" and r["world_size"] == "2"]
    assert halo2 and all(r["speedup"] not in ("", "nan") for r in halo2)   # T1 from gcn's one-rank run

    # a record edited inside the zip: ingest refuses
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(tmp / "outputs" / "minimal.zip") as src, zipfile.ZipFile(bad, "w") as dst:
        for info in src.infolist():
            data = src.read(info)
            if "/runs/" in info.filename and info.filename.endswith("-ddp2.json") and b'"test"' in data:
                rec = json.loads(data)
                rec["test"] = 1.0
                data = json.dumps(rec).encode()
            dst.writestr(info, data)
    refused = subprocess.run([sys.executable, str(ROOT / "scripts" / "campaign_outputs.py"), "ingest", str(bad),
                              "--out", str(tmp_path / "bad")], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert refused.returncode == 1 and "nothing ingested" in refused.stdout
    shutil.rmtree(tmp_path / "bad", ignore_errors=True)


@needs_torch
def test_the_network_steps_run_on_their_own_and_their_records_reach_the_zips(tmp_path):
    traffic = tmp_path / "traffic.json"
    rows = [[0, 3], [4, 0]]
    g = {"models": {m: {"bucket_bytes": [2048], "hidden": 8, "heads": 1, "depth": 2}
                    for m in ("gcn", "gat", "gcnii", "nhdp")},
         "splits": {"random/2/0": {"rows": rows}}}
    traffic.write_text(json.dumps({"meta": {"partitions": ["random"]}, "graphs": {"toy": g}}))
    done = _run(tmp_path, NET="yes", ONLY="net", WORLD_SIZES="2", CHECK="no", NET_TRAFFIC=str(traffic),
                NETBENCH_ARGS="--sizes 8 4096 --budget 0.02 --min-iters 3 --max-iters 4 --counter-calls 2",
                REPLAY_ARGS="--steps 2 --warmup 1 --counter-steps 1")
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    status = {s["id"]: s["status"] for s in _steps(tmp_path)}
    assert status == {"02-net-matrix": "skipped", "03-netbench-p2": "ok", "04-netreplay-p2": "ok"}
    with zipfile.ZipFile(tmp_path / "outputs" / "minimal.zip") as z:
        names = z.namelist()
    assert "campaign-minimal/net/netbench-p2.json" in names and "campaign-minimal/net/replay-p2.json" in names
    out = tmp_path / "ingested"
    ing = subprocess.run([sys.executable, str(ROOT / "scripts" / "campaign_outputs.py"), "ingest",
                          str(tmp_path / "outputs" / "minimal.zip"), "--out", str(out)], cwd=ROOT,
                         capture_output=True, text=True, timeout=300)
    assert ing.returncode == 0, ing.stdout + ing.stderr
    rec = json.loads((out / "net" / "replay-p2.json").read_text())
    assert {a["name"] for a in rec["arms"]} >= {"toy/gcn-drop", "toy/gcn-halo/random", "stage-b/packed"}
    assert "Network measurements" in (out / "README.md").read_text()
