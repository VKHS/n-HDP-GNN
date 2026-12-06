"""The pinned environment (requirements/lock-cpu.txt) and the container definitions built from it agree with each
other and with the workflow that builds and checks them."""
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DOCKER = (ROOT / "Dockerfile.cpu").read_text()
APPTAINER = (ROOT / "apptainer.def").read_text()
WORKFLOW = yaml.safe_load((ROOT / ".github" / "workflows" / "environment.yml").read_text())
CPU_INDEX = "https://download.pytorch.org/whl/cpu"


def test_both_images_install_the_lock_from_the_cpu_index_without_resolving_anything():
    for text in (DOCKER, APPTAINER):
        assert f"pip install --no-deps --extra-index-url {CPU_INDEX} -r requirements/lock-cpu.txt" in text
        assert "pip install --no-deps -e ." in text and "NHDP_CODE_COMMIT" in text
        assert "scripts/smoke.py" in text and ("--level full" in text or '"--level", "full"' in text)
    assert re.search(r"ARG PYTHON_VERSION=3\.12\nFROM python:\$\{PYTHON_VERSION\}-slim", DOCKER)
    assert "From: python:{{ PYTHON_VERSION }}-slim" in APPTAINER and "PYTHON_VERSION=3.12" in APPTAINER


def test_the_workflow_captures_the_lock_and_runs_the_smoke_check_in_both_images():
    jobs = WORKFLOW["jobs"]
    assert set(jobs) == {"lock", "docker", "apptainer"}
    assert jobs["docker"]["needs"] == "lock" and jobs["apptainer"]["needs"] == "lock"
    runs = {name: " ".join(s.get("run", "") for s in job["steps"]) for name, job in jobs.items()}
    assert "pip freeze" in runs["lock"] and f"--index-url {CPU_INDEX}" in runs["lock"]
    for name in ("docker", "apptainer"):
        assert "cp lock/lock-cpu.txt requirements/lock-cpu.txt" in runs[name]
    assert "docker build -f Dockerfile.cpu" in runs["docker"] and "scripts/smoke.py --level full" in runs["docker"]
    assert "apptainer build" in runs["apptainer"] and "apptainer run" in runs["apptainer"]


def test_the_images_leave_out_what_they_must_not_carry():
    ignored = (ROOT / ".dockerignore").read_text().split()
    assert {".git", "runs", "data", "cache"} <= set(ignored)
    assert "rm -rf .git runs cache data" in APPTAINER


def test_a_committed_lock_pins_every_package_and_names_its_origin():
    lock = ROOT / "requirements" / "lock-cpu.txt"
    if not lock.exists():                        # the environment workflow writes it; it is committed afterwards
        return
    lines = lock.read_text().splitlines()
    header = [ln for ln in lines if ln.startswith("#")]
    pins = [ln for ln in lines if ln and not ln.startswith("#")]
    assert any("environment.yml" in ln for ln in header) and any("article" in ln for ln in header)
    assert pins and all(re.fullmatch(r"[A-Za-z0-9_.\-\[\]]+==[^\s=]+", ln) for ln in pins), pins
    names = {ln.split("==")[0].lower().replace("_", "-") for ln in pins}
    assert {"torch", "torch-geometric", "numpy", "scipy", "scikit-learn", "networkx"} <= names
    assert any(ln.lower().startswith("torch==") and "+cpu" in ln for ln in pins)
