"""The workflow files parse, and what the documents say about them holds.

GitHub reports an invalid workflow only when it tries to run one, and a workflow that does not start is easy to miss,
so every file is parsed here.
"""
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
FILES = sorted(WORKFLOWS.glob("*.yml"))


def load(name: str) -> dict:
    data = yaml.safe_load((WORKFLOWS / f"{name}.yml").read_text(encoding="utf-8"))
    data["triggers"] = data.get("on", data.get(True))          # YAML 1.1 reads the key `on` as True
    return data


def steps(data: dict):
    for job in data["jobs"].values():
        yield from job["steps"]


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_each_workflow_parses_and_every_step_does_one_thing(path):
    data = load(path.stem)
    assert data["name"] == path.stem and data["triggers"] and data["jobs"]
    for job_name, job in data["jobs"].items():
        assert job.get("runs-on"), job_name
        for step in job["steps"]:
            assert ("uses" in step) != ("run" in step), f"{job_name}: {step}"


def test_every_action_is_pinned_to_a_major_version():
    for path in FILES:
        for step in steps(load(path.stem)):
            if "uses" in step:
                assert "@v" in step["uses"], f"{path.name}: {step['uses']}"


def test_a_push_never_cancels_a_run_on_main():
    """GitHub's badge calls a cancelled run failing, and a group that all pushes share also drops the runs that wait."""
    checked = []
    for path in FILES:
        data = load(path.stem)
        push = data["triggers"].get("push") if isinstance(data["triggers"], dict) else None
        if push is None or "main" not in push.get("branches", ["main"]) or "concurrency" not in data:
            continue
        rule = data["concurrency"]
        assert rule["group"] == f"{path.stem}-${{{{ github.ref == 'refs/heads/main' && github.sha || github.ref }}}}", path.name
        assert rule["cancel-in-progress"] == "${{ github.ref != 'refs/heads/main' }}", path.name
        checked.append(path.stem)
    assert {"tests", "smoke"} <= set(checked)


def test_the_tests_workflow_installs_what_the_figure_and_yaml_tests_need():
    installs = " ".join(s["run"] for s in steps(load("tests")) if "run" in s and "pip install" in s["run"])
    assert "torch_geometric" in installs and ".[test,figures]" in installs


def test_the_smoke_workflow_runs_the_full_level_and_keeps_its_report():
    data = load("smoke")
    runs = " ".join(s["run"] for s in steps(data) if "run" in s)
    assert "--level full" in runs and "scripts/smoke.py" in runs and "GITHUB_STEP_SUMMARY" in runs
    uploads = [s["with"] for s in steps(data) if str(s.get("uses", "")).startswith("actions/upload-artifact")]
    assert [u["name"] for u in uploads] == ["smoke-report"]
    assert "report.md" in uploads[0]["path"] and "report.json" in uploads[0]["path"]
    assert data["triggers"]["push"]["branches"] == ["main", "smoke/**"]
    assert data["triggers"]["workflow_dispatch"]["inputs"]["real"]["type"] == "boolean"
    assert data["permissions"] == {"contents": "read"}


def test_the_demo_workflow_trains_and_publishes_to_the_branch_the_documents_name():
    data = load("demo")
    runs = " ".join(s["run"] for s in steps(data) if "run" in s)
    assert "examples/demo.py" in runs and "--train yes" in runs
    assert "--out examples/output" in runs          # the links in the report are relative to the folder it is written to
    assert "refs/heads/results/demo" in runs and "examples/output" in runs
    uploads = [s["with"] for s in steps(data) if str(s.get("uses", "")).startswith("actions/upload-artifact")]
    assert [u["name"] for u in uploads] == ["demo-output"]
    assert data["triggers"]["push"]["branches"] == ["demo/**"]
    assert data["permissions"] == {"contents": "write"}                  # it pushes the branch
    for doc in ("examples/README.md", "docs/diagrams/verification.mmd"):
        text = (ROOT / doc).read_text(encoding="utf-8")
        assert "results/demo" in text and "demo-output" in text, doc


def test_the_reproducibility_workflow_uses_the_versions_that_the_results_were_made_with():
    data = load("reproducibility")
    assert data["triggers"]["schedule"][0]["cron"].endswith("* * 1") and "workflow_dispatch" in data["triggers"]
    assert data["permissions"] == {"contents": "read"} and set(data["jobs"]) == {"tables", "runs", "verdict"}
    page = (ROOT / "requirements" / "README.md").read_text(encoding="utf-8")
    for group in data["jobs"]["runs"]["strategy"]["matrix"]["group"]:
        assert (ROOT / "requirements" / group["lock"]).exists()
        row = next(line for line in page.splitlines() if line.startswith(f"| [{group['lock']}]"))
        for folder in group["records"].split():
            assert f"`{folder}" in row, f"{folder} is not listed next to {group['lock']} in requirements/README.md"
    runs = " ".join(s["run"] for s in steps(data) if "run" in s)
    assert "scripts/reproduce.py tables" in runs and "nhdp_gnn.repeat --combine" in runs


def test_workflows_that_make_results_install_a_lock():
    for name in ("reproduce", "reproducibility", "demo", "determinism", "verify"):
        for job, spec in load(name)["jobs"].items():
            installs = " ".join(s["run"] for s in spec["steps"] if "pip install" in s.get("run", ""))
            assert "requirements/" in installs, f"{name}: {job}"
            assert "torch<2.16" not in installs, f"{name}: {job} resolves torch by itself"
