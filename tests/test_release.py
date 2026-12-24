"""Releases: one version in every file (scripts/prepare_release.py), the notes, the Zenodo metadata (one software
author, the article as the related publication) and the release workflow."""
import importlib.util
import json
import re
import shutil
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("prepare_release", ROOT / "scripts" / "prepare_release.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


rel = _load()


def _copy(tmp_path: Path) -> Path:
    for name in ("pyproject.toml", "CITATION.cff", "CHANGELOG.md"):
        shutil.copy(ROOT / name, tmp_path / name)
    return tmp_path


def test_the_repository_carries_one_version():
    found = rel.versions(ROOT)
    assert found["pyproject.toml"] and found["pyproject.toml"] == found["CITATION.cff"]
    assert rel.changelog_section(ROOT, found["pyproject.toml"])          # the current version has its section


def test_set_names_the_unreleased_section_and_check_then_agrees(tmp_path):
    root = _copy(tmp_path)
    unreleased = (root / "CHANGELOG.md").read_text().split("## Unreleased\n", 1)[1].split("\n## ", 1)[0].strip()
    rel.set_version(root, "9.8.7", "2031-02-03")
    assert rel.versions(root) == {"pyproject.toml": "9.8.7", "CITATION.cff": "9.8.7"}
    assert 'date-released: "2031-02-03"' in (root / "CITATION.cff").read_text()
    log = (root / "CHANGELOG.md").read_text()
    assert log.index("## Unreleased") < log.index("## 9.8.7 (2031-02-03)")
    assert rel.changelog_section(root, "9.8.7") == unreleased
    assert rel.check(root, "v9.8.7") == []
    problems = rel.check(root, "v9.8.8")
    assert len(problems) == 3 and all("9.8.8" in p for p in problems)


def test_the_notes_hold_the_changelog_the_hashes_and_what_is_missing(tmp_path):
    root = _copy(tmp_path)
    rel.set_version(root, "9.8.7", "2031-02-03")
    asset = tmp_path / "nhdp_gnn-9.8.7-py3-none-any.whl"
    asset.write_bytes(b"wheel")
    text = rel.notes(root, "v9.8.7", [asset], ["tuned_final"], "VKHS/n-HDP-GNN")
    assert rel.changelog_section(root, "9.8.7")[:200] in text
    assert "| `nhdp_gnn-9.8.7-py3-none-any.whl` | 5 |" in text and rel._sha256(asset) in text
    assert "`tuned_final`" in text and "sha256sum -c SHA256SUMS" in text and "python -m nhdp_gnn.verify" in text


def test_zenodo_lists_the_one_author_of_the_software_and_the_article_as_related():
    zen = json.loads((ROOT / ".zenodo.json").read_text())
    cff = yaml.safe_load((ROOT / "CITATION.cff").read_text())
    (author,) = cff["authors"]
    assert zen["creators"] == [{"name": f"{author['family-names']}, {author['given-names']}",
                                "orcid": author["orcid"].rsplit("/", 1)[1]}]
    assert zen["license"] == cff["license"] == "MIT" and zen["upload_type"] == "software"
    assert zen["related_identifiers"] == [{"identifier": cff["preferred-citation"]["doi"], "relation": "isSupplementTo",
                                           "scheme": "doi", "resource_type": "publication-article"}]


def test_the_release_workflow_checks_builds_and_hashes_but_never_publishes():
    """A release shows who published it: the author does, and the workflow only adds the files."""
    data = yaml.safe_load((ROOT / ".github" / "workflows" / "release.yml").read_text())
    triggers = data.get("on", data.get(True))
    assert set(triggers) == {"release", "workflow_dispatch"} and triggers["release"]["types"] == ["published"]
    assert "tag" in triggers["workflow_dispatch"]["inputs"]
    runs = " ".join(s.get("run", "") for s in data["jobs"]["release"]["steps"])
    order = ["prepare_release.py check", "python -m build", "scripts/smoke.py", "sha256sum", "prepare_release.py notes",
             "gh release upload", "gh release edit"]
    positions = [runs.index(x) for x in order]
    assert positions == sorted(positions)
    assert data["permissions"] == {"contents": "write", "actions": "write"}
    assert "gh workflow run verify.yml" in runs
    for path in (ROOT / ".github" / "workflows").glob("*.yml"):
        code = "\n".join(line for line in path.read_text().splitlines() if not line.lstrip().startswith("#"))
        assert "release create" not in code and "git tag" not in code, path.name
    assert set(data["env"]["RELEASE_SWEEPS"].split()) >= {"tuned_final", "comm_study"}
    assert re.search(r"outputs-\$sweep", runs)
