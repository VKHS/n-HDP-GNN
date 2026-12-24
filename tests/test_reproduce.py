"""scripts/reproduce.py: the published tables follow from the published records, and the guide says what is true."""
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import reproduce as R  # noqa: E402

GUIDE = (ROOT / "docs" / "REPRODUCING.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("name", R.sweeps())
def test_every_published_table_follows_from_its_records(name):
    compared, different = R.differences(name)
    assert compared >= 3 and different == []


def test_a_changed_table_is_noticed(monkeypatch, tmp_path, capsys):
    import shutil

    copy = tmp_path / "results"
    shutil.copytree(R.RESULTS / "variance", copy / "variance")
    readme = copy / "variance" / "README.md"
    readme.write_text(readme.read_text().replace("2.68", "2.67", 1))
    monkeypatch.setattr(R, "RESULTS", copy)
    assert R.differences("variance") == (4, ["README.md"])
    assert R.tables(["variance"]) == 1 and "DIFFERENT: README.md" in capsys.readouterr().out


def test_the_tables_of_the_guide_are_what_the_records_give():
    assert R.written(GUIDE) == GUIDE, "run python scripts/reproduce.py list --write"
    total = re.search(r"\*\*together\*\* \| \*\*([\d,]+)\*\*", GUIDE).group(1)
    assert int(total.replace(",", "")) == sum(c["runs"] for c in R.listed())


def test_the_page_of_the_repeated_runs_follows_from_the_stored_comparisons():
    page = ROOT / "results" / "repeated" / "README.md"
    assert page.read_text(encoding="utf-8") == R.repeated_page(), "run python scripts/reproduce.py list --write"
    for d in R.repetitions():
        assert d["reproduced"] and not d["failed"] and d["runs"] == len(d["comparisons"])
        links = d["workflow_run"] if isinstance(d["workflow_run"], list) else [d["workflow_run"]]
        assert links and all(u.startswith("https://github.com/VKHS/n-HDP-GNN/actions/runs/") for u in links)
        for r in d["comparisons"]:                     # the recorded score is the one in this repository
            assert r["points"] == pytest.approx(100 * (r["repeated"] - r["recorded"]))


def test_the_first_page_quotes_a_check_as_it_was():
    text = re.sub(r"\s+", " ", (ROOT / "README.md").read_text(encoding="utf-8"))
    day, *said = re.search(r"The check of (\d+ \w+ \d+) repeated (\d+) published runs: (\d+) gave exactly the recorded score, the mean difference was "
                           r"(\S+) ± (\S+) points, and all (\d+) runs that met the CPU of their record agreed in every digit", text).groups()
    drawn = [d for d in R.repetitions() if "which" not in d]         # random draws only, and of these the newest
    d = drawn[-1]
    same = dict(R._groups(d["comparisons"]))["runs on the CPU of their record"]
    assert d["date"] == day and all(r["identical"] for r in same)
    assert said == [str(d["runs"]), str(d["same_score"]), R._signed(d["mean"]), f"{d['ci95']:.2f}", str(len(same))]


def test_the_commands_of_the_guide_exist():
    makefile = (ROOT / "Makefile").read_text()
    assert "make reproduce" in GUIDE and re.search(r"^reproduce:", makefile, flags=re.M)
    for name in set(re.findall(r"python scripts/reproduce\.py (\w+)", GUIDE + (ROOT / "README.md").read_text())):
        assert name in ("tables", "runs", "figures", "studies", "list"), name
    for module in set(re.findall(r"python -m (nhdp_gnn\.\w+)", GUIDE)):
        assert importlib.util.find_spec(module), module
    for path in set(re.findall(r"(?:python |\./)((?:scripts|examples)/[\w.]+)", GUIDE)):
        assert (ROOT / path).exists(), path
    key = re.search(r"--key (\w{12})", GUIDE).group(1)
    from nhdp_gnn import repeat

    assert [r["key"] for r in repeat.pick(repeat.record_files([ROOT / "results" / "table3_semi"]), keys=[key])[0]] == [key]


def test_studies_are_skipped_not_passed_when_a_package_is_missing(monkeypatch, capsys):
    monkeypatch.setitem(R.REPEATED, "traffic", ("results/net_traffic", R.study_traffic, ("a_package_that_does_not_exist",)))
    assert R.studies(["traffic"]) == 0
    out = capsys.readouterr().out
    assert "skipped: needs a_package_that_does_not_exist" in out and "1 skipped" in out


def test_pictures_are_compared_pixel_by_pixel(tmp_path):
    pytest.importorskip("PIL")
    from PIL import Image

    for d in ("old", "new"):
        (tmp_path / d).mkdir()
        for n in ("a", "b"):
            Image.new("RGB", (8, 8), "white").save(tmp_path / d / f"{n}.png")
    im = Image.new("RGB", (8, 8), "white")
    im.putpixel((3, 3), (254, 255, 255))
    im.save(tmp_path / "new" / "b.png")
    im.save(tmp_path / "new" / "c.png")
    assert R.pictures(tmp_path / "old", tmp_path / "new") == (3, ["b.png", "c.png (not committed)"])


def test_every_chart_script_and_its_folder_exist():
    for script, argv, folder in R.CHARTS:
        assert (ROOT / script).exists() and (ROOT / folder).is_dir() and "{out}" in argv


def test_values_are_compared_to_nine_digits_and_whole_numbers_exactly():
    old = {"a": 1.0, "b": [1, 2], "time_s": 3.0, "meta": {"x": 1}, "n": float("nan"), "madgap": 0.5}
    new = {"a": 1.0 + 1e-12, "b": [1, 2], "time_s": 9.0, "meta": {"x": 2}, "n": float("nan"), "madgap": 0.51}
    n, same, diff = R._values(old, new, ("meta",))
    assert (n, same, diff) == (5, 3, [])                   # a and madgap lie within their tolerances
    assert R._values(old, {**new, "b": [1, 3]}, ("meta",))[2] == [("b.1", 2, 3)]
    assert R._values(old, {k: v for k, v in new.items() if k != "a"}, ("meta",))[2] == [("a", 1.0, None)]


def test_the_studies_table_names_folders_that_exist():
    for folder, _, command, *_ in R.STUDIES:
        assert (ROOT / folder).is_dir(), folder
        script = re.search(r"((?:scripts|examples)/[\w.]+)|-m (nhdp_gnn\.\w+)", command)
        assert (ROOT / script.group(1)).exists() if script.group(1) else importlib.util.find_spec(script.group(2))


def test_the_lock_files_belong_to_the_results_the_requirements_page_names():
    """Every record that names its library versions agrees with the lock that requirements/README.md assigns to its folder."""
    import gzip

    text = (ROOT / "requirements" / "README.md").read_text(encoding="utf-8")
    rows = re.findall(r"^\| \[(lock-cpu[\w.-]*\.txt)\]\([^)]*\) \|[^|]*\| (.*?) \|$", text, flags=re.M)
    assert {f for f, _ in rows} == {p.name for p in (ROOT / "requirements").glob("*.txt")}
    assigned = {folder: lock for lock, cell in rows for folder in re.findall(r"`([\w/]+)`", cell)}
    seen = 0
    for path in [*(ROOT / "results").glob("*/runs.jsonl.gz"), *(ROOT / "artifacts").rglob("runs.jsonl.gz"), ROOT / "examples" / "output" / "runs.jsonl.gz"]:
        rows_ = [json.loads(line) for line in gzip.open(path, "rt")]
        named = [r["environment"]["packages"] for r in rows_ if r.get("environment")]
        folder = path.parent.relative_to(ROOT).as_posix()
        lock = next((v for k, v in assigned.items() if folder == k or folder.startswith(k + "/")), None)
        if not named:
            assert lock is None, f"{folder}: its records name no versions, so no lock can be assigned"
            continue
        pins = dict(line.lower().replace("_", "-").split("==") for line in (ROOT / "requirements" / lock).read_text().splitlines() if "==" in line and line[0] != "#")
        for p in named:
            assert all(pins[k.lower().replace("_", "-")] == v for k, v in p.items()), (folder, p)
        seen += 1
    assert seen >= 7
