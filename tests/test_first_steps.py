"""What a visitor sees first: the notebook, the snippet in the README, the contributing guide and the issue forms."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
NOTEBOOK = ROOT / "examples" / "quickstart.ipynb"


def _text(cell):
    return cell["source"] if isinstance(cell["source"], str) else "".join(cell["source"])


def test_the_notebook_is_the_one_the_script_writes_and_was_run_to_the_end():
    import make_notebook

    nb = json.loads(NOTEBOOK.read_text())
    assert [_text(c) for c in nb["cells"]] == [text for _, text in make_notebook.CELLS]
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert [c["execution_count"] for c in code] == list(range(1, len(code) + 1))
    outputs = [o for c in code for o in c["outputs"]]
    assert not [o for o in outputs if o["output_type"] == "error" or o.get("name") == "stderr"]
    assert any("image/png" in o.get("data", {}) for o in outputs), "the plot is there"
    assert not re.search(r"/home/|/root/|/tmp/", NOTEBOOK.read_text())


def test_the_notebook_can_be_run_where_the_package_is_not_installed():
    import make_notebook

    setup = next(text for kind, text in make_notebook.CELLS if kind == "code")
    assert "git+https://github.com/VKHS/n-HDP-GNN" in setup and "igraph" in setup
    imports = set(re.findall(r"^(?:from|import) (\w+)", "\n".join(t for k, t in make_notebook.CELLS if k == "code"), flags=re.M))
    assert imports <= {"importlib", "time", "copy", "numpy", "matplotlib", "nhdp_gnn", "torch"}, imports


@pytest.mark.skipif("## Add the gate to your GNN" not in (ROOT / "README.md").read_text(), reason="section not written yet")
def test_the_snippet_of_the_readme_runs():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    from torch_geometric.data import Data
    from torch_geometric.nn import GCNConv

    from nhdp_gnn.tag import generate

    section = (ROOT / "README.md").read_text().split("## Add the gate to your GNN", 1)[1]
    code = re.search(r"```python\n(.*?)```", section, flags=re.S).group(1)
    g = generate("tag+nodes=600+community_size=40", 0)
    data = Data(x=torch.from_numpy(g.features()), edge_index=torch.from_numpy(g.edge_index()),
                y=torch.from_numpy(g.y.astype(np.int64)), train_mask=torch.arange(600) % 2 == 0)
    names = {"data": data, "conv": GCNConv(g.spec.vocab, 8)}
    exec(compile(code, "README.md", "exec"), names)
    assert names["h"].shape == (600, 8) and data.edge_weight is None


def test_issue_forms_and_the_links_to_them():
    yaml = pytest.importorskip("yaml")
    folder = ROOT / ".github" / "ISSUE_TEMPLATE"
    for f in folder.glob("*.yml"):
        d = yaml.safe_load(f.read_text())
        if f.name == "config.yml":
            assert d["contact_links"][0]["url"].startswith("https://doi.org/")
            continue
        assert d["name"] and d["description"] and d["title"] and d["body"], f.name
        ids = [b["id"] for b in d["body"] if b["type"] != "markdown"]
        assert len(set(ids)) == len(ids) and all(b["attributes"].get("label") or b["type"] == "markdown" for b in d["body"])
    used = re.findall(r"issues/new\?template=([\w.-]+)", (ROOT / "CONTRIBUTING.md").read_text())
    assert used and all((folder / name).exists() for name in used)


def test_the_contributing_guide_points_to_things_that_exist():
    text = (ROOT / "CONTRIBUTING.md").read_text()
    for path in set(re.findall(r"`((?:nhdp_gnn|configs|docs|scripts)/[\w./]+)`", text)):
        assert (ROOT / path).exists(), path
    from nhdp_gnn import config, nhdp, plugin, tag

    assert hasattr(nhdp.Shard, "update") and hasattr(nhdp, "fit_nhdp") and hasattr(plugin.NHDPGate, "__call__")
    assert hasattr(tag, "TagSpec") and "_KEY_IF_NOT" in vars(config.RunConfig)


@pytest.fixture(scope="module")
def animations():
    return json.loads((ROOT / "docs" / "images" / "oversmoothing.json").read_text(encoding="utf-8"))


def test_the_animations_are_the_ones_the_script_draws(animations):
    import make_hero as hero

    Image = pytest.importorskip("PIL.Image")
    assert animations["steps"] == hero.STEPS
    assert [(x["graph"], x["title"]) for x in animations["scenes"]] == [s[:2] for s in hero.SCENES]
    assert [(x["row"], x["graph"], x["title"]) for x in animations["situations"]] == [(r, *g) for r, row in hero.SITUATIONS for g in row]
    for name, graphs in (("oversmoothing.gif", len(hero.SCENES)), ("situations.gif", 1)):
        path = ROOT / "docs" / "images" / name
        with Image.open(path) as im:
            assert im.n_frames == graphs * len(hero.STEPS) and im.info["loop"] == 0, name
        assert path.stat().st_size < 4e6, f"{name}: a visitor has to load it"


def test_the_readme_quotes_the_numbers_of_the_animations(animations):
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    end = {x["graph"]: tuple(f"{x[s][-1]:.0f}%" for s in ("without", "with")) for x in animations["scenes"] + animations["situations"]}
    for name, part in (("oversmoothing.gif", "scenes"), ("situations.gif", "situations")):
        alt = re.search(rf'{re.escape(name)}"[^>]*alt="([^"]*)"', readme).group(1)
        assert re.findall(r"\((\d+%), (\d+%)\)", alt) == [end[x["graph"]] for x in animations[part]], name
    said = re.search(r"right class for (\d+%) of\s+the documents without the gate and for (\d+%) with it", readme).groups()
    assert said == end["tag"]
    # "keeps most of the accuracy that plain message passing loses", and "it does not"
    for x in animations["situations"]:
        lost, kept = max(x["without"]) - x["without"][-1], x["with"][-1] - x["without"][-1]
        assert (kept > 0.5 * lost) == (x["row"] == animations["situations"][0]["row"]), x["title"]


@pytest.mark.skipif(not (ROOT / "artifacts" / "tag" / "README.md").exists(), reason="artifacts/tag is not built yet")
def test_the_animations_show_the_accuracies_of_the_study(animations):
    import gzip

    records = {}
    for name in ("probe", "real"):
        with gzip.open(ROOT / "artifacts" / "tag" / name / "runs.jsonl.gz", "rt") as f:
            for r in map(json.loads, f):
                c = r["config"]
                if "probe" in r and (c["tag"], c["seed"], c["semi_per_class"]) == ("n-HDP", animations["seed"], 20):
                    records[c["dataset"]] = r["probe"]
    compared = 0
    for x in animations["scenes"] + animations["situations"]:
        if x["graph"] in records:
            p = records[x["graph"]]
            for i, step in enumerate(p["steps"]):
                for side, strength in (("without", 0), ("with", -1)):
                    assert abs(x[side][animations["steps"].index(step)] - 100 * p["test"][strength][i]) < 0.5, (x["graph"], side, step)
            compared += 1
    assert compared >= 12
