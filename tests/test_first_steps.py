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
