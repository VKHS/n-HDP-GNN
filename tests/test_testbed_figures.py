"""The testbed section of the README: the photo, its two figures, the regions marked on the photo and the numbers
the README quotes from the measured partition study."""
import importlib.util
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "docs" / "images"
README = (ROOT / "README.md").read_text(encoding="utf-8")
FLAT = re.sub(r"\s+", " ", README)


def _load():
    spec = importlib.util.spec_from_file_location("make_testbed_figures", ROOT / "scripts" / "make_testbed_figures.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


mtf = _load()


def test_the_readme_shows_the_photo_and_both_figures():
    assert '<img src="docs/images/testbed.jpg"' in README
    for name in ("testbed.jpg", "testbed_annotated.png", "testbed_partition.svg"):
        assert (IMAGES / name).exists(), name
    assert "](docs/images/testbed_annotated.png)" in README and "](docs/images/testbed_partition.svg)" in README
    assert "](docs/diagrams/traffic.svg)" in README and "](docs/diagrams/worker-node.svg)" in README


def test_the_photo_is_published_without_metadata():
    from PIL import Image

    image = Image.open(IMAGES / "testbed.jpg")
    assert len(image.getexif()) == 0, "the photo carries EXIF data (location, camera)"
    assert not {"exif", "xmp", "XML:com.adobe.xmp", "comment"} & set(image.info), sorted(image.info)
    assert max(image.size) <= 1600


def test_the_regions_lie_on_the_photo_and_count_fourteen_desktops():
    marks = [r["mark"] for r in mtf.REGIONS]
    assert marks == ["1", "2", "3", "4", "S", "P", "T"]
    for r in mtf.REGIONS:
        x0, y0, x1, y1 = r["box"]
        assert 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1, r["mark"]
        assert r["kind"] in mtf.KIND_COLOUR
    workers = [r for r in mtf.REGIONS if r["kind"] == "worker"]
    assert sum(r["machines"] for r in workers) == 14
    for i, a in enumerate(workers):                     # the four groups of desktops do not overlap
        for b in workers[i + 1:]:
            ax0, ay0, ax1, ay1 = a["box"]
            bx0, by0, bx1, by1 = b["box"]
            assert ax1 <= bx0 or bx1 <= ax0 or ay1 <= by0 or by1 <= ay0, (a["mark"], b["mark"])
    assert "14 HP mini desktops: three on the top shelf (two stacked, one beside them) and eleven on the middle shelf " \
           "in stacks of three, three and five" in FLAT


def test_the_readme_quotes_the_partition_study_as_measured():
    rho = mtf.partition_rows()
    top = 14
    names = dict(mtf.DATASETS)
    community = {d: rho[(d, "community", top)] for d in names}
    quoted = (f"cuts {100 * community['citeseer']:.0f}% of the edges of CiteSeer, {100 * community['cora']:.0f}% of Cora, "
              f"{100 * community['pubmed']:.0f}% of PubMed, {100 * community['photo']:.0f}% of Photo and "
              f"{100 * community['computers']:.0f}% of Computers")
    assert quoted in FLAT
    kept = sorted(1 - v for v in community.values())
    assert f"between {100 * kept[0]:.0f}% and {100 * kept[-1]:.0f}% of the edges stay on one machine" in FLAT
    bfs = sorted(rho[(d, "bfs", top)] for d in names)
    assert f"A breadth-first split cuts {100 * bfs[0]:.0f}% to {100 * bfs[-1]:.0f}%" in FLAT
    random = {round(100 * rho[(d, "random", top)]) for d in names}
    assert random == {93} and "a random split cuts 93% on all five datasets" in FLAT
    expected = 1 - 1 / top                              # the README compares the random split with 1 - 1/p
    assert f"1 - 1/p = {100 * expected:.1f}%" in FLAT
    assert all(abs(rho[(d, "random", p)] - (1 - 1 / p)) < 0.03 for d in names for p in (2, 4, 8, 14))
    assert max(rho[(d, "community", p)] for d in names for p in (2, 4, 8, 14)) < min(
        rho[(d, "random", p)] for d in names for p in (2, 4, 8, 14))      # the title of panel a holds everywhere
    assert all(community[d] < rho[(d, "bfs", top)] < rho[(d, "random", top)] for d in names)  # and that of panel b


def test_the_readme_says_which_split_the_cluster_configurations_use():
    for name in ("hpc_products.toml", "hpc_proteins.toml"):
        assert re.search(r'^partition = "metis"\s', (ROOT / "configs" / name).read_text(), re.M), name
    assert re.search(r'^partition = "community"$', (ROOT / "configs" / "cluster_check.toml").read_text(), re.M)
    assert '(`partition = "metis"`)' in FLAT and "as `auto` would" in FLAT


def test_no_address_but_the_plans_and_no_model_number_in_the_section():
    """The article states no addresses; the only ones the section may give are the repository's own plan
    (docs/CLUSTER.md, section 5), named as such."""
    section = README.split("## The 14-node testbed")[1].split("\n## Install")[0]
    found = re.findall(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", section)
    assert all(a.startswith("192.168.100.") for a in found), f"an address outside the plan: {found}"
    if found:
        assert "The addressing plan (" in section and "docs/CLUSTER.md#5-the-addressing-plan" in section
    assert not re.search(r"ProDesk \d{3}|EliteDesk|\bG\d\b", section), "a model number that nobody recorded"


@pytest.mark.skipif(importlib.util.find_spec("matplotlib") is None, reason="needs matplotlib (pip install -e '.[figures]')")
def test_the_script_draws_both_figures(tmp_path):
    assert mtf.main(["--out", str(tmp_path)]) == 0
    png, svg = tmp_path / "testbed_annotated.png", tmp_path / "testbed_partition.svg"
    assert png.stat().st_size > 100_000 and svg.read_text(encoding="utf-8").lstrip().startswith("<?xml")
    from PIL import Image

    width, height = Image.open(png).size
    assert 1200 <= width <= 1600 and height < width      # 200 dpi, about 7 inches wide
