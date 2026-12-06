#!/usr/bin/env python
"""Figures of the 14-node testbed for the README: the annotated photo and the measured partition study.

    python scripts/make_testbed_figures.py              # writes docs/images/testbed_annotated.png and testbed_partition.svg
    python scripts/make_testbed_figures.py --out DIR

Inputs, both in the repository:

* ``docs/images/testbed.jpg``, the photo of the cluster. The regions drawn on it are fractions of its width and
  height (``REGIONS``), read off the photo by eye; each says what can be seen there, and the counts of machines are
  counted in the photo. Nothing in the figure says which machine is which host or rank: the photo does not show it.
* ``artifacts/stage_ab/partition_study.csv``, measured by ``python -m nhdp_gnn.artifacts`` (its command, commit and
  libraries are in ``artifacts/manifest.json``). The figure plots its ``rho`` column as it is: the share of the
  graph's edges whose two ends land in different parts when the graph is split into ``parts`` parts.

The figures use matplotlib only, with the fonts Liberation Sans, Arial or DejaVu Sans, whichever is installed.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PHOTO = ROOT / "docs" / "images" / "testbed.jpg"
PARTITION_CSV = ROOT / "artifacts" / "stage_ab" / "partition_study.csv"
OUT = ROOT / "docs" / "images"

# colours: one per kind of part, the same in the photo and in the schematic
WORKER, SWITCH, TOWER, POWER = "#1f8a55", "#b07800", "#2a78d6", "#6b6a66"
INK, MUTED, LINK = "#1b1b1a", "#5d5c58", "#8d8c88"
# the methods of the partition study, as in artifacts/figures/fig_partition.png
METHOD_STYLE = {"community": ("community-aware split (Louvain)", "#0072B2", "o"),
                "bfs": ("breadth-first split", "#E69F00", "s"),
                "random": ("random split", "#7f7f7f", "^")}
DATASETS = (("cora", "Cora"), ("citeseer", "CiteSeer"), ("pubmed", "PubMed"), ("photo", "Photo"),
            ("computers", "Computers"))

# What can be seen in the photo, as (x0, y0, x1, y1) fractions of its width and height, top-left origin.
REGIONS = (
    {"mark": "1", "kind": "worker", "machines": 3, "box": (0.445, 0.031, 0.854, 0.128),
     "what": "top shelf: three mini desktops, two stacked and one beside them"},
    {"mark": "2", "kind": "worker", "machines": 3, "box": (0.142, 0.188, 0.348, 0.309),
     "what": "middle shelf, left: a stack of three"},
    {"mark": "3", "kind": "worker", "machines": 3, "box": (0.350, 0.199, 0.560, 0.311),
     "what": "middle shelf, centre: a stack of three"},
    {"mark": "4", "kind": "worker", "machines": 5, "box": (0.567, 0.155, 0.801, 0.3125),
     "what": "middle shelf, right: a stack of five"},
    {"mark": "S", "kind": "switch", "machines": 0, "box": (0.336, 0.393, 0.782, 0.509),
     "what": "the HP switch; every desktop's cable runs to it"},
    {"mark": "P", "kind": "power", "machines": 0, "box": (0.145, 0.598, 0.455, 0.765),
     "what": "external power adapters of the desktops"},
    {"mark": "T", "kind": "tower", "machines": 0, "box": (0.342, 0.819, 0.875, 0.999),
     "what": "a Fujitsu CELSIUS tower"},
)
KIND_COLOUR = {"worker": WORKER, "switch": SWITCH, "tower": TOWER, "power": POWER}


def style(sizes=(10, 9, 8)) -> None:
    import matplotlib as mpl

    base, small, tiny = sizes
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
        "font.size": base, "axes.titlesize": base, "axes.labelsize": base, "axes.titleweight": "normal",
        "axes.titlelocation": "left", "legend.fontsize": small, "xtick.labelsize": tiny, "ytick.labelsize": tiny,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.linewidth": 0.8,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.direction": "out", "ytick.direction": "out",
        "axes.labelcolor": INK, "text.color": INK, "legend.frameon": False, "svg.fonttype": "path",
        "savefig.bbox": "tight", "savefig.pad_inches": 0.04, "figure.facecolor": "white",
    })


# --------------------------------------------------------------------------------------------- the photo
def _badge(ax, x, y, text, colour, size=9, transform=None):
    import matplotlib.patheffects as pe

    kw = {"transform": transform} if transform is not None else {}
    ax.text(x, y, text, ha="center", va="center", fontsize=size, fontweight="bold", color="white", zorder=6,
            bbox={"boxstyle": "circle,pad=0.28", "fc": colour, "ec": "white", "lw": 1.2},
            path_effects=[pe.withStroke(linewidth=0, foreground=colour)], **kw)


def _photo_panel(ax, photo):
    import matplotlib.patheffects as pe
    from matplotlib.patches import FancyBboxPatch
    from PIL import Image

    image = Image.open(photo).convert("RGB")
    w, h = image.size
    ax.imshow(image, extent=(0, w, h, 0), interpolation="lanczos")
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_axis_off()
    for region in REGIONS:
        x0, y0, x1, y1 = region["box"]
        colour = KIND_COLOUR[region["kind"]]
        box = FancyBboxPatch((x0 * w, y0 * h), (x1 - x0) * w, (y1 - y0) * h,
                             boxstyle=f"round,pad=0,rounding_size={0.012 * w}", fill=False, ec=colour, lw=1.8,
                             ls="--" if region["kind"] == "power" else "-", zorder=4,
                             path_effects=[pe.withStroke(linewidth=3.6, foreground="white", alpha=0.85)])
        ax.add_patch(box)
        bx = x0 * w + 0.035 * w if region["mark"] != "T" else x0 * w + 0.05 * w
        by = y0 * h + 0.022 * h if region["mark"] not in "1" else y1 * h + 0.022 * h
        _badge(ax, bx, by, region["mark"], colour)


# --------------------------------------------------------------------------------------------- the schematic
def _machine(ax, x, y, w=1.5, h=0.40):
    from matplotlib.patches import FancyBboxPatch

    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.07", fc="#34373b",
                                ec="#1d1f22", lw=0.6, zorder=3))
    for i in range(4):                                  # the vents of the rear panel
        ax.plot([x + 0.16 + 0.07 * i] * 2, [y + 0.12, y + h - 0.12], color="#6d7076", lw=0.6, zorder=4)
    ax.add_patch(FancyBboxPatch((x + w - 0.36, y + 0.12), 0.18, 0.16, boxstyle="round,pad=0,rounding_size=0.03",
                                fc="#55585d", ec="none", zorder=4))         # the network port
    ax.plot(x + w - 0.13, y + h / 2, "o", ms=3.2, color="#4cd37b", mec="#1b5e36", mew=0.4, zorder=5)
    return x + w - 0.27, y + 0.12                       # where the cable leaves


def _cable(ax, start, end, colour=LINK, lw=1.0, ls="-", z=2):
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as MPath

    (x0, y0), (x1, y1) = start, end
    verts = [(x0, y0), (x0, y0 - 0.9 * (y0 - y1) / 2), (x1, y1 + 0.6 * (y0 - y1) / 2), (x1, y1)]
    ax.add_patch(PathPatch(MPath(verts, [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4]), fc="none",
                           ec=colour, lw=lw, ls=ls, zorder=z, capstyle="round"))


def _schematic_panel(ax):
    from matplotlib.patches import FancyBboxPatch, Rectangle

    ax.set_xlim(0, 10.6)
    ax.set_ylim(-0.2, 12.3)
    ax.set_aspect("equal")
    ax.set_axis_off()
    wood = "#d9bf93"
    for y in (9.55, 6.35):                              # the two shelf boards
        ax.add_patch(Rectangle((0.3, y - 0.16), 8.4, 0.16, fc=wood, ec="#b39563", lw=0.6, zorder=1))
    ports = []
    stacks = [("1", [(3.2, 9.55), (3.2, 9.99)]), ("1", [(5.05, 9.55)]),
              ("2", [(0.55, 6.35 + 0.44 * i) for i in range(3)]),
              ("3", [(2.45, 6.35 + 0.44 * i) for i in range(3)]),
              ("4", [(4.75, 6.35 + 0.44 * i) for i in range(5)])]
    for mark, places in stacks:
        for x, y in places:
            ports.append(_machine(ax, x, y))
    _badge(ax, 2.85, 10.0, "1", WORKER)                 # each group's mark sits above or beside its stack
    _badge(ax, 1.3, 7.95, "2", WORKER)
    _badge(ax, 3.2, 7.95, "3", WORKER)
    _badge(ax, 5.5, 9.0, "4", WORKER)
    ax.text(6.7, 10.75, "14 worker desktops", fontsize=9, color=WORKER, fontweight="bold", va="center")
    ax.text(6.7, 9.9, "3 + 3 + 3 + 5, one\nnetwork cable each", fontsize=8, color=MUTED, va="center",
            linespacing=1.1)

    # the switch
    sx0, sx1, sy0, sy1 = 0.9, 7.6, 3.55, 4.35
    ax.add_patch(FancyBboxPatch((sx0, sy0), sx1 - sx0, sy1 - sy0, boxstyle="round,pad=0,rounding_size=0.12",
                                fc="#f7ecd2", ec=SWITCH, lw=1.4, zorder=3))
    port_x = [sx0 + 0.55 + 0.38 * i for i in range(12)]
    for row, py in enumerate((sy0 + 0.44, sy0 + 0.14)):
        for px in port_x:
            ax.add_patch(Rectangle((px, py), 0.26, 0.2, fc="white", ec="#9b8a63", lw=0.5, zorder=4))
    for i in range(4):                                  # the uplink ports on the right
        ax.add_patch(Rectangle((sx0 + 5.45 + 0.3 * (i % 2), sy0 + 0.14 + 0.3 * (i // 2)), 0.22, 0.2, fc="#efe3c4",
                               ec="#9b8a63", lw=0.5, zorder=4))
    _badge(ax, sx0 - 0.42, (sy0 + sy1) / 2, "S", SWITCH)
    ax.text(sx1 + 0.25, sy1 - 0.05, "switch", fontsize=9, color=SWITCH, fontweight="bold", va="top")
    ax.text(sx1 + 0.25, sy1 - 0.52, "24 ports, Gigabit\nEthernet (article)", fontsize=8, color=MUTED, va="top",
            linespacing=1.1)

    # one cable per desktop, from its port to the top of the switch, in the order of the ports along the switch
    order = sorted(range(len(ports)), key=lambda i: ports[i][0] + 0.001 * ports[i][1])
    targets = [sx0 + 0.6 + (sx1 - sx0 - 1.9) * k / (len(ports) - 1) for k in range(len(ports))]
    for k, i in enumerate(order):
        _cable(ax, ports[i], (targets[k], sy1))

    # the tower and its link
    tx0, tx1, ty0, ty1 = 4.6, 7.4, 0.05, 2.25
    ax.add_patch(FancyBboxPatch((tx0, ty0), tx1 - tx0, ty1 - ty0, boxstyle="round,pad=0,rounding_size=0.12",
                                fc="#e5eef9", ec=TOWER, lw=1.4, zorder=3))
    ax.text((tx0 + tx1) / 2, (ty0 + ty1) / 2 + 0.25, "tower", ha="center", fontsize=9, color=TOWER,
            fontweight="bold", zorder=4)
    ax.text((tx0 + tx1) / 2, (ty0 + ty1) / 2 - 0.35, "master and\nlauncher (article)", ha="center", va="center",
            fontsize=8, color=MUTED, zorder=4, linespacing=1.1)
    _badge(ax, tx1 + 0.42, ty1 - 0.25, "T", TOWER)
    _cable(ax, ((tx0 + tx1) / 2, ty1), (sx0 + 5.56, sy0), colour=TOWER, lw=1.2, ls=(0, (3, 2)))

    # the power adapters
    px0, px1, py0, py1 = 0.3, 3.9, 0.35, 2.05
    ax.add_patch(FancyBboxPatch((px0, py0), px1 - px0, py1 - py0, boxstyle="round,pad=0,rounding_size=0.12",
                                fc="none", ec=POWER, lw=1.1, ls=(0, (4, 2.5)), zorder=3))
    for i in range(3):
        ax.add_patch(FancyBboxPatch((px0 + 0.35 + 1.05 * i, py0 + 0.3), 0.8, 0.42,
                                    boxstyle="round,pad=0,rounding_size=0.08", fc="#2c2e31", ec="none", zorder=4))
    ax.text((px0 + px1) / 2, py1 - 0.42, "power adapters", ha="center", fontsize=8, color=MUTED, zorder=4)
    _badge(ax, px0 + 0.05, py1 + 0.02, "P", POWER)


def annotated_figure(photo: Path = PHOTO):
    """Two panels: the photo with the parts marked, and the same parts drawn as the network they form."""
    import matplotlib.pyplot as plt

    style()
    fig = plt.figure(figsize=(7.2, 4.5))
    ax_photo = fig.add_axes((0.0, 0.0, 0.43, 0.92))
    ax_net = fig.add_axes((0.46, 0.0, 0.54, 0.92))
    _photo_panel(ax_photo, photo)
    _schematic_panel(ax_net)
    fig.text(0.0, 0.985, "a", fontsize=11, fontweight="bold", va="top")
    fig.text(0.03, 0.985, "Photo: 14 desktops, a switch, a tower", va="top")
    fig.text(0.46, 0.985, "b", fontsize=11, fontweight="bold", va="top")
    fig.text(0.49, 0.985, "Drawn as a network: a star around one switch", va="top")
    return fig


# --------------------------------------------------------------------------------------------- the partition study
def partition_rows(path: Path = PARTITION_CSV) -> dict:
    """{(dataset, method, parts): rho} from the measured partition study."""
    with open(path, newline="", encoding="utf-8") as fh:
        return {(r["dataset"], r["method"], int(r["parts"])): float(r["rho"]) for r in csv.DictReader(fh)}


def partition_figure(path: Path = PARTITION_CSV):
    """The share of edges cut, (a) against the number of parts for the community-aware and the random split,
    (b) at 14 parts, the full testbed, for the three splits of the study."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    style()
    rho = partition_rows(path)
    parts = sorted({p for _, _, p in rho})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.15), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.5})

    label, colour, marker = METHOD_STYLE["random"]
    for key, _ in DATASETS:
        ax.plot(parts, [rho[(key, "random", p)] for p in parts], color=colour, lw=1.0, ls=(0, (4, 2)),
                marker=marker, ms=3.5, mfc="white", zorder=2)
    ax.text(parts[-1] + 0.5, rho[("cora", "random", parts[-1])], "random split,\nall five datasets", va="center",
            fontsize=9, color=colour, linespacing=1.05)
    label, colour, marker = METHOD_STYLE["community"]
    markers = ("o", "s", "D", "v", "P")
    ends = []
    for (key, name), mk in zip(DATASETS, markers):
        ys = [rho[(key, "community", p)] for p in parts]
        ax.plot(parts, ys, color=colour, lw=1.4, marker=mk, ms=4, zorder=3)
        ends.append((ys[-1], name))
    for y, name in ends:
        ax.text(parts[-1] + 0.5, y, name, va="center", fontsize=9, color=colour)
    ax.text(5.0, 0.30, "community-aware\nsplit (Louvain)", fontsize=9, color=colour, ha="center", va="bottom",
            linespacing=1.05)
    ax.set_xticks(parts)
    ax.set_xlim(1.2, parts[-1] + 0.8)
    ax.set_ylim(0, 1.0)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("machines the graph is split over (p)")
    ax.set_ylabel("share of edges cut (ρ)")
    ax.set_title("Community-aware splits cut far fewer edges", pad=8)
    ax.text(0.0, -0.3, "↓ lower = more edges stay on one machine", transform=ax.transAxes, fontsize=8, color=MUTED)

    top = parts[-1]
    rows = list(range(len(DATASETS)))[::-1]
    for row, (key, name) in zip(rows, DATASETS):
        values = [rho[(key, m, top)] for m in ("community", "bfs", "random")]
        bx.plot([min(values), max(values)], [row, row], color="#d6d5d0", lw=2.2, zorder=1, solid_capstyle="round")
        for method in ("community", "bfs", "random"):
            label, colour, marker = METHOD_STYLE[method]
            bx.plot(rho[(key, method, top)], row, marker=marker, ms=6.5, color=colour, mec="white", mew=0.6,
                    zorder=3, ls="none", label=label if row == rows[0] else None)
        c = rho[(key, "community", top)]
        bx.text(c, row + 0.3, f"{100 * c:.0f}%", ha="center", va="bottom", fontsize=8, color=METHOD_STYLE["community"][1])
    bx.set_yticks(rows)
    bx.set_yticklabels([name for _, name in DATASETS])
    bx.tick_params(axis="y", length=0, labelsize=9)
    bx.spines["left"].set_visible(False)
    bx.set_xlim(0, 1.0)
    bx.set_ylim(-0.6, len(DATASETS) - 0.1)
    bx.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    bx.set_xlabel(f"share of edges cut at p = {top} (ρ)")
    bx.set_title(f"At p = {top} the community-aware split cuts least", pad=8)
    bx.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.26), ncol=1, handletextpad=0.3, borderaxespad=0,
              labelspacing=0.25)
    for a, letter in ((ax, "a"), (bx, "b")):
        a.text(-0.16 if a is ax else -0.33, 1.07, letter, transform=a.transAxes, fontsize=11, fontweight="bold")
    return fig


def set_svg_width(path: Path, width_pt: float = 620.0) -> None:
    """Scale a saved SVG uniformly so that it is ``width_pt`` points wide (620 pt is about the width of a README's
    column): the viewBox is kept, only the width and height attributes change, so text and lines scale together."""
    import re

    text = path.read_text(encoding="utf-8")
    m = re.search(r'<svg[^>]*?\swidth="([\d.]+)pt"\s+height="([\d.]+)pt"', text)
    if m is None:
        raise ValueError(f"{path}: no width and height in pt")
    w, h = float(m.group(1)), float(m.group(2))
    k = width_pt / w
    head = m.group(0).replace(f'width="{m.group(1)}pt"', f'width="{w * k:.3f}pt"', 1)
    head = head.replace(f'height="{m.group(2)}pt"', f'height="{h * k:.3f}pt"', 1)
    path.write_text(text.replace(m.group(0), head, 1), encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--photo", type=Path, default=PHOTO)
    ap.add_argument("--partition", type=Path, default=PARTITION_CSV)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed: pip install -e '.[figures]'", file=sys.stderr)
        return 2
    args.out.mkdir(parents=True, exist_ok=True)
    fig = annotated_figure(args.photo)
    fig.savefig(args.out / "testbed_annotated.png", dpi=200)
    plt.close(fig)
    fig = partition_figure(args.partition)
    fig.savefig(args.out / "testbed_partition.svg")
    plt.close(fig)
    set_svg_width(args.out / "testbed_partition.svg")
    print(f"wrote {args.out / 'testbed_annotated.png'} and {args.out / 'testbed_partition.svg'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
