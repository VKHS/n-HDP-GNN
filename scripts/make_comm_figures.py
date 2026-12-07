#!/usr/bin/env python
"""Figures of the accuracy-communication study (configs/comm_study.toml, configs/comm_reference.toml).

    python scripts/make_comm_figures.py --study results/comm_study --reference results/comm_reference \\
        --out docs/images

comm_tradeoff.png  test accuracy against the bytes each rank sends per training step, at 14 parts (the testbed's
                   size), one panel per graph and partition: every arm's seeds as small marks and their mean as a
                   large one, and the one-process accuracy of each model (configs/comm_reference.toml) as a tick on
                   the right edge.
comm_parts.png     test accuracy against the number of parts (1 = one process) for every arm, METIS partition, one
                   panel per graph: what dropping the cut edges costs as the graph is split further, and what
                   exchanging the halo keeps.

Every value is a measurement of the runs: distributed runs of num_parts processes on one machine (GitHub runners),
so accuracy, bytes and memory, not network time. Means are over the seeds that completed; a cell without runs is
left empty.
"""
from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ARMS = ["gcn-drop", "gcn-halo", "gat-drop", "gat-halo", "gcnii-drop", "gcnii-halo", "nhdp", "nhdp-nogate",
        "nhdp-louvain"]
LABEL = {"gcn-drop": "GCN, cut edges dropped", "gcn-halo": "GCN, halo exchanged",
         "gat-drop": "GAT, cut edges dropped", "gat-halo": "GAT, halo exchanged",
         "gcnii-drop": "GCNII, cut edges dropped", "gcnii-halo": "GCNII, halo exchanged",
         "nhdp": "n-HDP-GNN (gate from n-HDP)", "nhdp-nogate": "n-HDP-GNN without the gate",
         "nhdp-louvain": "n-HDP-GNN, Louvain gate"}
# one hue per model family (Okabe-Ito, colour-blind safe); filled markers drop the cut edges, open ones keep them
COLOUR = {"gcn": "#0072B2", "gat": "#E69F00", "gcnii": "#009E73", "nhdp": "#CC79A7"}
MARKER = {"gcn-drop": "o", "gcn-halo": "o", "gat-drop": "s", "gat-halo": "s", "gcnii-drop": "D", "gcnii-halo": "D",
          "nhdp": "^", "nhdp-nogate": "v", "nhdp-louvain": "P"}
REF_TAG = {"gcn-drop": "gcn", "gcn-halo": "gcn", "gat-drop": "gat", "gat-halo": "gat", "gcnii-drop": "gcnii",
           "gcnii-halo": "gcnii", "nhdp": "nhdp", "nhdp-nogate": "nhdp-nogate", "nhdp-louvain": "nhdp-louvain"}
NAMES = {"cora": "Cora", "citeseer": "CiteSeer", "pubmed": "PubMed", "photo": "Photo", "computers": "Computers"}
INK, MUTED = "#1f1f1f", "#6b6b6b"


def family(arm: str) -> str:
    return arm.split("-")[0]


def load(results_dir: Path) -> list[dict]:
    path = Path(results_dir) / "runs.jsonl.gz"
    if not path.exists():
        return []
    with gzip.open(path, "rt") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def table(study: list[dict]) -> dict:
    """{(dataset, partition, num_parts, arm): [(seed, test %, KiB per step per rank)]}"""
    out = defaultdict(list)
    for r in study:
        c, s = r["config"], r["systems"]
        out[(c["dataset"], c["partition"], c["num_parts"], c["tag"])].append(
            (c["seed"], 100.0 * r["test"], s["bytes_per_step_sent_per_rank"] / 1024.0))
    return out


def reference(ref: list[dict]) -> dict:
    """{(dataset, tag): [test %]} of the one-process runs."""
    out = defaultdict(list)
    for r in ref:
        out[(r["config"]["dataset"], r["config"]["tag"])].append(100.0 * r["test"])
    return out


def style() -> None:
    import matplotlib as mpl

    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "axes.titlelocation": "left",
        "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.linewidth": 0.8,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK, "text.color": INK,
        "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.04, "figure.facecolor": "white",
        "savefig.dpi": 200})


def _marker_kw(arm: str, size: float) -> dict:
    colour = COLOUR[family(arm)]
    open_ = arm.endswith("-halo")
    return {"marker": MARKER[arm], "s": size, "edgecolor": colour, "linewidth": 1.1,
            "facecolor": "white" if open_ else colour}


def _plain_log_ticks(ax) -> None:
    """Log axis labelled with plain numbers: 1, 2 and 5 times the powers of ten in view, or, where fewer than two of
    those fall in view (a range of less than about a decade), three or four evenly spaced round numbers."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullFormatter, NullLocator

    lo, hi = ax.get_xlim()
    nice = [m * 10.0 ** e for e in range(int(np.floor(np.log10(lo))), int(np.ceil(np.log10(hi))) + 1)
            for m in (1.0, 2.0, 5.0)]
    ticks = [t for t in nice if lo <= t <= hi]
    if len(ticks) < 2:
        ticks = [t for t in MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10]).tick_values(lo, hi) if lo <= t <= hi]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())


def tradeoff_figure(cells: dict, refs: dict, parts: int, out: Path) -> Path | None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    datasets = [d for d in NAMES if any(k[0] == d and k[2] == parts for k in cells)]
    partitions = [p for p in ("random", "metis", "community") if any(k[1] == p and k[2] == parts for k in cells)]
    if not datasets or not partitions:
        return None
    fig, axes = plt.subplots(len(partitions), len(datasets), figsize=(2.3 * len(datasets) + 0.6, 2.25 * len(partitions)),
                             squeeze=False, constrained_layout=True)
    for i, part in enumerate(partitions):
        for j, d in enumerate(datasets):
            ax = axes[i][j]
            for arm in ARMS:
                pts = cells.get((d, part, parts, arm), [])
                if not pts:
                    continue
                acc = np.array([p[1] for p in pts])
                kib = np.array([p[2] for p in pts])
                ax.scatter(kib, acc, alpha=0.35, zorder=2, **_marker_kw(arm, 10))
                ax.scatter([kib.mean()], [acc.mean()], zorder=3, **_marker_kw(arm, 42))
            for arm in ("gcn-drop", "gat-drop", "gcnii-drop", "nhdp"):
                vals = refs.get((d, REF_TAG[arm]), [])
                if vals:
                    ax.annotate("", xy=(1.0, np.mean(vals)), xycoords=("axes fraction", "data"),
                                xytext=(1.06, np.mean(vals)), textcoords=("axes fraction", "data"),
                                arrowprops={"arrowstyle": "-", "color": COLOUR[family(arm)], "lw": 2.2})
            ax.set_xscale("log")
            ax.margins(0.08)
            _plain_log_ticks(ax)
            ax.grid(True, which="major", axis="y", color="#e5e5e5", lw=0.6)
            if i == 0:
                ax.set_title(NAMES[d], fontweight="bold")
            if j == 0:
                ax.set_ylabel(f"{part} partition\ntest accuracy (%)")
            if i == len(partitions) - 1:
                ax.set_xlabel("KiB sent per step per rank")
    handles = [Line2D([], [], linestyle="none", markersize=6, marker=MARKER[a], markeredgecolor=COLOUR[family(a)],
                      markerfacecolor="white" if a.endswith("-halo") else COLOUR[family(a)], label=LABEL[a])
               for a in ARMS if any(k[3] == a for k in cells)]
    handles.append(Line2D([], [], color=MUTED, lw=2.2, label="one process (tick on the right edge)"))
    fig.legend(handles=handles, loc="outside lower center", ncol=min(4, len(handles)))
    fig.suptitle(f"Accuracy against bytes sent at {parts} parts: seeds (small) and their mean (large)",
                 x=0.01, ha="left", fontsize=10)
    path = out / "comm_tradeoff.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def parts_figure(cells: dict, refs: dict, partition: str, out: Path) -> Path | None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    datasets = [d for d in NAMES if any(k[0] == d and k[1] == partition for k in cells)]
    if not datasets:
        return None
    fig, axes = plt.subplots(1, len(datasets), figsize=(2.3 * len(datasets) + 0.6, 2.6), squeeze=False,
                             constrained_layout=True)
    for j, d in enumerate(datasets):
        ax = axes[0][j]
        for arm in ARMS:
            xs, ys = [], []
            ref = refs.get((d, REF_TAG[arm]), [])
            if ref:
                xs.append(1)
                ys.append(np.mean(ref))
            for p in sorted({k[2] for k in cells if k[0] == d and k[1] == partition and k[3] == arm}):
                pts = cells[(d, partition, p, arm)]
                xs.append(p)
                ys.append(np.mean([q[1] for q in pts]))
            if not xs:
                continue
            colour = COLOUR[family(arm)]
            ax.plot(xs, ys, color=colour, lw=1.0, ls="--" if arm.endswith("-halo") else "-", zorder=2)
            ax.scatter(xs, ys, zorder=3, **_marker_kw(arm, 22))
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 14], ["1", "2", "4", "8", "14"])
        ax.minorticks_off()
        ax.margins(0.08)
        ax.grid(True, axis="y", color="#e5e5e5", lw=0.6)
        ax.set_title(NAMES[d], fontweight="bold")
        ax.set_xlabel("parts (1 = one process)")
        if j == 0:
            ax.set_ylabel("test accuracy (%)")
    handles = [Line2D([], [], color=COLOUR[family(a)], ls="--" if a.endswith("-halo") else "-", marker=MARKER[a],
                      markersize=5, markerfacecolor="white" if a.endswith("-halo") else COLOUR[family(a)],
                      label=LABEL[a]) for a in ARMS if any(k[3] == a for k in cells)]
    fig.legend(handles=handles, loc="outside lower center", ncol=min(4, len(handles)))
    fig.suptitle(f"Accuracy as the graph is split further: mean over seeds, {partition} partition", x=0.01, ha="left",
                 fontsize=10)
    path = out / "comm_parts.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--study", type=Path, default=Path("results/comm_study"))
    ap.add_argument("--reference", type=Path, default=Path("results/comm_reference"))
    ap.add_argument("--out", type=Path, default=Path("docs/images"))
    ap.add_argument("--parts", type=int, default=14)
    ap.add_argument("--partition", default="metis")
    args = ap.parse_args(argv)
    style()
    cells, refs = table(load(args.study)), reference(load(args.reference))
    if not cells:
        raise SystemExit(f"no records in {args.study}")
    args.out.mkdir(parents=True, exist_ok=True)
    for path in (tradeoff_figure(cells, refs, args.parts, args.out),
                 parts_figure(cells, refs, args.partition, args.out)):
        print(f"wrote {path}" if path else "nothing to draw for one of the figures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
