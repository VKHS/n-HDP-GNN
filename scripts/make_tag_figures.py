#!/usr/bin/env python
"""The figures of the study on synthetic text-attributed graphs (artifacts/tag/, docs/TAG.md).

    python scripts/make_tag_figures.py                     # every figure whose records are there
    python scripts/make_tag_figures.py noise overview      # only these

All values come from the committed records through scripts/tag_artifacts.py; nothing is typed in.  Lines and dots are
means over the graphs of a level, bands and bars 95% t-intervals.  In the comparisons blue means better, orange worse
(Holm-adjusted p < 0.05) and grey no clear difference.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import tag_artifacts  # noqa: E402
import tag_study  # noqa: E402
from make_net_figures import GRID, INK, MUTED, letter, style  # noqa: E402

GATE, FULL, PLAIN, WORSE, CONTROL = "#0072B2", "#009E73", "#8a8985", "#D55E00", "#E69F00"
NETWORKS = {"sgc": "SGC", "appnp": "APPNP", "gcn": "GCN", "gcnii": "GCNII"}
NETWORK_COLOUR = {"sgc": "#0072B2", "appnp": "#E69F00", "gcn": "#009E73", "gcnii": "#CC79A7"}
VERDICT = {"better": GATE, "worse": WORSE, "no clear difference": "#b9b8b3"}
WIDTH = 7.2


def ticks(name: str, v) -> str:
    if name == "noise":
        return f"{100 * v:.0f}"
    if name == "scale":
        return f"{v / 1000:.0f}k"
    if name == "topics":
        return f"{10 * v}"
    return f"{v:g}"


def axis_x(ax, s: dict, levels, show_label=True) -> None:
    from matplotlib.ticker import NullLocator

    if s["name"] != "noise":
        ax.set_xscale("log")
        ax.xaxis.set_minor_locator(NullLocator())
        lo, hi = min(levels), max(levels)
        ax.set_xlim(lo / (hi / lo) ** 0.07, hi * (hi / lo) ** 0.07)
    ax.set_xticks(levels, [ticks(s["name"], v) for v in levels])
    ax.tick_params(axis="x", labelsize=7 if len(levels) <= 5 else 6.3)
    if show_label:
        ax.set_xlabel({"noise": "Random edges (%)", "mixing": "Mixing of topics, a0", "labels": "Labels per class",
                       "text": "Words per document", "imbalance": "Largest / smallest class",
                       "communities": "Nodes per community", "topics": "Planted topics", "scale": "Nodes",
                       "depth": "Layers"}[s["name"]], fontsize=8)


def line(ax, rows, colour, ls="-", marker="o", label=None, z=3, lw=1.6, band=True):
    """Mean and 95% band of rows with level, mean, ci95."""
    rows = sorted(rows, key=lambda r: r["level"])
    if not rows:
        return
    x, m, h = (np.array([r[k] for r in rows], dtype=float) for k in ("level", "mean", "ci95"))
    if band:
        ax.fill_between(x, m - h, m + h, color=colour, alpha=0.15, lw=0, zorder=z - 1)
    ax.plot(x, m, ls, marker=marker, color=colour, ms=3.4, lw=lw, label=label, zorder=z, mec="white", mew=0.5)


def arm_rows(a: dict, arm: str) -> list[dict]:
    return [r for r in a["accuracy"] if r["arm"] == arm]


def best_baseline_rows(a: dict) -> list[dict]:
    cell = {(r["arm"], r["level"]): r for r in a["accuracy"]}
    return [cell[r["baseline"], r["level"]] for r in a["versus"] if r["who"] == "best design"]


def dots(ax, rows, colour_by_verdict=True, colour=INK, x_key="level", dx=0.0) -> None:
    for r in rows:
        c = VERDICT[r["verdict"]] if colour_by_verdict else colour
        ax.errorbar(r[x_key] + dx, r["mean"], yerr=0 if np.isnan(r["ci95"]) else r["ci95"], fmt="o", color=c, ms=4,
                    lw=1.2, capsize=0, mec="white", mew=0.5, zorder=3)


def zero(ax) -> None:
    ax.axhline(0, color=INK, lw=0.8, zorder=1)
    ax.margins(y=0.12)


# ----------------------------------------------------------------------------- one scenario: two rows of four panels
def fig_scenario(p: dict, a: dict, s: dict):
    import matplotlib.pyplot as plt

    lv, name = a["levels"], s["name"]
    fig = plt.figure(figsize=(WIDTH, 4.5), layout="constrained")
    grid = fig.add_gridspec(2, 4, height_ratios=[1, 1.05])
    top = [fig.add_subplot(grid[0, 0])]
    top += [fig.add_subplot(grid[0, i], sharey=top[0]) for i in (1, 2, 3)]
    unit = "Macro-F1 (%)" if a["metric"] == "test_macro_f1" else "Test accuracy (%)"
    for i, (n, title) in enumerate(NETWORKS.items()):
        ax = top[i]
        line(ax, arm_rows(a, n), PLAIN, "--", "s", "no gate", 3)
        line(ax, arm_rows(a, f"{n}+cosine"), CONTROL, ":", "D", "cosine gate (control)", 3, 1.3)
        if s.get("full_strength"):
            line(ax, arm_rows(a, f"{n}+gate b=1"), FULL, "-", "^", "n-HDP gate, published strength", 4)
        line(ax, arm_rows(a, f"{n}+gate"), GATE, "-", "o", "n-HDP gate" if not s.get("full_strength") else "n-HDP gate, tuned strength", 5)
        ax.set_title(title)
        ax.grid(axis="y", color=GRID, lw=0.5)
        axis_x(ax, s, lv, show_label=False)
        letter(ax, "abcd"[i])
        if i:
            ax.tick_params(labelleft=False)
    top[0].set_ylabel(unit)
    fig.legend(*top[0].get_legend_handles_labels(), loc="outside upper center", ncols=4, handlelength=2.2, fontsize=8)

    ax = fig.add_subplot(grid[1, 0])
    line(ax, best_baseline_rows(a), PLAIN, "--", "s", "best baseline", 3)
    line(ax, arm_rows(a, "nhdp-published"), FULL, "-", "^", "published", 4)
    line(ax, arm_rows(a, "nhdp"), GATE, "-", "o", "tuned", 5)
    others = (("gat", "#E69F00", "v", "GAT"), ("dropedge", "#CC79A7", "D", "DropEdge"), ("pairnorm", "#56B4E9", "P", "PairNorm"))
    for arm, c, m, _ in others if name == "depth" else ():
        line(ax, arm_rows(a, arm), c, ":", m, None, 2, 1.1)
    ax.set_title("n-HDP-GNN")
    ax.set_ylabel(unit)
    ax.grid(axis="y", color=GRID, lw=0.5)
    axis_x(ax, s, lv)
    if name == "depth":                     # the lines fall through the middle: the names stand on their right
        named = [(PLAIN, "s", "best baseline"), (FULL, "^", "published"), (GATE, "o", "tuned")] + [x[1:] for x in others]
        for i, (c, m, text) in enumerate(named):
            y = 0.735 - 0.078 * i
            ax.plot([0.55], [y], m, color=c, ms=3.8, mec="white", mew=0.5, transform=ax.transAxes)
            ax.text(0.59, y, text, transform=ax.transAxes, fontsize=6.4, va="center")
    else:
        ax.legend(loc="best", handlelength=1.6, borderaxespad=0.2, fontsize=6.6)
    letter(ax, "e")

    ax = fig.add_subplot(grid[1, 1])
    messages(ax, a, s)
    letter(ax, "f")

    ax = fig.add_subplot(grid[1, 2])
    zero(ax)
    for n in NETWORKS:
        rows = sorted((r for r in a["gain"] if r["network"] == n), key=lambda r: r["level"])
        if rows:
            ax.plot([r["level"] for r in rows], [r["mean"] for r in rows], "-", color=NETWORK_COLOUR[n], lw=1.3, zorder=2)
            ax.plot([], [], "-o", color=NETWORK_COLOUR[n], ms=3.8, lw=1.3, label=NETWORKS[n])
            for r in rows:
                ax.errorbar(r["level"], r["mean"], yerr=r["ci95"], fmt="o", ms=3.8, lw=1, color=NETWORK_COLOUR[n], zorder=3,
                            mfc=NETWORK_COLOUR[n] if r["verdict"] != "no clear difference" else "white")
    ax.set_title("The gate adds")
    ax.set_ylabel("Points", labelpad=1)
    axis_x(ax, s, lv)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.24 * (hi - lo))              # a band of its own for the legend
    ax.legend(loc="upper left", handlelength=1.2, borderaxespad=0.2, fontsize=6.6, ncols=2, columnspacing=0.8)
    letter(ax, "g")

    ax = fig.add_subplot(grid[1, 3])
    zero(ax)
    rows = [r for r in a["versus"] if r["who"] == "best design"]
    ax.plot([r["level"] for r in rows], [r["mean"] for r in rows], "-", color="#c9c8c3", lw=1.2, zorder=2)
    dots(ax, rows)
    ax.set_title("Best with − best without")
    ax.set_ylabel("Points", labelpad=1)
    axis_x(ax, s, lv)
    letter(ax, "h")
    return fig


def messages(ax, a: dict, s: dict) -> None:
    """The share of the message weight inside a class, before and after the gate."""
    g = a["gate"]
    ax.set_title("Messages inside a class")
    if s["name"] in ("depth", "labels", "reference") or len(g) == 1:
        r = g[0]
        for i, (k, c, text) in enumerate((("homophily", PLAIN, "edges"), ("homophily_gated", FULL, "after the\npublished gate"))):
            ax.barh(1 - i, 100 * r[k], color=c, height=0.5)
            ax.text(100 * r[k] - 3, 1 - i, f"{100 * r[k]:.0f}%", ha="right", va="center", color="white", fontsize=8, fontweight="bold")
        ax.set_yticks([1, 0], ["edges", "after the\npublished\ngate"], fontsize=7)
        ax.set_xlim(0, 100)
        ax.set_ylim(-0.6, 1.6)
        ax.set_xlabel("Share (%)", fontsize=8)
        return
    x = [r["level"] for r in g]
    ax.fill_between(x, [100 * r["homophily"] for r in g], [100 * r["homophily_gated"] for r in g], color=FULL, alpha=0.12, lw=0)
    ax.plot(x, [100 * r["homophily"] for r in g], "--s", color=PLAIN, ms=3.4, lw=1.5, mec="white", mew=0.5, label="edges")
    ax.plot(x, [100 * r["homophily_gated"] for r in g], "-^", color=FULL, ms=3.8, lw=1.6, mec="white", mew=0.5,
            label="after the published gate")
    ax.set_ylim(0, 100)
    ax.set_ylabel("Share (%)", labelpad=1)
    ax.grid(axis="y", color=GRID, lw=0.5)
    axis_x(ax, s, a["levels"])
    ax.legend(loc="lower left", handlelength=1.6, borderaxespad=0.2, fontsize=6.6)


def fig_reference(p: dict, a: dict):
    import matplotlib.pyplot as plt

    label = {x["name"]: x["label"] for x in p["arm"]}
    group = {x["name"]: x["group"] for x in p["arm"]}
    rows = sorted(a["accuracy"], key=lambda r: r["mean"])
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 3.3), layout="constrained", gridspec_kw={"width_ratios": [2.2, 1.1, 1.1]})
    ax = axes[0]
    for i, r in enumerate(rows):
        c = GATE if group[r["arm"]] == "design" else CONTROL if r["arm"].endswith("+cosine") else PLAIN
        ax.plot(list(r["seeds"].values()) and [100 * v for v in r["seeds"].values()], [i] * r["n"], "o", color=c, ms=2.6, alpha=0.35,
                mec="none", zorder=2)
        ax.errorbar(r["mean"], i, xerr=r["ci95"], fmt="o", color=c, ms=5, lw=1.6, mec="white", mew=0.6, zorder=3)
    ax.set_yticks(range(len(rows)), [label[r["arm"]] for r in rows], fontsize=7.5)
    for t, r in zip(ax.get_yticklabels(), rows):
        t.set_color(GATE if group[r["arm"]] == "design" else INK)
    ax.set_xlabel("Test accuracy (%)")
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_title("All models (blue: n-HDP gate, orange: cosine)")
    letter(ax, "a")
    ax = axes[1]
    messages(ax, a, next(x for x in p["scenario"] if x["name"] == "reference"))
    letter(ax, "b")
    ax = axes[2]
    zero(ax)
    for i, n in enumerate(NETWORKS):
        for r in a["gain"]:
            if r["network"] == n:
                ax.errorbar(i, r["mean"], yerr=r["ci95"], fmt="o", ms=5, lw=1.6, color=VERDICT[r["verdict"]], mec="white", mew=0.6)
    ax.set_xticks(range(4), NETWORKS.values(), fontsize=7)
    ax.set_xlim(-0.5, 3.5)
    ax.set_title("The gate adds")
    ax.set_ylabel("Points")
    letter(ax, "c")
    return fig


def fig_scale(p: dict, a: dict, s: dict):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, NullLocator

    lv = a["levels"]
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 4.5), layout="constrained")
    ax = axes[0, 0]
    for n, c in NETWORK_COLOUR.items():
        line(ax, arm_rows(a, n), c, "--", "s", None, 3, 1.1, band=False)
        line(ax, arm_rows(a, f"{n}+gate"), c, "-", "o", NETWORKS[n], 4, band=False)
    ax.set_title("Accuracy: gate (solid), no gate (dashed)", fontsize=8)
    ax.set_ylabel("Test accuracy (%)")
    ax.legend(loc="best", fontsize=6.6, ncols=2, handlelength=1.4, columnspacing=0.8)
    ax = axes[0, 1]
    line(ax, best_baseline_rows(a), PLAIN, "--", "s", "best baseline", 3, band=False)
    line(ax, arm_rows(a, "nhdp-published"), FULL, "-", "^", "published", 4, band=False)
    line(ax, arm_rows(a, "nhdp-published 8 parts"), FULL, ":", "v", "published, 8 parts", 4, band=False)
    line(ax, arm_rows(a, "nhdp"), GATE, "-", "o", "tuned", 5, band=False)
    ax.set_title("n-HDP-GNN")
    ax.legend(loc="best", fontsize=6.6, handlelength=1.6)
    ax = axes[0, 2]
    zero(ax)
    rows = [r for r in a["versus"] if r["who"] == "best design"]
    ax.plot([r["level"] for r in rows], [r["mean"] for r in rows], "-", color="#c9c8c3", lw=1.2, zorder=2)
    dots(ax, rows)
    ax.set_title("Best with − best without the gate", fontsize=8)
    ax.set_ylabel("Points")
    shown = (("nhdp-published", FULL, "^", "n-HDP-GNN, published"), ("nhdp-published 8 parts", FULL, "v", "the same in 8 parts"),
             ("appnp+gate", "#E69F00", "o", "APPNP + gate"), ("sgc+gate", "#0072B2", "o", "SGC + gate"), ("gcn", PLAIN, "s", "GCN"))
    for i, (k, title, unit) in enumerate((("epoch_s", "Training", "Seconds per epoch"), ("stages_s", "Stages A and B", "Seconds, once"),
                                          ("peak_rss_mb", "Memory", "Peak memory (GB)"))):
        ax = axes[1, i]
        for arm, c, m, text in shown:
            rows = sorted((r for r in a["cost"] if r["arm"] == arm), key=lambda r: r["level"])
            if k == "stages_s" and arm == "gcn" or not rows:
                continue
            y = [r[k] / (1024 if k == "peak_rss_mb" else 1) for r in rows]
            ax.plot([r["level"] for r in rows], y, ":" if "parts" in arm else "-", marker=m, color=c, ms=4, lw=1.5, mec="white", mew=0.5,
                    label=text)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_locator(NullLocator())
        if k == "stages_s":
            ax.set_yticks([30, 100, 300])
        x = np.array([min(lv), max(lv)], dtype=float)
        first = next((r for r in sorted(a["cost"], key=lambda r: r["level"]) if r["arm"] == "nhdp-published"), None)
        if first:
            y0 = first[k] / (1024 if k == "peak_rss_mb" else 1)
            ax.plot(x, 0.55 * y0 * x / x[0], ":", color=MUTED, lw=1)
            ax.annotate("linear", (x[1], 0.55 * y0 * x[1] / x[0]), xytext=(6, -17 if k == "stages_s" else 5), textcoords="offset points",
                        ha="right", fontsize=6.6, color=MUTED)
        ax.set_title(title)
        ax.set_ylabel(unit)
    for i, ax in enumerate(axes.ravel()):
        axis_x(ax, s, lv, show_label=i > 2)
        if i != 2:
            ax.grid(axis="y", color=GRID, lw=0.5)
        letter(ax, "abcdef"[i])
    fig.legend(*axes[1, 0].get_legend_handles_labels(), loc="outside lower center", ncols=5, handlelength=1.8, fontsize=7.4, columnspacing=1.4)
    return fig


# ----------------------------------------------------------------------------- the gate alone
GATES = (("n-HDP", GATE, "-", "o", "n-HDP gate"), ("HDP", "#56B4E9", "-", "X", "two-level HDP gate"),
         ("cosine", CONTROL, "-", "D", "cosine gate"), ("Louvain", "#D55E00", "-", "^", "hard Louvain gate"),
         ("random", "#CC79A7", "-", "v", "random gate"))


def step_curves(ax, a: dict, dataset: str, legend=True, labels=20, gates=GATES) -> None:
    from matplotlib.ticker import NullLocator

    g = {x["gate"]: x for x in a["grids"] if x["dataset"] == dataset and x["labels"] == labels}
    any_ = g["n-HDP"]
    x = any_["steps"]
    ax.plot(x, any_["oracle"], ":", color=INK, lw=1.3, label="perfect gate")
    for name, c, ls, m, text in gates:
        if name in g:
            ax.plot(x, g[name]["test"][-1], ls, marker=m, color=c, ms=4, lw=1.7, mec="white", mew=0.5, label=text,
                    zorder=5 if name == "n-HDP" else 3)
    ax.plot(x, any_["test"][0], "--s", color=PLAIN, ms=3.6, lw=1.6, mec="white", mew=0.5, label="no gate")
    ax.axhline(any_["text"], color=MUTED, lw=0.9, ls=(0, (1, 2)), label="text only, no edges")
    ax.set_xscale("log", base=2)
    ax.set_xticks(x, [str(v) for v in x])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_ylim(0, 100)
    ax.set_xlabel("Propagation steps")
    ax.set_ylabel("Test accuracy (%)")
    ax.grid(axis="y", color=GRID, lw=0.5)
    if legend:
        ax.legend(loc="lower left", fontsize=6.8, handlelength=1.8, borderaxespad=0.2)


def heat(ax, g: dict, vmin: float, vmax: float):
    from matplotlib.colors import LinearSegmentedColormap

    z = np.array(g["test"])
    cmap = LinearSegmentedColormap.from_list("b", ["#f4f3ef", "#9ec5e8", "#0072B2", "#07304d"])
    im = ax.imshow(z, aspect="auto", origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            ax.text(j, i, f"{z[i, j]:.0f}", ha="center", va="center", fontsize=6.4,
                    color="white" if z[i, j] > vmin + 0.55 * (vmax - vmin) else INK)
    i, j = np.unravel_index(z.argmax(), z.shape)
    ax.add_patch(__import__("matplotlib.patches", fromlist=["Rectangle"]).Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=WORSE, lw=1.6))
    ax.set_xticks(range(z.shape[1]), [str(v) for v in g["steps"]])
    ax.set_yticks(range(z.shape[0]), [f"{b:g}" for b in g["strengths"]])
    ax.set_xlabel("Propagation steps")
    ax.set_ylabel("Strength of the gate, b")
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    return im


def fig_probe(p: dict, a: dict):
    import matplotlib.pyplot as plt

    from tag_text import _graph_order, graph_text

    fig = plt.figure(figsize=(WIDTH, 6.6), layout="constrained")
    grid = fig.add_gridspec(2, 6, height_ratios=[1, 1.35])
    for i, (d, t) in enumerate((("tag", "Reference graph"), ("tag+noise=0.4", "40% random edges"))):
        ax = fig.add_subplot(grid[0, 3 * i: 3 * i + 3])
        step_curves(ax, a, d, legend=i == 0)
        ax.set_title(f"{t}: published strength")
        letter(ax, "ab"[i])
    grids = {(g["dataset"], g["labels"], g["gate"]): g for g in a["grids"]}
    pair = [grids["tag", 20, "n-HDP"], grids["tag+noise=0.4", 20, "n-HDP"]]
    sub = grid[1, :3].subgridspec(2, 1)
    for i, (g, t) in enumerate(zip(pair, ("Reference graph: accuracy (%)", "40% random edges: accuracy (%)"))):
        ax = fig.add_subplot(sub[i])
        z = np.array(g["test"])
        heat(ax, g, float(np.floor(z.min())), float(np.ceil(z.max())))
        ax.set_title(t)
        letter(ax, "cd"[i])
        if i == 0:
            ax.set_xlabel("")
    ax = fig.add_subplot(grid[1, 3:])
    rows = [r for r in a["gain"] if r["gate"] == "n-HDP"]
    keys = sorted({(r["dataset"], r["labels"]) for r in rows}, key=lambda k: _graph_order(p, *k))
    cell = {(r["dataset"], r["labels"], r["what"]): r for r in rows}
    for i, k in enumerate(reversed(keys)):
        for what, m, dy in (("64 steps", "^", 0.0), ("best", "o", 0.0)):
            r = cell[*k, what]
            ax.errorbar(r["mean"], i + dy, xerr=r["ci95"], fmt=m, ms=4.6 if m == "o" else 4.8, lw=1.3,
                        color=GATE if m == "o" else FULL, mec="white", mew=0.5, zorder=3, alpha=1 if r["verdict"] != "no clear difference" else 0.45)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(range(len(keys)), [graph_text(*k) for k in reversed(keys)], fontsize=6.8)
    ax.set_ylim(-0.7, len(keys) - 0.3)
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_xlabel("Gate − no gate (points)")
    ax.set_title("What the gate adds, every graph", loc="left")
    ax.plot([], [], "o", color=GATE, label="best strength and depth")
    ax.plot([], [], "^", color=FULL, label="published strength, 64 steps")
    ax.legend(loc="upper center", bbox_to_anchor=(0.42, -0.115), ncols=2, fontsize=6.8, handlelength=1, columnspacing=1.2)
    letter(ax, "e")
    return fig


# ----------------------------------------------------------------------------- the search
def fig_tuning(p: dict, a: dict):
    import matplotlib.pyplot as plt

    shade = dict(zip(p["tuning"]["depth"], ("#9ec5e8", "#4f9bd3", "#0072B2", "#07304d")))
    fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 2.5), layout="constrained", sharex=True, sharey=True)
    for i, (n, title) in enumerate(NETWORKS.items()):
        ax = axes[i]
        ax.plot([0, 100], [0, 100], color=MUTED, lw=0.8)
        for d, c in shade.items():
            v = [r for r in a["rows"] if r["network"] == n and r["depth"] == d]
            ax.plot([r["without"] for r in v], [r["with"] for r in v], "o", color=c, ms=4.5, mec="white", mew=0.5, label=f"{d} layers")
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.set_aspect("equal")
        ax.set_title(title)
        ax.set_xlabel("No gate (%)")
        letter(ax, "abcd"[i])
    axes[0].set_ylabel("With the gate (%)")
    axes[0].text(6, 94, "gate higher", fontsize=7, color=MUTED, va="top")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=4, fontsize=7.5, handlelength=1)
    return fig


# ----------------------------------------------------------------------------- the design, the machines, real graphs
def fig_design(p: dict, a: dict):
    import matplotlib.pyplot as plt

    from tag_text import graph_text

    variants = [v for v in p["design"]["variant"] if v["name"] != "full"]
    graphs = p["design"]["graphs"]
    cell = {(r["variant"], r["dataset"]): r for r in a["against"]}
    acc = {(r["variant"], r["dataset"]): r for r in a["accuracy"]}
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 4.7), layout="constrained", sharey=True)
    for i, (ax, d) in enumerate(zip(axes, graphs)):
        for j, v in enumerate(reversed(variants)):
            r = cell.get((v["name"], d))
            if r:
                ax.errorbar(r["mean"], j, xerr=r["ci95"], fmt="o", ms=5, lw=1.6, color=VERDICT[r["verdict"]], mec="white", mew=0.6, zorder=3)
        ax.axvline(0, color=INK, lw=0.8, zorder=1)
        ax.grid(axis="x", color=GRID, lw=0.5)
        full = acc["full", d]
        where = graph_text(d)
        ax.set_title(f"{where[0].upper()}{where[1:]} (published: {full['mean']:.1f}%)")
        ax.set_xlabel("Difference to the published design (points)")
        letter(ax, "ab"[i])
    axes[0].set_yticks(range(len(variants)), [v["label"] for v in reversed(variants)], fontsize=7.6)
    for c, t in (("better", "better"), ("worse", "worse"), ("no clear difference", "no clear difference")):
        axes[1].plot([], [], "o", color=VERDICT[c], label=t)
    fig.legend(*axes[1].get_legend_handles_labels(), loc="outside lower right", ncols=3, fontsize=7.4, handlelength=1)
    return fig


def fig_machines(p: dict, a: dict):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, NullLocator

    rows = defaultdict(list)
    for r in a["rows"]:
        if r["partition"] == "community":
            rows[r["arm"]].append({**r, "level": r["parts"], "mean": r["test"]})
    colour = {"nhdp-published": FULL, "appnp": "#E69F00", "gcnii": "#CC79A7", "gcn": "#0072B2"}
    parts, one = p["machines"]["parts"], p["machines"]["baseline"]
    for arm in [x["name"] for x in p["machines"]["arms"] if x["cut_edges"] == "halo"]:      # one machine has nothing to exchange
        rows[arm] += [r for r in rows[arm.rsplit(" ", 1)[0] + " drop"] if r["parts"] == one]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 3.0), layout="constrained")
    for arm in (x["name"] for x in p["machines"]["arms"]):
        base, cut = arm.rsplit(" ", 1)
        c = colour[base.replace("+gate", "")]
        gated = base.endswith("+gate") or base == "nhdp-published"
        ls, m = ("-", "o") if gated else ((":", "D") if cut == "halo" else ("--", "s"))
        line(axes[0], rows[arm], c, ls, m, None, 4 if gated else 3, 1.6 if gated else 1.2, band=False)
        xs = sorted((r for r in rows[arm] if r["parts"] != one), key=lambda r: r["parts"])
        axes[1].plot([r["parts"] for r in xs], [r["kib_per_step"] for r in xs], ls, marker=m, color=c, ms=3.8, lw=1.4, mec="white", mew=0.5)
        last = xs[-1]
        aside = {"appnp": 0.93, "gcn": 1.07}.get(base.replace("+gate", ""), 1) if cut == "drop" else 1     # both send the same amount
        open_ = not gated and cut == "drop"
        axes[2].errorbar(last["kib_per_step"] * aside, last["test"], yerr=last["ci95"], fmt=m, color=c, ms=5 if open_ else 5.5, lw=1.2,
                         mec=c if open_ else "white", mew=1.2 if open_ else 0.6, mfc="white" if open_ else c)
    axes[0].set_ylabel("Test accuracy (%)")
    axes[0].set_title("Accuracy")
    axes[1].set_title("Sent per machine and step")
    axes[1].set_ylabel("KiB")
    axes[1].set_yscale("log")
    axes[2].set_xscale("log")
    axes[2].set_title(f"Both, {max(parts)} machines")
    axes[2].set_xlabel("KiB per machine and step")
    axes[2].set_ylabel("Test accuracy (%)")
    for ax, k in zip(axes, ([one, *parts], parts)):
        ax.set_xticks(k)
        ax.set_xlabel("Machines")
    for ax in axes:
        ax.grid(axis="y", color=GRID, lw=0.5)
    axes[1].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    axes[2].xaxis.set_minor_locator(NullLocator())
    axes[2].set_xticks([300, 1000, 3000], ["300", "1,000", "3,000"])
    for i, ax in enumerate(axes):
        letter(ax, "abc"[i])
    handles = [plt.Line2D([], [], color=c, lw=3, label=t) for t, c in (("n-HDP-GNN, published", FULL), ("APPNP", "#E69F00"),
                                                                       ("GCNII", "#CC79A7"), ("GCN", "#0072B2"))]
    handles += [plt.Line2D([], [], color=INK, ls="-", marker="o", ms=4, label="gate, cut edges dropped"),
                plt.Line2D([], [], color=INK, ls="--", marker="s", ms=4, label="no gate, dropped"),
                plt.Line2D([], [], color=INK, ls=":", marker="D", ms=4, label="no gate, exchanged")]
    fig.legend(handles=handles, loc="outside lower center", ncols=4, fontsize=7, handlelength=2)
    return fig


def fig_real(p: dict, a: dict):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullLocator

    from tag_text import REAL

    r = p["real"]
    fig, axes = plt.subplots(2, 4, figsize=(WIDTH, 4.2), layout="constrained", sharey="row")
    for j, d in enumerate(r["datasets"]):
        ax = axes[0, j]
        zero(ax)
        for k, n in enumerate(r["models"]):
            for b, ls, face in zip(r["strengths"], ("-", ":"), (NETWORK_COLOUR[n], "white")):
                rows = sorted((x for x in a["gain"] if (x["network"], x["strength"], x["dataset"]) == (n, b, d)), key=lambda x: x["depth"])
                xs = [x["depth"] * 1.05 ** (k - 1.5) for x in rows]
                ax.plot(xs, [x["mean"] for x in rows], ls, marker="o", ms=3.6, color=NETWORK_COLOUR[n], mfc=face, lw=1.2,
                        label=f"{NETWORKS[n]}" if b == r["strengths"][0] else None)
        ax.set_xscale("log")
        ax.set_xticks(r["depths"], [str(v) for v in r["depths"]])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_title(f"{REAL[d]}, clean")
        ax.set_xlabel("Layers", fontsize=8)
        letter(ax, "abcd"[j])
        ax = axes[1, j]
        zero(ax)
        for pair, c, m, text in (("gate - none", GATE, "o", "n-HDP gate"), ("cosine - none", CONTROL, "D", "cosine gate")):
            for s, dx in zip(r["noise"]["shares"], (0, 0, 0)):
                rows = [x for x in a["noise"] if (x["dataset"], x["share"], x["pair"]) == (d, s, pair)]
                off = -0.022 if m == "o" else 0.022
                ax.plot([100 * (s + off)] * len(rows), [x["mean"] for x in rows], m, color=c, ms=3.4, alpha=0.45, mec="none")
                if rows:
                    ax.plot([100 * (s + off) - 1.6, 100 * (s + off) + 1.6], [np.mean([x["mean"] for x in rows])] * 2, color=c, lw=2.4,
                            label=text if s == r["noise"]["shares"][0] else None, solid_capstyle="butt")
        ax.set_xticks([100 * s for s in r["noise"]["shares"]])
        ax.set_title(f"{REAL[d]}, noisy")
        ax.set_xlabel("Random edges (%)", fontsize=8)
        ax.grid(axis="y", color=GRID, lw=0.5)
        letter(ax, "efgh"[j])
    axes[0, 0].set_ylabel("Gate − no gate (points)")
    axes[1, 0].set_ylabel("Gate − no gate (points)")
    h, t = axes[0, 0].get_legend_handles_labels()
    h += [plt.Line2D([], [], color=INK, ls="-", marker="o", ms=3.6), plt.Line2D([], [], color=INK, ls=":", marker="o", mfc="white", ms=3.6)]
    t += [f"strength {r['strengths'][0]:g}", "published strength"]
    h2, t2 = axes[1, 0].get_legend_handles_labels()
    fig.legend(h + h2, t + t2, loc="outside lower center", ncols=8, fontsize=7, handlelength=1.6, columnspacing=1.0)
    return fig


# ----------------------------------------------------------------------------- everything at a glance
def strips(ax, rows_of, title: str, xlabel: str) -> None:
    """One row per scenario, one dot per comparison, coloured by its verdict; None leaves a gap."""
    y = len(rows_of)
    places, names = [], []
    for name, rows in rows_of:
        y -= 1
        if rows is None:
            ax.axhline(y, color=GRID, lw=0.8, zorder=0)
            continue
        places.append(y)
        names.append(name)
        rows = sorted(rows, key=lambda r: r["mean"])
        off = np.linspace(-0.26, 0.26, len(rows)) if len(rows) > 1 else [0.0]
        many = len(rows) > 12                    # white rims would cover the neighbours
        for r, dy in zip(rows, off):
            ax.plot(r["mean"], y + dy, "o", ms=3.4 if many else 4, color=VERDICT[r["verdict"]], mec="white", mew=0.12 if many else 0.45, zorder=3)
    ax.axvline(0, color=INK, lw=0.8, zorder=1)
    ax.set_yticks(places, names, fontsize=7.4)
    ax.set_ylim(-0.6, len(rows_of) - 0.4)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.tick_params(axis="y", length=0)


def overview_rows(p: dict, done: dict) -> list[tuple]:
    """(name, the gate against no gate, against the cosine gate, best model with against best without); None leaves a gap."""
    title = {s["name"]: s["title"] for s in p["scenario"]}
    rows = []
    if "probe" in done:
        a = done["probe"]
        rows.append(("The gate alone, no training", [r for r in a["gain"] if (r["gate"], r["what"]) == ("n-HDP", "best")],
                     [r for r in a["against"] if (r["other"], r["what"]) == ("cosine", "best")], []))
    for n in (s["name"] for s in p["scenario"]):
        if n in done:
            rows.append((title[n], done[n]["gain"], done[n]["control"], [r for r in done[n]["versus"] if r["who"] == "best design"]))
    if "real" in done:                           # the real graphs stand apart, below a line
        a = done["real"]
        rows.append(("", None, None, None))
        rows += [(f"Real graphs, strength {b:g}", [r for r in a["gain"] if r["strength"] == b], [], []) for b in p["real"]["strengths"]]
        if a["noise"]:
            rows.append(("Real graphs, noisy edges", [r for r in a["noise"] if r["pair"] == "gate - none"],
                         [r for r in a["noise"] if r["pair"] == "gate - cosine"], []))
    return rows


def fig_overview(p: dict, done: dict):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(WIDTH, 4.2), layout="constrained")
    axes = fig.subplots(1, 4, gridspec_kw={"width_ratios": [1.2, 0.95, 0.88, 0.82]})
    if "probe" in done:
        step_curves(axes[0], done["probe"], "tag", gates=[g for g in GATES if g[0] in ("n-HDP", "cosine", "Louvain")])
        axes[0].set_title("The gate alone")
    rows = overview_rows(p, done)
    for i, (ax, title) in enumerate(zip(axes[1:], ("n-HDP − no gate", "n-HDP − cosine gate", "Best with − without")), 1):
        strips(ax, [(r[0], r[i]) for r in rows], title, "Points")
        if i > 1:
            ax.set_yticks([])
    for c in ("better", "worse", "no clear difference"):
        axes[3].plot([], [], "o", color=VERDICT[c], ms=4.5, label=c)
    fig.legend(*axes[3].get_legend_handles_labels(), loc="outside lower right", ncols=3, fontsize=7, handlelength=1)
    for i, ax in enumerate(axes):
        letter(ax, "abcd"[i])
    return fig


# ----------------------------------------------------------------------------- what such a graph looks like
def fig_anatomy():
    """The reference graph, seed 0: its communities, their topics, one document, and where random edges go."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    from nhdp_gnn.tag import generate, vocabulary

    g = generate("tag", 0)
    J = g.super_of.size
    size = np.bincount(g.community, minlength=J)
    order = np.argsort(g.super_of, kind="stable")
    rank = np.empty(J, dtype=int)
    rank[order] = np.arange(J)
    a, b = rank[g.community[g.edges[:, 0]]], rank[g.community[g.edges[:, 1]]]
    M = np.zeros((J, J))
    np.add.at(M, (a, b), 1.0)
    M = M + M.T
    density = M / np.outer(size[order], size[order])
    fig = plt.figure(figsize=(WIDTH, 5.0), layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=[1.25, 1])
    ax = fig.add_subplot(grid[0, 0])
    im = ax.imshow(np.where(density > 0, density, np.nan), cmap="Blues", norm=LogNorm(1e-5, density.max()), interpolation="nearest")
    ax.set_title("Edges between communities")
    ax.set_xlabel(f"{J} communities")
    ax.set_xticks([])
    ax.set_yticks([])
    fig.colorbar(im, ax=ax, shrink=0.75, label="Edge density")
    letter(ax, "a")
    ax = fig.add_subplot(grid[0, 1])
    T = np.zeros((J, g.spec.topics))
    np.add.at(T, (rank[g.community], g.topic), 1.0)
    T /= T.sum(1, keepdims=True)
    im = ax.imshow(T, aspect="auto", cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
    ax.set_title("Topics of the communities")
    ax.set_xlabel(f"{g.spec.topics} topics, 4 per class")
    ax.set_ylabel("Community")
    ax.set_xticks([])
    ax.set_yticks([])
    fig.colorbar(im, ax=ax, shrink=0.75, label="Share of the nodes")
    letter(ax, "b")
    ax = fig.add_subplot(grid[0, 2])
    same = g.y[g.edges[:, 0]] == g.y[g.edges[:, 1]]
    names = ["inside a\ncommunity", "same super-\ncommunity", "random"]
    share = [100 * (g.kind == k).mean() for k in range(3)]
    inside = [100 * same[g.kind == k].mean() for k in range(3)]
    x = np.arange(3)
    ax.bar(x, share, color="#d9d9d6", width=0.62)
    ax.bar(x, np.array(share) * np.array(inside) / 100, color=GATE, width=0.62)
    for i in range(3):
        ax.text(i, share[i] + 1.5, f"{share[i]:.0f}%", ha="center", fontsize=8)
    ax.set_xticks(x, names, fontsize=7)
    ax.set_ylabel("Share of the edges (%)")
    ax.set_title("Edges inside a class (blue)")
    ax.set_ylim(0, 92)
    letter(ax, "c")

    # two documents: the words that are at least twice as common in the node's topic as elsewhere
    ax = fig.add_subplot(grid[1, :])
    ax.axis("off")
    counts = g.counts().toarray()
    words = vocabulary(g.spec.vocab)
    pick = document_example(g)
    y = 0.97
    for node in pick:
        t = g.topic == g.topic[node]
        lift = ((counts[t].sum(0) + 0.5) / counts[t].sum()) / ((counts[~t].sum(0) + 0.5) / counts[~t].sum())
        doc = g.doc_word[g.doc_ptr[node]:g.doc_ptr[node + 1]]
        ax.text(0, y, f"Node {node}: class {g.y[node]}, topic {g.topic[node]}, community {g.community[node]}, "
                      f"{len(doc)} words, {int((g.edges == node).sum())} edges", fontsize=8, fontweight="bold", va="top", transform=ax.transAxes)
        y -= 0.105
        write_words(fig, ax, [(words[w], lift[w] >= 2) for w in doc], y)
        y -= 0.40
    ax.set_title("Two documents (blue: words at least twice as common in the node's topic as elsewhere)")
    letter(ax, "d")
    return fig


def document_example(g) -> list[int]:
    """The two lowest node numbers with 38 to 46 words, of different classes: no choice by content."""
    n = np.diff(g.doc_ptr)
    ok = np.flatnonzero((n >= 38) & (n <= 46))
    first = int(ok[0])
    return [first, int(next(i for i in ok if g.y[i] != g.y[first]))]


def write_words(fig, ax, words, y, size=7.6, line_height=0.095) -> None:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    x = 0.0
    for text, marked in words:
        t = ax.text(x, y, text, fontsize=size, color=GATE if marked else MUTED, fontweight="bold" if marked else "normal", va="top",
                    transform=ax.transAxes)
        w = t.get_window_extent(renderer).width / ax.get_window_extent(renderer).width
        if x + w > 0.995:
            y -= line_height
            t.set_position((0.0, y))
            x = 0.0
        x += w + 0.008


def fig_auxiliary(p: dict, a: dict):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, NullLocator

    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.7), layout="constrained")
    ax = axes[0]
    for task, c, ls, m in (("with", FULL, ":", "v"), ("without", GATE, "-", "o")):
        rows = sorted(((int(r["dataset"].split("=")[1]), r["epoch_s"]) for r in a["cost"] if r["task"] == task and "nodes=" in r["dataset"]))
        ax.plot(*zip(*rows), ls, marker=m, color=c, ms=4.6, lw=1.7, mec="white", mew=0.5, label=f"{task} the auxiliary task")
        first = rows[0]
    x = np.array([min(p["auxiliary"]["sizes"]), max(p["auxiliary"]["sizes"])], dtype=float)
    ax.plot(x, 0.6 * first[1] * x / x[0], ":", color=MUTED, lw=1)
    ax.annotate("linear", (x[1], 0.6 * first[1] * x[1] / x[0]), xytext=(0, -11), textcoords="offset points", ha="right", fontsize=6.8, color=MUTED)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(p["auxiliary"]["sizes"], [f"{v // 1000}k" for v in p["auxiliary"]["sizes"]])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticks([1, 3, 10, 30], ["1", "3", "10", "30"])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("Nodes")
    ax.set_ylabel("Seconds per epoch")
    ax.set_title("n-HDP-GNN in 8 parts")
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.legend(loc="upper left", fontsize=7.4, handlelength=2)
    ax = axes[1]
    zero(ax)
    for i, r in enumerate(a["against"]):
        ax.errorbar(i, r["mean"], yerr=r["ci95"], fmt="o", color=VERDICT[r["verdict"]], ms=5, lw=1.6, mec="white", mew=0.6, zorder=3)
    names = {"tag": "20k", "tag+noise=0.4": "20k\nnoisy"}
    ax.set_xticks(range(len(a["against"])), [names.get(r["dataset"]) or f"{int(r['dataset'].split('=')[1]) // 1000}k" for r in a["against"]], fontsize=7.4)
    ax.set_xlim(-0.6, len(a["against"]) - 0.4)
    ax.set_xlabel("Nodes (noisy: 40% random edges)")
    ax.set_ylabel("Points")
    ax.set_title("Accuracy without the task minus with it")
    for ax, k in zip(axes, "ab"):
        letter(ax, k)
    return fig


# ----------------------------------------------------------------------------- all of them
def build(p: dict, chosen: dict, only=()) -> dict:
    """{path below the repository: figure}."""
    done = tag_artifacts.everything(p, chosen)
    out = {}

    def want(name):
        return not only or name in only

    for s in p["scenario"]:
        n = s["name"]
        if n in done and want(n):
            f = {"reference": lambda: fig_reference(p, done[n]), "scale": lambda: fig_scale(p, done[n], s)}.get(n, lambda: fig_scenario(p, done[n], s))
            out[f"artifacts/tag/{n}/figure.png"] = f()
    for n, f in (("probe", fig_probe), ("tuning", fig_tuning), ("design", fig_design), ("auxiliary", fig_auxiliary), ("machines", fig_machines),
                 ("real", fig_real)):
        if n in done and want(n):
            out[f"artifacts/tag/{n}/figure.png"] = f(p, done[n])
    if want("overview") and "probe" in done and "reference" in done:
        out["artifacts/tag/overview.png"] = fig_overview(p, done)
    if want("anatomy"):
        out["docs/images/tag_anatomy.png"] = fig_anatomy()
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("only", nargs="*", help="figures to draw (default: all)")
    ap.add_argument("--out", type=Path, default=ROOT, help="folder under which the paths are written")
    args = ap.parse_args(argv)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style()
    chosen = json.loads(tag_study.CHOSEN.read_text())["arms"] if tag_study.CHOSEN.exists() else {}
    for name, fig in build(tag_study.protocol(), chosen, args.only).items():
        path = args.out / name
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
        plt.close(fig)
        print(f"wrote {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
