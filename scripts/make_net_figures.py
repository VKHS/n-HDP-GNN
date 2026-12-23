#!/usr/bin/env python
"""Figures of the network study (docs/NETWORK.md).

    python scripts/make_net_figures.py --out docs/images

Inputs: results/net_traffic/traffic.json (scripts/net_traffic.py), results/net_emulated/ (scripts/emulated_campaign.sh),
results/net_smoke/ (scripts/net_smoke.sh) and results/comm_reference/runs.jsonl.gz (one-process step times). Every figure says in its caption, in
docs/NETWORK.md, which of its values are exact counts, which were measured on the emulated star and which are
projections of the latency-bandwidth model.

net_wire.png        the bytes of a frame; the data share of the wire against message size (model); the wire bytes per
                    payload byte that every kind of message of a run cost on the emulated star (measured)
net_traffic.png     who sends whom how much in one training step at 14 ranks (exact, from the partitions), the busiest
                    rank's bytes per step for every graph, and how many ranks each rank exchanges halo rows with
net_collectives.png the collectives between two emulated nodes: time and rate against message size, with Hockney fits
net_bytes.png       bytes on the wire per rank and call against the number of ranks (measured, emulated star), next
                    to the bytes the algorithms send
net_ceiling.png     the speed-up that the network alone allows: one-process step time over the network time of a
                    step (projection)
net_stageb.png      stage B's five all-reduces per iteration against one packed all-reduce: model, emulated pair, bytes
net_emulator.png    what the emulated star can and cannot stand for: link calibration, all links at once, incast
net_smoke.png       repeated runs of the network smoke test: the rates it found against the range it allows, and how
                    long every rank took to stop after a rank was killed or a cable pulled
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nhdp_gnn import netmodel as nm  # noqa: E402

NAMES = {"cora": "Cora", "citeseer": "CiteSeer", "pubmed": "PubMed", "photo": "Photo", "computers": "Computers"}
SPLITS = {"random": "random split", "metis": "METIS", "community": "community-aware"}
# Okabe-Ito, colour-blind safe; one hue per graph, one per way of splitting
GRAPH_COLOUR = {"cora": "#0072B2", "citeseer": "#E69F00", "pubmed": "#009E73", "photo": "#CC79A7",
                "computers": "#D55E00"}
SPLIT_COLOUR = {"random": "#D55E00", "metis": "#0072B2", "community": "#009E73", "drop": "#1f1f1f"}
OP_COLOUR = {"pingpong": "#1f1f1f", "all_reduce": "#0072B2", "broadcast": "#E69F00", "all_to_all": "#009E73"}
OP_LABEL = {"pingpong": "ping-pong (one way)", "all_reduce": "all-reduce", "broadcast": "broadcast",
            "all_to_all": "all-to-all"}
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#d9d9d6"
LINE_MBPS = nm.goodput_bps() / 1e6          # 941.5


# --- inputs --------------------------------------------------------------------------------------------------------
def jload(path: Path):
    return json.loads(Path(path).read_text()) if Path(path).exists() else None


def one_process_times(path: Path) -> dict:
    """{(dataset, tag): mean time per step (s)} of the one-process reference runs."""
    out = defaultdict(list)
    if path.exists():
        with gzip.open(path, "rt") as fh:
            for line in fh:
                r = json.loads(line)
                out[(r["config"]["dataset"], r["config"]["tag"])].append(r["systems"]["time_per_epoch_s"])
    return {k: float(np.mean(v)) for k, v in out.items()}


def alpha_pair(nb2: dict | None) -> float | None:
    """One-way start-up of the emulated pair: the median one-way ping-pong time of messages up to 1 KiB."""
    if not nb2:
        return None
    return ((nb2.get("fit", {}).get("pingpong") or {}).get("asymptotic") or {}).get("a_s")


def style() -> None:
    import matplotlib as mpl

    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "axes.titlelocation": "left",
        "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.linewidth": 0.8,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK, "text.color": INK,
        "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.04, "figure.facecolor": "white",
        "savefig.dpi": 200, "mathtext.default": "regular"})


def letter(ax, s: str) -> None:
    ax.text(-0.02, 1.02, s, transform=ax.transAxes, ha="right", va="bottom", fontweight="bold", fontsize=10)


def bytes_label(v: float, _=None) -> str:
    for unit, f in (("GiB", 2 ** 30), ("MiB", 2 ** 20), ("KiB", 2 ** 10)):
        if v >= f:
            x = v / f
            return f"{x:.0f} {unit}" if x >= 10 or x == int(x) else f"{x:.1f} {unit}"
    return f"{v:.0f} B"


def log_bytes_axis(axis, lo: float, hi: float) -> None:
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    ticks = [4.0 ** k for k in range(0, 20) if lo <= 4.0 ** k <= hi]
    if len(ticks) > 6:
        ticks = ticks[::2]
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(FuncFormatter(bytes_label))
    axis.set_minor_locator(NullLocator())


# --- 1. the wire ---------------------------------------------------------------------------------------------------
def wire_ratio(phase: dict) -> float:
    """Wire byte times per payload byte of one phase of a replay, over all ranks: the interface's bytes (headers
    included) plus 24 byte times of preamble, check sequence and gap per packet."""
    tx = sum(phase["tx_bytes_per_rank"]) + nm.LINE_OVERHEAD * sum(phase["tx_packets_per_rank"])
    pay = sum(phase["payload_per_rank"])
    return tx / pay if pay else float("nan")


def fig_wire(replay14: dict | None, traffic: dict | None):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(7.2, 2.85), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[0.95, 1.4, 1.0])
    # (a) a full frame
    ax = fig.add_subplot(gs[0])
    parts = [("preamble, start delimiter", 8), ("Ethernet header", 14), ("IPv4 header", nm.IPV4_HEADER),
             ("TCP header", nm.TCP_HEADER), ("TCP timestamps", nm.TCP_TIMESTAMPS), ("data", nm.mss()),
             ("frame check sequence", nm.ETH_FCS), ("inter-frame gap", nm.ETH_IFG)]
    y = np.arange(len(parts))[::-1]
    for yi, (name, b) in zip(y, parts):
        ax.barh(yi, b, color="#0072B2" if name == "data" else "#b8b7b2", height=0.62)
        ax.text(b * 1.15, yi, f"{b}", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(y, [p[0] for p in parts], fontsize=7.5)
    ax.set_xscale("log")
    ax.set_xlim(3, 9000)
    ax.set_xlabel("bytes in one full frame")
    ax.tick_params(axis="y", length=0)
    ax.set_title("a full frame: 94% data", fontsize=8.5)
    letter(ax, "a")
    # (b) data share against message size (model)
    ax = fig.add_subplot(gs[1])
    n = np.logspace(0, 24 * math.log10(2), 400)
    for mtu, ls, lab in ((1500, "-", "MTU 1500"), (9000, ":", "MTU 9000")):
        seg = np.ceil(n / nm.mss(mtu))
        ax.plot(n, n / (n + seg * nm.frame_overhead(mtu)), ls, color=INK, lw=1.2, label=lab)
    seg = np.ceil(n / nm.mss())
    ax.plot(n, n / (n + seg * nm.FRAME_OVERHEAD + np.ceil(seg / 2) * nm.ACK_FRAME), "--", color="#0072B2", lw=1.2,
            label="1500, acks back")
    if traffic:
        g = traffic["graphs"]
        halo = [r * 64 * 4 for d in g for k, s in g[d]["splits"].items() if k.endswith("/14/0")
                for row in s["rows"] for r in row if r > 0]
        grad = min(b for d in g for m in g[d]["models"].values() for b in m["bucket_bytes"])
        ax.axvspan(8, 16384, ymin=0, ymax=0.05, color="#E69F00", alpha=0.45, lw=0)
        ax.text(300, 0.07, "stage B arrays", fontsize=7, color="#9a6a00", transform=ax.get_xaxis_transform())
        for x, y, lab in ((float(np.median(halo)), 0.30, "halo message,\nmedian at 14 ranks"),
                          (float(grad), 0.15, "smallest gradient\nbuffer")):
            ax.plot([x, x], [0, y - 0.01], color=MUTED, lw=0.7, transform=ax.get_xaxis_transform())
            ax.text(x, y, lab, fontsize=6.8, color=MUTED, ha="center", va="bottom",
                    transform=ax.get_xaxis_transform())
    ax.set_xscale("log")
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    ax.xaxis.set_major_locator(FixedLocator([1, 1024, 2 ** 20]))
    ax.xaxis.set_major_formatter(FuncFormatter(bytes_label))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(1, 2 ** 24)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("data in one message")
    ax.set_ylabel("data share of the wire")
    ax.legend(loc="center right", fontsize=6.8, handlelength=1.4, bbox_to_anchor=(1.0, 0.6))
    ax.set_title("small messages pay for headers", fontsize=8.5)
    letter(ax, "b")
    # (c) measured on the emulated star, 14 ranks
    ax = fig.add_subplot(gs[2])
    if replay14:
        rows = []
        arms = replay14["arms"]
        grad = [wire_ratio(a["wire"]["gradient"]) for a in arms if a.get("cut_edges") == "drop"]
        rows.append(("gradient all-reduce", grad, "#1f1f1f"))
        for part in ("random", "metis", "community"):
            vals = [wire_ratio(a["wire"]["halo"]) for a in arms if a.get("partition") == part and "halo" in a["wire"]]
            rows.append((f"halo, {SPLITS[part]}", vals, SPLIT_COLOUR[part]))
        for name, lab in (("stage-b/separate", "stage B, 5 all-reduces"), ("stage-b/packed", "stage B, 1 packed")):
            a = next((x for x in arms if x["name"] == name), None)
            if a:
                rows.append((lab, [wire_ratio(a["wire"]["stage_b"])], "#E69F00"))
        yy = np.arange(len(rows))[::-1]
        rng = np.random.default_rng(0)
        for yi, (lab, vals, col) in zip(yy, rows):
            vals = np.asarray(vals, dtype=float)
            jitter = (rng.random(vals.size) - 0.5) * 0.35 if vals.size > 1 else np.zeros(1)
            ax.scatter(vals, yi + jitter, s=12, color=col, alpha=0.75, lw=0)
            ax.plot([np.median(vals)] * 2, [yi - 0.3, yi + 0.3], color=col, lw=2)
        ax.axvline(nm.wire_bytes(nm.mss()) / nm.mss(), color=MUTED, lw=0.8, ls="-", label="full frames")
        ax.axvline((nm.mss() + nm.FRAME_OVERHEAD + nm.ACK_FRAME / 2) / nm.mss(), color="#0072B2", lw=0.8, ls="--",
                   label="with acks back")
        ax.legend(loc="lower right", fontsize=6.8, handlelength=1.2, borderaxespad=0.1, labelspacing=0.25)
        ax.set_yticks(yy, [r[0] for r in rows], fontsize=7.5)
        ax.tick_params(axis="y", length=0)
        ax.set_xscale("log")
        from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

        ax.xaxis.set_major_locator(FixedLocator([1, 1.5, 2, 3]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlim(1.0, 4.6)
        ax.set_xlabel("wire byte times per data byte")
        ax.set_title("measured: 14 emulated ranks", fontsize=8.5)
    letter(ax, "c")
    return fig


# --- 2. traffic of a step ------------------------------------------------------------------------------------------
def fig_traffic(traffic: dict, dataset: str = "computers", p: int = 14, model: str = "gcn"):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    g = traffic["graphs"]
    fig = plt.figure(figsize=(7.2, 5.3), constrained_layout=True)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 0.95], width_ratios=[1, 1, 1, 0.06])
    buckets = g[dataset]["models"][model]["bucket_bytes"]
    width = int(g[dataset]["models"][model]["hidden"])
    ex = int(g[dataset]["models"][model]["depth"]) - 1
    mats = {}
    for part in ("random", "metis", "community"):
        rows = np.asarray(g[dataset]["splits"][f"{part}/{p}/0"]["rows"])
        mats[part] = nm.step_matrix(p, buckets, rows, width, ex) / 1024.0
    vmax = max(m.max() for m in mats.values())
    vmin = max(0.5, min(m[m > 0].min() for m in mats.values()))
    norm = LogNorm(vmin=vmin, vmax=vmax)
    for j, part in enumerate(("random", "metis", "community")):
        ax = fig.add_subplot(gs[0, j])
        m = np.ma.masked_where(mats[part] <= 0, mats[part])
        im = ax.imshow(m, cmap="viridis", norm=norm, interpolation="nearest")
        ax.set_facecolor("#f1f0ec")
        ax.set_xticks([0, 4, 8, 13])
        ax.set_yticks([0, 4, 8, 13])
        ax.set_xlabel("receiving rank")
        if j == 0:
            ax.set_ylabel("sending rank")
        tot = mats[part].sum() / 1024.0
        ax.set_title(f"{SPLITS[part]}: {tot:.1f} MiB in all", fontsize=8.5)
        for s in ax.spines.values():
            s.set_visible(False)
        letter(ax, "abc"[j])
    cax = fig.add_subplot(gs[0, 3])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("KiB per training step")
    cb.outline.set_visible(False)
    # (d) busiest rank's bytes per step at p ranks, every graph
    ax = fig.add_subplot(gs[1, 0:2])
    ds = [d for d in NAMES if d in g]
    yy = np.arange(len(ds))[::-1]
    most = 0.0
    for yi, d in zip(yy, ds):
        info = g[d]["models"][model]
        ring = nm.ring_matrix(p, info["bucket_bytes"])
        ax.scatter([ring.sum(1).max() / 2 ** 20], [yi], marker="o", s=34, facecolor="white", edgecolor=INK, lw=1.2,
                   zorder=3, label="dropped: gradients" if yi == yy[0] else None)
        for k, part in enumerate(("random", "metis", "community")):
            rows = np.asarray(g[d]["splits"][f"{part}/{p}/0"]["rows"])
            m = nm.step_matrix(p, info["bucket_bytes"], rows, int(info["hidden"]), int(info["depth"]) - 1)
            busiest = max(m.sum(1).max(), m.sum(0).max()) / 2 ** 20
            most = max(most, busiest / (ring.sum(1).max() / 2 ** 20))
            ax.scatter([busiest], [yi + (k - 1) * 0.18], marker="o", s=26, color=SPLIT_COLOUR[part], zorder=3,
                       label=f"halo, {SPLITS[part].replace(' split', '').replace('-aware', '')}"
                       if yi == yy[0] else None)
    ax.set_yticks(yy, [NAMES[d] for d in ds])
    ax.tick_params(axis="y", length=0)
    ax.set_xscale("log")
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    ax.set_xlim(0.17, 32)
    ax.xaxis.set_major_locator(FixedLocator([0.2, 0.5, 1, 2, 5, 10, 20]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel(f"MiB through the busiest port per step, {p} ranks (sent or received)")
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.legend(loc="center right", fontsize=6.8, handletextpad=0.3, borderaxespad=0.2)
    ax.set_title(f"halo: up to {most:.1f}× the gradients' bytes ({model.upper()})", fontsize=8.5)
    letter(ax, "d")
    # (e) halo partners per rank against the number of ranks
    ax = fig.add_subplot(gs[1, 2:4])
    for part in ("random", "metis", "community"):
        ps, lo, mid, hi = [], [], [], []
        for q in (2, 4, 8, 14):
            vals = []
            for d in ds:
                key = f"{part}/{q}/0"
                if key in g[d]["splits"]:
                    rows = np.asarray(g[d]["splits"][key]["rows"])
                    partners = ((rows > 0) | (rows.T > 0)).sum(1)
                    vals.append(partners.mean() / (q - 1))
            if vals:
                ps.append(q)
                lo.append(min(vals))
                mid.append(float(np.mean(vals)))
                hi.append(max(vals))
        ax.fill_between(ps, lo, hi, color=SPLIT_COLOUR[part], alpha=0.15, lw=0)
        ax.plot(ps, mid, "-o", color=SPLIT_COLOUR[part], ms=3.5, lw=1.3, label=SPLITS[part])
    ax.set_xticks([2, 4, 8, 14])
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("ranks")
    ax.set_ylabel("share of the other ranks")
    ax.set_title("a rank exchanges rows with most others", fontsize=8.5)
    ax.legend(loc="lower left", fontsize=7)
    letter(ax, "e")
    return fig


# --- 3. collectives between two emulated nodes --------------------------------------------------------------------
def fig_collectives(nb2: dict):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), constrained_layout=True)
    ax = axes[0]
    for op in ("pingpong", "all_reduce", "broadcast", "all_to_all"):
        rows = nb2["results"].get(op)
        if not rows:
            continue
        n = np.array([r["bytes"] for r in rows], float)
        t = np.array([r["median_s"] for r in rows]) * 1e3
        lo = np.array([r["ci95_s"][0] for r in rows]) * 1e3
        hi = np.array([r["ci95_s"][1] for r in rows]) * 1e3
        ax.fill_between(n, lo, hi, color=OP_COLOUR[op], alpha=0.18, lw=0)
        ax.plot(n, t, "o", ms=2.6, color=OP_COLOUR[op], label=OP_LABEL[op])
        f = (nb2["fit"].get(op) or {}).get("asymptotic") or {}
        if f:
            ax.plot(n, (f["a_s"] + f["b_s_per_byte"] * n) * 1e3, "-", lw=0.9, color=OP_COLOUR[op], alpha=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    log_bytes_axis(ax.xaxis, 8, 2 ** 24)
    ax.set_xlabel("message size per rank")
    ax.set_ylabel("time (ms)")
    ax.axvspan(8, 32 * 1538, color=GRID, alpha=0.35, lw=0, zorder=0)
    ax.text(11, 0.95, "the shaper's bucket\npasses this at once", transform=ax.get_xaxis_transform(), fontsize=6.8,
            color=MUTED, va="top")
    ax.set_title("start-up first, the wire from 1 MiB on", fontsize=8.5)
    letter(ax, "a")
    ax = axes[1]
    for op in ("pingpong", "all_reduce", "broadcast", "all_to_all"):
        rows = nb2["results"].get(op)
        if not rows:
            continue
        n = np.array([r["bytes"] for r in rows], float)
        t = np.array([r["median_s"] for r in rows])
        p = nb2["world_size"]
        moved = {"pingpong": n, "all_reduce": 2 * (p - 1) / p * n, "broadcast": n, "all_to_all": (p - 1) / p * n}[op]
        ax.plot(n, moved * 8 / t / 1e6, "-o", ms=2.6, lw=1.0, color=OP_COLOUR[op], label=OP_LABEL[op])
    ax.axhline(LINE_MBPS, color=MUTED, lw=0.8, ls="--")
    ax.axvspan(8, 32 * 1538, color=GRID, alpha=0.35, lw=0, zorder=0)
    ax.text(9, LINE_MBPS * 1.15, f"{LINE_MBPS:.1f} Mbit/s:\nthe wire's limit", fontsize=6.8, color=MUTED, va="bottom")
    ax.set_xscale("log")
    ax.set_yscale("log")
    log_bytes_axis(ax.xaxis, 8, 2 ** 24)
    ax.set_ylim(0.05, 2500)
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    ax.yaxis.set_major_locator(FixedLocator([0.1, 1, 10, 100, 1000]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("message size per rank")
    ax.set_ylabel("data per link per second (Mbit/s)")
    ax.set_title("the all-reduce stays below the wire here", fontsize=8.5)
    letter(ax, "b")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, fontsize=7, markerscale=1.4)
    return fig


# --- 4. bytes per rank and call against the number of ranks ------------------------------------------------------------
def fig_bytes(nbs: dict, size: int = 4 << 20):
    import matplotlib.pyplot as plt

    ps = sorted(nbs)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), constrained_layout=True, sharey=False)
    data_hdr = (nm.mss() + nm.frame_overhead() - nm.LINE_OVERHEAD) / nm.mss()        # what tx_bytes counts per data byte
    pp = np.arange(2, 15)

    def row(nb, op):
        for r in nb["results"].get(op, []):
            if r["bytes"] >= size:
                return r
        return None

    # (a) all-reduce
    ax = axes[0]
    for p in ps:
        r = row(nbs[p], "all_reduce")
        if r and r.get("wire"):
            v = np.array(r["wire"]["tx_bytes_per_call"], float) / r["bytes"]
            ax.scatter([p] * len(v), v, s=10, color="#0072B2", alpha=0.6, lw=0, zorder=3)
    f = 2 * (pp - 1) / pp
    ax.plot(pp, f * data_hdr, color=INK, lw=1.0, label="ring: 2(p−1)/p, data and headers")
    ax.plot(pp, f, ":", color=MUTED, lw=1.0, label="ring: data alone")
    ax.set_title("all-reduce: a ring, 2(p−1)/p", fontsize=8.5)
    ax.legend(loc="lower right", fontsize=6.8)
    # (b) broadcast
    ax = axes[1]
    for p in ps:
        r = row(nbs[p], "broadcast")
        if r and r.get("wire"):
            v = np.array(r["wire"]["tx_bytes_per_call"], float) / r["bytes"]
            ax.scatter([p], [v[0]], s=18, color="#E69F00", zorder=3, label="rank 0, the root" if p == ps[0] else None)
            ax.scatter([p] * (len(v) - 1), v[1:], s=10, color=MUTED, alpha=0.6, lw=0, zorder=3,
                       label="other ranks" if p == ps[0] else None)
    ax.plot(pp, (pp - 1) * data_hdr, color=INK, lw=1.0, label="flat: p − 1 copies")
    ax.plot(pp, np.ceil(np.log2(pp)) * data_hdr, "--", color=INK, lw=1.0,
            label=r"binomial: $\lceil \log_2 p \rceil$ copies")
    ax.set_title("broadcast: a binomial tree", fontsize=8.5)
    ax.legend(loc="upper left", fontsize=6.5, handlelength=1.5, borderaxespad=0.1)
    # (c) all-to-all
    ax = axes[2]
    for p in ps:
        r = row(nbs[p], "all_to_all")
        if r and r.get("wire"):
            v = np.array(r["wire"]["tx_bytes_per_call"], float) / r["bytes"]
            ax.scatter([p] * len(v), v, s=10, color="#009E73", alpha=0.6, lw=0, zorder=3)
    ax.plot(pp, (pp - 1) / pp * data_hdr, color=INK, lw=1.0, label="(p−1)/p, data and headers")
    ax.set_title("all-to-all: (p−1)/p", fontsize=8.5)
    ax.legend(loc="lower right", fontsize=6.8)
    for k, ax in enumerate(axes):
        ax.set_xticks([2, 4, 8, 14])
        ax.set_xlabel("ranks")
        if k == 0:
            ax.set_ylabel(f"bytes a rank sends per call,\nin message sizes ({bytes_label(size)})")
        letter(ax, "abc"[k])
    axes[1].set_ylim(0, None)
    return fig


# --- 5. the speed-up the network allows ----------------------------------------------------------------------------
def fig_ceiling(traffic: dict, t1: dict, alpha: float | None):
    import matplotlib.pyplot as plt

    g = traffic["graphs"]
    beta = nm.beta_wire()
    panels = [("nhdp", None, "n-HDP-GNN, cut edges dropped"), ("gcn", "metis", "GCN with halo, METIS"),
              ("gcn", "random", "GCN with halo, random split")]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), constrained_layout=True, sharey=True)
    for k, (model, part, title) in enumerate(panels):
        ax = axes[k]
        for d in NAMES:
            if d not in g or (d, model) not in t1:
                continue
            info = g[d]["models"][model]
            ps = [2, 4, 8, 14]
            for a_val, ls in ((0.0, "-"), (alpha, "--")):
                if a_val is None:
                    continue
                s = []
                for p in ps:
                    rows = None if part is None else np.asarray(g[d]["splits"][f"{part}/{p}/0"]["rows"])
                    t = nm.step_time(p, info["bucket_bytes"], a_val, beta, rows, int(info["hidden"]),
                                     0 if part is None else int(info["depth"]) - 1)["total_s"]
                    s.append(t1[(d, model)] / t)
                ax.plot(ps, s, ls, color=GRAPH_COLOUR[d], lw=1.3 if ls == "-" else 1.0, marker="o" if ls == "-" else None,
                        ms=3, label=NAMES[d] if (ls == "-" and k == 0) else None)
        ax.plot([2, 14], [2, 14], color=MUTED, lw=0.8, ls=":")
        ax.set_xscale("log")
        ax.set_yscale("log")
        from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

        ax.xaxis.set_major_locator(FixedLocator([2, 4, 8, 14]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_locator(FixedLocator([0.1, 1, 10, 100, 1000]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.axhline(1, color=GRID, lw=0.8)
        ax.set_xlabel("ranks p")
        ax.set_title(title, fontsize=8.5)
        letter(ax, "abc"[k])
    axes[0].set_ylabel("most speed-up the network allows")
    from matplotlib.lines import Line2D

    handles, labels = axes[0].get_legend_handles_labels()
    handles += [Line2D([], [], color=INK, lw=1.3), Line2D([], [], color=INK, lw=1.0, ls="--"),
                Line2D([], [], color=MUTED, lw=0.8, ls=":")]
    labels += ["bytes alone (α = 0)", f"and α = {alpha * 1e6:.0f} µs per message" if alpha else "with α",
               "speed-up p (linear)"]
    fig.legend(handles, labels, loc="outside lower center", ncol=8, fontsize=6.8, handlelength=1.5, columnspacing=0.9)
    return fig


# --- 6. stage B -----------------------------------------------------------------------------------------------------
def fig_stageb(replays: dict, alpha: float | None, K: int = 64, d: int = 32):
    import matplotlib.pyplot as plt

    msgs = nm.stage_b_messages(K, d)
    beta = nm.beta_wire()
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), constrained_layout=True)
    ax = axes[0]
    a = np.logspace(-6, -3, 200)
    p = 14
    sep = np.array([sum(nm.ring_allreduce(n, p, x, beta) for n in msgs) for x in a]) * 1e3
    pk = np.array([nm.ring_allreduce(sum(msgs), p, x, beta) for x in a]) * 1e3
    rd = np.array([nm.recursive_doubling_allreduce(sum(msgs), p, x, beta) for x in a]) * 1e3
    ax.plot(a * 1e6, sep, color="#D55E00", lw=1.3, label="five ring all-reduces (now)")
    ax.plot(a * 1e6, pk, color="#0072B2", lw=1.3, label="one packed ring all-reduce")
    ax.plot(a * 1e6, rd, "--", color="#009E73", lw=1.2, label="one packed, recursive doubling")
    if alpha:
        ax.axvline(alpha * 1e6, color=MUTED, lw=0.7, ls=":")
        ax.text(alpha * 1e6 / 1.1, 0.03, "emulated\npair", fontsize=6.8, color=MUTED, ha="right",
                transform=ax.get_xaxis_transform())
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("start-up per message α (µs)")
    ax.set_ylabel("network time per iteration (ms)")
    ax.set_title("model, 14 ranks, 1 GbE", fontsize=8.5)
    ax.legend(loc="upper left", fontsize=6.5, handlelength=1.5, borderaxespad=0.1)
    letter(ax, "a")
    # (b) measured, emulated pair
    ax = axes[1]
    r2 = replays.get(2)
    if r2:
        vals = []
        for name, lab, col in (("stage-b/separate", "five\nall-reduces", "#D55E00"),
                               ("stage-b/packed", "one packed", "#0072B2")):
            arm = next((x for x in r2["arms"] if x["name"] == name), None)
            if arm:
                s = arm["step_s"]
                vals.append((lab, s["median"] * 1e3, s["q1"] * 1e3, s["q3"] * 1e3, col))
        for i, (lab, m, q1, q3, col) in enumerate(vals):
            ax.bar(i, m, color=col, width=0.6)
            ax.plot([i, i], [q1, q3], color=INK, lw=1.0)
            ax.text(i, q3 * 1.04, f"{m:.2f} ms", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(range(len(vals)), [v[0] for v in vals])
        ax.set_ylim(0, max(v[3] for v in vals) * 1.3 if vals else 1)
        if len(vals) == 2:
            ax.set_title(f"emulated pair: one packed is {vals[0][1] / vals[1][1]:.0f}× faster", fontsize=8.5)
    ax.set_ylabel("time per iteration (ms)")
    if not r2:
        ax.set_title("emulated pair", fontsize=8.5)
    letter(ax, "b")
    # (c) bytes on the wire per rank and iteration against p
    ax = axes[2]
    for name, lab, col in (("stage-b/separate", "five all-reduces", "#D55E00"), ("stage-b/packed", "one packed", "#0072B2")):
        ps, v = [], []
        for p_, rec in sorted(replays.items()):
            arm = next((x for x in rec["arms"] if x["name"] == name), None)
            if arm:
                w = arm["wire"]["stage_b"]
                tx = (np.array(w["tx_bytes_per_rank"]) + nm.LINE_OVERHEAD * np.array(w["tx_packets_per_rank"]))
                ps.append(p_)
                v.append(tx.mean() / 1024)
        ax.plot(ps, v, "-o", color=col, ms=3.5, lw=1.3, label=lab)
    pp = np.array([2, 4, 8, 14])
    ax.plot(pp, 2 * (pp - 1) / pp * sum(msgs) / 1024, ":", color=MUTED, lw=1.0, label="the data: 2(p−1)/p × 33 KiB")
    ax.set_xticks([2, 4, 8, 14])
    ax.set_xlabel("ranks")
    ax.set_ylabel("KiB on the wire per rank")
    ax.set_ylim(0, None)
    ax.set_title("bytes on the emulated wire", fontsize=8.5)
    ax.legend(loc="lower right", fontsize=6.5, handlelength=1.5)
    letter(ax, "c")
    return fig


# --- 7. the emulator -------------------------------------------------------------------------------------------------
def flow_mbps(test: dict) -> list[float]:
    """Mbit/s of every flow of a net_matrix test, on the basis its summary used: the receiver's count over the common
    window where the test has it (ring and incast), else iperf3's own figure."""
    key = "window_bps" if test.get("summary", {}).get("basis") == "receiver window" else "received_bps"
    return [f[key] / 1e6 for f in test["flows"] if f.get(key) is not None]


def fig_emulator(calib: dict, matrix14: dict | None, incast: dict):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(7.2, 4.9), constrained_layout=True)
    gs = fig.add_gridspec(2, 2)
    ax = fig.add_subplot(gs[0, 0])
    bs = sorted(calib)
    for i, b in enumerate(bs):
        flows = calib[b]["pairs"]["flows"]
        v = [f["received_bps"] / 1e6 for f in flows if f.get("received_bps")]
        ax.scatter([i] * len(v), v, color="#0072B2", s=16, zorder=3)
    ax.axhline(LINE_MBPS, color=MUTED, lw=0.8, ls="--")
    ax.text(0, LINE_MBPS - 2, f"ideal link: {LINE_MBPS:.1f}", fontsize=6.8, color=MUTED, va="top")
    ax.set_xticks(range(len(bs)), [str(b) for b in bs])
    ax.set_xlim(-0.5, len(bs) - 0.5)
    ax.set_xlabel("token bucket of the shaper (full frames)")
    ax.set_ylabel("TCP goodput (Mbit/s)")
    ax.set_ylim(850, 952)
    ax.set_yticks([860, 880, 900, 920, 940])
    if 32 in calib:
        worst = min(f["received_bps"] for f in calib[32]["pairs"]["flows"] if f.get("received_bps")) / 1e6
        ax.set_title(f"32 frames: {100 * worst / LINE_MBPS:.0f}% of the line, both ways", fontsize=8.5)
    letter(ax, "a")
    ax = fig.add_subplot(gs[0, 1])
    if matrix14:
        alone, ring = flow_mbps(matrix14["pairs"]), flow_mbps(matrix14["ring"])
        rng = np.random.default_rng(1)
        for i, (lab, v, col) in enumerate((("each link alone", alone, "#0072B2"),
                                           ("all 14 links at once", ring, "#D55E00"))):
            ax.scatter(i + (rng.random(len(v)) - 0.5) * 0.25, v, s=14, color=col, alpha=0.8, lw=0, zorder=3)
            ax.text(i, max(v) + 40, f"sum {sum(v) / 1000:.2f} Gbit/s", ha="center", va="bottom", fontsize=7.5)
        ax.axhline(LINE_MBPS, color=MUTED, lw=0.8, ls="--")
        ax.set_xticks([0, 1], ["each link alone", "all 14 links at once"])
        ax.set_xlim(-0.6, 1.6)
        ax.set_ylim(0, 1080)
    ax.set_ylabel("TCP goodput per flow (Mbit/s)")
    if matrix14:
        ax.set_title(f"two processors carry {sum(ring) / 1000:.1f} Gbit/s, not {sum(alone) / 1000:.0f}", fontsize=8.5)
    letter(ax, "b")
    ax = fig.add_subplot(gs[1, 0])
    limits = sorted(incast, key=str) if any(isinstance(k, str) for k in incast) else sorted(incast)
    rng = np.random.default_rng(2)
    used, top = [], 0.0
    for i, L in enumerate(limits):
        v = flow_mbps(incast[L]["incast"])
        used.append(sum(v) / LINE_MBPS)
        top = max(top, max(v))
        ax.scatter(i + (rng.random(len(v)) - 0.5) * 0.3, v, s=12, color="#0072B2", alpha=0.75, lw=0, zorder=3)
        ax.plot([i - 0.25, i + 0.25], [np.median(v)] * 2, color=INK, lw=1.6)
        jain = sum(v) ** 2 / (len(v) * sum(x * x for x in v))
        ax.text(i, max(v) + 6, f"J {jain:.2f}", ha="center", va="bottom", fontsize=7, color=INK)
    n_send = incast[limits[0]]["incast"]["senders"]
    ax.axhline(LINE_MBPS / n_send, color=MUTED, lw=0.8, ls="--")
    ax.text(len(limits) - 0.62, LINE_MBPS / n_send + 3, "fair\nshare", fontsize=7, color=MUTED, ha="left",
            va="bottom", linespacing=1.0)
    ax.set_xticks(range(len(limits)), [str(L) for L in limits])
    ax.set_xlim(-0.5, len(limits) - 0.15)
    ax.set_xlabel("queue of the receiving port (full frames)")
    ax.set_ylabel("goodput per sender (Mbit/s)")
    ax.set_ylim(0, top * 1.22)
    ax.set_title(f"incast: {n_send} senders keep the port {100 * min(used):.0f}% full", fontsize=8.5)
    letter(ax, "c")
    ax = fig.add_subplot(gs[1, 1])
    for i, L in enumerate(limits):
        s = incast[L]["incast"]
        rate = s["summary"]["retransmits"] / s["seconds"]
        ax.bar(i, rate, color="#D55E00", width=0.6)
        ax.text(i, rate + 60, f"{rate:,.0f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(range(len(limits)), [str(L) for L in limits])
    ax.set_xlabel("queue of the receiving port (full frames)")
    ax.set_ylabel("retransmitted segments per second")
    ax.set_ylim(0, None)
    ax.set_title("a shallower queue drops more", fontsize=8.5)
    letter(ax, "d")
    return fig


# --- 8. the smoke test -----------------------------------------------------------------------------------------------
TCP_GIVES_UP_S = 924.6       # 15 retransmissions, each after twice the wait, from 0.2 s up to 120 s (tcp_retries2)


def smoke_values(repeat: dict, step: str, check: str) -> list:
    """The value of one check of the smoke test in every run (``repeat.json`` of scripts/net_smoke_check.py)."""
    return next(c["values"] for c in repeat["checks"] if c["step"] == step and c["check"] == check)


def fig_smoke(repeat: dict, defaults: list[dict]):
    """``repeat``: repeat.json of several runs; ``defaults``: records of scripts/net_fault.py for a pulled cable with
    PyTorch's default time limit."""
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(3)
    fig = plt.figure(figsize=(7.2, 2.75), constrained_layout=True)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.35])
    ax = fig.add_subplot(gs[0])
    links = [x for v in smoke_values(repeat, "links", "every link alone carries 1 Gbit/s Ethernet's goodput") for x in v]
    port = smoke_values(repeat, "incast", "the receiving port stays full")
    pair = [v["ping_pong_mbps"] for v in smoke_values(repeat, "netbench-p2", "large messages move at the link's rate")]
    rows = [(f"one iperf3 flow\non each link ({len(links)})", links), (f"port of the incast\nreceiver ({len(port)})", port),
            (f"large messages of\ntwo ranks ({len(pair)})", pair)]
    low, high = 0.95 * LINE_MBPS, 1.002 * LINE_MBPS
    ax.axvspan(low, high, color="#e6f1ea", lw=0, zorder=0)
    ax.axvline(LINE_MBPS, color=MUTED, lw=0.8, ls="--", zorder=1)
    for i, (_, v) in enumerate(rows):
        ax.scatter(v, i + (rng.random(len(v)) - 0.5) * 0.4, s=12, color="#0072B2", alpha=0.75, lw=0, zorder=3)
    ax.text(low + 1, -0.62, "allowed", fontsize=7.5, color="#3b7a57", va="center")
    ax.text(LINE_MBPS - 1, -0.62, f"ideal {LINE_MBPS:.1f}", fontsize=7.5, color=MUTED, va="center", ha="right")
    ax.set_yticks(range(3), [r[0] for r in rows], fontsize=7.5)
    ax.set_ylim(2.5, -0.9)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(low - 6, high + 5)
    ax.set_xlabel("Mbit/s")
    ax.set_title(f"{repeat['runs']} runs: always at the link's rate", fontsize=8.5)
    letter(ax, "a")

    ax = fig.add_subplot(gs[1])
    killed = [x for v in smoke_values(repeat, "killed-rank", "they stop at once") for x in v]
    pulled = [x for v in smoke_values(repeat, "link-down", "they stop when the time limit runs out") for x in v]
    after = [x for d in defaults for x in d["stopped_after_fault_s"]]
    rows = [(f"a rank is killed\n({len(killed)} ranks)", killed, "#0072B2"),
            (f"a cable is pulled,\nlimit 30 s ({len(pulled)} ranks)", pulled, "#D55E00"),
            (f"a cable is pulled, no\nlimit set ({len(after)} ranks)", after, "#D55E00")]
    for x, name, side in ((30, "limit of\nthe test", "right"), (TCP_GIVES_UP_S, "TCP\ngives up", "right"),
                          (1800, "PyTorch's\ndefault", "left")):
        ax.axvline(x, color=MUTED, lw=0.8, ls="--", zorder=1)
        ax.text(x / 1.07 if side == "right" else x * 1.07, -0.72, name, fontsize=7.5, color=MUTED, ha=side, va="center",
                linespacing=1.0)
    for i, (_, v, colour) in enumerate(rows):
        ax.scatter(v, i + (rng.random(len(v)) - 0.5) * 0.4, s=14, color=colour, alpha=0.75, lw=0, zorder=3)
    ax.set_xscale("log")
    ax.set_xlim(0.03, 9000)
    ax.set_xticks([0.1, 1, 10, 60, 300, 1800], ["0.1 s", "1 s", "10 s", "1 min", "5 min", "30 min"])
    ax.minorticks_off()
    ax.set_yticks(range(3), [r[0] for r in rows], fontsize=7.5)
    ax.set_ylim(2.5, -1.1)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("time from the fault until a rank has stopped")
    ax.set_title("a killed rank shows at once, a pulled cable only by a clock", fontsize=8.5)
    letter(ax, "b")
    return fig


# --- main ------------------------------------------------------------------------------------------------------------
def build(traffic_dir: Path, emulated: Path, reference: Path, smoke: Path | None = None) -> dict:
    """Every figure that its inputs allow, as {name: Figure}."""
    style()
    traffic = jload(traffic_dir / "traffic.json")
    nbs = {p: jload(emulated / f"netbench-p{p}.json") for p in (2, 4, 8, 14)}
    nbs = {p: v for p, v in nbs.items() if v}
    replays = {p: jload(emulated / f"replay-p{p}.json") for p in (2, 4, 8, 14)}
    replays = {p: v for p, v in replays.items() if v}
    calib = {b: jload(emulated / f"calibration-b{b}.json") for b in (8, 16, 32, 64)}
    calib = {b: v for b, v in calib.items() if v}
    incast = {L: jload(emulated / f"incast-limit{L}.json") for L in (16, 64, 256, 1000)}
    incast = {L: v for L, v in incast.items() if v}
    matrix14 = jload(emulated / "matrix-p14.json") or jload(emulated / "matrix.json")   # emulated / cluster campaign
    if not incast and matrix14 and "incast" in matrix14:          # the testbed: its switch's own queue
        incast = {"switch": matrix14}
    t1 = one_process_times(reference / "runs.jsonl.gz")
    alpha = alpha_pair(nbs.get(2))
    figs = {}
    if traffic:
        figs["net_wire"] = fig_wire(replays.get(14), traffic)
        figs["net_traffic"] = fig_traffic(traffic)
        if t1:
            figs["net_ceiling"] = fig_ceiling(traffic, t1, alpha)
    if 2 in nbs:
        figs["net_collectives"] = fig_collectives(nbs[2])
    if len(nbs) >= 2:
        figs["net_bytes"] = fig_bytes(nbs)
    if replays:
        figs["net_stageb"] = fig_stageb(replays, alpha)
    if calib and incast:
        figs["net_emulator"] = fig_emulator(calib, matrix14, incast)
    repeat = jload(smoke / "repeat.json") if smoke else None
    defaults = [jload(p) for p in sorted(smoke.glob("link-down-default-*.json"))] if smoke else []
    if repeat and defaults:
        figs["net_smoke"] = fig_smoke(repeat, defaults)
    return figs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--traffic", type=Path, default=ROOT / "results" / "net_traffic")
    ap.add_argument("--emulated", type=Path, default=ROOT / "results" / "net_emulated")
    ap.add_argument("--reference", type=Path, default=ROOT / "results" / "comm_reference")
    ap.add_argument("--smoke", type=Path, default=ROOT / "results" / "net_smoke")
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "images")
    a = ap.parse_args(argv)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    a.out.mkdir(parents=True, exist_ok=True)
    figs = build(a.traffic, a.emulated, a.reference, a.smoke)
    for name, fig in figs.items():
        path = a.out / f"{name}.png"
        fig.savefig(path)
        plt.close(fig)
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
