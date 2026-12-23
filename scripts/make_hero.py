#!/usr/bin/env python
"""The animation at the top of the README: what repeated message passing does to the documents of a graph.

    python scripts/make_hero.py                     # docs/images/oversmoothing.gif, its last frame as a PNG, and the
                                                    # preview image that is shown when someone shares the repository

The reference graph of the TAG study (nhdp_gnn/tag.py, 20,000 synthetic documents, seed 0).  Its text features are
propagated 0 to 64 times over all edges (left) and over the edges weighted by the n-HDP gate at its published strength
(right); no network is trained.  Every frame shows, for both sides in the same way, the two directions that separate the
four largest classes best (linear discriminant analysis on the features of that step), so the left side is not drawn
worse than it is.  The accuracy is that of a linear classifier on 20 labelled documents per class, over all ten classes
and on the test nodes, as in nhdp_gnn/tagprobe.py.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

FRAMES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 56, 64]
SHOWN = 4                      # classes in the picture
COLOURS = ("#0072B2", "#E69F00", "#009E73", "#CC79A7")


def view(Z: np.ndarray, y: np.ndarray, previous: np.ndarray | None) -> np.ndarray:
    """The two best discriminant directions of the features, scaled to unit spread and turned to match the last frame."""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

    P = LinearDiscriminantAnalysis(solver="eigen", shrinkage=1e-3, n_components=2).fit(Z, y).transform(Z)
    P = P - P.mean(0)
    P = P / np.sqrt((P ** 2).sum(1).mean())
    if previous is not None:                     # rotation or reflection only: it moves no point relative to another
        U, _, Vt = np.linalg.svd(P.T @ previous)
        P = P @ (U @ Vt)
    return P


def compute(seed: int = 0, points: int = 450):
    from nhdp_gnn.plugin import NHDPGate
    from nhdp_gnn.splits import regime_split
    from nhdp_gnn.tag import generate
    from nhdp_gnn.tagprobe import linear_probe, operator

    g = generate("tag", seed)
    X, ei, y, n = g.features(), g.edge_index(), g.y.astype(int), g.num_nodes
    split = regime_split(y, "semi", seed)
    gate = NHDPGate(1.0, seed=seed, backend="igraph").fit(X, ei).weights(ei).astype(np.float64)
    keep = np.flatnonzero(y < SHOWN)             # class 0 is the largest
    rng = np.random.default_rng(seed)
    drawn = np.concatenate([rng.choice(np.flatnonzero(y[keep] == c), points, replace=False) for c in range(SHOWN)])
    rng.shuffle(drawn)
    out = []
    for weights in (np.ones(ei.shape[1]), gate):
        P, Z, frames, last = operator(ei, n, weights), X, [], None
        for step in range(max(FRAMES) + 1):
            if step:
                Z = P @ Z
            if step in FRAMES:
                last = view(Z[keep].astype(np.float64), y[keep], last)
                frames.append((last[drawn], 100 * linear_probe(Z, y, *split, g.spec.classes)[1]))
        out.append(frames)
    return out, y[keep][drawn]


def draw(data, labels, path: Path, fps: int = 4) -> None:
    import io

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    from make_net_figures import INK, MUTED, style

    style()
    matplotlib.rcParams["savefig.bbox"] = "standard"         # every frame has the same size
    titles = ("Without a gate", "With the n-HDP gate")
    curves = [[f[1] for f in side] for side in data]
    images = []
    for i, step in enumerate(FRAMES):
        fig = plt.figure(figsize=(8.4, 3.9), dpi=100)
        for s, side in enumerate(data):
            ax = fig.add_axes([0.015 + 0.34 * s, 0.07, 0.32, 0.72])
            P, acc = side[i]
            for c in range(SHOWN):
                m = labels == c
                ax.scatter(P[m, 0], P[m, 1], s=5, color=COLOURS[c], alpha=0.55, lw=0)
            ax.set_xlim(-2.6, 2.6)
            ax.set_ylim(-2.6, 2.6)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color("#c9c8c3")
            fig.text(0.015 + 0.34 * s, 0.81, titles[s], fontsize=12, fontweight="bold", color=INK)
        ax = fig.add_axes([0.765, 0.17, 0.215, 0.60])
        for s, (c, t) in enumerate((("#8a8985", "no gate"), ("#0072B2", "gate"))):
            ax.plot(FRAMES, curves[s], color=c, lw=1, alpha=0.35)
            ax.plot(FRAMES[: i + 1], curves[s][: i + 1], color=c, lw=2.4)
            ax.plot(step, curves[s][i], "o", color=c, ms=6, mec="white", mew=0.8)
            ax.text(step + 2.5 if step < 44 else step - 2.5, curves[s][i] + (4 if s else -4), f"{curves[s][i]:.0f}%", color=c, fontsize=11,
                    fontweight="bold", ha="left" if step < 44 else "right", va="bottom" if s else "top")
        ax.set_xlim(-2, 68)
        ax.set_ylim(0, 100)
        ax.set_xticks([0, 16, 32, 48, 64])
        ax.set_xlabel("Message-passing steps", fontsize=9)
        ax.set_title("Accuracy (%)", fontsize=10)
        fig.text(0.015, 0.90, f"{step} step{'s' if step != 1 else ''} of message passing", fontsize=15, fontweight="bold", color=INK)
        fig.text(0.015, 0.018, "20,000 synthetic documents; the four largest of ten classes are drawn. No network is trained.", fontsize=7.5, color=MUTED)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100, facecolor="white")
        plt.close(fig)
        buf.seek(0)
        images.append(Image.open(buf).convert("RGB"))
    path.parent.mkdir(parents=True, exist_ok=True)
    images[-1].save(path.with_suffix(".png"))
    small = [im.quantize(colors=96, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for im in images]
    hold = [int(1000 / fps)] * len(small)
    hold[0], hold[-1] = 1200, 3500
    small[0].save(path, save_all=True, append_images=small[1:], duration=hold, loop=0, optimize=False, disposal=1)
    print(f"wrote {path} ({path.stat().st_size / 1e6:.2f} MB): " + ", ".join(f"{s}: {a:.1f}/{b:.1f}" for s, a, b in zip(FRAMES, *curves)))


def preview(data, labels, path: Path) -> None:
    """1280 x 640 pixels, GitHub's size for the picture of a shared link: the two last frames and one sentence."""
    import matplotlib.pyplot as plt

    from make_net_figures import INK, MUTED

    fig = plt.figure(figsize=(12.8, 6.4), dpi=100)
    fig.text(0.045, 0.865, "n-HDP-GNN", fontsize=40, fontweight="bold", color=INK)
    fig.text(0.045, 0.775, "Deep graph neural networks that resist over-smoothing.", fontsize=22, color=INK)
    fig.text(0.045, 0.705, "A Bayesian gate for the edges. It needs no labels and fits into any GNN in three lines.", fontsize=16, color=MUTED)
    for s, (side, title, colour) in enumerate(zip(data, ("Without a gate", "With the n-HDP gate"), ("#6b6b6b", "#0072B2"))):
        ax = fig.add_axes([0.045 + 0.47 * s, 0.075, 0.44, 0.50])
        P, acc = side[-1]
        for c in range(SHOWN):
            m = labels == c
            ax.scatter(P[m, 0], 1.0 * P[m, 1], s=11, color=COLOURS[c], alpha=0.6, lw=0)
        ax.set_xlim(-4.6, 4.6)
        ax.set_ylim(-2.35, 2.7)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color("#c9c8c3")
        ax.text(0.02, 0.95, title, transform=ax.transAxes, fontsize=17, fontweight="bold", color=INK, va="top")
        ax.text(0.98, 0.95, f"{acc:.0f}%", transform=ax.transAxes, fontsize=30, fontweight="bold", color=colour, ha="right", va="top")
    fig.text(0.045, 0.026, "Accuracy after 64 message-passing steps on a graph of 20,000 synthetic documents; no network is trained.", fontsize=11, color=MUTED)
    fig.savefig(path, dpi=100, facecolor="white")
    plt.close(fig)
    print(f"wrote {path} ({path.stat().st_size / 1e6:.2f} MB)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "images" / "oversmoothing.gif")
    args = ap.parse_args(argv)
    data, labels = compute()
    draw(data, labels, args.out)
    preview(data, labels, args.out.with_name("social_preview.png"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
