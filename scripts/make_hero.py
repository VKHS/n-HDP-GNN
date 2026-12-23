#!/usr/bin/env python
"""The two animations of the README: what repeated message passing does to the nodes of a graph.

    python scripts/make_hero.py                     # about 15 minutes on two cores; downloads three real graphs
    python scripts/make_hero.py --positions DIR     # keeps what was computed in DIR and takes it from there next time

It writes to docs/images:

    oversmoothing.gif     five graphs, one after the other (SCENES), and the last frame of the first as oversmoothing.png
    situations.gif        nine other graphs at the same time (SITUATIONS); in the last row the gate does not help
    oversmoothing.json    every accuracy in the two, with the SHA-256 of the synthetic graphs
    social_preview.png    the picture that is shown when someone shares the repository

Nothing is trained.  The features of a graph are propagated 0 to 64 times over all edges (left) and over the edges
weighted by the n-HDP gate at its published strength (right), exactly as in nhdp_gnn/tagprobe.py: the accuracy is that
of a linear classifier on 20 labelled nodes per class, over all classes and on the test nodes, and it is the accuracy in
the records of artifacts/tag.  A picture shows the two directions that separate the four largest classes best (principal
components, then linear discriminant analysis).  They are found on one half of the nodes and drawn for nodes of the other
half, separately for every step and side, so no side is drawn worse than it is.  The scale is the 80th percentile of the
distance to the centre.  Turning a picture to match the one before moves no point relative to another.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

STEPS = [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48, 56, 64]
CLOSING = 40                   # from this step on, the closing sentence is shown
SHOWN = 4                      # classes in a picture
POINTS = 400                   # nodes of each of them
COLOURS = np.array(["#0072B2", "#E69F00", "#009E73", "#CC79A7"])
PLAIN, GATE, RULE = "#7d7c78", "#0072B2", "#d5d4cf"
TITLES = ("Without a gate", "With the n-HDP gate")

# graph, its name on the tab, what its nodes are, what it is, what one sees at the end
SCENES = (
    ("tag", "20,000 documents", "Documents", "Every document has a text and edges to others. 10% of the edges join two random documents.",
     "Without a gate the classes run into one another. With it they stay apart."),
    ("tag+noise=0.4", "40% random edges", "Documents", "The same kind of graph, but 40% of the edges join two random documents.",
     "Without a gate, almost all that is left of a document is its number of edges."),
    ("tag+a0=3", "Mixed communities", "Documents", "Documents that are joined often treat different topics, so an edge says less about the class.",
     "The gate loses a little over 64 steps, plain message passing half of its accuracy."),
    ("tag+nodes=200000", "200,000 documents", "Documents", "The same kind of graph as the first, ten times larger.",
     "Ten times larger, and the same result."),
    ("photo", "Real: Amazon Photo", "Products", "7,650 real products of 8 categories, joined when customers buy them together.",
     "On these real data both sides start equal. Then plain message passing falls behind."))
SITUATIONS = (
    ("The gate keeps the classes apart", (
        ("tag+noise=0.8", "80% random edges"), ("tag+topics_per_class=16", "160 topics in 10 classes"),
        ("tag+community_size=1000", "Communities of 1,000"), ("tag+community_size=10", "Communities of 10"),
        ("tag+imbalance=30", "Rare classes, 30 to 1"), ("tag+words=25", "Texts of 25 words"))),
    ("Here the gate does not help, or does harm", (
        ("tag+words=10", "Texts of 10 words"), ("cora", "Real: Cora"), ("citeseer", "Real: CiteSeer"))))


# ----------------------------------------------------------------------------- the computation
def directions(Z: np.ndarray, c: np.ndarray, fit: np.ndarray, draw: np.ndarray) -> np.ndarray:
    """The nodes ``draw`` in the two directions that separate the classes ``c`` of the nodes ``fit`` best."""
    from sklearn.decomposition import PCA
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

    solver = "covariance_eigh" if Z.shape[1] <= 1000 else "randomized"
    pca = PCA(min(100, Z.shape[1]), svd_solver=solver, random_state=0).fit(Z[fit])
    A, B = (pca.transform(Z[k]).astype(np.float64) for k in (fit, draw))
    size = max(float(A.std()), 1e-300)
    return LinearDiscriminantAnalysis(solver="eigen", shrinkage=1e-3, n_components=2).fit(A / size, c[fit]).transform(B / size)


def framed(P: np.ndarray, previous: np.ndarray | None) -> np.ndarray:
    """Centred on the median, scaled by the bulk of the points, and turned to match the picture before."""
    def bulk(A):                                 # far points do not decide how a picture is turned
        return A * np.minimum(1.0, 2.0 / np.maximum(np.linalg.norm(A, axis=1), 1e-12))[:, None]

    P = P - np.median(P, 0)
    P = P / max(float(np.percentile(np.linalg.norm(P, axis=1), 80)), 1e-300)
    if previous is not None:                     # a rotation or a reflection
        U, _, Vt = np.linalg.svd(bulk(P).T @ bulk(previous))
        P = P @ (U @ Vt)
    return P


def compute(dataset: str, seed: int = 0) -> dict:
    """Positions (steps x nodes x 2) and accuracies (%) of both sides of one graph."""
    from nhdp_gnn.config import RunConfig
    from nhdp_gnn.data import load_dataset
    from nhdp_gnn.gating import gate_weights
    from nhdp_gnn.pipeline import run_stages
    from nhdp_gnn.splits import split_for
    from nhdp_gnn.tag import is_tag
    from nhdp_gnn.tagprobe import linear_probe, operator

    # the settings of configs/tag_probe.toml and configs/tag_real_probe.toml
    cfg = RunConfig(dataset=dataset, model="probe", edge_gate=True, regime="semi", seed=seed,
                    louvain_backend="igraph" if is_tag(dataset) else "networkx")
    data = load_dataset(cfg.dataset, cfg.root, cfg.synthetic, cfg.seed)
    split = split_for(cfg, data)
    R = run_stages(data, cfg.pipeline(), cache_dir=cfg.cache_dir).R
    ei, n, y = data.edge_index, data.num_nodes, np.asarray(data.y).astype(int)
    size = np.bincount(y)
    code = np.full(size.size, -1)
    code[np.argsort(-size, kind="stable")[:SHOWN]] = range(SHOWN)
    c = code[y]
    rng = np.random.default_rng(seed)
    nodes = rng.permutation(np.flatnonzero(c >= 0))
    fit, rest = nodes[: min(nodes.size // 2, 20_000)], nodes[nodes.size // 2:]
    draw = rng.permutation(np.concatenate([rest[c[rest] == k][:POINTS] for k in range(SHOWN)]))
    out = {"labels": c[draw], "nodes": n, "classes": size.size, "sha256": str(data.sha256 or "")}
    gate = gate_weights(ei, R).astype(np.float64)
    for side, weights in (("without", np.ones(ei.shape[1])), ("with", gate)):
        P, Z = operator(ei, n, weights), np.asarray(data.x, dtype=np.float32)
        positions, accuracy, last = [], [], None
        for step in range(max(STEPS) + 1):
            if step:
                Z = P @ Z
            if step in STEPS:
                last = framed(directions(Z, c, fit, draw), last)
                positions.append(last.astype(np.float32))
                accuracy.append(100 * linear_probe(Z, y, *split, data.num_classes)[1])
        out[side], out[f"{side}_accuracy"] = np.array(positions), np.array(accuracy)
    return out


def everything(folder: Path | None) -> dict[str, dict]:
    """{graph: compute(graph)} for all graphs in the two animations."""
    done = {}
    for name in [s[0] for s in SCENES] + [g for _, row in SITUATIONS for g, _ in row]:
        path = folder / f"{name}.npz" if folder else None
        if path and path.exists():
            with np.load(path) as z:
                done[name] = {k: z[k] for k in z.files}
        else:
            done[name] = compute(name)
            if path:
                folder.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(path, **done[name])
        a, b = (done[name][f"{s}_accuracy"][-1] for s in ("without", "with"))
        print(f"{name}: after {STEPS[-1]} steps {a:.1f}% without a gate, {b:.1f}% with it", flush=True)
    return done


# ----------------------------------------------------------------------------- drawing
class Canvas:
    """A figure measured in pixels from its top left corner."""

    def __init__(self, width: int, height: int):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from make_net_figures import INK, MUTED, style

        style()
        matplotlib.rcParams["savefig.bbox"] = "standard"         # every frame has the same size
        self.w, self.h, self.ink, self.muted = width, height, INK, MUTED
        self.fig = plt.figure(figsize=(width / 100, height / 100), dpi=100)

    def text(self, x, y, s="", **k):
        return self.fig.text(x / self.w, 1 - y / self.h, s, **{"va": "center", "color": self.ink, **k})

    def bar(self, x, y, width, **k):
        """A line that ``fill`` makes longer from left to right."""
        from matplotlib.lines import Line2D

        self.fig.add_artist(Line2D([x / self.w, (x + width) / self.w], [1 - y / self.h] * 2, color=RULE, lw=2.2, solid_capstyle="butt"))
        line = Line2D([], [], color=GATE, lw=2.6, solid_capstyle="butt")
        self.fig.add_artist(line)
        return lambda share: line.set_data([x / self.w, (x + share * width) / self.w], [1 - y / self.h] * 2)

    def axes(self, x, y, width, height):
        return self.fig.add_axes([x / self.w, 1 - (y + height) / self.h, width / self.w, height / self.h])

    def cloud(self, x, y, width, height, labels, size):
        ax = self.axes(x, y, width, height)
        ax.set_xlim(-2.2 * width / height, 2.2 * width / height)
        ax.set_ylim(-2.2, 2.2)
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_visible(True)
            side.set_color(RULE)
        zero = np.zeros(len(labels))
        return ax.scatter(zero, zero, s=size, lw=0, alpha=0.65, c=COLOURS[labels])

    def image(self):
        from PIL import Image

        buf = io.BytesIO()
        self.fig.savefig(buf, format="png", dpi=100, facecolor="white")
        buf.seek(0)
        return Image.open(buf).convert("RGB")


def steps_text(step: int) -> str:
    return f"{step} step{'s' if step != 1 else ''} of message passing"


def fig_scenes(done: dict) -> tuple[list, list[int]]:
    """The graphs of SCENES one after the other: (frames, how long each is shown in ms)."""
    c = Canvas(1000, 700)
    gap = 12
    width = (980 - gap * (len(SCENES) - 1)) / len(SCENES)
    tabs = [(c.text(11 + i * (width + gap), 20, s[1], fontsize=10.5), c.bar(10 + i * (width + gap), 36, width)) for i, s in enumerate(SCENES)]
    head, sentence = c.text(10, 62, fontsize=17, fontweight="bold"), c.text(10, 88, fontsize=11)
    clouds, numbers = [], []
    for side, title in enumerate(TITLES):
        x = 10 + 494 * side
        c.text(x, 117, title, fontsize=12.5, fontweight="bold")
        numbers.append(c.text(x + 486, 117, fontsize=20, fontweight="bold", color=(PLAIN, GATE)[side], ha="right"))
        clouds.append(c.cloud(x, 130, 486, 412, done[SCENES[0][0]]["labels"], 9))
    ax = c.axes(46, 570, 942, 86)
    ax.set_xlim(-0.8, 64.8)
    ax.set_ylim(0, 100)
    ax.set_xticks(range(0, 65, 8))
    ax.set_yticks([0, 50, 100])
    ax.tick_params(labelsize=8.5)
    ax.grid(axis="y", color="#ecebe7", lw=0.8)
    ax.set_axisbelow(True)
    what = c.text(10, 558, fontsize=9.2, color=c.muted)
    c.text(988, 687, "message-passing steps", fontsize=9.2, color=c.muted, ha="right")
    foot = c.text(10, 687, fontsize=9.2, color=c.muted)
    curves = [(ax.plot([], [], color=k, lw=1.2, alpha=0.35)[0], ax.plot([], [], color=k, lw=2.6)[0],
               ax.plot([], [], "o", color=k, ms=7, mec="white", mew=1)[0]) for k in (PLAIN, GATE)]
    frames, hold = [], []
    for i, (name, _, noun, start, end) in enumerate(SCENES):
        d = done[name]
        what.set_text(f"{noun} in the right class (%)")
        foot.set_text(f"Coloured: the {SHOWN} largest of {int(d['classes'])} classes. No network is trained.")
        for k, step in enumerate(STEPS):
            head.set_text(steps_text(step))
            sentence.set_text(end if step >= CLOSING else start)
            sentence.set_color(c.ink if step >= CLOSING else c.muted)
            for j, (tab, fill) in enumerate(tabs):
                tab.set_fontweight("bold" if j == i else "normal")
                tab.set_color(c.ink if j == i else c.muted)
                fill(step / STEPS[-1] if j == i else 0)
            for side, key in enumerate(("without", "with")):
                a = d[f"{key}_accuracy"]
                clouds[side].set_facecolor(COLOURS[d["labels"]])
                clouds[side].set_offsets(d[key][k])
                numbers[side].set_text(f"{a[k]:.0f}%")
                whole, part, dot = curves[side]
                whole.set_data(STEPS, a)
                part.set_data(STEPS[: k + 1], a[: k + 1])
                dot.set_data([step], [a[k]])
            frames.append(c.image())
            hold.append(1500 if step == 0 else 3600 if step == STEPS[-1] else 260)
    return frames, hold


def fig_situations(done: dict) -> tuple[list, list[int]]:
    """The graphs of SITUATIONS at the same time."""
    wide, high, gap, card = 154, 126, 6, 333
    c = Canvas(1000, 690)
    head = c.text(10, 22, fontsize=17, fontweight="bold")
    for y, title, colour, where in ((14, TITLES[0], PLAIN, "left"), (30, TITLES[1], GATE, "right")):
        c.text(990, y, f"{where}: {title[0].lower()}{title[1:]}", fontsize=9.6, fontweight="bold", color=colour, ha="right")
    fill = c.bar(10, 42, 980)
    parts, y = [], 61
    for title, graphs in SITUATIONS:
        c.text(10, y, title, fontsize=11.5, fontweight="bold")
        for i, (name, label) in enumerate(graphs):
            x0, y0, d = 10 + card * (i % 3), y + 23 + 188 * (i // 3), done[name]
            pick = np.sort(np.concatenate([np.flatnonzero(d["labels"] == k)[:130] for k in range(SHOWN)]))
            c.text(x0, y0 + 4, label, fontsize=10.8)
            for side, key in enumerate(("without", "with")):
                x = x0 + side * (wide + gap)
                parts.append((c.cloud(x, y0 + 34, wide, high, d["labels"][pick], 4.4),
                              c.text(x + wide, y0 + 23, fontsize=12.5, fontweight="bold", color=(PLAIN, GATE)[side], ha="right"),
                              d[key][:, pick], d[f"{key}_accuracy"]))
        y += 188 * ((len(graphs) + 2) // 3) + 28
    c.text(10, 679, f"Numbers: test nodes in the right class. Coloured: the {SHOWN} largest classes of each graph. No network is trained.",
           fontsize=9.2, color=c.muted)
    frames, hold = [], []
    for k, step in enumerate(STEPS):
        head.set_text(steps_text(step))
        fill(step / STEPS[-1])
        for cloud, number, positions, accuracy in parts:
            cloud.set_offsets(positions[k])
            number.set_text(f"{accuracy[k]:.0f}%")
        frames.append(c.image())
        hold.append(1800 if step == 0 else 5000 if step == STEPS[-1] else 320)
    return frames, hold


def save_gif(frames: list, hold: list[int], path: Path, colours: int = 64) -> None:
    """One palette for all frames, and pixels that did not change are left out: half the size of separate frames."""
    from PIL import Image

    some = [frames[i] for i in np.linspace(0, len(frames) - 1, 6).astype(int)]
    sheet = Image.new("RGB", (some[0].width, some[0].height * len(some)))
    for i, f in enumerate(some):
        sheet.paste(f, (0, i * f.height))
    palette = sheet.quantize(colors=colours, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    table = np.array((palette.getpalette() + [255] * 768)[: 3 * colours]).reshape(-1, 3)
    table[table.min(1) >= 250] = 255             # the page around the picture is pure white
    table = [*table.ravel().tolist(), 255, 255, 255]
    out, last = [], None
    for f in frames:
        index = np.array(f.quantize(palette=palette, dither=Image.Dither.NONE))
        image = Image.fromarray(index if last is None else np.where(index == last, colours, index).astype(np.uint8), "P")
        image.putpalette(table)
        out.append(image)
        last = index
    out[0].save(path, save_all=True, append_images=out[1:], duration=hold, loop=0, optimize=False, disposal=1, transparency=colours)
    print(f"wrote {path} ({len(out)} frames, {sum(hold) / 1000:.0f} s, {path.stat().st_size / 1e6:.2f} MB)")


def fig_preview(d: dict):
    """1280 x 640 pixels, GitHub's size for the picture of a shared link: the two last frames of the first graph."""
    c = Canvas(1280, 640)
    c.text(58, 74, "n-HDP-GNN", fontsize=40, fontweight="bold")
    c.text(58, 137, "Deep graph neural networks that resist over-smoothing.", fontsize=22)
    c.text(58, 182, "A Bayesian gate for the edges. It needs no labels and fits into any GNN in three lines.", fontsize=16, color=c.muted)
    for side, (key, title) in enumerate(zip(("without", "with"), TITLES)):
        x = 58 + 602 * side
        cloud = c.cloud(x, 222, 563, 370, d["labels"], 12)
        cloud.axes.set_ylim(-2.2, 2.6)
        cloud.set_offsets(d[key][-1])
        c.text(x + 12, 246, title, fontsize=17, fontweight="bold")
        c.text(x + 552, 252, f"{d[f'{key}_accuracy'][-1]:.0f}%", fontsize=30, fontweight="bold", color=(PLAIN, GATE)[side], ha="right")
    c.text(58, 617, f"Accuracy after {STEPS[-1]} message-passing steps on a graph of 20,000 synthetic documents; no network is trained.",
           fontsize=11, color=c.muted)
    return c.image()


def numbers(done: dict) -> dict:
    def one(name, title):
        d = done[name]
        return {"graph": name, "title": title, "nodes": int(d["nodes"]), "classes": int(d["classes"]), "sha256": str(d["sha256"]) or None,
                **{s: [round(float(a), 2) for a in d[f"{s}_accuracy"]] for s in ("without", "with")}}

    return {"steps": STEPS, "seed": 0, "scenes": [one(s[0], s[1]) for s in SCENES],
            "situations": [{**one(g, t), "row": row} for row, graphs in SITUATIONS for g, t in graphs]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "images")
    ap.add_argument("--positions", type=Path, help="keep the computed positions here, and use those that are there")
    args = ap.parse_args(argv)
    done = everything(args.positions)
    args.out.mkdir(parents=True, exist_ok=True)
    frames, hold = fig_scenes(done)
    save_gif(frames, hold, args.out / "oversmoothing.gif")
    frames[len(STEPS) - 1].save(args.out / "oversmoothing.png")
    save_gif(*fig_situations(done), args.out / "situations.gif")
    fig_preview(done[SCENES[0][0]]).save(args.out / "social_preview.png")
    text = json.dumps(numbers(done), indent=1)
    (args.out / "oversmoothing.json").write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
