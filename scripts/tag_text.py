"""The READMEs of artifacts/tag, written from the analyses of scripts/tag_artifacts.py.

Every sentence is a template filled from the comparisons.  "Better" and "worse" are used only for a Holm-adjusted
p-value below 0.05 (docs/TAG.md, section 6); losses are named like gains.
"""
from __future__ import annotations

from collections import Counter

NETWORKS = {"sgc": "SGC", "appnp": "APPNP", "gcn": "GCN", "gcnii": "GCNII"}
# how a level is written in a table head, and (before, value, after) for a list of levels in a sentence
LEVEL = {
    "reference": (lambda v: "reference graph", ("on", lambda v: "the reference graph", "")),
    "depth": (lambda v: f"{v} layers", ("at", str, "layers")),
    "noise": (lambda v: f"{100 * v:.0f}%", ("at", lambda v: f"{100 * v:.0f}%", "random edges")),
    "mixing": (lambda v: f"a0 = {v:g}", ("at a0 =", lambda v: f"{v:g}", "")),
    "labels": (str, ("with", str, "labels per class")),
    "text": (lambda v: f"{v:g} words", ("with", lambda v: f"{v:g}", "words per document")),
    "imbalance": (lambda v: f"{v:g} : 1", ("at", lambda v: f"{v:g} : 1", "")),
    "communities": (lambda v: f"{v:,.0f} nodes", ("with", lambda v: f"{v:,.0f}", "nodes per community")),
    "topics": (lambda v: f"{10 * v} topics", ("with", lambda v: str(10 * v), "topics")),
    "scale": (lambda v: f"{v:,} nodes", ("at", lambda v: f"{v:,}", "nodes")),
}


def say(name: str, levels) -> str:
    """"at 0%, 20% and 40% random edges"."""
    levels = list(levels) if isinstance(levels, (list, tuple)) else [levels]
    before, value, after = LEVEL[name][1]
    if name == "labels" and levels == [1]:
        after = "label per class"
    return " ".join(x for x in (before, listing([value(v) for v in levels]), after) if x)


SYNTHETIC = ("*Synthetic data: the documents, classes and edges are invented by "
             "[nhdp_gnn/tag.py](../../../nhdp_gnn/tag.py). The accuracies are measured on them. How the study was "
             "planned and which rules were fixed in advance: [docs/TAG.md](../../../docs/TAG.md).*")


CAPTION = {
    "panels": "*Means over the graphs with 95% intervals. A clear difference (adjusted p below 0.05) has a filled marker in **g** and a coloured "
              "one in **h**, blue for better and orange for worse; open and grey markers are no clear difference.*",
    "reference": "*Large dots: means with 95% intervals; small dots: the single graphs. In **c**, blue is clearly better (adjusted p below 0.05), "
                 "orange clearly worse, grey no clear difference.*",
    "scale": "*In **a** and **b**: means over three graphs; their intervals are in the table below. In **c**: the difference on the same graphs with "
             "its 95% interval; blue is clearly better (adjusted p below 0.05), orange clearly worse, grey no clear difference. **d** to **f**: "
             "measured on GitHub's machines, one core per run; the dotted line grows in proportion to the graph.*",
    "probe": "*Means over ten graphs. **a**, **b**: the gates at full strength. **c**, **d**: every strength and number of steps; the frame marks the "
             "best cell. **e**: gate minus no gate with 95% intervals; pale means no clear difference.*",
    "design": "*One change to the published network at a time, on the same ten graphs, with 95% intervals. Blue is clearly better than the published "
              "design (adjusted p below 0.05), orange clearly worse, grey no clear difference.*",
    "tuning": "*One point per trial of the search: the same settings with the gate and without it, on the two tuning graphs. Above the line the gate "
              "is higher.*",
    "machines": "*Community-aware split, means over five graphs. In **c**: 95% intervals; APPNP and GCN send the same amount and are drawn side by "
                "side.*",
    "auxiliary": "*In **a**: the graph in 8 parts, one core of a GitHub runner, means over three graphs; the dotted line grows in proportion to the "
                 "graph. In **b**: the difference on the same graphs with its 95% interval, ten graphs for the first two and three for the others; blue "
                 "is clearly better (adjusted p below 0.05), orange clearly worse, grey no clear difference.*",
    "real": "*Top: means over five seeds, with the settings of the repository's own Table 3. Bottom: each dot is one of the four networks, the bar "
            "their mean.*"}


def signed(x: float, digits: int = 1) -> str:
    text = f"{x:+.{digits}f}"
    return ("0.0" if digits == 1 else "0.00") if float(text) == 0 else text.replace("-", "−")


def points(row: dict) -> str:
    """"+3.0 ± 0.4", in bold when the adjusted p-value is below 0.05."""
    if row["n"] < 2:
        return f"{signed(row['mean'])} (n = {row['n']})"
    text = f"{signed(row['mean'])} ± {row['ci95']:.1f}"
    return f"**{text}**" if row["verdict"] != "no clear difference" else text


def table(head: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows]


def listing(items: list[str]) -> str:
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def count_words(n: int, singular: str, plural: str | None = None) -> str:
    return f"{n:,} {singular if n == 1 else plural or singular + 's'}"


# ----------------------------------------------------------------------------- scenarios
def _gate_sentence(name: str, a: dict) -> str | None:
    g = a["gate"]
    if not g:
        return None
    if name in ("depth", "labels"):             # the graph is the same at every level
        r = g[0]
        verb = "raises" if r["homophily_gated"] > r["homophily"] else "lowers"
        return (f"**What the gate does to the messages.** Without seeing a label, the published gate {verb} the share of the "
                f"message weight that stays inside a class from {100 * r['homophily']:.0f}% to "
                f"{100 * r['homophily_gated']:.0f}%.")
    ends = [g[0]] if len(g) == 1 else [g[0], g[-1]]
    parts = [f"from {100 * r['homophily']:.0f}% to {100 * r['homophily_gated']:.0f}% {say(name, r['level'])}" for r in ends]
    return ("**What the gate does to the messages.** Without seeing a label, the published gate changes the share of "
            "the message weight that stays inside a class " + listing(parts) + ".")


def _gain_sentence(name: str, a: dict) -> str | None:
    rows = a["gain"]
    if not rows:
        return None
    n = Counter(r["verdict"] for r in rows)
    top = max(rows, key=lambda r: r["mean"])
    text = (f"**The gate as a plug-in.** Added to a tuned network (SGC, APPNP, GCN, GCNII), the gate makes it better in "
            f"{n['better']} of {len(rows)} comparisons, worse in {n['worse']}, and gives no clear difference in "
            f"{n['no clear difference']}.")
    if top["verdict"] == "better":
        text += f" The largest gain is {signed(top['mean'])} points ({NETWORKS[top['network']]} {say(name, top['level'])})."
    low = min(rows, key=lambda r: r["mean"])
    if low["verdict"] == "worse":
        text += f" The largest loss is {signed(low['mean'])} points ({NETWORKS[low['network']]} {say(name, low['level'])})."
    return text


def _control_sentence(name: str, a: dict) -> str | None:
    rows = a.get("control")
    if not rows:
        return None
    n = Counter(r["verdict"] for r in rows)
    top, low = max(rows, key=lambda r: r["mean"]), min(rows, key=lambda r: r["mean"])
    text = (f"**Against the simplest gate.** In the same networks, tuned alike, the n-HDP gate is better than the cosine similarity of "
            f"the texts in {n['better']} of {len(rows)} comparisons and worse in {n['worse']}")
    ends = [f"{signed(r['mean'])} points in {NETWORKS[r['network']]} {say(name, r['level'])}" for r in (top, low)
            if r["verdict"] == ("better" if r is top else "worse")]
    return text + (f" (extremes: {listing(ends)})." if ends else ".")


def _versus_sentence(p, name: str, a: dict, who: str, start: str) -> str | None:
    rows = [r for r in a["versus"] if r["who"] == who]
    if not rows:
        return None
    out = []
    for verdict, word in (("better", "above"), ("worse", "below")):
        hit = [r for r in rows if r["verdict"] == verdict]
        if hit:
            lo, hi = min(r["mean"] for r in hit), max(r["mean"] for r in hit)
            size = f"{signed(lo)}" if len(hit) == 1 else f"{signed(lo)} to {signed(hi)}"
            where = "at every level" if len(hit) == len(rows) and len(rows) > 1 else say(name, [r["level"] for r in hit])
            out.append(f"{word} the best baseline {where} ({size} points)")
    open_ = [r for r in rows if r["verdict"] == "no clear difference"]
    if open_:
        where = "at any level" if len(open_) == len(rows) and len(rows) > 1 else say(name, [r["level"] for r in open_])
        out.append(f"{'not clearly different from the best baseline' if not out else 'not clearly different'} {where}")
    return f"{start} is " + "; ".join(out) + "."


def _smoothing_sentences(p, a: dict) -> list[str]:
    s = a["smoothing"]
    loss = {r["arm"]: r for r in s["loss"]}
    out = []
    pairs = [(NETWORKS[n], loss.get(n), loss.get(f"{n}+gate b=1")) for n in NETWORKS]
    pairs = [x for x in pairs if x[1] and x[2]]
    if pairs:
        out.append(f"**Over-smoothing.** From {s['from']} to {s['to']} layers the accuracy changes by "
                   + listing([f"{signed(u['mean'])} points in {n} ({signed(g['mean'])} with the published gate)"
                              for n, u, g in pairs]) + ".")
    deep = [r for r in s["rescue"] if r["level"] == s["to"]]
    if deep:
        out.append(f"At {s['to']} layers the published gate changes the accuracy of "
                   + listing([f"{NETWORKS[r['network']]} by {signed(r['mean'])} points" + ("" if r["verdict"] != "no clear difference" else " (no clear difference)")
                              for r in deep]) + ".")
    at = {r["arm"]: r["mean"] for r in a["accuracy"] if r["level"] == s["to"]}
    kept, lost = at.get("sgc+gate b=1", 0), at.get("gcn+gate b=1", 100)
    if kept > 2 * lost:
        out.append(f"SGC has no trained layers between its steps, so it shows what the messages are worth: with the gate they still give {kept:.1f}% "
                   f"after {s['to']} steps. A GCN of that depth gets the same messages and reaches {lost:.1f}%: what fails there is the training of many "
                   "layers, and the gate does not change that.")
    if "nhdp-published" in loss:
        r = loss["nhdp-published"]
        out.append(f"The published n-HDP-GNN changes by {signed(r['mean'])} points from {s['from']} to {s['to']} layers"
                   + (", which is no clear difference." if r["verdict"] == "no clear difference" else "."))
    return out


def _accuracy_table(p, name: str, a: dict, label) -> list[str]:
    show = LEVEL[name][0]
    cell = {(r["arm"], r["level"]): r for r in a["accuracy"]}
    top = {x: max(r["mean"] for r in a["accuracy"] if r["level"] == x) for x in a["levels"]}
    group = {x["name"]: x["group"] for x in p["arm"]}
    rows = []
    for g, title in (("design", "*with the n-HDP gate*"), ("baseline", "*without it*")):
        rows.append([title] + [""] * len(a["levels"]))
        for arm in a["arms"]:
            if group.get(arm.replace(" b=1", "") if not arm.endswith(" parts") else arm.split(" ")[0]) != g:
                continue
            row = [label(p, arm)]
            for x in a["levels"]:
                r = cell.get((arm, x))
                text = "–" if r is None else f"{r['mean']:.1f} ± {r['ci95']:.1f}"
                row.append(f"**{text}**" if r is not None and r["mean"] == top[x] else text)
            rows.append(row)
    what = "Macro-F1 (every class counts the same)" if a["metric"] == "test_macro_f1" else "Accuracy"
    n = sorted({r["n"] for r in a["accuracy"]})
    graphs = f"{n[0]} graphs" if len(n) == 1 else f"{n[0]} to {n[-1]} graphs"
    return [f"## {what} on the test nodes, in %", "",
            f"Mean ± 95% interval over {graphs}. Bold: the highest mean of a column.", "",
            *table(["model"] + [show(x) for x in a["levels"]], rows), ""]


def scenario_readme(p, chosen, name: str, a: dict, label, n_runs: int, failures: list) -> str:
    s = next(x for x in p["scenario"] if x["name"] == name)
    show = LEVEL[name][0]
    bullets = [_gate_sentence(name, a)]
    bullets += _smoothing_sentences(p, a) if "smoothing" in a else []
    bullets += [_gain_sentence(name, a), _control_sentence(name, a), _versus_sentence(p, name, a, "best design", "**The best model with the gate**"),
                _versus_sentence(p, name, a, "nhdp", "**n-HDP-GNN, tuned,**"),
                _versus_sentence(p, name, a, "nhdp-published", "**n-HDP-GNN as published**")]
    if "cost" in a:
        bullets.append(_cost_sentence(a, failures))
    lines = [f"# {s['title']}", "", f"**{s['question']}**", "", SYNTHETIC, "",
             f"![{s['title']}: accuracy with and without the n-HDP gate, and what the gate does](figure.png)", "",
             CAPTION.get(name, CAPTION["panels"]), "", "## What came out", ""] + [f"- {b}" for b in bullets if b] + [""]
    lines += _accuracy_table(p, name, a, label)
    if a["gain"]:
        cell = {(r["network"], r["level"]): r for r in a["gain"]}
        lines += ["## What the gate adds to each network, in points", "",
                  "The network tuned with the gate minus the same network tuned without it, on the same graphs. Mean ± 95% "
                  "interval; bold: Holm-adjusted p < 0.05 over this table.", "",
                  *table(["network"] + [show(x) for x in a["levels"]],
                         [[NETWORKS[n]] + [points(cell[n, x]) if (n, x) in cell else "–" for x in a["levels"]]
                          for n in NETWORKS]), ""]
    if a.get("control"):
        cell = {(r["network"], r["level"]): r for r in a["control"]}
        lines += ["## The n-HDP gate against the cosine gate, in points", "",
                  "The control: the same network, tuned with the same search, whose edges are weighted by the cosine similarity of the "
                  "features that stage B clusters. Bold: Holm-adjusted p < 0.05 over this table.", "",
                  *table(["network"] + [show(x) for x in a["levels"]],
                         [[NETWORKS[n]] + [points(cell[n, x]) if (n, x) in cell else "–" for x in a["levels"]]
                          for n in NETWORKS]), ""]
    if a["versus"]:
        cell = {(r["who"], r["level"]): r for r in a["versus"]}
        rows = [["best model with the gate"] + [points(cell["best design", x]) for x in a["levels"]],
                ["*which is*"] + [label(p, cell["best design", x]["arm"]) for x in a["levels"]],
                ["n-HDP-GNN, tuned"] + [points(cell["nhdp", x]) if ("nhdp", x) in cell else "–" for x in a["levels"]],
                ["n-HDP-GNN, as published"] + [points(cell["nhdp-published", x]) if ("nhdp-published", x) in cell else "–"
                                               for x in a["levels"]],
                ["*compared with*"] + [label(p, cell["best design", x]["baseline"]) for x in a["levels"]]]
        lines += ["## Against the best baseline, in points", "",
                  "The best model of a group is picked by its validation accuracy, not by its test accuracy. The baselines are all "
                  "models without the n-HDP gate, the cosine-gated ones included.", "",
                  *table([""] + [show(x) for x in a["levels"]], rows), ""]
    if a["gate"]:
        g = {r["level"]: r for r in a["gate"]}
        same = name in ("depth", "labels")
        cols = a["levels"][:1] if same else [x for x in a["levels"] if x in g]
        rows = [[text] + [f"{g[x][k]:.{d}f}" for x in cols] for text, k, d in (
            ("edges inside a class, share", "homophily", 2), ("the same share, weighted by the gate", "homophily_gated", 2),
            ("mean gate of an edge inside a class", "gate_same_class", 2),
            ("mean gate of an edge between classes", "gate_cross_class", 2),
            ("chance that the first is larger than the second", "gate_auc", 2),
            ("atoms that hold 90% of the nodes", "atoms_90", 0))]
        lines += ["## The gate itself", "",
                  "The published stage B (64 atoms, full strength) against the planted truth. It uses no label."
                  + (" The graph is the same at every level." if same else ""), "",
                  *table([""] + (["all levels"] if same else [show(x) for x in cols]), rows), ""]
    if "smoothing" in a:
        lines += _smoothing_tables(p, a, label)
    if "cost" in a:
        lines += _cost_table(p, a, label)
    lines += _without_result(p, failures, label)
    lines += _files(name, n_runs, failures, extra=[f for f, k in (("gain.csv", a["gain"]), ("control.csv", a.get("control")), ("versus.csv", a["versus"]),
                                                                  ("gate.csv", a["gate"])) if k])
    return "\n".join(lines) + "\n"


def _smoothing_tables(p, a, label) -> list[str]:
    s = a["smoothing"]
    show = LEVEL["depth"][0]
    cell = {(r["network"], r["level"]): r for r in s["rescue"]}
    return ["## Over-smoothing", "",
            f"Accuracy at {s['to']} layers minus accuracy at {s['from']} layers, in points (bold: adjusted p < 0.05).", "",
            *table(["model", f"{s['from']} → {s['to']} layers"], [[label(p, r["arm"]), points(r)] for r in
                                                                  sorted(s["loss"], key=lambda r: -r["mean"])]), "",
            "The published gate (strength 1) in each network minus the same network without a gate, in points:", "",
            *table(["network"] + [show(x) for x in a["levels"]],
                   [[NETWORKS[n]] + [points(cell[n, x]) if (n, x) in cell else "–" for x in a["levels"]] for n in NETWORKS]),
            ""]


def _cost_sentence(a: dict, failures: list) -> str | None:
    cell = {(r["arm"], r["level"]): r for r in a["cost"]}
    lo, hi = min(a["levels"]), max(a["levels"])
    gb = lambda r: f"{r['peak_rss_mb'] / 1024:.1f}"  # noqa: E731
    x, y = cell.get(("appnp+gate", lo)), cell.get(("appnp+gate", hi))
    if not x or not y:
        return None
    text = (f"**Cost.** From {lo:,} to {hi:,} nodes ({hi / lo:.0f} times as many) the preparation of the gate, which runs once, takes "
            f"{y['stages_s'] / x['stages_s']:.0f} times as long ({x['stages_s']:.0f} s to {y['stages_s']:.0f} s on one core), a training epoch of APPNP "
            f"with the gate {y['epoch_s'] / x['epoch_s']:.0f} times ({x['epoch_s']:.2f} s to {y['epoch_s']:.1f} s), and the memory grows from {gb(x)} to "
            f"{gb(y)} GB.")
    whole = max((r for r in a["cost"] if r["arm"] == "nhdp-published"), key=lambda r: r["level"], default=None)
    if whole and whole["level"] < hi:
        text += f" The published n-HDP-GNN in one piece needs {gb(whole)} GB at {whole['level']:,} nodes"
        if any((f["config"]["tag"], f["failure"]["reason"]) == ("nhdp-published", "memory") for f in failures):
            text += f" and more than the 13 GB that a run may use at {hi:,}"
        parts = cell.get(("nhdp-published 8 parts", hi))
        text += f"; in 8 parts it needs {gb(parts)} GB there." if parts else "."
        aux = {(r["dataset"], r["task"]): r["epoch_s"] for r in (a.get("auxiliary") or {}).get("cost", [])}
        before = max((lv for lv in a["levels"] if lv < hi and ("nhdp-published 8 parts", lv) in cell), default=None)
        if parts and before and (f"tag+nodes={hi}", "without") in aux:
            text += (f" An epoch takes {parts['epoch_s']:.0f} s there, {parts['epoch_s'] / cell['nhdp-published 8 parts', before]['epoch_s']:.0f} times as "
                     f"long as on {before:,} nodes, because the network also scores every node against every community of the graph; without this "
                     f"[auxiliary task](../auxiliary/README.md) it takes {aux[f'tag+nodes={hi}', 'without']:.0f} s.")
    return text


def _without_result(p, failures: list, label) -> list[str]:
    """The runs that gave no result, by model and graph."""
    if not failures:
        return []
    why = {"memory": "more memory than a run may use", "time": "longer than a run may take", "diverged": "the loss became NaN"}
    n = Counter((f["config"]["tag"], f["config"]["dataset"], f["failure"]["reason"]) for f in failures)
    return ["## Runs without a result", "", *[f"- {label(p, arm)} on `{graph}`: {count_words(k, 'run')}, {why.get(reason, reason)}"
                                              for (arm, graph, reason), k in sorted(n.items())], ""]


def _cost_table(p, a, label) -> list[str]:
    show = LEVEL["scale"][0]
    cell = {(r["arm"], r["level"]): r for r in a["cost"]}
    arms = [x for x in a["arms"] if any((x, lv) in cell for lv in a["levels"])]
    out = ["## Time and memory", "", "One core of a GitHub runner. Seconds per training epoch, seconds for the stages before "
                                     "training (drawing the graph is not counted), and the peak memory of the process.", ""]
    for title, k, f in (("seconds per epoch", "epoch_s", "{:.2f}"), ("stages A and B, seconds", "stages_s", "{:.0f}"),
                        ("peak memory, GB", "peak_rss_mb", None)):
        rows = [[label(p, x)] + ["–" if (x, lv) not in cell else
                                 (f.format(cell[x, lv][k]) if f else f"{cell[x, lv][k] / 1024:.1f}") for lv in a["levels"]]
                for x in arms]
        out += [f"*{title}*", "", *table(["model"] + [show(x) for x in a["levels"]], rows), ""]
    return out


def _files(name: str, n_runs: int, failures: list, extra=()) -> list[str]:
    out = ["## Files", "", f"- `runs.jsonl.gz`: {count_words(n_runs, 'run')}, one JSON object per line (settings, seeds, "
                           "scores, timings, the graph's SHA-256, versions, CPU)",
           "- `accuracy.csv`: every mean, its interval and the single graphs",
           *[f"- `{f}`: the table above with p-values" for f in extra],
           "- `graphs.csv`: the graphs of these runs and their SHA-256; `python -m nhdp_gnn.tag <graph> --seed <seed>` "
           "draws any of them again"]
    if failures:
        n = Counter(f["failure"]["reason"] for f in failures)
        out.append(f"- `failures.jsonl.gz`: {count_words(len(failures), 'run')} without a result ("
                   + ", ".join(f"{k} {v}" for k, v in sorted(n.items())) + "); they are missing from the means above")
    return out


# ----------------------------------------------------------------------------- the other artifacts
GRAPH_TEXT = {"tag": "reference graph"}


def graph_text(d: str, labels: int = 20) -> str:
    if d == "tag":
        return "reference graph" if labels == 20 else f"{labels} label{'s' if labels != 1 else ''} per class"
    knob, _, v = d.partition("+")[2].partition("=")
    return {"noise": lambda x: f"{100 * x:.0f}% random edges", "a0": lambda x: f"mixed communities, a0 = {x:g}",
            "words": lambda x: f"{x:g} words per document", "community_size": lambda x: f"communities of {x:g} nodes",
            "topics_per_class": lambda x: f"{10 * x:g} topics", "imbalance": lambda x: f"classes {x:g} : 1"}[knob](float(v))


def probe_readme(p, a: dict, n_runs: int, failures: list) -> str:
    gain = {(r["dataset"], r["labels"], r["gate"], r["what"]): r for r in a["gain"]}
    ref = {w: gain["tag", 20, "n-HDP", w] for w in ("best", "64 steps")}
    lou = gain["tag", 20, "Louvain", "64 steps"]
    grid = next(g for g in a["grids"] if (g["dataset"], g["labels"], g["gate"]) == ("tag", 20, "n-HDP"))
    mine = [r for r in a["gain"] if r["gate"] == "n-HDP"]
    best, deep = ([r for r in mine if r["what"] == w] for w in ("best", "64 steps"))
    n_best, n_deep = (Counter(r["verdict"] for r in x) for x in (best, deep))
    ag = {(r["dataset"], r["labels"], r["other"], r["what"]): r for r in a["against"]}
    others = [v["name"] for v in p["probe"]["variant"] if v["name"] != "n-HDP"]
    lines = [f"# {p['probe']['title']}", "", f"**{p['probe']['question']}**", "", SYNTHETIC, "",
             "Nothing is trained here except a linear classifier on the labelled nodes. The features are propagated 1 to 64 "
             "times with the article's operator, P_ij = Â_ij · w_ij with w_ij = (1 − b) + b⟨π_i, π_j⟩, so every difference is a "
             "difference between operators ([nhdp_gnn/tagprobe.py](../../../nhdp_gnn/tagprobe.py)).", "",
             "![The gate without a network: accuracy over steps and strength](figure.png)", "", CAPTION["probe"], "", "## What came out", "",
             f"- **After 64 steps** on the reference graph, plain propagation gives {ref['64 steps']['without']:.1f}%, a hard "
             f"Louvain gate {lou['with']:.1f}% and the n-HDP gate {ref['64 steps']['with']:.1f}% "
             f"({signed(ref['64 steps']['mean'])} points against no gate).",
             f"- **Across {len(deep)} graph and label settings** the published gate is better than no gate after 64 steps in "
             f"{n_deep['better']}, worse in {n_deep['worse']}, not clearly different in {n_deep['no clear difference']}.",
             f"- **At its best depth.** With strength and number of steps picked on the validation nodes, the gated operator "
             f"gives {ref['best']['with']:.1f}% on the reference graph and the plain one {ref['best']['without']:.1f}% "
             f"({signed(ref['best']['mean'])} points). Over all settings the gate is better in {n_best['better']} of "
             f"{len(best)}, worse in {n_best['worse']}, not clearly different in {n_best['no clear difference']}.",
             f"- **There is room above.** An operator that keeps exactly the edges inside a class would reach "
             f"{max(grid['oracle']):.1f}%.", ""]
    keys = sorted({(r["dataset"], r["labels"]) for r in best}, key=lambda k: _graph_order(p, *k))
    cell = {(r["dataset"], r["labels"], r["what"]): r for r in mine}
    lines += ["## The n-HDP gate against no gate", "",
              "Accuracy in %, difference in points with its 95% interval; bold: Holm-adjusted p < 0.05. *Best*: strength and "
              "steps picked on the validation nodes. *64 steps*: the published gate, strength 1.", "",
              *table(["graph", "best, no gate", "best, n-HDP gate", "difference", "64 steps, no gate", "64 steps, n-HDP gate",
                      "difference"],
                     [[graph_text(*k)] + [x for w in ("best", "64 steps") for x in (
                         f"{cell[*k, w]['without']:.1f}", f"{cell[*k, w]['with']:.1f}", points(cell[*k, w]))] for k in keys]), "",
              "## The n-HDP gate against other gates", "",
              "Points by which the n-HDP gate is above the other gate, each at its best strength and depth. *HDP* leaves out the "
              "super-communities, *from DP* starts stage B from the clusters of a plain Dirichlet-process fit.", "",
              *table(["graph"] + others, [[graph_text(*k)] + [points(ag[*k, o, "best"]) if (*k, o, "best") in ag else "–"
                                                              for o in others] for k in keys]), "",
              "The same after 64 steps at full strength:", "",
              *table(["graph"] + others, [[graph_text(*k)] + [points(ag[*k, o, "64 steps"]) if (*k, o, "64 steps") in ag else "–"
                                                              for o in others] for k in keys]), ""]
    lines += ["## Files", "", f"- `runs.jsonl.gz`: {count_words(n_runs, 'run')}, each with the whole grid of 6 strengths and 7 "
                              "numbers of steps",
              "- `accuracy.csv`: the mean of every point of the grids", "- `gain.csv`, `against.csv`: the comparisons with p-values",
              "- `graphs.csv`: the graphs and their SHA-256"]
    return "\n".join(lines) + "\n"


def _graph_order(p, d: str, labels: int):
    if d == "tag":
        return (0, labels) if labels == 20 else (2, labels)
    names = [x["knob"] for x in p["scenario"] if "knob" in x]
    knob, _, v = d.partition("+")[2].partition("=")
    return (1, names.index(knob), float(v))


def design_readme(p, a: dict, n_runs: int, failures: list) -> str:
    graphs = p["design"]["graphs"]
    cell = {(r["variant"], r["dataset"]): r for r in a["against"]}
    acc = {(r["variant"], r["dataset"]): r for r in a["accuracy"]}
    bullets = []
    for d in graphs:
        rows = [r for r in a["against"] if r["dataset"] == d]
        up = sorted([r for r in rows if r["verdict"] == "better"], key=lambda r: -r["mean"])
        down = sorted([r for r in rows if r["verdict"] == "worse"], key=lambda r: r["mean"])
        where = "On the reference graph" if d == "tag" else f"With {graph_text(d)}"
        names = lambda x: listing([f"{r['label']} ({signed(r['mean'])})" for r in x])  # noqa: E731
        bullets.append(f"**{where}** the published design reaches {acc['full', d]['mean']:.1f}%. "
                       + (f"Better than it: {names(up)}. " if up else "No variant is better. ")
                       + (f"Worse: {names(down)}." if down else "No variant is worse."))
    rows = [[v["label"]] + [x for d in graphs for x in (f"{acc[v['name'], d]['mean']:.1f} ± {acc[v['name'], d]['ci95']:.1f}",
                                                        "" if v["name"] == "full" else points(cell[v["name"], d]))]
            for v in p["design"]["variant"] if all((v["name"], d) in acc for d in graphs)]
    lines = [f"# {p['design']['title']}", "", f"**{p['design']['question']}**", "", SYNTHETIC, "",
             "![Every variant against the published design](figure.png)", "", CAPTION["design"], "", "## What came out", "",
             *[f"- {b}" for b in bullets], "", "## Every variant", "",
             "One change at a time, everything else as published (2 layers, 4 heads, 64 atoms, no tuning). Accuracy in %, "
             "difference to the published design in points, both with 95% intervals over ten graphs; bold: Holm-adjusted "
             "p < 0.05.", "",
             *table(["variant"] + [x for d in graphs for x in (graph_text(d), "difference")], rows), "",
             "## Files", "", f"- `runs.jsonl.gz`: {count_words(n_runs, 'run')}",
             "- `accuracy.csv`, `against.csv`: the table above with p-values", "- `graphs.csv`: the graphs and their SHA-256"]
    return "\n".join(lines) + "\n"


def tuning_readme(p, chosen, a: dict, n_runs: int, failures: list) -> str:
    label = {x["name"]: x["label"] for x in p["arm"]}
    knobs = {x["name"]: x.get("knobs", []) for x in p["arm"]}
    trials = int(p["tuning"]["trials"])
    cell = {(g["network"], g["depth"]): g for g in a["groups"]}
    depths = p["tuning"]["depth"]
    deep, shallow = [r for r in a["rows"] if r["depth"] >= 8], [r for r in a["rows"] if r["depth"] < 8]
    bullets = [f"**Same settings, with and without the gate.** At {depths[2]} and {depths[3]} layers the gate gives the higher validation "
               f"accuracy in {sum(r['mean'] > 0 for r in deep)} of {len(deep)} pairs, at {depths[0]} and {depths[1]} layers in "
               f"{sum(r['mean'] > 0 for r in shallow)} of {len(shallow)}.",
               "**The strength that won.** The search picked a gate strength of "
               + listing([f"{chosen[k]['settings']['gate_strength']:g} for {v}" for k, v in
                          [(f"{n}+gate", NETWORKS[n]) for n in NETWORKS] + [("nhdp", "n-HDP-GNN")]]) + " (1 is the published gate)."]
    show = lambda v: ("yes" if v else "no") if isinstance(v, bool) else f"{v:.3g}" if isinstance(v, float) else str(v)  # noqa: E731
    rows = [[label[n], f"{100 * c['val']:.1f}", str(c["trial"]), ", ".join(
        f"{k.replace('_', ' ')} {show(v)}" for k, v in c["settings"].items() if k == "depth" or k in knobs[n])] for n, c in chosen.items()]
    lines = ["# The hyper-parameter search", "", "**Which settings does each model run with, and does the gate depend on them?**", "", SYNTHETIC, "",
             f"Every model got {trials} trials on two graphs that are used nowhere else (seeds {listing([str(x) for x in p['seeds']['tuning']])}). A trial "
             "gives all models the same value of the settings they share, so SGC, APPNP, GCN and GCNII exist with and without the gate "
             "at every trial.", "", "![Every trial with the gate against the same trial without it](figure.png)", "", CAPTION["tuning"], "", "## What came out", "",
             *[f"- {b}" for b in bullets], "", "## Trials in which the gate gives the higher validation accuracy", "",
             "Number of trials, and the median difference in points.", "",
             *table(["network"] + [f"{d} layers" for d in depths],
                    [[NETWORKS[n]] + [f"{cell[n, d]['higher']} of {cell[n, d]['trials']} ({signed(cell[n, d]['median'])})" if (n, d) in cell
                                      else "–" for d in depths] for n in NETWORKS]), "",
             "## The chosen settings", "", "The trial with the highest mean validation accuracy. All other settings are the defaults.", "",
             *table(["model", "validation accuracy, %", "trial", "settings"], rows), "",
             "## Files", "", f"- `runs.jsonl.gz`: {count_words(n_runs, 'run')}", "- `accuracy.csv`: the pairs of trials", "- `by_depth.csv`: the first table",
             "- `graphs.csv`: the two graphs and their SHA-256"]
    if failures:
        lines.append(f"- `failures.jsonl.gz`: {count_words(len(failures), 'run')} without a result; a trial needs both graphs to be chosen")
    return "\n".join(lines) + "\n"


def auxiliary_readme(p, a: dict, n_runs: int, failures: list) -> str:
    x, first = p["auxiliary"], p["design"]["graphs"]
    diff, cost = {r["dataset"]: r for r in a["against"]}, {(r["dataset"], r["task"]): r for r in a["cost"]}
    nodes = lambda d: int(d.split("=")[1])  # noqa: E731
    title = lambda d: graph_text(d) if d in first else f"{nodes(d):,} nodes, 8 parts"  # noqa: E731
    large = [d for d in diff if d not in first]
    gb = lambda r: f"{r['peak_rss_mb'] / 1024:.1f}"  # noqa: E731
    clear = [title(r["dataset"]) for r in a["against"] if r["verdict"] != "no clear difference"]
    bullets = ["**What it is worth.** Without the task the accuracy changes by "
               + listing([f"{points(diff[d])} points " + ("on the reference graph" if d == "tag" else f"with {graph_text(d)}") for d in first if d in diff])
               + (f", and by {span([diff[d] for d in large])} on larger graphs in 8 parts" if large else "") + ". "
               + ("None of these differences is clear." if not clear else "Clear differences: " + listing(clear) + ".")
               + "".join(f" The {signed(r['mean'])} points {'on the reference graph' if r['dataset'] == 'tag' else 'on ' + title(r['dataset'])} come nearest to it, with "
                         f"p = {r['p_t']:.2f} alone and {r['p_holm']:.2f} after the correction for {len(a['against'])} comparisons."
                         for r in a["against"] if r["p_t"] < 0.05 and r["verdict"] == "no clear difference")]
    both = [d for d in large if (d, "with") in cost and (d, "without") in cost]
    if both:
        d = max(both, key=nodes)
        w, o = cost[d, "with"], cost[d, "without"]
        text = (f"**What it costs.** On {nodes(d):,} nodes an epoch takes {w['epoch_s']:.1f} s with the task and {o['epoch_s']:.1f} s without it, and a run "
                f"needs {gb(w)} and {gb(o)} GB.")
        if len(both) > 1:
            e = sorted(both, key=nodes)[-2]
            text += (f" From {nodes(e):,} to {nodes(d):,} nodes ({nodes(d) / nodes(e):g} times as many) an epoch becomes "
                     f"{w['epoch_s'] / cost[e, 'with']['epoch_s']:.1f} times as long with the task and {o['epoch_s'] / cost[e, 'without']['epoch_s']:.1f} times without it.")
        bullets.append(text)
    bullets.append("**How to leave it out.** `aux_weight = 0`. The distributed runs of [machines](../machines/README.md) always do, because their communities "
                   "are numbered on each machine by itself.")
    body = [[title(d), *(f"{cost[d, t]['test']:.1f}" if (d, t) in cost else "–" for t in ("with", "without")), points(diff[d]) if d in diff else "–",
             *(f"{cost[d, t]['epoch_s']:.2f}" if (d, t) in cost else "–" for t in ("with", "without")),
             *(gb(cost[d, t]) if (d, t) in cost else "–" for t in ("with", "without"))]
            for d in [*first, *(f"tag+nodes={n}" for n in x["sizes"])] if (d, "with") in cost or (d, "without") in cost]
    lines = [f"# {x['title']}", "", f"**{x['question']}**", "", SYNTHETIC, "",
             "The published network is also trained to predict the Louvain community of every node (weight 0.01 in the loss). For that it scores every "
             "node against every community of the graph in every epoch, and both numbers grow with the graph. *Added on 24 December 2026, after the "
             "first results; the runs with the task are those of [design](../design/README.md) and [scale](../scale/README.md).*", "",
             "![Seconds per epoch and accuracy with and without the auxiliary task](figure.png)", "", CAPTION["auxiliary"], "", "## What came out", "",
             *[f"- {b}" for b in bullets], "", "## With and without the task", "",
             "Accuracy in % and its difference in points (without minus with, 95% interval; bold: Holm-adjusted p < 0.05), seconds per epoch, and the peak "
             "memory in GB.", "",
             *table(["graph", "with", "without", "difference", "s per epoch, with", "without", "GB, with", "without"], body), "",
             *_without_result(p, failures, lambda p, arm: "n-HDP-GNN without the auxiliary task"),
             "## Files", "", f"- `runs.jsonl.gz`: {count_words(n_runs, 'run')} without the task", "- `against.csv`: the differences with p-values",
             "- `cost.csv`: accuracy, time and memory with and without the task", "- `graphs.csv`: the graphs and their SHA-256"]
    return "\n".join(lines) + "\n"


def machines_readme(p, a: dict, n_runs: int, failures: list) -> str:
    rows = {(r["arm"], r["partition"], r["parts"]): r for r in a["rows"]}
    arms, parts, most = [x["name"] for x in p["machines"]["arms"]], p["machines"]["parts"], max(p["machines"]["parts"])
    base = p["machines"]["baseline"]
    cut = {q: rows[arms[0], q, most]["cut_share"] for q in ("community", "random") if (arms[0], q, most) in rows}
    pretty = lambda n: tag_name(p, n)  # noqa: E731
    bullets = []
    if len(cut) == 2:
        bullets.append(f"**The split decides.** On {most} machines the community-aware split cuts {100 * cut['community']:.0f}% of "
                       f"the edges, a random split {100 * cut['random']:.0f}%.")
    keep = [r for (n, q, k), r in rows.items() if q == "community" and k == most and n.endswith("drop")]
    if keep:
        clear = [pretty(r["arm"]).replace(", cut edges dropped", "") for r in keep if r["vs_one_verdict"] != "no clear difference"]
        bullets.append(f"**Dropping the cut edges** on {most} machines (community-aware split) changes the accuracy, against the same code on one "
                       "machine, by " + listing([f"{signed(r['vs_one_mean'])} points in {pretty(r['arm']).replace(', cut edges dropped', '')}" for r in keep]) + ". "
                       + ("None of these differences is clear." if not clear else f"Clear: {listing(clear)}."))
    h, g = rows.get(("gcnii halo", "community", most)), rows.get(("gcnii+gate drop", "community", most))
    if h and g:
        bullets.append(f"**Traffic.** GCNII that exchanges the cut edges sends {h['kib_per_step']:,.0f} KiB per machine and step on "
                       f"{most} machines; GCNII with the gate, which drops them, sends {g['kib_per_step']:,.0f} KiB "
                       f"({h['kib_per_step'] / g['kib_per_step']:.0f} times less).")
    d = {(r["arm"], r["parts"]): r for r in a["drop_vs_halo"]}
    best = [d.get((f"{n}+gate drop", most)) for n in ("gcn", "gcnii")]
    if all(best):
        bullets.append(f"**Gate and no exchange against exchange and no gate** on {most} machines: "
                       + listing([f"{NETWORKS[r['network']]} {signed(r['mean'])} points"
                                  + (" (no clear difference)" if r["verdict"] == "no clear difference" else "") for r in best]) + ".")
    lines = [f"# {p['machines']['title']}", "", f"**{p['machines']['question']}**", "", SYNTHETIC, "",
             "Every run is a real distributed run of 1 to 14 processes on one computer (`nhdp_gnn.distributed`), so accuracy and "
             "bytes are measured; times are not reported, because the processes share four cores. *drop*: edges between machines "
             "are not used. *halo*: the states at their ends are exchanged at every layer.", "",
             "Because of the small parts, all runs here, those on one machine too, use layer normalisation and leave out the "
             "[auxiliary task](../auxiliary/README.md) of n-HDP-GNN. So its accuracy on one machine is not the one of "
             "[reference](../reference/README.md). The other networks have neither.", "",
             "![Accuracy and traffic on 2 to 14 machines](figure.png)", "", CAPTION["machines"], "", "## What came out", "", *[f"- {b}" for b in bullets], "",
             "## Accuracy in %, graph split by its communities", "",
             *table(["model"] + [f"{k} machine{'s' if k > 1 else ''}" for k in (base, *parts)] + [f"{most} machines, random split"],
                    [[pretty(n)] + [f"{rows[n, 'community', k]['test']:.1f} ± {rows[n, 'community', k]['ci95']:.1f}"
                                    if (n, "community", k) in rows else "–" for k in (base, *parts)]
                     + [f"{rows[n, 'random', most]['test']:.1f} ± {rows[n, 'random', most]['ci95']:.1f}"
                        if (n, "random", most) in rows else "–"] for n in arms]), "",
             "## KiB that a machine sends per training step", "",
             *table(["model"] + [f"{k} machines" for k in parts],
                    [[pretty(n)] + [f"{rows[n, 'community', k]['kib_per_step']:,.0f}" if (n, "community", k) in rows else "–"
                                    for k in parts] for n in arms]), "",
             "## Files", "", f"- `runs.jsonl.gz`: {count_words(n_runs, 'run')}",
             "- `accuracy.csv`: accuracy, difference to one machine with p-values, cut edges and bytes",
             "- `drop_vs_halo.csv`: dropping against exchanging the cut edges, with p-values",
             "- `graphs.csv`: the graphs and their SHA-256"]
    return "\n".join(lines) + "\n"


def tag_name(p, name: str) -> str:
    a = next(x for x in p["machines"]["arms"] if x["name"] == name)
    return next(x["label"] for x in p["arm"] if x["name"] == a["arm"]) + (", cut edges exchanged" if a["cut_edges"] == "halo"
                                                                          else ", cut edges dropped")


REAL = {"cora": "Cora", "citeseer": "CiteSeer", "pubmed": "PubMed", "photo": "Photo"}


def real_readme(p, a: dict, n_runs: int, failures: list) -> str:
    r = p["real"]
    cell = {(x["network"], x["strength"], x["dataset"], x["depth"]): x for x in a["gain"]}
    acc = {(x["arm"], x["dataset"], x["depth"]): x for x in a["accuracy"]}
    alone = {(x["dataset"], x["gate"], x["what"]): x for x in a["alone"]}
    noise = {(x["dataset"], x["share"], x["network"], x["pair"]): x for x in a["noise"]}
    noisy = {(x["dataset"], x["gate"], x["what"]): x for x in a["noise_alone"]}
    shares = r["noise"]["shares"]
    bullets = []
    if alone:
        lo, hi = (f(alone[d, "n-HDP", "best"]["gate_auc"] for d in r["datasets"]) for f in (min, max))
        bullets.append(f"**The gate hardly separates these classes.** The chance that an edge inside a class has a larger gate than an edge "
                       f"between two classes is {lo:.2f} to {hi:.2f}, where 0.5 is guessing "
                       f"([synthetic reference graph](../reference/README.md): 0.85). These graphs are also clean: "
                       + listing([f"{100 * alone[d, 'n-HDP', 'best']['homophily']:.0f}% of the edges of {REAL[d]}" for d in r["datasets"]])
                       + " stay inside a class.")
        rows = [alone[d, "n-HDP", "best"] for d in r["datasets"]]
        bullets.append("**So the gate alone changes little** at its best strength and depth: "
                       + listing([f"{signed(x['mean'])} points on {REAL[x['dataset']]}" for x in rows]) + ". After 64 steps at full strength: "
                       + listing([f"{signed(alone[d, 'n-HDP', '64 steps']['mean'])} on {REAL[d]}" for d in r["datasets"]]) + ".")
    for b in r["strengths"]:
        rows = [x for x in a["gain"] if x["strength"] == b]
        n = Counter(x["verdict"] for x in rows)
        parts = [f"{signed(sum(v) / len(v))} at {k} layers" for k in r["depths"] if (v := [x["mean"] for x in rows if x["depth"] == k])]
        if rows:
            bullets.append(f"**In trained networks, strength {b:g}{' (as published)' if b == 1 else ''},** the gate is better than no gate in "
                           f"{n['better']} of {len(rows)} comparisons, worse in {n['worse']}, not clearly different in "
                           f"{n['no clear difference']}. Mean difference in points: {listing(parts)}.")
    if noise:
        g, c = ([x for x in a["noise"] if x["pair"] == k] for k in ("gate - none", "gate - cosine"))
        n, m = Counter(x["verdict"] for x in g), Counter(x["verdict"] for x in c)
        parts = [f"{signed(sum(v) / len(v))} at {100 * s:.0f}%" for s in shares if (v := [x["mean"] for x in g if x["share"] == s])]
        bullets.append(f"**Real documents, noisy edges.** When random edges are added, the gate (strength {r['noise']['strength']:g}, not tuned) is "
                       f"better than no gate in {n['better']} of {len(g)} comparisons and worse in {n['worse']}. Mean difference in points: "
                       f"{listing(parts)} random edges. Against the cosine gate it is better in {m['better']} and worse in {m['worse']} of {len(c)}.")
    lines = [f"# {r['title']}", "", f"**{r['question']}**", "",
             "*Real data: the four graphs of the article, public Planetoid splits (Photo: 20 labels per class), with the settings of "
             "[results/table3_semi](../../../results/table3_semi/README.md) and no tuning.*", "",
             "![The gate in four networks on four real graphs, clean and with random edges](figure.png)", "", CAPTION["real"], "", "## What came out", "",
             *[f"- {b}" for b in bullets], ""]
    for b in r["strengths"]:
        lines += [f"## Clean graphs, strength {b:g}{' (the published gate)' if b == 1 else ''}: difference to no gate, in points", "",
                  "Mean ± 95% interval over five seeds; bold: Holm-adjusted p < 0.05 over both strengths.", "",
                  *table(["graph", "layers"] + [NETWORKS[m] for m in r["models"]],
                         [[REAL[d], str(k)] + [points(cell[m, b, d, k]) if (m, b, d, k) in cell else "–" for m in r["models"]]
                          for d in r["datasets"] for k in r["depths"]]), ""]
    if noise:
        for pair, title, note in (("gate - none", "the n-HDP gate against no gate", ""), ("cosine - none", "the cosine gate against no gate", ""),
                                  ("gate - cosine", "the n-HDP gate against the cosine gate", "")):
            lines += [f"## Noisy edges: {title}, in points", "",
                      f"Random edges are added until they make up the given share. {r['noise']['depth']} layers, strength {r['noise']['strength']:g} for "
                      "both gates, five seeds; bold: Holm-adjusted p < 0.05 over the three tables.", "",
                      *table(["graph", "random edges"] + [NETWORKS[m] for m in r["models"]],
                             [[REAL[d], f"{100 * s:.0f}%"] + [points(noise[d, s, m, pair]) if (d, s, m, pair) in noise else "–" for m in r["models"]]
                              for d in r["datasets"] for s in shares]), ""]
    if alone:
        names = [v["name"] for v in r["probe"]["variant"]]
        lines += ["## The gate alone, with other settings of stage B (exploratory)", "",
                  "Difference to no gate in points, no trained network, ten seeds. *Best*: strength and steps picked on the validation nodes; "
                  "*64 steps*: full strength. In brackets the chance that an edge inside a class has the larger gate.", "",
                  *table(["gate"] + [f"{REAL[d]}, {w}" for d in r["datasets"] for w in ("best", "64 steps")],
                         [[n] + [(points(alone[d, n, w]) + (f" ({alone[d, n, w]['gate_auc']:.2f})" if w == "best" else "")) if (d, n, w) in alone else "–"
                                 for d in r["datasets"] for w in ("best", "64 steps")] for n in names]), ""]
    if noisy:
        lines += ["## The gate alone on noisy edges", "", "Difference to no gate in points at the best strength and depth; in brackets as above.", "",
                  *table(["graph", "random edges"] + r["noise"]["probe_gates"],
                         [[REAL[d], f"{100 * s:.0f}%"] + [f"{points(noisy[f'{d}+noise={s:g}', g, 'best'])} ({noisy[f'{d}+noise={s:g}', g, 'best']['gate_auc']:.2f})"
                                                        if (f"{d}+noise={s:g}", g, "best") in noisy else "–" for g in r["noise"]["probe_gates"]]
                          for d in r["datasets"] for s in shares]), ""]
    lines += ["## Accuracy without a gate on the clean graphs, in %", "",
              *table(["graph", "layers"] + [NETWORKS[m] for m in r["models"]],
                     [[REAL[d], str(k)] + [f"{acc[m, d, k]['mean']:.1f} ± {acc[m, d, k]['ci95']:.1f}" if (m, d, k) in acc else "–"
                                           for m in r["models"]] for d in r["datasets"] for k in r["depths"]]), "",
              "## Files", "", f"- `runs.jsonl.gz`: {count_words(n_runs, 'run')} of four sweeps",
              "- `accuracy.csv`, `gain.csv`: trained networks on the clean graphs", "- `noise.csv`: trained networks on the noisy graphs",
              "- `alone.csv`, `noise_alone.csv`: the gate without a trained network"]
    if failures:
        lines.append(f"- `failures.jsonl.gz`: {count_words(len(failures), 'run')} without a result")
    return "\n".join(lines) + "\n"


def calibration_readme(p, records) -> str:
    """The runs that set the difficulty of the reference graph, next to the published values they aim at."""
    from nhdp_gnn.tag import parse_name

    mean = lambda v: sum(v) / len(v)  # noqa: E731
    share = {d: parse_name(d).on_topic for d in p["calibration"]["datasets"]}
    score = {(d, m): mean([100 * r["test"] for r in records if (r["config"]["dataset"], r["config"]["model"]) == (d, m)])
             for d in share for m in p["calibration"]["models"]}
    rows = [[f"{100 * v:.0f}%" + (" (chosen)" if d == "tag" else "")] + [f"{score[d, m]:.1f}" for m in ("mlp", "gcn")] for d, v in share.items()]
    seeds = listing([str(x) for x in p["seeds"]["calibration"]])
    return "\n".join([
        "# How difficult the reference graph is", "", "**How strongly must the documents point to their topics, so that the graph is as difficult as the "
        "citation graphs?**", "", SYNTHETIC, "",
        f"Two models that do not contain the method were trained on graphs that are used nowhere else (seeds {seeds}): a perceptron on the text "
        "alone and a 2-layer GCN, with 20 labels per class. The targets are the means over CiteSeer, Cora and PubMed in Table 3 of Kipf and Welling, "
        "[*Semi-Supervised Classification with Graph Convolutional Networks*](https://arxiv.org/abs/1609.02907) (ICLR 2017).", "",
        "Test accuracy in %, mean over three graphs:", "",
        *table(["words that come from the topic", "perceptron", "2-layer GCN"], rows + [["*the three citation graphs*", "57.7", "76.9"]]), "",
        "## Files", "", f"- `runs.jsonl.gz`: {count_words(len(records), 'run')}", "- `graphs.csv`: the graphs and their SHA-256"]) + "\n"


def development_readme(p, records) -> str:
    """The gates on the two tuning graphs: what was known before the protocol was fixed."""
    mean = lambda v: sum(v) / len(v)  # noqa: E731
    rows = []
    for d in dict.fromkeys(r["config"]["dataset"] for r in records):
        here = [r for r in records if r["config"]["dataset"] == d]
        rows.append([graph_text(d), "none", f"{100 * mean([r['planted']['homophily'] for r in here]):.0f}%",
                     f"{100 * mean([r['probe']['plain']['test'] for r in here]):.1f}", f"{100 * mean([r['probe']['test'][0][-1] for r in here]):.1f}"])
        for v in p["probe"]["variant"]:
            x = [r for r in here if r["config"]["tag"] == v["name"]]
            if x:
                rows.append([graph_text(d), v["name"], f"{100 * mean([r['planted']['homophily_gated'] for r in x]):.0f}%",
                             f"{100 * mean([r['probe']['gated']['test'] for r in x]):.1f}", f"{100 * mean([r['probe']['test'][-1][-1] for r in x]):.1f}"])
    return "\n".join([
        "# What was known before the protocol was fixed", "", "**Which gates were looked at before the final runs, and on which graphs?**", "", SYNTHETIC, "",
        f"Two graphs of each kind (seeds {listing([str(x) for x in p['seeds']['tuning']])}) served for development and for the "
        "[hyper-parameter search](../tuning/README.md); no other comparison uses them. The gates work without a network here, as in "
        "[probe](../probe/README.md). The cosine gate came later, with the control ([docs/TAG.md](../../../docs/TAG.md), section 5).", "",
        "Test accuracy in %, mean over two graphs. *Best*: strength and steps picked on the validation nodes. *64 steps*: full strength. *Inside a class*: "
        "the share of the message weight on edges inside a class.", "",
        *table(["graph", "gate", "inside a class", "best", "64 steps"], rows), "",
        "## Files", "", f"- `runs.jsonl.gz`: {count_words(len(records), 'run')}, each with the whole grid of strengths and steps",
        "- `graphs.csv`: the graphs and their SHA-256"]) + "\n"


def readme(p, chosen, name: str, done: dict) -> str:
    from tag_artifacts import failures_of, label, runs_of

    args = (len(runs_of(name)), failures_of(name))
    special = {"probe": probe_readme, "design": design_readme, "auxiliary": auxiliary_readme, "machines": machines_readme, "real": real_readme}
    if name == "tuning":
        return tuning_readme(p, chosen, done[name], *args)
    if name in special:
        return special[name](p, done[name], *args)
    return scenario_readme(p, chosen, name, done[name], label, *args)


# ----------------------------------------------------------------------------- the index
def index(p, chosen, done: dict) -> str:
    from tag_artifacts import failures_of, runs_of, sweeps_of

    names = [n for n in sweeps_of(p) if runs_of(n)]
    total, failed = sum(len(runs_of(n)) for n in names), sum(len(failures_of(n)) for n in names)
    graphs = {(r["planted"]["sha256"]) for n in names for r in runs_of(n) if (r.get("planted") or {}).get("sha256")}
    title = {s["name"]: s["title"] for s in p["scenario"]} | {k: p[k]["title"] for k in ("probe", "design", "auxiliary", "machines", "real")}
    title["tuning"] = "The hyper-parameter search"
    rows = []
    for n in ["probe"] + [s["name"] for s in p["scenario"]] + ["machines", "design", "auxiliary", "tuning", "real"]:
        if n not in done:
            continue
        a = done[n]
        gain = a.get("gain", []) if n != "probe" else [r for r in a["gain"] if r["gate"] == "n-HDP" and r["what"] == "best"]
        c = Counter(r["verdict"] for r in gain)
        ctl = {"probe": lambda: [r for r in a["against"] if r["other"] == "cosine" and r["what"] == "best"],
               "real": lambda: [r for r in a["noise"] if r["pair"] == "gate - cosine"]}.get(n, lambda: a.get("control") or [])()
        t = Counter(r["verdict"] for r in ctl)
        v = [r for r in a.get("versus", []) if r["who"] == "best design"]
        w = Counter(r["verdict"] for r in v)
        rows.append([f"[{title[n]}]({n}/README.md)", f"{len(runs_of(n)):,}",
                     f"{c['better']} / {c['no clear difference']} / {c['worse']}" if gain else "",
                     f"{t['better']} / {t['no clear difference']} / {t['worse']}" if ctl else "",
                     f"{w['better']} / {w['no clear difference']} / {w['worse']}" if v else "",
                     f"{signed(min(r['mean'] for r in v))} to {signed(max(r['mean'] for r in v))}" if len(v) > 1 else
                     (signed(v[0]["mean"]) if v else "")])
    pool = pooled(p, done)
    g, v = pool["gain"], [r for r in pool["versus"] if r["who"] == "best design"]
    lines = ["# Large synthetic text-attributed graphs: the artifacts", "",
             f"{total:,} runs on {len(graphs):,} different graphs of up to 500,000 synthetic documents. Each folder holds one scenario: "
             "its runs, tables, comparisons, a figure and a graph to look at.", "",
             "*The documents and labels are synthetic, the results are measured. [docs/TAG.md](../../docs/TAG.md) says how the graphs are "
             "drawn, how the study was planned, and which rules were fixed before the runs.*", "",
             "![All comparisons of the study at a glance](overview.png)", "", "## All scenarios", "",
             "Counts are *better / no clear difference / worse* (Holm-adjusted p < 0.05 inside each scenario).", "",
             *table(["scenario", "runs", "the gate against no gate, same network", "the gate against the cosine gate", "best model with the gate against the best without",
                     "range of that difference, points"], rows), "",
             f"Over all scenarios with trained networks, a tuned network with the gate is {tally(g)}, than the same network without it. The "
             f"best model with the gate is {tally(v, 'settings')}, than the best model without it. The reference graph is a level of most "
             "scenarios and counts once here.", ""]
    if failed:
        lines += [f"{count_words(failed, 'run')} gave no result; the folders list them by reason.", ""]
    if early := [n for n in ("calibration", "development") if runs_of(n)]:
        lines += ["Before the protocol was fixed: " + listing([f"[{n}]({n}/README.md) ({len(runs_of(n))} runs)" for n in early]) + ".", ""]
    lines += ["## Use a graph", "", "```python", "from nhdp_gnn.tag import generate, load",
              'g = load("artifacts/tag/noise/tag+noise=0.4-seed0.npz")     # or: generate("tag+noise=0.4", seed=0)',
              "g.edges, g.y, g.topic, g.community                         # 60,000 edges and the planted truth",
              "g.text(17)                                                 # the document of node 17",
              "g.features()                                               # TF-IDF, 20,000 x 500", "```", "",
              "## Rebuild", "", "```bash", "python scripts/tag_artifacts.py check      # tables and texts are what the records give",
              "python -m nhdp_gnn.tag --check artifacts/tag/noise/tag+noise=0.4-seed0.npz", "```"]
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------- the results in README.md and docs/TAG.md
START, END = "<!-- results of artifacts/tag, written by scripts/tag_artifacts.py build -->", "<!-- end of these results -->"


def span(rows: list[dict]) -> str:
    """"−0.4 to +3.1 points", or the one value."""
    lo, hi = min(r["mean"] for r in rows), max(r["mean"] for r in rows)
    return f"{signed(lo)} points" if len(rows) == 1 else f"{signed(lo)} to {signed(hi)} points"


def tally(rows: list[dict], what: str = "comparisons") -> str:
    """"better in 12 of 20 comparisons, worse in 3"."""
    n = Counter(r["verdict"] for r in rows)
    return f"better in {n['better']} of {len(rows)} {what}, worse in {n['worse']}"


def pooled(p, done: dict) -> dict[str, list[dict]]:
    """The comparisons of all scenarios with trained networks together.  The reference graph is a level of most scenarios;
    its comparisons count once, with the reference scenario."""
    out = {"gain": [], "control": [], "versus": []}
    for sc in p["scenario"]:
        if sc["name"] in done:
            for k in out:
                out[k] += [{**r, "scenario": sc["name"]} for r in done[sc["name"]][k]
                           if sc["name"] == "reference" or r["level"] != sc.get("reference")]
    return out


def average(rows: list[dict]) -> str:
    """"SGC +4.0, APPNP +0.3, ..." over the rows of each network."""
    return ", ".join(f"{NETWORKS[n]} {signed(sum(v) / len(v))}" for n in NETWORKS if (v := [r["mean"] for r in rows if r["network"] == n]))


def front_page(p, done: dict) -> str:
    """What the study found, for the README: gains and losses in one table."""
    probe = done["probe"]
    gain = {(r["dataset"], r["labels"], r["gate"], r["what"]): r for r in probe["gain"]}
    deep, best = ([r for r in probe["gain"] if (r["gate"], r["what"]) == ("n-HDP", w)] for w in ("64 steps", "best"))
    ref = {w: gain["tag", 20, "n-HDP", w] for w in ("64 steps", "best")}
    pool = pooled(p, done)
    versus = {w: [r for r in pool["versus"] if r["who"] == w] for w in ("best design", "nhdp")}
    design = {(r["variant"], r["dataset"]): r for r in done["design"]["accuracy"]}
    noisy, counts = p["design"]["graphs"][1], Counter(r["verdict"] for r in versus["nhdp"])
    short = gain["tag+words=10", 20, "n-HDP", "best"]
    alone = [r for r in probe["against"] if (r["other"], r["what"]) == ("cosine", "best")]
    alone_deep = [r for r in probe["against"] if (r["other"], r["what"]) == ("cosine", "64 steps")]
    whole = (f"stays below the best baseline in all {len(versus['nhdp'])} settings" if counts["worse"] == len(versus["nhdp"]) else
             f"is above the best baseline in {counts['better']} of {len(versus['nhdp'])} settings and below it in {counts['worse']}")
    few = sorted((r for r in done.get("text", {}).get("gain", ()) if r["level"] == 10), key=lambda r: r["mean"])
    in_networks = "; in tuned networks " + " to ".join(f"{signed(r['mean'])} points ({NETWORKS[r['network']]})" for r in (few[0], few[-1])) if few else ""
    rows = [
        ["64 steps of message passing, no network",
         f"**{ref['64 steps']['without']:.0f}% without a gate, {ref['64 steps']['with']:.0f}% with it** (a hard Louvain gate: "
         f"{gain['tag', 20, 'Louvain', '64 steps']['with']:.0f}%); {tally(deep, 'kinds of graph')}"],
        ["the same at the best number of steps",
         f"{ref['best']['without']:.1f}% without, {ref['best']['with']:.1f}% with it; {tally(best, 'kinds of graph')}"],
        ["the gate added to a tuned SGC, APPNP, GCN or GCNII", f"{tally(pool['gain'])}; on average {average(pool['gain'])} points"],
        ["the best model with the gate against the best without", f"{tally(versus['best design'], 'settings')}; {span(versus['best design'])}"],
        ["the gate against the simplest alternative, the cosine similarity of two texts",
         f"in tuned networks: {tally(pool['control'])}; without a network: {tally(alone, 'kinds of graph')}; after 64 steps: "
         f"{tally(alone_deep, 'kinds of graph')}"],
        ["three levels (n-HDP) against two (HDP), no network",
         "; ".join(f"{w}: {tally([r for r in probe['against'] if (r['other'], r['what']) == ('HDP', k)], 'kinds of graph')}"
                   for w, k in (("at the best number of steps", "best"), ("after 64 steps", "64 steps")))],
        ["the whole network, n-HDP-GNN",
         f"the gate helps it (40% random edges: {design['gate-off', noisy]['mean']:.1f}% without, {design['full', noisy]['mean']:.1f}% with it), "
         f"but tuned like the others it {whole}"],
        ["very short texts, 10 words", f"the clusters cannot be found: {signed(short['mean'])} points without a network{in_networks}"]]
    if "real" in done and done["real"]["alone"]:
        a = done["real"]
        clean = [r for r in a["alone"] if (r["gate"], r["what"]) == ("n-HDP", "best")]
        auc = [r["gate_auc"] for r in clean]
        text = (f"the gate hardly tells the edges inside a class from the others (score {min(auc):.2f} to {max(auc):.2f}, where 0.5 is guessing; "
                f"synthetic: {gain['tag', 20, 'n-HDP', 'best']['gate_auc']:.2f}): {span(clean)} without a network")
        if a["gain"]:
            strong = [r for r in a["gain"] if r["strength"] == p["real"]["strengths"][0]]
            full = Counter(r["verdict"] for r in a["gain"] if r["strength"] == 1)
            text += (f"; in networks {tally(strong)}, on average {average(strong)} (strength {p['real']['strengths'][0]:g}; at full strength, as "
                     f"published, better in {full['better']}, worse in {full['worse']})")
        rows.append(["real graphs as they are: Cora, CiteSeer, PubMed, Photo", text])
        noise = [r for r in a["noise"] if r["pair"] == "gate - none"]
        if noise:
            rows.append(["the same real graphs with 20% to 60% random edges",
                         f"{tally(noise)}; on average {average(noise)} points; against the cosine gate "
                         f"{tally([r for r in a['noise'] if r['pair'] == 'gate - cosine'])}"])
    n_runs = sum(len(v) for v in _runs(p, done).values())
    return "\n".join([
        f"{n_runs:,} runs on large graphs of synthetic documents, whose true classes are known, and on four real graphs. On the synthetic graphs "
        "all models got the same tuning. The rules were fixed before the final runs, and every run is in the repository. *Better* and *worse* mean a "
        "Holm-adjusted p below 0.05.", "",
        "![The gate alone over 64 steps, and every comparison of the study: against no gate, against a cosine gate, and the best model with "
        "the gate against the best without](artifacts/tag/overview.png)", "",
        *table(["what was tested", "what came out"], rows), "",
        "[artifacts/tag](artifacts/tag/README.md) has one folder per scenario with its runs, tables and figure; "
        "[docs/TAG.md](docs/TAG.md) explains the graphs and the plan."]) + "\n"


def answers(p, chosen, done: dict) -> str:
    """The answers to the eight questions of docs/TAG.md, and the check on real graphs."""
    from tag_artifacts import failures_of

    probe, design, title = done["probe"], done["design"], {x["name"]: x["title"] for x in p["scenario"]}
    link = lambda n, text=None: f"[{text or n}](../artifacts/tag/{n}/README.md)"  # noqa: E731
    gain = {(r["dataset"], r["labels"], r["gate"], r["what"]): r for r in probe["gain"]}
    deep, best = ([r for r in probe["gain"] if (r["gate"], r["what"]) == ("n-HDP", w)] for w in ("64 steps", "best"))
    against = lambda other, w: [r for r in probe["against"] if (r["other"], r["what"]) == (other, w)]  # noqa: E731
    pool = pooled(p, done)
    out = []

    def block(q: str, question: str, paragraphs: list[str]) -> None:
        out.extend([f"### {q}. {question}", ""])
        for x in paragraphs:
            if x:
                out.extend([x, ""])

    ref = gain["tag", 20, "n-HDP", "best"]
    low, high = (f(best, key=lambda r: r["gate_auc"]) for f in (min, max))
    noisy = max((r for r in best if r["dataset"].startswith("tag+noise=")), key=lambda r: float(r["dataset"].split("=")[1]))
    block("Q1", "Does the gate clean the messages without seeing labels?", [
        f"On the reference graph the published gate raises the share of the message weight that stays inside a class from "
        f"{100 * ref['homophily']:.0f}% to {100 * ref['homophily_gated']:.0f}%, with {100 * float(noisy['dataset'].split('=')[1]):.0f}% random edges from "
        f"{100 * noisy['homophily']:.0f}% to {100 * noisy['homophily_gated']:.0f}%. The chance that an edge inside a class has a larger weight than "
        f"an edge between classes is {ref['gate_auc']:.2f} on the reference graph; over the {len(best)} kinds of graph it lies between "
        f"{low['gate_auc']:.2f} ({graph_text(low['dataset'], low['labels'])}) and {high['gate_auc']:.2f} "
        f"({graph_text(high['dataset'], high['labels'])}). 0.5 would be guessing."])

    r64 = gain["tag", 20, "n-HDP", "64 steps"]
    text = [f"Without a network ({link('probe')}): after 64 steps the accuracy is {r64['without']:.1f}% without a gate and {r64['with']:.1f}% with it. "
            f"Over the {len(deep)} kinds of graph the gate is {tally(deep, 'cases')} ({span(deep)})."]
    if "depth" in done:
        text += [f"In trained networks ({link('depth')}): " + " ".join(_smoothing_sentences(p, done["depth"])).replace("**Over-smoothing.** ", "")]
    block("Q2", "Does it stop over-smoothing?", text)

    if pool["gain"]:
        by = {n: [r for r in pool["gain"] if r["network"] == n] for n in NETWORKS}
        top, bad = max(pool["gain"], key=lambda r: r["mean"]), min(pool["gain"], key=lambda r: r["mean"])
        where = lambda r: f"{NETWORKS[r['network']]}, {title[r['scenario']].lower()}: {LEVEL[r['scenario']][0](r['level'])}"  # noqa: E731
        block("Q3", "Does it improve established networks?", [
            f"Each network was tuned twice with the same search, with and without the gate. Over all levels of all scenarios the network with the "
            f"gate is {tally(pool['gain'])}.",
            "\n".join(table(["network", "better", "no clear difference", "worse", "mean difference, points", "range"],
                            [[NETWORKS[n], *(str(Counter(r["verdict"] for r in v)[k]) for k in ("better", "no clear difference", "worse")),
                              signed(sum(r["mean"] for r in v) / len(v)), span(v).replace(" points", "")] for n, v in by.items() if v])),
            f"The largest gain is {signed(top['mean'])} points ({where(top)}), the largest loss {signed(bad['mean'])} ({where(bad)})."])

        rows = []
        for who, name in (("best design", "best model with the gate"), ("nhdp", "n-HDP-GNN, tuned"), ("nhdp-published", "n-HDP-GNN as published")):
            v = [r for r in pool["versus"] if r["who"] == who]
            if v:
                c = Counter(r["verdict"] for r in v)
                rows.append([name, str(c["better"]), str(c["no clear difference"]), str(c["worse"]), signed(sum(r["mean"] for r in v) / len(v)),
                             span(v).replace(" points", "")])
        lost = [f"{title[r['scenario']].lower()}, {LEVEL[r['scenario']][0](r['level'])} ({signed(r['mean'])})" for r in pool["versus"]
                if r["who"] == "best design" and r["verdict"] == "worse"]
        block("Q4", "Does the design beat the best baseline?", [
            "Against the best of all models without the n-HDP gate, the cosine-gated ones included, picked by validation accuracy at every level:",
            "\n".join(table(["", "better", "no clear difference", "worse", "mean difference, points", "range"], rows)),
            f"The best model with the gate is worse at: {'; '.join(lost)}." if lost else "The best model with the gate is worse nowhere."])

    names = {"HDP": "two-level HDP", "cosine": "cosine gate", "Louvain": "hard Louvain gate", "random": "random gate"}
    rows = [[names[o]] + [f"{c['better']} / {c['no clear difference']} / {c['worse']}" if k == 0 else signed(sum(r["mean"] for r in v) / len(v))
                          for w in ("best", "64 steps") if (v := against(o, w)) for c in [Counter(r["verdict"] for r in v)] for k in (0, 1)]
            for o in names if against(o, "best")]
    d = {(r["variant"], r["dataset"]): r for r in design["against"]}
    g0, g1 = p["design"]["graphs"]
    block("Q5", "Is the Bayesian gate better than a simpler one?", [
        f"Without a network, the n-HDP gate against each other gate over the kinds of graph ({link('probe')}; better / no clear difference / worse, and the "
        "mean difference in points):",
        "\n".join(table(["other gate", "best number of steps", "points", "64 steps", "points"], rows)),
        (f"In the tuned networks, against the cosine gate, it is {tally(pool['control'])}; on average {average(pool['control'])} points." if pool["control"] else ""),
        f"Inside the published network ({link('design')}) a hard Louvain gate changes the accuracy by {points(d['gate-louvain', g0])} points on the reference graph and "
        f"{points(d['gate-louvain', g1])} with 40% random edges, a random gate by {points(d['gate-random', g0])} and {points(d['gate-random', g1])}, and leaving out the "
        f"super-communities by {points(d['two-levels', g0])} and {points(d['two-levels', g1])}."])

    pick = lambda verdict, g: [r for r in design["against"] if r["verdict"] == verdict and r["dataset"] == g]  # noqa: E731
    both = lambda verdict: [v for v in p["design"]["variant"] if all(any(r["variant"] == v["name"] for r in pick(verdict, g)) for g in (g0, g1))]  # noqa: E731
    say2 = lambda vs: listing([f"{v['label']} ({signed(d[v['name'], g0]['mean'])} and {signed(d[v['name'], g1]['mean'])})" for v in vs]) if vs else "none"  # noqa: E731
    block("Q6", "Which part of the published network should change?", [
        f"Better than the published design on both graphs ({link('design')}; points on the reference graph and with 40% random edges): {say2(both('better'))}. "
        f"Worse on both: {say2(both('worse'))}."])

    if "machines" in done:
        text = machines_readme(p, done["machines"], 0, []).split("## What came out\n\n", 1)[1].split("\n\n", 1)[0]
        block("Q7", "What does it cost to split the graph over machines?", [f"{link('machines')}:", text])
    if "scale" in done:
        a = done["scale"]
        v = [r for r in a["gain"] if r["level"] == max(x["level"] for x in a["gain"])]
        cost = (_cost_sentence(a, failures_of("scale")) or "").replace("**Cost.** ", "").replace("](../auxiliary/", "](../artifacts/tag/auxiliary/")
        block("Q8", "Does it scale?", [cost, f"At {v[0]['level']:,} nodes the gate changes the accuracy of "
                                       + listing([f"{NETWORKS[r['network']]} by {points(r)}" for r in v]) + f" points ({link('scale')})."])
    if "real" in done and done["real"]["alone"]:
        text = real_readme(p, done["real"], 0, []).split("## What came out\n\n", 1)[1].split("\n\n", 1)[0]
        out.extend(["### Real graphs", "", f"The same gate, not tuned, on Cora, CiteSeer, PubMed and Photo ({link('real')}):", "",
                    text.replace("](../reference/README.md)", "](../artifacts/tag/reference/README.md)"), ""])
    return "\n".join(out).rstrip("\n") + "\n"


def _runs(p, done) -> dict[str, tuple]:
    from tag_artifacts import runs_of, sweeps_of

    return {n: runs_of(n) for n in sweeps_of(p) if runs_of(n)}


def sections(p, chosen, done: dict) -> dict[str, str]:
    """{document: the text between its two markers}."""
    return {"README.md": front_page(p, done), "docs/TAG.md": answers(p, chosen, done)}


def replace_section(document: str, text: str) -> str:
    """``document`` with the text between START and END replaced."""
    a, b = document.index(START) + len(START), document.index(END)
    return document[:a] + "\n" + text + document[b:]
