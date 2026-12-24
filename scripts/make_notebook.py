#!/usr/bin/env python
"""Writes and runs examples/quickstart.ipynb, so that its outputs are always those of the present code.

    pip install nbformat nbclient ipykernel matplotlib torch
    python scripts/make_notebook.py

The notebook installs the package from GitHub when it is not there (Google Colab); here it uses this checkout.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COLAB = "https://colab.research.google.com/github/VKHS/n-HDP-GNN/blob/main/examples/quickstart.ipynb"

CELLS = [
    ("md", f'''# A gate against over-smoothing, in five minutes

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)]({COLAB})

A graph neural network mixes every node with its neighbours, layer after layer. After many layers all nodes look the same: *over-smoothing*.
The n-HDP gate gives every edge a weight **before training and without a label**. Edges between nodes on different topics become weak, so a
deep network keeps mixing the right nodes.

You will draw a graph of 20,000 synthetic documents, compute the gate (about 20 seconds), look at 64 steps of message passing with and without
it, and train a GCN on both. Everything runs on a CPU.

Code and study: [github.com/VKHS/n-HDP-GNN](https://github.com/VKHS/n-HDP-GNN) · Article:
[J. Supercomputing 81, 1560 (2025)](https://doi.org/10.1007/s11227-025-08017-9)'''),
    ("code", '''# On Colab this installs the package (PyTorch is already there); in a checkout of the repository it does nothing.
import importlib.util
if importlib.util.find_spec("nhdp_gnn") is None:
    %pip install -q igraph "git+https://github.com/VKHS/n-HDP-GNN"

import time
import numpy as np
import matplotlib.pyplot as plt'''),
    ("md", '''## 1. A graph whose truth is known

The documents are drawn from a tree of topics: super-communities, communities, topics, words. 10% of the edges join two random nodes.
The model will see the words and the edges, and 20 labels per class.'''),
    ("code", '''from nhdp_gnn.tag import generate

graph = generate("tag", seed=0)                     # "tag+noise=0.4" would have 40% random edges
x, edge_index, y = graph.features(), graph.edge_index(), graph.y.astype(int)

info = graph.summary()
print(f"{info['nodes']:,} documents, {info['edges']:,} edges, {info['classes']} classes")
print(f"{info['edge_homophily']:.0%} of the edges stay inside a class")
print("\\nDocument 12:", graph.text(12)[:170], "...")'''),
    ("md", '''## 2. The gate

Stage A finds nested communities in the edges. Stage B clusters the texts with a nested hierarchical Dirichlet process that uses these communities
as its prior. Two nodes that share no cluster get a weight near 0. **No label is used.**'''),
    ("code", '''from nhdp_gnn import NHDPGate

start = time.time()
gate = NHDPGate(strength=1.0).fit(x, edge_index)    # 1.0 is the gate of the article
print(f"{time.time() - start:.0f} seconds")

check = gate.separation(edge_index, y)              # compared with the truth, only to see how good it is
print(f"mean weight of an edge inside a class {check['inside']:.2f}, between two classes {check['between']:.2f}")'''),
    ("md", '''## 3. Sixty-four steps of message passing

No network yet: the features are only averaged over the neighbours again and again, and a linear classifier reads the class from the result.'''),
    ("code", '''from nhdp_gnn.splits import regime_split
from nhdp_gnn.tagprobe import STEPS, curve, operator

split = regime_split(y, "semi", seed=0)             # 20 labels per class for training
n = len(y)
plain = curve(operator(edge_index, n, np.ones(edge_index.shape[1])), x, y, split, 10)[1]
gated = curve(operator(edge_index, n, gate.weights(edge_index).astype(float)), x, y, split, 10)[1]

plt.figure(figsize=(6, 3.4))
plt.plot(STEPS, 100 * np.array(plain), "s--", color="#8a8985", label="no gate")
plt.plot(STEPS, 100 * np.array(gated), "o-", color="#0072B2", label="n-HDP gate")
plt.xscale("log", base=2); plt.xticks(STEPS, STEPS); plt.ylim(0, 100)
plt.xlabel("steps of message passing"); plt.ylabel("test accuracy (%)"); plt.legend(); plt.grid(axis="y", alpha=0.3)
plt.show()
print(f"after 64 steps: {plain[-1]:.0%} without the gate, {gated[-1]:.0%} with it")'''),
    ("md", '''## 4. The gate in a GCN

A two-layer GCN in plain PyTorch, trained twice with the same settings: once on the edges as they are, once with the gate's weights. A leaky gate
(strength 0.8, the default) keeps 20% of every edge and works best in shallow networks.

With PyTorch Geometric it is one line, because the gate is a transform: `data = NHDPGate()(data)`, and then
`conv(data.x, data.edge_index, data.edge_weight)`.'''),
    ("code", '''import copy
import torch
import torch.nn.functional as F

device = "cuda" if torch.cuda.is_available() else "cpu"
X, Y = torch.tensor(x, device=device), torch.tensor(y, device=device)
train, val, test = (torch.tensor(m, device=device) for m in split)


def adjacency(weights):
    """The normalised adjacency matrix D^-1/2 (W + I) D^-1/2 as a sparse tensor."""
    P = operator(edge_index, n, weights).tocoo()
    return torch.sparse_coo_tensor(np.stack([P.row, P.col]), P.data, P.shape, device=device).coalesce()


class GCN(torch.nn.Module):
    def __init__(self, hidden=64, dropout=0.75):
        super().__init__()
        self.a, self.b, self.dropout = torch.nn.Linear(X.shape[1], hidden), torch.nn.Linear(hidden, 10), dropout

    def forward(self, A):
        h = torch.sparse.mm(A, self.a(F.dropout(X, self.dropout, self.training))).relu()
        return torch.sparse.mm(A, self.b(F.dropout(h, self.dropout, self.training)))


def fit(A, seed=0, epochs=400, patience=60):
    torch.manual_seed(seed)
    net = GCN().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0016, weight_decay=2.4e-5)
    best, state, wait = 0.0, None, 0
    for epoch in range(epochs):
        net.train(); opt.zero_grad()
        F.cross_entropy(net(A)[train], Y[train]).backward(); opt.step()
        net.eval()
        with torch.no_grad():
            acc = (net(A)[val].argmax(1) == Y[val]).float().mean().item()
        best, state, wait = (acc, copy.deepcopy(net.state_dict()), 0) if acc > best else (best, state, wait + 1)
        if wait == patience:                        # early stopping on the validation nodes
            break
    net.load_state_dict(state); net.eval()
    with torch.no_grad():
        return (net(A)[test].argmax(1) == Y[test]).float().mean().item()


leaky = NHDPGate(strength=0.8)
leaky.responsibilities = gate.responsibilities      # the clusters are the same, only the strength differs
without = fit(adjacency(np.ones(edge_index.shape[1])))
with_gate = fit(adjacency(leaky.weights(edge_index).astype(float)))
print(f"GCN test accuracy: {without:.1%} without the gate, {with_gate:.1%} with it (one graph, one seed)")'''),
    ("md", '''## 5. Your own graph

```python
from nhdp_gnn import NHDPGate

data = NHDPGate()(data)                                       # a PyTorch Geometric graph; strength 0.8

for gate in (NHDPGate(), NHDPGate(levels=2), NHDPGate(kind="cosine")):      # which one suits this graph?
    print(gate, gate.fit(data.x, data.edge_index).separation(data.edge_index, data.y, data.train_mask | data.val_mask))
```

`separation` compares the weights of edges inside a class and between classes, without the test labels. An `auc` near 0.5 means that the text does not
tell which edges are wrong, and no gate will help: that is the case on Cora, CiteSeer and PubMed as they are. Look at `auc_low` and `auc_high` too, a
95% interval: with few labelled edges it is wide, and the validation accuracy with and without the gate is the better judge.

What the [study](https://github.com/VKHS/n-HDP-GNN/blob/main/docs/TAG.md) found: the n-HDP gate pays off when the network is deep, when communities
mix topics, and when labels are few. If most edges are noise, the version with two levels is better. On real citation texts with noisy edges the
simple cosine gate did at least as well, so try it too.

If you use it, please cite the [article](https://doi.org/10.1007/s11227-025-08017-9). Questions and results from your graphs are welcome in the
[issues](https://github.com/VKHS/n-HDP-GNN/issues).'''),
]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "examples" / "quickstart.ipynb")
    args = ap.parse_args(argv)
    import nbformat
    from nbclient import NotebookClient

    nb = nbformat.v4.new_notebook()
    for i, (kind, text) in enumerate(CELLS):
        cell = nbformat.v4.new_markdown_cell(text) if kind == "md" else nbformat.v4.new_code_cell(text)
        cell["id"] = f"cell-{i:02d}"             # fixed, so that a new run changes only what is different
        nb.cells.append(cell)
    os.environ["PYTHONPATH"] = str(ROOT)
    os.environ["PYTHONWARNINGS"] = "ignore"
    NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
    nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"},
                   "colab": {"name": "n-HDP-GNN quick start"}}
    for cell in nb.cells:
        cell.metadata = {}
        if cell.cell_type == "code":
            for o in cell.outputs:
                if o.output_type == "stream" and o.name == "stderr":
                    raise SystemExit(f"a cell wrote to stderr:\n{o.text}")
    nbformat.validate(nb)
    nbformat.write(nb, args.out)
    for cell in nb.cells:
        for o in cell.get("outputs", []):
            if o.output_type == "stream":
                print(o.text, end="")
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e3:.0f} kB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
