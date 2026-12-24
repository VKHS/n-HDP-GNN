"""The n-HDP gate as a plug-in for any graph neural network that takes edge weights.

With PyTorch Geometric it is a transform.  It reads the features and the edges, never a label:

    from nhdp_gnn import NHDPGate

    data = NHDPGate()(data)                                    # adds data.edge_weight
    h = conv(data.x, data.edge_index, data.edge_weight)        # GCNConv, SGConv, APPNP, GCN2Conv, ARMAConv, ...

Without it, ``edge_weights`` takes numpy arrays or torch tensors:

    from nhdp_gnn import edge_weights

    w = edge_weights(x, edge_index)                            # one weight in (0, 1] per column of edge_index

What happens: nested Louvain communities are found in the edges (stage A), a nested hierarchical Dirichlet process
clusters the features with these communities as a prior (stage B), and an edge gets the weight
(1 - strength) + strength <pi_i, pi_j>, where pi_i are the cluster probabilities of node i.  An edge between two nodes
that hardly share a cluster keeps only 1 - strength.  These are the stages of n-HDP-GNN with their published settings;
strength 1 is the published gate, and the default 0.8 is what a hyper-parameter search chose for APPNP, GCN and
n-HDP-GNN on synthetic text graphs (docs/TAG.md).  The network, its loss and its training stay as they are.

``NHDPGate(kind="cosine")`` is the simplest gate of this kind: the weight comes from the cosine similarity of the two
nodes' reduced features, without communities or clusters.  Compare the two on your graph with ``separation`` or with the
validation accuracy.  Where nodes form clusters, the n-HDP gate keeps deep propagation intact and the cosine gate does
not; on citation graphs with noisy edges the cosine gate was the better one (artifacts/tag/real).
"""
from __future__ import annotations

import copy

import numpy as np

from .data import GraphData, undirected
from .gating import gate_weights
from .metrics import _auc
from .nhdp import NHDPConfig
from .pipeline import PipelineConfig, run_stages


def _array(a) -> np.ndarray:
    """numpy view of an array, a torch tensor (any device) or a scipy sparse matrix."""
    if hasattr(a, "detach"):
        a = a.detach().cpu()
        a = (a.to_dense() if a.is_sparse else a).numpy()
    return np.asarray(a.todense()) if hasattr(a, "todense") else np.asarray(a)


def _wilson(share: float, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson's 95% interval for a share of n; it does not collapse at 0 or 1.  An AUC has at most the variance
    share (1 - share) / n with n the size of the smaller group (van Dantzig 1951)."""
    middle = (share + z * z / (2 * n)) / (1 + z * z / n)
    half = z / (1 + z * z / n) * (share * (1 - share) / n + z * z / (4 * n * n)) ** 0.5
    return max(0.0, middle - half), min(1.0, middle + half)


class NHDPGate:
    """Adds ``edge_weight`` to a graph; use it like any transform of PyTorch Geometric.

    strength     0 leaves every edge at 1, 1 is the published gate; in between the gate is leaky
    atoms        most clusters the nested HDP may use (at most the number of nodes)
    topk         clusters kept per node
    feature_dim  the features are reduced to this many SVD components for the clustering
    levels       3: communities inside super-communities (n-HDP), 2: communities only (HDP), the better choice when most
                 edges are noise
    seed         the communities and the start of the clustering
    backend      Louvain: "igraph" (fast), "networkx", or "auto" (igraph when it is installed)
    kind         "n-hdp", or "cosine" for the similarity of the features alone; the settings of the clusters then have no
                 effect

    After a call, ``responsibilities`` (nodes x clusters; with ``kind="cosine"`` the unit-length features),
    ``communities`` and ``diagnostics`` describe the fit."""

    def __init__(self, strength: float = 0.8, *, atoms: int = 64, topk: int = 4, feature_dim: int = 32,
                 levels: int = 3, seed: int = 0, max_iter: int = 100, backend: str = "auto", kind: str = "n-hdp"):
        if not 0.0 <= strength <= 1.0:
            raise ValueError(f"strength must lie in [0, 1], not {strength}")
        if kind not in ("n-hdp", "cosine"):
            raise ValueError(f"unknown kind of gate {kind!r}: n-hdp or cosine")
        self.kind = kind
        self.strength, self.atoms, self.topk, self.feature_dim = float(strength), int(atoms), int(topk), int(feature_dim)
        self.levels, self.seed, self.max_iter, self.backend = int(levels), int(seed), int(max_iter), backend
        self.responsibilities = self.communities = self.diagnostics = None

    def __repr__(self) -> str:
        if self.kind == "cosine":
            return f"NHDPGate(strength={self.strength:g}, kind='cosine', feature_dim={self.feature_dim})"
        return f"NHDPGate(strength={self.strength:g}, atoms={self.atoms}, topk={self.topk}, levels={self.levels})"

    def fit(self, x, edge_index) -> "NHDPGate":
        """Stages A and B on the features (nodes x features) and the edges (2 x edges)."""
        x, ei = _array(x), _array(edge_index)
        if x.ndim != 2 or ei.ndim != 2 or ei.shape[0] != 2:
            raise ValueError(f"expected features of shape (nodes, features) and edges of shape (2, edges), got {x.shape} "
                             f"and {ei.shape}")
        n = x.shape[0]
        if ei.size and (ei.min() < 0 or ei.max() >= n):
            raise ValueError(f"edge_index names a node outside 0..{n - 1}")
        if not np.isfinite(x).all():
            raise ValueError("the features contain NaN or infinity")
        K = min(self.atoms, n)
        T1 = min(16, K)
        cosine = self.kind == "cosine"
        cfg = PipelineConfig(topk=min(self.topk, K), feature_dim=self.feature_dim, seed=self.seed, louvain_backend=self.backend,
                             assign="cosine" if cosine else "nhdp", communities=not cosine,
                             nhdp=NHDPConfig(K=K, T1=T1, T2=min(8, T1), levels=self.levels, seed=self.seed, max_iter=self.max_iter))
        # no labels: the stages use them only for diagnostics, which multilabel=True switches off
        graph = GraphData("graph", x, np.zeros((n, 1), np.float32), undirected(ei.astype(np.int64), n), 1, multilabel=True)
        out = run_stages(graph, cfg, cache_dir=None)
        self.responsibilities, self.communities = out.R, None if cosine else out.community
        self.diagnostics = {k: v for k, v in out.diagnostics.items() if k != "nhdp_elbo_trace"}
        return self

    def weights(self, edge_index) -> np.ndarray:
        """The weight of every column of ``edge_index`` (float32), after ``fit``.  A self-loop keeps weight 1."""
        if self.responsibilities is None:
            raise RuntimeError("call fit first")
        ei = _array(edge_index).astype(np.int64)
        w = (1.0 - self.strength) + self.strength * gate_weights(ei, self.responsibilities)
        w[ei[0] == ei[1]] = 1.0
        return w.astype(np.float32)

    def separation(self, edge_index, y, mask=None) -> dict:
        """Does the gate suit this graph?  The mean weight of the edges inside a class and between classes, and the
        chance (``auc``) that an edge of the first kind has the larger weight: 0.5 is guessing, 1 is perfect.

        With ``mask`` only edges whose two ends are labelled count, so the test labels stay out of the decision.  Use
        ``train_mask | val_mask``: a choice like this one is what the validation labels are for, and the training labels
        of the usual splits alone leave only a handful of edges.  ``auc_low`` and ``auc_high`` say how much the edges
        can tell: a 95% interval (Wilson's, with the smaller of the two numbers of edges as the sample size, which is on
        the safe side; an edge that is listed in both directions counts once)."""
        ei, y = _array(edge_index).astype(np.int64), _array(y).reshape(-1)
        keep = ei[0] != ei[1]
        if mask is not None:
            m = _array(mask).astype(bool).reshape(-1)
            keep &= m[ei[0]] & m[ei[1]]
        ei = ei[:, keep]
        same, w = y[ei[0]] == y[ei[1]], self.weights(ei)
        first = np.unique(ei.min(0, initial=0) * len(y) + ei.max(0, initial=0), return_index=True)[1] if ei.size else []
        inside, between = int(same[first].sum()), int((~same[first]).sum())
        if not inside or not between:
            raise ValueError(f"both kinds of edges are needed, but {inside} edges with two labelled ends lie inside a class and {between} between "
                             "classes; add the validation labels to the mask, or compare the validation accuracy with and without the gate")
        auc = _auc(w, same)
        low, high = _wilson(auc, min(inside, between))
        return {"inside": float(w[same].mean()), "between": float(w[~same].mean()), "auc": auc, "auc_low": low, "auc_high": high,
                "edges": int(keep.sum())}

    def __call__(self, data):
        """A shallow copy of ``data`` with ``edge_weight``; weights that are already there are multiplied by the gate."""
        for name in ("x", "edge_index"):
            if getattr(data, name, None) is None:
                raise ValueError(f"the graph has no {name}")
        w = _like(self.fit(data.x, data.edge_index).weights(data.edge_index), data.edge_index)
        old = getattr(data, "edge_weight", None)
        out = copy.copy(data)
        out.edge_weight = w if old is None else old.reshape(-1) * w
        return out


def _like(w: np.ndarray, ref):
    """``w`` as a torch tensor on the device of ``ref`` when ``ref`` is one."""
    if hasattr(ref, "detach"):
        import torch

        return torch.from_numpy(w).to(ref.device)
    return w


def edge_weights(x, edge_index, strength: float = 0.8, **settings):
    """The gate's weight for every column of ``edge_index``; ``settings`` are those of ``NHDPGate``.  Returns a torch
    tensor when ``edge_index`` is one, and a numpy array otherwise."""
    gate = NHDPGate(strength, **settings)
    return _like(gate.fit(x, edge_index).weights(edge_index), edge_index)
