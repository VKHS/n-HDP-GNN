"""What the gate does on its own: propagation without a trained network (a runner for ``nhdp_gnn.sweep``).

For one graph and one assignment (n-HDP, two-level HDP, Louvain, random) the features are propagated L times with the
article's operator, P_ij = A_hat_ij w_ij, w_ij = (1 - b) + b <pi_i, pi_j>, and a linear classifier (ridge regression on
the class indicators, its penalty chosen on the validation nodes) is fitted to the labelled nodes.  Nothing else is
learned, so a difference between two strengths b, or between two assignments, is a difference between the operators.
b = 0 is plain propagation (the features SGC uses), b = 1 the published gate.  The operator that keeps exactly the edges
inside a class shows how much a perfect gate could give.  Works on every graph with one class per node.

A sweep file uses it with ``runner = "nhdp_gnn.tagprobe:run"``, ``model = "probe"`` and ``edge_gate = true``; the
fields ``assign``, ``nhdp_levels``, ``nhdp_init``, ``topk`` and so on say which assignment is probed.
"""
from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy import sparse

from .config import RunConfig
from .data import load_dataset
from .gating import gate_weights
from .metrics import planted_report
from .pipeline import run_stages
from .splits import split_for
from .utils import code_version, environment, save_json, set_seed

STEPS = (1, 2, 4, 8, 16, 32, 64)
STRENGTHS = (0.0, 0.5, 0.8, 0.9, 0.95, 1.0)
PENALTIES = tuple(10.0 ** k for k in range(-4, 3))         # times the mean eigenvalue of the Gram matrix


def operator(edge_index: np.ndarray, num_nodes: int, weights: np.ndarray) -> sparse.csr_matrix:
    """D^-1/2 (W + I) D^-1/2 with the edge weights W: what GCN, SGC, APPNP and GCNII build from weighted edges."""
    A = sparse.csr_matrix((weights, (edge_index[0], edge_index[1])), shape=(num_nodes, num_nodes))
    A = A + sparse.eye(num_nodes, format="csr")
    d = 1.0 / np.sqrt(np.asarray(A.sum(1)).ravel())
    return (sparse.diags(d) @ A @ sparse.diags(d)).tocsr().astype(np.float32)


def linear_probe(Z: np.ndarray, y: np.ndarray, train, val, test, num_classes: int) -> tuple[float, float]:
    """(validation, test) accuracy of ridge regression on the class indicators, the penalty chosen on ``val``."""
    mean = Z[train].mean(0)
    Zt = (Z[train] - mean).astype(np.float64)
    T = np.eye(num_classes)[y[train]]
    prior = T.mean(0)
    small = Zt.shape[0] < Zt.shape[1]
    ev, U = np.linalg.eigh(Zt @ Zt.T if small else Zt.T @ Zt)
    ev = np.maximum(ev, 0.0)
    scale = max(float(ev.mean()), 1e-300)
    B = U.T @ ((T - prior) if small else Zt.T @ (T - prior))
    Zv, Ze = (Z[val] - mean).astype(np.float64), (Z[test] - mean).astype(np.float64)
    if small:
        Kv, Ke = (Zv @ Zt.T) @ U, (Ze @ Zt.T) @ U
    else:
        Kv, Ke = Zv @ U, Ze @ U
    best = (-1.0, float("nan"))
    for c in PENALTIES:
        W = B / (ev + c * scale)[:, None]
        v = float(((Kv @ W + prior).argmax(1) == y[val]).mean())
        if v > best[0]:
            best = (v, float(((Ke @ W + prior).argmax(1) == y[test]).mean()))
    return best


def curve(P, X: np.ndarray, y, split, num_classes: int) -> tuple[list, list]:
    """Validation and test accuracy of the probe after every number of steps in STEPS."""
    Z, val, test = X, [], []
    for step in range(1, max(STEPS) + 1):
        Z = P @ Z
        if step in STEPS:
            v, t = linear_probe(Z, y, *split, num_classes)
            val.append(v)
            test.append(t)
    return val, test


def _best(strengths, val, test) -> dict:
    """The strength and the number of steps with the highest validation accuracy, and the test accuracy there."""
    v = np.asarray(val)
    i, j = np.unravel_index(int(v.argmax()), v.shape)
    return {"strength": float(strengths[i]), "steps": int(STEPS[j]), "val": float(v[i, j]),
            "test": float(np.asarray(test)[i, j])}


def run(cfg: RunConfig, verbose: bool = True) -> dict:
    if cfg.model != "probe" or not cfg.edge_gate:
        raise ValueError('the probe needs model = "probe" and edge_gate = true')
    if cfg.num_parts != 1:
        raise ValueError("the probe looks at the whole graph (num_parts = 1)")
    set_seed(cfg.seed)
    t0 = time.perf_counter()
    data = load_dataset(cfg.dataset, cfg.root, cfg.synthetic, cfg.seed)
    if data.multilabel:
        raise ValueError("the probe needs one class per node")
    split = split_for(cfg, data)
    stages = run_stages(data, cfg.pipeline(), cache_dir=cfg.cache_dir)
    t_stages = time.perf_counter() - t0
    ei, n, y = data.edge_index, data.num_nodes, np.asarray(data.y)
    X = np.asarray(data.x, dtype=np.float32)
    g = gate_weights(ei, stages.R)
    val, test = [], []
    for b in STRENGTHS:
        v, t = curve(operator(ei, n, (1.0 - b) + b * g), X, y, split, data.num_classes)
        val.append(v)
        test.append(t)
    gated = _best(STRENGTHS[1:], val[1:], test[1:])
    plain = _best(STRENGTHS[:1], val[:1], test[:1])
    result = {"key": cfg.key(), "config": asdict(cfg), "metric": data.metric, **code_version(),
              "environment": environment(), "val": gated["val"], "test": gated["test"], "epochs_run": 0,
              "best_epoch": 0, "propagation_depth": gated["steps"],
              "timings": {"stages_s": t_stages, "probe_s": time.perf_counter() - t0 - t_stages},
              "stages": {k: v for k, v in stages.diagnostics.items() if k != "nhdp_elbo_trace"},
              "probe": {"steps": list(STEPS), "strengths": list(STRENGTHS), "val": val, "test": test,
                        "gated": gated, "plain": plain}}
    src, dst = ei
    v, t = curve(operator(ei, n, (y[src] == y[dst]).astype(np.float64)), X, y, split, data.num_classes)
    result["probe"].update(oracle_val=v, oracle_test=t)
    v, t = linear_probe(X, y, *split, data.num_classes)
    result["probe"].update(text_val=v, text_test=t)
    report = planted_report(ei, y, data.topic, stages.R)
    if data.topic is not None:
        result["planted"] = {"sha256": data.sha256, **report}
    else:                                                # a real graph: only the classes are known
        result["by_class"] = report
    save_json(Path(cfg.out_dir) / f"{cfg.key()}.json", result)
    if verbose:
        print(f"[{cfg.dataset} {cfg.regime} probe {cfg.tag} seed={cfg.seed}] plain {plain['test']:.4f} "
              f"(L={plain['steps']})  gated {gated['test']:.4f} (b={gated['strength']:g}, L={gated['steps']})")
    return result
