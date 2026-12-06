#!/usr/bin/env python
"""The Dirichlet process, the hierarchical DP and the three-level HDP of stage B, side by side: their priors, and
demonstrations that compare them where the truth is known, with what the fitted model does on five real graphs.

    python examples/bnp_demo.py                   # every part (about nine minutes on two cores) into examples/bnp/
    python examples/bnp_demo.py --seeds 3         # fewer seeds, for a quick look
    python examples/bnp_demo.py --figures-only    # redraw the figures from examples/bnp/results.json

Figures (examples/bnp/README.md describes each; results.json holds every number they show):
  bnp_0_models.png       the three models as graphical models, in plate notation
  bnp_0_franchise.png    the three-level franchise of slots that the variational updates use
  bnp_1_priors.png       the DP prior: stick-breaking weights, the number of clusters, the truncation error
  bnp_2_sharing.png      which atoms groups share a priori: independent DPs, the HDP, the three-level HDP
  bnp_3_recovery.png     data drawn from each of the three priors on one community tree, each model fitted to each
  bnp_4_planted.png      planted hierarchical graphs with small communities: what each model recovers
  bnp_5_iterations.png   coordinate ascent, iteration by iteration, for the DP and the three-level HDP
  bnp_6_depth.png        the gate each model's responsibilities give, and P^L X probed at depth without training
  bnp_7_sensitivity.png  the three-level HDP's dependence on K, the concentrations and the feature signal
  bnp_8_real_graphs.png  stage B on Cora, CiteSeer, PubMed, Photo and Computers (artifacts/stage_ab)
  bnp_9_restarts.png     the three-level HDP started from k-means, from the DP fit and from the planted classes

The fits use nhdp_gnn.nhdp.fit_nhdp, the code that stage B runs: "HDP" is that code with the communities as groups
(levels = 2), "n-HDP" with communities nested in super-communities (levels = 3), and "DP" with every node in one
group (J = 1: one restaurant whose tables take dishes from the global DP, a DP mixture with a DP-distributed base
measure, the nearest the shared code comes to a plain DP mixture).  All use the pipeline's truncations (K = 64
atoms, T1 = 16 and T2 = 8 slots) and concentrations (1) unless a part says otherwise.  NumPy and scikit-learn only;
no download.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nhdp_gnn import bnp  # noqa: E402
from nhdp_gnn.metrics import mean_ci  # noqa: E402

OUT = ROOT / "examples" / "bnp"
MODELS = ("DP", "HDP", "n-HDP")
COLOUR = {"DP": "#0072B2", "HDP": "#E69F00", "n-HDP": "#CC79A7", "none": "#7f7f7f", "planted": "#009E73"}
START_COLOUR = {"k-means": "#CC79A7", "DP fit": "#0072B2", "planted classes": "#009E73"}
CLASS_HEX = ("#0072B2", "#E69F00", "#009E73")          # the planted classes (Okabe-Ito blue, orange, green)
GRAPHS = ("cora", "citeseer", "pubmed", "photo", "computers")
GRAPH_NAME = {"cora": "Cora", "citeseer": "CiteSeer", "pubmed": "PubMed", "photo": "Photo", "computers": "Computers"}
GRAPH_COLOUR = {"cora": "#0072B2", "citeseer": "#E69F00", "pubmed": "#009E73", "photo": "#CC79A7",
                "computers": "#D55E00"}
SIZES = (4, 8, 16, 40)                                  # nodes per community in the planted graphs
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


# ============================================================================= fitting helpers
def fit(model: str, X, community, super_of, seed: int, max_iter: int = 1000, K: int = 64, T1: int = 16, T2: int = 8,
        gamma: float = 1.0, alpha: float = 1.0, callback=None, init_labels=None):
    """fit_nhdp as stage B runs it, for the DP (one group), the HDP (levels 2) or the three-level HDP (levels 3)."""
    from nhdp_gnn.nhdp import NHDPConfig, fit_nhdp, make_shards

    n = len(X)
    common = dict(K=K, gamma=gamma, alpha0=alpha, alpha1=alpha, seed=seed, max_iter=max_iter)
    if model == "DP":
        comm, sup, cfg = np.zeros(n, dtype=int), np.array([0]), NHDPConfig(T1=K, levels=2, **common)
    elif model == "HDP":
        comm, sup, cfg = community, super_of, NHDPConfig(T1=min(T1, K), levels=2, **common)
    else:
        comm, sup, cfg = community, super_of, NHDPConfig(T1=min(T1, K), T2=min(T2, T1, K), levels=3, **common)
    return fit_nhdp(make_shards(X, comm, sup, cfg), cfg, callback=callback, init_labels=init_labels)


def nmi(a, b) -> float:
    from sklearn.metrics import normalized_mutual_info_score

    return float(normalized_mutual_info_score(a, b))


def planted(nodes_per_comm: int, seed: int, snr: float = 1.0) -> dict:
    """Six super-communities, three classes (super-communities s and s + 3 share a class), 960 nodes."""
    from nhdp_gnn.synthetic import hierarchical_sbm

    return hierarchical_sbm(num_super=6, comm_per_super=160 // nodes_per_comm, nodes_per_comm=nodes_per_comm,
                            num_classes=3, class_alignment=0.9, feature_dim=16, feature_snr=snr, seed=seed)


def features(g: dict, seed: int) -> np.ndarray:
    from nhdp_gnn.nhdp import reduce_features

    return reduce_features(g["x"], 32, seed=seed)


def duplication(R, g) -> dict:
    """How tied each atom is to one super-community, and over how many atoms each planted class is spread."""
    hard = R.argmax(1)
    sup = g["super_of"][g["community"]]
    y = g["y"]
    atoms = np.unique(hard)
    tied = sum(np.bincount(sup[hard == a]).max() for a in atoms) / len(hard)
    per_class = float(np.mean([sum(np.sum((hard == a) & (y == c)) >= 0.05 * np.sum(y == c) for a in atoms)
                               for c in np.unique(y)]))
    return {"atoms_tied_to_one_super": float(tied), "atoms_per_class": per_class}


def describe(res, g) -> dict:
    """The numbers every planted fit reports."""
    trace = np.asarray(res.elbo_trace)
    return {"nmi": nmi(g["y"], res.R.argmax(1)), "effective_k": int(res.effective_k), "converged": bool(res.converged),
            "iterations": int(res.n_iter), "elbo_per_node": float(trace[-1] / len(g["y"])),
            "elbo_monotone": bool(np.all(np.diff(trace) >= -1e-9 * np.abs(trace[:-1]))), **duplication(res.R, g)}


def summary(values) -> dict:
    vals = [float(v) for v in values]
    m, h = mean_ci(vals)
    return {"mean": m, "ci95": h, "n": len(vals), "values": vals}


def atom_by_super(R, g) -> dict:
    """Nodes of every used atom in every super-community (atoms ordered by majority class, then size)."""
    hard, y = R.argmax(1), g["y"]
    sup = g["super_of"][g["community"]]
    atoms = np.unique(hard)
    major = np.array([np.bincount(y[hard == a], minlength=3).argmax() for a in atoms])
    size = np.array([np.sum(hard == a) for a in atoms])
    order = np.lexsort((-size, major))
    M = np.array([[int(np.sum((hard == a) & (sup == s))) for s in range(int(sup.max()) + 1)] for a in atoms[order]])
    return {"counts": M.tolist(), "majority_class": major[order].tolist()}


# ============================================================================= the computations
def part_priors(seeds: int) -> dict:
    rng = np.random.default_rng(1)
    alphas = (1.0, 5.0, 25.0)
    n_grid = np.unique(np.round(np.logspace(0, np.log10(20000), 60)).astype(int))
    sizes = {"cora": 2708, "citeseer": 3327, "pubmed": 19717, "photo": 7650, "computers": 13752}
    out = {"alphas": list(alphas), "sticks": {}, "expected_clusters": {}, "crp_runs": {}, "truncation": {},
           "n_grid": n_grid.tolist(), "graph_sizes": sizes, "sticks_drawn": 200}
    for a in alphas:
        out["sticks"][str(a)] = bnp.stick_breaking(a, 200, rng)[:25].tolist()
        out["expected_clusters"][str(a)] = bnp.expected_clusters(a, n_grid).tolist()
        runs = np.stack([bnp.crp_occupied(a, int(n_grid[-1]), rng)[n_grid - 1] for _ in range(max(seeds, 3) * 10)])
        out["crp_runs"][str(a)] = {"q05": np.quantile(runs, 0.05, axis=0).tolist(),
                                   "q50": np.quantile(runs, 0.5, axis=0).tolist(),
                                   "q95": np.quantile(runs, 0.95, axis=0).tolist(), "runs": int(runs.shape[0])}
        out["truncation"][str(a)] = bnp.truncation_mass(a, np.arange(1, 129)).tolist()
    out["prior_clusters_at_graph_sizes_alpha1"] = {k: float(bnp.expected_clusters(1.0, v)[0]) for k, v in sizes.items()}
    out["mass_beyond_64"] = {str(a): float(bnp.truncation_mass(a, 64)) for a in alphas}
    return out


def part_sharing(seeds: int) -> dict:
    rng = np.random.default_rng(2)
    groups, atoms_shown = 4, 15
    indep = []
    for _ in range(groups):                               # independent DPs: every group its own atoms
        w = bnp.stick_breaking(3.0, atoms_shown, rng)
        indep.append({"locations": rng.normal(size=atoms_shown).tolist(), "weights": w.tolist()})
    beta = bnp.stick_breaking(3.0, atoms_shown, rng)        # HDP: one menu of atoms, group-specific weights
    locs = rng.normal(size=atoms_shown)
    hdp = [{"locations": locs.tolist(), "weights": bnp.dirichlet(5.0 * beta, rng).tolist()} for _ in range(groups)]
    community, super_of = bnp.tree(6, 8, 1)
    draws = max(seeds, 3) * 30

    def mean_similarity(model, alpha1=1.0):
        S = np.zeros((super_of.size, super_of.size))
        for _ in range(draws):
            W = bnp.community_measures(model, super_of, 64, 1.0, alpha1, 1.0, rng)
            W = W / np.linalg.norm(W, axis=1, keepdims=True)
            S += W @ W.T
        return S / draws

    same = super_of[:, None] == super_of[None, :]
    off = ~np.eye(super_of.size, dtype=bool)
    sims = {m: mean_similarity(m) for m in ("nhdp", "hdp")}
    curve = []
    for a1 in np.logspace(-2, 2, 9):
        S = mean_similarity("nhdp", a1)
        curve.append({"alpha1": float(a1), "within": float(S[same & off].mean()), "between": float(S[~same].mean())})
    return {"independent": indep, "hdp": {"beta": beta.tolist(), "groups": hdp}, "tree": {"super_of": super_of.tolist()},
            "similarity": {m: S.tolist() for m, S in sims.items()},
            "within_between": {m: {"within": float(S[same & off].mean()), "between": float(S[~same].mean())}
                               for m, S in sims.items()},
            "alpha1_curve": curve, "draws": draws}


def part_recovery(seeds: int) -> dict:
    """Data from each prior on one tree (6 x 10 communities of 12 nodes), every model fitted to every dataset."""
    community, super_of = bnp.tree(6, 10, 12)
    rows = []
    for gen in ("dp", "hdp", "nhdp"):
        for seed in range(seeds):
            rng = np.random.default_rng(1000 + seed)
            labels = bnp.sample_labels(gen, community, super_of, 30, rng, gamma=3.0, alpha1=1.0, alpha0=1.0)
            X = bnp.sample_features(labels, 8, 3.0, rng, K=30)
            X = (X - X.mean(0)) / X.std(0)
            true_k = int(np.unique(labels).size)
            for model in MODELS:
                res = fit(model, X, community, super_of, seed)
                rows.append({"generated_by": gen, "model": model, "seed": seed, "true_atoms": true_k,
                             "effective_k": int(res.effective_k), "nmi": nmi(labels, res.R.argmax(1)),
                             "converged": bool(res.converged)})
    cells = {}
    for gen in ("dp", "hdp", "nhdp"):
        for model in MODELS:
            sel = [r for r in rows if r["generated_by"] == gen and r["model"] == model]
            cells[f"{gen}|{model}"] = {"nmi": summary(r["nmi"] for r in sel),
                                       "effective_k": summary(r["effective_k"] for r in sel),
                                       "true_atoms": summary(r["true_atoms"] for r in sel)}
    return {"tree": {"super": 6, "communities_per_super": 10, "nodes_per_community": 12}, "features": "8-d, "
            "atom means N(0, 3^2 I), unit noise, standardised", "sampling": {"K": 30, "gamma": 3.0, "alpha1": 1.0,
                                                                          "alpha0": 1.0},
            "rows": rows, "cells": cells, "converged_share": float(np.mean([r["converged"] for r in rows]))}


def part_planted(seeds: int) -> dict:
    rows = []
    for npc in SIZES:
        for seed in range(seeds):
            g = planted(npc, seed)
            X = features(g, seed)
            for model in MODELS:
                rows.append({"nodes_per_community": npc, "seed": seed, "model": model,
                             **describe(fit(model, X, g["community"], g["super_of"], seed), g)})
    default_limit = []
    for seed in range(seeds):                             # the pipeline's iteration limit (100)
        g = planted(8, seed)
        X = features(g, seed)
        for model in MODELS:
            res = fit(model, X, g["community"], g["super_of"], seed, max_iter=100)
            default_limit.append({"seed": seed, "model": model, "converged": bool(res.converged),
                                  "nmi": nmi(g["y"], res.R.argmax(1)), "effective_k": int(res.effective_k)})
    cells = {}
    for npc in SIZES:
        for model in MODELS:
            sel = [r for r in rows if r["nodes_per_community"] == npc and r["model"] == model]
            cells[f"{npc}|{model}"] = {k: summary(r[k] for r in sel) for k in
                                       ("nmi", "effective_k", "atoms_tied_to_one_super", "atoms_per_class")}
            cells[f"{npc}|{model}"]["converged_share"] = float(np.mean([r["converged"] for r in sel]))
    limit = {m: {"converged_share": float(np.mean([r["converged"] for r in default_limit if r["model"] == m])),
                 "nmi": summary(r["nmi"] for r in default_limit if r["model"] == m)} for m in MODELS}
    g = planted(8, 0)                                     # one graph to draw
    X = features(g, 0)
    show = {m: fit(m, X, g["community"], g["super_of"], 0).R.argmax(1).tolist() for m in MODELS}
    return {"graph": "hierarchical SBM: 6 super-communities, 3 classes (super-communities s and s+3 share one), "
                     "class alignment 0.9, 16-d features around one mean per class, 960 nodes",
            "sizes": list(SIZES), "rows": rows, "cells": cells, "default_iteration_limit": limit,
            "all_converged": bool(all(r["converged"] for r in rows)),
            "all_elbo_monotone": bool(all(r["elbo_monotone"] for r in rows)),
            "drawn": {"y": g["y"].tolist(), "community": g["community"].tolist(), "super_of": g["super_of"].tolist(),
                      "edges": g["edge_index"][:, g["edge_index"][0] < g["edge_index"][1]].tolist(), "atoms": show}}


def part_iterations() -> dict:
    g = planted(8, 0)
    X = features(g, 0)
    keep = (1, 2, 5, 15)
    out = {}
    for model in ("DP", "n-HDP"):
        snaps, trace = {}, []

        def cb(it, R, elbo, snaps=snaps, trace=trace):
            trace.append({"iteration": it, "elbo": elbo, "atoms_in_use": int((R.sum(0) >= 1.0).sum())})
            if it in keep:
                snaps[it] = R.argmax(1).tolist()

        res = fit(model, X, g["community"], g["super_of"], 0, callback=cb)
        snaps["final"] = res.R.argmax(1).tolist()
        out[model] = {"snapshots": snaps, "trace": trace, **describe(res, g)}
    return {"kept": list(keep), "fits": out}


def _operator_probe(g, R_by_name: dict, seeds: int, depths=(0, 1, 2, 4, 8, 16, 32, 64)) -> dict:
    from nhdp_gnn.artifacts import linear_probe
    from nhdp_gnn.gating import gated_operator, normalized_adjacency
    from nhdp_gnn.splits import regime_split
    from scipy import sparse
    from scipy.sparse import csgraph

    ei, n, y = g["edge_index"], len(g["y"]), g["y"]
    ops = {"no gate": normalized_adjacency(ei, n)}
    ops.update({name: gated_operator(ei, n, R) for name, R in R_by_name.items()})
    X = np.asarray(g["x"], dtype=np.float64)
    out = {}
    for name, P in ops.items():
        H, done, accs = X.copy(), 0, []
        for L in depths:
            for _ in range(L - done):
                H = P @ H
            done = L
            accs.append(float(np.mean([linear_probe(H, y, regime_split(y, "semi", s, semi_per_class=20))["test"]
                                       for s in range(seeds)])))
        comps = csgraph.connected_components(sparse.csr_matrix((abs(P) > 0).astype(np.int8)), directed=False)[0]
        out[name] = {"depths": list(depths), "probe_test": accs, "components": int(comps)}
    return out


def part_depth(seeds: int) -> dict:
    from nhdp_gnn.gating import gate_weights
    from nhdp_gnn.nhdp import topk_responsibilities

    g = planted(8, 0)
    X = features(g, 0)
    R = {m: topk_responsibilities(fit(m, X, g["community"], g["super_of"], 0).R, 4) for m in MODELS}
    R["planted super-communities"] = np.eye(6)[g["super_of"][g["community"]]]
    probe = _operator_probe(g, R, seeds)
    ei = g["edge_index"][:, g["edge_index"][0] < g["edge_index"][1]]
    same = g["y"][ei[0]] == g["y"][ei[1]]
    gates = {}
    for m in MODELS:
        w = gate_weights(ei, R[m])
        gates[m] = {"values": np.round(w, 4).tolist(), "mean_same_class": float(w[same].mean()),
                    "mean_cross_class": float(w[~same].mean()), "kept_mass": float(w.mean())}
    return {"probe": probe, "gates": gates, "probe_seeds": seeds, "split": "20 labels per class (semi regime)",
            "edges": ei.tolist(), "same_class_edge_share": float(same.mean())}


def part_sensitivity(seeds: int) -> dict:
    grids = {"K": (4, 8, 16, 32, 64, 128), "alpha": (0.01, 0.1, 1.0, 10.0, 100.0),
             "gamma": (0.01, 0.1, 1.0, 10.0, 100.0), "signal": (0.25, 0.5, 1.0, 2.0, 4.0)}
    rows = []
    for knob, values in grids.items():
        for v in values:
            for seed in range(seeds):
                g = planted(8, seed, snr=v if knob == "signal" else 1.0)
                X = features(g, seed)
                kw = {"K": int(v)} if knob == "K" else {"alpha": v} if knob == "alpha" else \
                    {"gamma": v} if knob == "gamma" else {}
                rows.append({"knob": knob, "value": v, "seed": seed,
                             **describe(fit("n-HDP", X, g["community"], g["super_of"], seed, **kw), g)})
    cells = {}
    for knob, values in grids.items():
        for v in values:
            sel = [r for r in rows if r["knob"] == knob and r["value"] == v]
            cells[f"{knob}|{v:g}"] = {k: summary(r[k] for r in sel) for k in
                                      ("effective_k", "nmi", "elbo_per_node", "atoms_per_class")}
    return {"grids": {k: list(v) for k, v in grids.items()}, "rows": rows, "cells": cells,
            "fixed": "planted graph with 8 nodes per community; K = 64, T1 = 16, T2 = 8, gamma = alpha = 1, signal 1 "
                     "except the varied knob (T1 and T2 shrink with K when K < 16)"}


def part_restarts(seeds: int) -> dict:
    """The three-level HDP at K = 64 from three starts: k-means (stage B), the DP fit's clusters, the planted classes."""
    rows, drawn = [], {}
    for npc in SIZES:
        for seed in range(seeds):
            g = planted(npc, seed)
            X = features(g, seed)
            dp = fit("DP", X, g["community"], g["super_of"], seed)
            starts = {"k-means": None, "DP fit": dp.R.argmax(1), "planted classes": g["y"]}
            for name, labels in starts.items():
                res = fit("n-HDP", X, g["community"], g["super_of"], seed, init_labels=labels)
                rows.append({"nodes_per_community": npc, "seed": seed, "start": name, **describe(res, g)})
                if npc == 8 and seed == 0:
                    drawn[name] = atom_by_super(res.R, g)
    cells = {}
    for npc in SIZES:
        base = {r["seed"]: r["elbo_per_node"] for r in rows if r["nodes_per_community"] == npc
                and r["start"] == "k-means"}
        for name in START_COLOUR:
            sel = [r for r in rows if r["nodes_per_community"] == npc and r["start"] == name]
            cells[f"{npc}|{name}"] = {k: summary(r[k] for r in sel) for k in
                                      ("nmi", "effective_k", "atoms_per_class", "elbo_per_node")}
            cells[f"{npc}|{name}"]["elbo_gain_over_kmeans"] = summary(r["elbo_per_node"] - base[r["seed"]] for r in sel)
    return {"rows": rows, "cells": cells, "drawn": drawn,
            "all_converged": bool(all(r["converged"] for r in rows)),
            "graph": "the planted graphs of bnp_4 (drawn: seed 0, 8 nodes per community)",
            "note": "same model (levels 3), same truncations (K = 64, T1 = 16, T2 = 8), same data: only the start differs"}


def prior_atoms(nodes: int, communities: int, supers: int, rng, draws: int = 100, K: int = 64) -> dict:
    """Atoms with at least one node under the three-level HDP prior (gamma = alpha1 = alpha0 = 1, K atoms) on a
    balanced tree with the given counts: community sizes and super-community sizes differ by at most one."""
    community = np.arange(nodes) * communities // nodes
    super_of = np.arange(communities) * supers // communities
    used = [np.unique(bnp.sample_labels("nhdp", community, super_of, K, rng)).size for _ in range(draws)]
    return {"mean": float(np.mean(used)), "q05": float(np.quantile(used, 0.05)), "q95": float(np.quantile(used, 0.95)),
            "draws": draws}


def part_real() -> dict:
    out = {}
    rng = np.random.default_rng(8)
    for d in GRAPHS:
        rec = json.loads((ROOT / "artifacts" / "stage_ab" / f"{d}.json").read_text())
        sb = rec["stage_b"]
        out[d] = {"nodes": rec["nodes"], "classes": rec["classes"], "elbo_trace": sb["elbo_trace"],
                  "iterations": sb["iterations"], "converged": sb["converged"], "effective_k": sb["effective_k"],
                  "K": rec["config"]["nhdp"]["K"], "mean_max_responsibility": sb["mean_max_responsibility"],
                  "elbo_monotone": sb["elbo_monotone"], "communities": rec["stage_a"]["communities"]["count"],
                  "community_median_size": rec["stage_a"]["communities"]["median_size"],
                  "super_communities": rec["stage_a"]["super_communities"]["count"],
                  "purity": rec["purity"], "gates": rec["gates"]["nhdp_topk"],
                  "depth_limit": {k: v["purity_bound"] for k, v in rec["depth_limit"].items()},
                  "prior_atoms_nhdp": prior_atoms(rec["nodes"], rec["stage_a"]["communities"]["count"],
                                                  rec["stage_a"]["super_communities"]["count"], rng),
                  "prior_clusters_dp": float(bnp.expected_clusters(1.0, rec["nodes"])[0])}
    manifest = json.loads((ROOT / "artifacts" / "manifest.json").read_text())
    return {"graphs": out, "source": "artifacts/stage_ab/*.json, written by `python -m nhdp_gnn.artifacts` at commit "
                                     f"{manifest['code_commit'][:12]} ({manifest['generated_utc']})"}


# ============================================================================= figures
def style() -> None:
    import matplotlib as mpl

    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans", "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
        "axes.titlelocation": "left", "axes.titleweight": "bold", "legend.fontsize": 8, "xtick.labelsize": 8,
        "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
        "axes.linewidth": 0.8, "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK, "text.color": INK,
        "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.05, "figure.facecolor": "white",
        "savefig.dpi": 170})


def _tag(ax, letter: str) -> None:
    ax.text(-0.02, 1.04, letter, transform=ax.transAxes, fontsize=11, fontweight="bold", ha="right", va="bottom")


def _plain_ticks(ax, values, axis="x") -> None:
    """Ticks at exactly ``values``, labelled with plain numbers, no minor ticks (for log axes)."""
    labels = [f"{v:g}" for v in values]
    (ax.set_xticks if axis == "x" else ax.set_yticks)(values, labels)
    ax.minorticks_off()


def _layout(community, super_of, seed: int = 0) -> np.ndarray:
    """Super-communities on a large circle, their communities on small circles, nodes scattered around each."""
    rng = np.random.default_rng(seed)
    community, super_of = np.asarray(community), np.asarray(super_of)
    S = int(super_of.max()) + 1
    pos = np.zeros((community.size, 2))
    for s in range(S):
        cs = np.flatnonzero(super_of == s)
        centre = 3.2 * np.array([np.cos(2 * np.pi * s / S), np.sin(2 * np.pi * s / S)])
        for i, c in enumerate(cs):
            cc = centre + 1.05 * np.array([np.cos(2 * np.pi * i / cs.size), np.sin(2 * np.pi * i / cs.size)])
            nodes = np.flatnonzero(community == c)
            pos[nodes] = cc + rng.normal(scale=0.16, size=(nodes.size, 2))
    return pos


def _shade(hex_colour: str, t: float) -> tuple:
    """t < 0 darkens towards black, t > 0 lightens towards white."""
    import matplotlib as mpl

    c = np.array(mpl.colors.to_rgb(hex_colour))
    return tuple(c * (1 + t) if t < 0 else c + (1 - c) * t)


def _atom_colours(atoms, y) -> list:
    """Every node coloured by its atom: the hue of the atom's majority class, one shade per atom (darkest =
    largest), so one class split over several atoms shows as several shades of one hue."""
    atoms, y = np.asarray(atoms), np.asarray(y)
    ids, sizes = np.unique(atoms, return_counts=True)
    major = np.array([np.bincount(y[atoms == a], minlength=len(CLASS_HEX)).argmax() for a in ids])
    colour = {}
    for c in range(len(CLASS_HEX)):
        sel = ids[major == c][np.argsort(-sizes[major == c], kind="stable")]
        for rank, a in enumerate(sel):
            colour[int(a)] = _shade(CLASS_HEX[c], 0.0 if sel.size == 1 else -0.45 + 1.05 * rank / (sel.size - 1))
    return [colour[int(a)] for a in atoms]


def _graph_panel(ax, pos, colours, edges=None, edge_alpha=None, title="", size=6):
    from matplotlib.collections import LineCollection

    if edges is not None:
        segs = np.stack([pos[edges[0]], pos[edges[1]]], axis=1)
        if edge_alpha is None:
            lc = LineCollection(segs, colors=[(0.55, 0.55, 0.55, 0.10)], linewidths=0.4, zorder=1)
        else:
            rgba = np.zeros((len(segs), 4))
            rgba[:, :3] = 0.2
            rgba[:, 3] = 0.02 + 0.45 * np.asarray(edge_alpha)
            lc = LineCollection(segs, colors=rgba, linewidths=0.45, zorder=1)
        ax.add_collection(lc)
    ax.scatter(pos[:, 0], pos[:, 1], s=size, c=colours, linewidths=0, zorder=2)
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ax.set_title(title, fontweight="bold")


def _gap_to_final(trace) -> tuple[np.ndarray, np.ndarray]:
    """Iterations and (final ELBO - ELBO) for every recorded step before the last; the last gap is 0 by definition."""
    e = np.asarray(trace, dtype=np.float64)
    return np.arange(1, e.size), e[-1] - e[:-1]


# ----------------------------------------------------------------------------- graphical models
def _pgm(ax, kind: str) -> None:
    """Plate diagram (Teh et al. 2006 conventions): open circles latent, shaded observed, dots fixed, plates repeat."""
    from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

    r, X0, XA = 0.33, 1.6, 3.85

    def node(x, y, text, observed=False):
        ax.add_patch(Circle((x, y), r, facecolor="#d9d9d9" if observed else "white", edgecolor=INK, lw=1.1, zorder=3))
        ax.text(x, y, text, ha="center", va="center", fontsize=11, zorder=4)

    def fixed(x, y, text):
        ax.add_patch(Circle((x, y), 0.06, color=INK, zorder=3))
        ax.text(x + 0.13, y, text, ha="left", va="center", fontsize=10.5)

    def arrow(a, b, ra=r, rb=r):
        a, b = np.asarray(a, float), np.asarray(b, float)
        d = (b - a) / np.linalg.norm(b - a)
        ax.add_patch(FancyArrowPatch(a + d * ra, b - d * rb, arrowstyle="-|>", mutation_scale=10, color=INK, lw=0.9,
                                     zorder=2, shrinkA=0, shrinkB=0))

    def plate(x0, y0, x1, y1, label):
        ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.1",
                                    fill=False, edgecolor=MUTED, lw=0.9))
        ax.text(x1 - 0.06, y0 + 0.05, label, ha="right", va="bottom", fontsize=8.5, color=MUTED)

    y_x, y_z, y_pj, y_ps = 0.9, 1.9, 2.9, 3.9
    y_beta = {"dp": 2.9, "hdp": 3.9, "nhdp": 4.9}[kind]
    node(X0, y_x, r"$x_i$", observed=True)
    node(X0, y_z, r"$z_i$")
    node(X0, y_beta, r"$\beta$")
    node(XA, y_x, r"$\theta_k$")
    fixed(XA, 2.15, r"$H$")
    fixed(X0, y_beta + 0.85, r"$\alpha$" if kind == "dp" else r"$\gamma$")
    arrow((X0, y_beta + 0.85), (X0, y_beta), ra=0.06)
    arrow((XA, 2.15), (XA, y_x), ra=0.06)
    arrow((XA, y_x), (X0, y_x))
    arrow((X0, y_z), (X0, y_x))
    plate(3.0, 0.2, 4.62, 1.6, r"$k = 1, \dots, \infty$")
    if kind == "dp":
        arrow((X0, y_beta), (X0, y_z))
        plate(0.95, 0.15, 2.3, 2.5, r"$i = 1, \dots, N$")
        eqs = [r"$\beta \sim \mathrm{GEM}(\alpha)$,   $\theta_k \sim H$",
               r"$z_i \sim \mathrm{Cat}(\beta)$,   $x_i \sim F(\theta_{z_i})$"]
    else:
        node(X0, y_pj, r"$\pi_j$")
        fixed(3.2, y_pj, r"$\alpha_0$")
        arrow((3.2, y_pj), (X0, y_pj), ra=0.06)
        arrow((X0, y_pj), (X0, y_z))
        plate(0.95, 0.15, 2.3, 2.5, r"$i \in j$")
        if kind == "hdp":
            arrow((X0, y_beta), (X0, y_pj))
            plate(0.8, -0.25, 2.45, 3.45, r"$j = 1, \dots, J$")
            eqs = [r"$\beta \sim \mathrm{GEM}(\gamma)$,   $\pi_j \sim \mathrm{DP}(\alpha_0, \beta)$",
                   r"$z_i \sim \mathrm{Cat}(\pi_{j(i)})$,   $x_i \sim F(\theta_{z_i})$"]
        else:
            node(X0, y_ps, r"$\pi_s$")
            fixed(3.2, y_ps, r"$\alpha_1$")
            arrow((3.2, y_ps), (X0, y_ps), ra=0.06)
            arrow((X0, y_beta), (X0, y_ps))
            arrow((X0, y_ps), (X0, y_pj))
            plate(0.8, -0.25, 2.45, 3.45, r"$j \in s$")
            plate(0.65, -0.65, 2.6, 4.45, r"$s = 1, \dots, S$")
            eqs = [r"$\beta \sim \mathrm{GEM}(\gamma)$,   $\pi_s \sim \mathrm{DP}(\alpha_1, \beta)$",
                   r"$\pi_j \sim \mathrm{DP}(\alpha_0, \pi_{s(j)})$",
                   r"$z_i \sim \mathrm{Cat}(\pi_{j(i)})$,   $x_i \sim \mathcal{N}(\mu_{z_i}, \lambda_{z_i}^{-1})$",
                   r"$\theta_k = (\mu_k, \lambda_k) \sim$ Normal-Gamma"]
    for i, e in enumerate(eqs):
        ax.text(0.0, -1.05 - 0.42 * i, e, fontsize=8.5, ha="left", va="center")
    ax.set_xlim(-0.1, 4.7)
    ax.set_ylim(-2.45, 6.0)
    ax.set_aspect("equal")
    ax.axis("off")


def fig_models(path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 4.9), constrained_layout=True)
    titles = ("DP mixture", "HDP: communities share atoms", "Three-level HDP of stage B")
    for ax, kind, title, letter in zip(axes, ("dp", "hdp", "nhdp"), titles, "abc"):
        _pgm(ax, kind)
        ax.set_title(title)
        _tag(ax, letter)
    fig.savefig(path)
    plt.close(fig)


def fig_franchise(path: Path) -> None:
    """The slots behind the closed-form updates: node -> community slot -> super-community slot -> global atom."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, FancyBboxPatch

    atom_hex = ("#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9")
    beta = (0.40, 0.24, 0.15, 0.10, 0.06, 0.05)
    atom_x = [5.1 + 1.4 * k for k in range(6)]
    supers = {"s = 1": (2.8, 8.2, (0, 1, 3)), "s = 2": (9.0, 14.4, (0, 2, 1))}       # slot -> atom (phi)
    comms = {"j = 1": ("s = 1", 2.8, (0, 1)), "j = 2": ("s = 1", 5.7, (0, 2)),        # slot -> super slot (psi)
             "j = 3": ("s = 2", 9.0, (1, 0)), "j = 4": ("s = 2", 11.9, (2, 1))}
    nodes = {"j = 1": (0, 0, 1, 0), "j = 2": (1, 0, 1, 1), "j = 3": (0, 0, 1, 0), "j = 4": (1, 0, 0, 1)}  # zeta
    y_atom, y_sup, y_com, y_node = 6.0, 4.3, 2.55, 0.75
    fig, ax = plt.subplots(figsize=(11.2, 4.9), constrained_layout=True)

    def box(x0, x1, y, label, h=0.95):
        ax.add_patch(FancyBboxPatch((x0, y - h / 2), x1 - x0, h, boxstyle="round,pad=0,rounding_size=0.15",
                                    facecolor="#f4f4f4", edgecolor=MUTED, lw=0.8, zorder=1))
        ax.text(x0 + 0.13, y, label, ha="left", va="center", fontsize=8, color=MUTED, zorder=2)

    def link(a, b, colour, lw=1.1):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=colour, lw=lw, zorder=1.5, solid_capstyle="round")

    for k, (x, c, b) in enumerate(zip(atom_x, atom_hex, beta)):
        ax.add_patch(Circle((x, y_atom), 0.3, facecolor=c, edgecolor=INK, lw=0.8, zorder=3))
        ax.text(x, y_atom, rf"$\theta_{k + 1}$", ha="center", va="center", fontsize=9.5, color="white", zorder=4)
        ax.add_patch(plt.Rectangle((x - 0.18, y_atom + 0.42), 0.36, 1.6 * b, facecolor=c, edgecolor="none", zorder=3))
    ax.text(atom_x[-1] + 0.55, y_atom + 0.45, r"$\beta_k$", fontsize=9, color=MUTED, va="bottom")
    sup_slot_x = {}
    for name, (x0, x1, phi) in supers.items():
        box(x0, x1, y_sup, name)
        for t, k in enumerate(phi):
            x = x0 + 1.5 + 1.75 * t
            sup_slot_x[(name, t)] = x
            link((x, y_sup + 0.27), (atom_x[k], y_atom - 0.3), atom_hex[k])
            ax.add_patch(Circle((x, y_sup), 0.27, facecolor=atom_hex[k], edgecolor=INK, lw=0.7, zorder=3))
    for name, (sup, x0, psi) in comms.items():
        box(x0, x0 + 2.5, y_com, name)
        for t, st in enumerate(psi):
            x = x0 + 1.15 + 0.85 * t
            k = supers[sup][2][st]
            link((x, y_com + 0.24), (sup_slot_x[(sup, st)], y_sup - 0.27), atom_hex[k])
            ax.add_patch(Circle((x, y_com), 0.24, facecolor=atom_hex[k], edgecolor=INK, lw=0.7, zorder=3))
            for m, slot in enumerate(nodes[name]):
                if slot == t:
                    xn = x0 + 0.4 + 0.55 * m
                    link((xn, y_node + 0.1), (x, y_com - 0.24), atom_hex[k], lw=0.9)
                    ax.add_patch(Circle((xn, y_node), 0.1, facecolor=atom_hex[k], edgecolor=INK, lw=0.5, zorder=3))
    rows = ((y_atom, "global atoms", r"$\theta_k$, weights $\beta \sim \mathrm{GEM}(\gamma)$"),
            (y_sup, "super-community slots", r"$q(\phi_{s t})$: slot $t$ of $s$ $\to$ atom"),
            (y_com, "community slots", r"$q(\psi_{j t})$: slot $t$ of $j$ $\to$ slot of $s(j)$"),
            (y_node, "nodes", r"$q(\zeta_i)$: node $i$ $\to$ slot of $j(i)$"))
    for y, head, body in rows:
        ax.text(0.0, y + 0.13, head, ha="left", va="bottom", fontsize=9, fontweight="bold")
        ax.text(0.0, y - 0.05, body, ha="left", va="top", fontsize=8.5, color=MUTED)
    ax.text(14.75, 3.4, "atom of node $i$:\n" + r"$z_i = \phi(\psi(\zeta_i))$", fontsize=9, va="center")
    ax.text(14.75, 1.9, "arrays of the updates:\n" + r"$\phi$: $S \times T_1 \times K$" + "\n" +
            r"$\psi$: $J \times T_2 \times T_1$" + "\n" + r"$\zeta$: $n \times T_2$", fontsize=8.5, va="center",
            color=MUTED)
    ax.text(14.75, 5.6, "atoms no slot points to\ncarry no nodes", fontsize=8.5, va="center", color=MUTED)
    ax.set_xlim(-0.1, 17.6)
    ax.set_ylim(0.3, 7.8)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("The three-level franchise: every node reaches an atom through two levels of slots", loc="left")
    fig.savefig(path)
    plt.close(fig)


# ----------------------------------------------------------------------------- data figures
def fig_priors(res: dict, path: Path) -> None:
    import matplotlib.pyplot as plt

    p = res["priors"]
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.3), constrained_layout=True)
    shades = {"1.0": "#0072B2", "5.0": "#E69F00", "25.0": "#CC79A7"}
    ax = axes[0]
    width = 0.27
    for i, a in enumerate(p["alphas"]):
        w = np.array(p["sticks"][str(a)])
        k = np.arange(1, w.size + 1)
        ax.bar(k + (i - 1) * width, w, width=width, color=shades[str(a)], label=rf"$\alpha = {a:g}$")
        ax.plot(k, (1 / (1 + a)) * (a / (1 + a)) ** (k - 1), color=shades[str(a)], lw=1.0, ls="--")
    ax.set_xlabel("stick $k$")
    ax.set_ylabel("weight $w_k$")
    ax.set_title(r"Stick-breaking: one draw of GEM($\alpha$)")
    ax.text(0.98, 0.62, f"first 25 of {p['sticks_drawn']} sticks\ndashed: " + r"$E[w_k]$", transform=ax.transAxes,
            ha="right", va="top", fontsize=8, color=MUTED)
    ax.legend(loc="upper right")
    _tag(ax, "a")
    ax = axes[1]
    n = np.array(p["n_grid"])
    for a in p["alphas"]:
        c = shades[str(a)]
        runs = p["crp_runs"][str(a)]
        ax.fill_between(n, runs["q05"], runs["q95"], color=c, alpha=0.18, lw=0)
        ax.plot(n, p["expected_clusters"][str(a)], color=c, lw=1.6, label=rf"$\alpha = {a:g}$")
    for d, size in p["graph_sizes"].items():
        ax.plot([size], [p["prior_clusters_at_graph_sizes_alpha1"][d]], "o", ms=4, color=GRAPH_COLOUR[d], zorder=4,
                mec="white", mew=0.6)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("customers (nodes) $n$")
    ax.set_ylabel("occupied tables $K_n$")
    ax.set_title(r"Chinese restaurant process: $E[K_n]$, 5-95% of runs")
    ax.text(0.98, 0.04, r"dots: the five graphs' sizes, $\alpha = 1$", transform=ax.transAxes, ha="right", fontsize=8,
            color=MUTED)
    ax.legend(loc="upper left")
    _tag(ax, "b")
    ax = axes[2]
    K = np.arange(1, 129)
    for a in p["alphas"]:
        ax.plot(K, p["truncation"][str(a)], color=shades[str(a)], lw=1.6, label=rf"$\alpha = {a:g}$")
    ax.axvline(64, color=MUTED, lw=0.8, ls=":")
    ax.text(66, 1e-15, "K = 64\n(stage B)", fontsize=8, color=MUTED, va="center")
    ax.set_yscale("log")
    ax.set_ylim(1e-22, 3)
    ax.set_xlabel("truncation $K$")
    ax.set_ylabel(r"$E[\sum_{k>K} w_k]$")
    ax.set_title(r"Truncation error: $(\alpha / (1 + \alpha))^K$")
    ax.legend(loc="lower left")
    _tag(ax, "c")
    fig.savefig(path)
    plt.close(fig)


def fig_sharing(res: dict, path: Path) -> None:
    import matplotlib.pyplot as plt

    s = res["sharing"]
    fig = plt.figure(figsize=(11.2, 6.4), constrained_layout=True)
    gs = fig.add_gridspec(2, 6)
    group_colours = ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]
    for col, (key, title) in enumerate((("independent", "Independent DPs: every group its own atoms"),
                                        ("hdp", "HDP: one menu of atoms, group-specific weights"))):
        ax = fig.add_subplot(gs[0, 3 * col:3 * col + 3])
        groups = s["independent"] if key == "independent" else s["hdp"]["groups"]
        for gi, grp in enumerate(groups):
            x = np.array(grp["locations"])
            w = np.array(grp["weights"])
            h = w / max(w.max(), 1e-12) * 0.85
            ax.vlines(x, gi, gi + h, color=group_colours[gi], lw=1.8)
            ax.plot(x, gi + h, "o", ms=2.8, color=group_colours[gi])
        ax.set_yticks([0.4, 1.4, 2.4, 3.4], ["group 1", "group 2", "group 3", "group 4"])
        ax.set_xlabel(r"atom location $\theta$, drawn from $H = \mathcal{N}(0, 1)$; stem height: weight")
        ax.set_title(title)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        _tag(ax, "ab"[col])
    tree = np.array(s["tree"]["super_of"])
    for col, (m, title) in enumerate((("hdp", "HDP prior: communities alike"),
                                      ("nhdp", "Three-level HDP prior: tree blocks"))):
        ax = fig.add_subplot(gs[1, 2 * col:2 * col + 2])
        S = np.array(s["similarity"][m])
        im = ax.imshow(S, cmap="viridis", vmin=0, vmax=1)
        for b in np.flatnonzero(np.diff(tree)) + 0.5:
            ax.axhline(b, color="white", lw=0.6)
            ax.axvline(b, color="white", lw=0.6)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("48 communities (6 super-communities × 8)")
        ax.set_title(title)
        _tag(ax, "cd"[col])
    cb = fig.colorbar(im, ax=fig.axes[-2:], shrink=0.8, location="right")
    cb.set_label("E[cosine similarity of two\ncommunities' atom weights]")
    ax = fig.add_subplot(gs[1, 4:6])
    a1 = [c["alpha1"] for c in s["alpha1_curve"]]
    ax.plot(a1, [c["within"] for c in s["alpha1_curve"]], "-o", ms=3.5, color=COLOUR["n-HDP"],
            label="same super-community")
    ax.plot(a1, [c["between"] for c in s["alpha1_curve"]], "-s", ms=3.5, color=MUTED, label="different ones")
    ax.axhline(s["within_between"]["hdp"]["within"], color=COLOUR["HDP"], lw=1.0, ls="--", label="HDP (no tree)")
    ax.set_xscale("log")
    _plain_ticks(ax, [0.01, 0.1, 1, 10, 100])
    ax.set_ylim(0, 1.05)
    ax.set_xlabel(r"$\alpha_1$ (super-community concentration)")
    ax.set_ylabel("E[similarity] of two communities")
    ax.set_title("How strongly the tree ties communities")
    ax.legend(loc="lower left")
    _tag(ax, "e")
    fig.savefig(path)
    plt.close(fig)


def fig_recovery(res: dict, path: Path) -> None:
    import matplotlib.pyplot as plt

    r = res["recovery"]
    gens = ("dp", "hdp", "nhdp")
    gen_name = {"dp": "DP prior", "hdp": "HDP prior", "nhdp": "three-level\nHDP prior"}
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.7), constrained_layout=True, gridspec_kw={"width_ratios": [1, 1.6]})
    ax = axes[0]
    M = np.array([[r["cells"][f"{g}|{m}"]["nmi"]["mean"] for m in MODELS] for g in gens])
    im = ax.imshow(M, cmap="magma", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ci = r["cells"][f"{gens[i]}|{MODELS[j]}"]["nmi"]["ci95"]
            ax.text(j, i, f"{M[i, j]:.2f}\n±{ci:.2f}", ha="center", va="center",
                    color="white" if M[i, j] < 0.6 else INK, fontsize=9, fontweight="bold")
    ax.set_xticks(range(3), MODELS)
    ax.set_yticks(range(3), [gen_name[g] for g in gens])
    ax.set_xlabel("model fitted")
    ax.set_ylabel("data drawn from")
    ax.set_title("NMI of the fitted atoms with the true ones")
    fig.colorbar(im, ax=ax, shrink=0.85)
    _tag(ax, "a")
    ax = axes[1]
    width = 0.26
    top = 0.0
    for j, m in enumerate(MODELS):
        for i, g in enumerate(gens):
            vals = r["cells"][f"{g}|{m}"]["effective_k"]["values"]
            x = i + (j - 1) * width
            ax.bar(x, np.mean(vals), width=width * 0.92, color=COLOUR[m], label=m if i == 0 else None)
            ax.plot(np.full(len(vals), x) + np.linspace(-0.06, 0.06, len(vals)), vals, ".", ms=3, color=INK, alpha=0.5)
            top = max(top, max(vals))
    for i, g in enumerate(gens):
        t = r["cells"][f"{g}|DP"]["true_atoms"]["mean"]
        ax.plot([i - 1.5 * width, i + 1.5 * width], [t, t], color=INK, lw=1.4, ls="--",
                label="atoms in the data (mean)" if i == 0 else None)
        top = max(top, t)
    ax.set_xticks(range(3), [gen_name[g].replace("\n", " ") for g in gens])
    ax.set_ylim(0, 1.32 * top)
    ax.set_ylabel("atoms the fit uses (≥ 1 expected node)")
    ax.set_title("How many atoms each fit keeps; dots: seeds")
    ax.legend(loc="upper left", ncol=4)
    _tag(ax, "b")
    fig.savefig(path)
    plt.close(fig)


def _line_panel(ax, xs, cells, keys, colours, key, labels=None):
    for name in keys:
        mean = [cells[f"{x}|{name}"][key]["mean"] for x in xs]
        ci = [cells[f"{x}|{name}"][key]["ci95"] for x in xs]
        ax.errorbar(xs, mean, yerr=ci, color=colours[name], marker="o", ms=4, lw=1.4, capsize=2,
                    label=(labels or {}).get(name, name))
    ax.set_xscale("log", base=2)
    _plain_ticks(ax, list(xs))
    ax.grid(True, axis="y", color=GRID, lw=0.6)


def fig_planted(res: dict, path: Path) -> None:
    import matplotlib.pyplot as plt

    p = res["planted"]
    d = p["drawn"]
    y = np.array(d["y"])
    pos = _layout(d["community"], d["super_of"])
    edges = np.array(d["edges"])
    fig = plt.figure(figsize=(11.2, 6.9), constrained_layout=True)
    gs = fig.add_gridspec(2, 12)
    ax = fig.add_subplot(gs[0, 0:3])
    _graph_panel(ax, pos, [CLASS_HEX[c] for c in y], edges, title="Planted: 3 classes")
    ax.text(0.5, -0.02, "super-communities s and s+3\n(opposite) share a class", transform=ax.transAxes, ha="center",
            va="top", fontsize=8, color=MUTED)
    _tag(ax, "a")
    for k, m in enumerate(MODELS):
        ax = fig.add_subplot(gs[0, 3 + 3 * k:6 + 3 * k])
        atoms = np.array(d["atoms"][m])
        _graph_panel(ax, pos, _atom_colours(atoms, y), edges, title=f"{m} fit: {np.unique(atoms).size} atoms (argmax)")
        if k == 0:
            ax.text(0.5, -0.02, "hue: the atom's majority class;\none shade per atom", transform=ax.transAxes,
                    ha="center", va="top", fontsize=8, color=MUTED)
        _tag(ax, "bcd"[k])
    for k, (key, label, title) in enumerate((
            ("nmi", "NMI with the planted classes", "Recovery"),
            ("atoms_per_class", "atoms per planted class", "Copies of one class"),
            ("atoms_tied_to_one_super", "share of an atom's nodes in\nits main super-community",
             "Atoms tied to super-communities"))):
        ax = fig.add_subplot(gs[1, 4 * k:4 * k + 4])
        _line_panel(ax, p["sizes"], p["cells"], MODELS, COLOUR, key)
        ax.set_xlabel("nodes per community (960 nodes in all)")
        ax.set_ylabel(label)
        if key == "atoms_tied_to_one_super":
            ax.axhline(0.5, color=MUTED, lw=0.8, ls=":")
            ax.axhline(1.0, color=MUTED, lw=0.8, ls=":")
            ax.text(0.98, 0.9, "0.5: an atom shared by its class's two super-communities\n"
                               "1: an atom confined to one", transform=ax.transAxes, ha="right", va="top",
                    fontsize=7.5, color=MUTED)
        if key == "atoms_per_class":
            ax.axhline(1.0, color=MUTED, lw=0.8, ls=":")
            ax.legend(loc="upper left")
        ax.set_title(title)
        _tag(ax, "efg"[k])
    fig.savefig(path)
    plt.close(fig)


def fig_iterations(res: dict, path: Path) -> None:
    import matplotlib.pyplot as plt

    it = res["iterations"]
    d = res["planted"]["drawn"]
    y = np.array(d["y"])
    pos = _layout(d["community"], d["super_of"])
    cols = [str(k) for k in it["kept"]] + ["final"]
    fig = plt.figure(figsize=(11.2, 5.2), constrained_layout=True)
    gs = fig.add_gridspec(2, len(cols) + 1, width_ratios=[1] * len(cols) + [1.4])
    for row, m in enumerate(("DP", "n-HDP")):
        f = it["fits"][m]
        snaps = {str(k): v for k, v in f["snapshots"].items()}
        for c, key in enumerate(cols):
            ax = fig.add_subplot(gs[row, c])
            atoms = np.array(snaps[key])
            _graph_panel(ax, pos, _atom_colours(atoms, y), size=3.5)
            label = f"iteration {key}" if key != "final" else f"final, iteration {f['iterations']}"
            ax.set_title(f"{m}: {label}" if c == 0 else label, fontsize=8.5)
            ax.text(0.5, -0.02, f"{np.unique(atoms).size} atoms (argmax)", transform=ax.transAxes, ha="center", va="top",
                    fontsize=7.5, color=MUTED)
            if c == 0:
                _tag(ax, "ab"[row])
    ax = fig.add_subplot(gs[0, -1])
    for m in ("DP", "n-HDP"):
        tr = it["fits"][m]["trace"]
        ax.plot([t["iteration"] for t in tr], [t["atoms_in_use"] for t in tr], color=COLOUR[m], lw=1.6, label=m)
    ax.set_xscale("log")
    ax.set_xlabel("iteration")
    ax.set_ylabel("atoms with ≥ 1 expected node")
    ax.set_title("Atoms in use")
    ax.legend()
    _tag(ax, "c")
    ax = fig.add_subplot(gs[1, -1])
    for m in ("DP", "n-HDP"):
        tr = [t["elbo"] for t in it["fits"][m]["trace"] if t["elbo"] is not None]
        x, gap = _gap_to_final(tr)
        ax.plot(x, gap / len(y), color=COLOUR[m], lw=1.6, label=m)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("iteration")
    ax.set_ylabel("final ELBO − ELBO, per node")
    ax.set_title("Distance to the final bound")
    _tag(ax, "d")
    fig.savefig(path)
    plt.close(fig)


def fig_depth(res: dict, path: Path) -> None:
    import matplotlib.pyplot as plt

    dp = res["depth"]
    d = res["planted"]["drawn"]
    y = np.array(d["y"])
    pos = _layout(d["community"], d["super_of"])
    edges = np.array(dp["edges"])
    fig = plt.figure(figsize=(11.2, 6.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.95])
    for k, m in enumerate(MODELS):
        ax = fig.add_subplot(gs[0, k])
        g = dp["gates"][m]
        _graph_panel(ax, pos, [CLASS_HEX[c] for c in y], edges, edge_alpha=np.array(g["values"]),
                     title=f"{m} gate: edge darkness " + r"$\langle \pi_i, \pi_j \rangle$")
        ax.text(0.5, -0.02, f"mean gate: same class {g['mean_same_class']:.2f}, cross-class "
                            f"{g['mean_cross_class']:.2f}", transform=ax.transAxes, ha="center", va="top",
                fontsize=8, color=MUTED)
        _tag(ax, "abc"[k])
    ax = fig.add_subplot(gs[1, 0:2])
    order = ["no gate", "DP", "HDP", "n-HDP", "planted super-communities"]
    colours = {"no gate": COLOUR["none"], "DP": COLOUR["DP"], "HDP": COLOUR["HDP"], "n-HDP": COLOUR["n-HDP"],
               "planted super-communities": COLOUR["planted"]}
    labels = {"no gate": "no gate (normalised adjacency)", "DP": "DP gate", "HDP": "HDP gate", "n-HDP": "n-HDP gate",
              "planted super-communities": "planted super-communities (hard gate)"}
    for name in order:
        rec = dp["probe"][name]
        x = np.array(rec["depths"], dtype=float)
        x[x == 0] = 0.5
        ax.plot(x, rec["probe_test"], marker="o", ms=3.5, lw=1.6, color=colours[name],
                ls="--" if name == "planted super-communities" else "-", label=labels[name])
    ax.axhline(1 / 3, color=MUTED, lw=0.8, ls=":")
    ax.text(0.55, 1 / 3 + 0.012, "chance (3 classes)", fontsize=7.5, color=MUTED, va="bottom", ha="left")
    ax.set_xscale("log", base=2)
    ax.set_xticks([0.5, 1, 2, 4, 8, 16, 32, 64], ["0", "1", "2", "4", "8", "16", "32", "64"])
    ax.minorticks_off()
    ax.set_xlabel("depth L (propagation steps, no training)")
    ax.set_ylabel(r"linear-probe test accuracy of $P^L X$")
    ax.set_title(f"Over-smoothing without training (mean over {dp['probe_seeds']} label splits)")
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.42), fontsize=7.5)
    ax.grid(True, axis="y", color=GRID, lw=0.6)
    _tag(ax, "d")
    ax = fig.add_subplot(gs[1, 2])
    width = 0.36
    for k, m in enumerate(MODELS):
        g = dp["gates"][m]
        ax.bar(k - width / 2, g["mean_same_class"], width, color=COLOUR[m])
        ax.bar(k + width / 2, g["mean_cross_class"], width, color=COLOUR[m], alpha=0.4, hatch="///", edgecolor="white")
    ax.set_xticks(range(3), MODELS)
    ax.set_ylabel("mean gate on an edge")
    ax.set_title("Same-class (solid) and\ncross-class (hatched) edges")
    _tag(ax, "e")
    fig.savefig(path)
    plt.close(fig)


def fig_sensitivity(res: dict, path: Path) -> None:
    import matplotlib.pyplot as plt

    s = res["sensitivity"]
    knobs = ("K", "alpha", "gamma", "signal")
    xlabel = {"K": r"truncation $K$ ($T_1, T_2 \leq K$)", "alpha": r"$\alpha_0 = \alpha_1$", "gamma": r"$\gamma$",
              "signal": "feature signal (class-mean scale)"}
    rows = (("effective_k", "atoms in use"), ("nmi", "NMI with the classes"), ("atoms_per_class", "atoms per class"))
    fig, axes = plt.subplots(3, 4, figsize=(11.2, 7.0), constrained_layout=True, sharex="col")
    for c, knob in enumerate(knobs):
        vals = s["grids"][knob]
        for r, (key, label) in enumerate(rows):
            ax = axes[r][c]
            mean = [s["cells"][f"{knob}|{v:g}"][key]["mean"] for v in vals]
            ci = [s["cells"][f"{knob}|{v:g}"][key]["ci95"] for v in vals]
            ax.errorbar(vals, mean, yerr=ci, color=COLOUR["n-HDP"], marker="o", ms=4, lw=1.4, capsize=2)
            if knob == "K" and key == "effective_k":
                ax.plot(vals, vals, color=MUTED, lw=0.8, ls=":", label="all K atoms")
            if key in ("effective_k", "atoms_per_class"):
                ax.axhline(3 if key == "effective_k" else 1, color=COLOUR["planted"], lw=1.0, ls="--",
                           label="planted truth (3 classes,\none atom per class)")
                if c == 0 and key == "effective_k":
                    ax.legend(loc="upper left", fontsize=7.5)
            ax.set_xscale("log")
            _plain_ticks(ax, vals)
            ax.grid(True, axis="y", color=GRID, lw=0.6)
            if c == 0:
                ax.set_ylabel(label)
            if r == 2:
                ax.set_xlabel(xlabel[knob])
            if r == 0:
                ax.set_title({"K": "Truncation K", "alpha": "Group concentrations",
                              "gamma": "Global concentration", "signal": "Feature signal"}[knob])
    for c, letter in enumerate("abcd"):
        _tag(axes[0][c], letter)
    fig.savefig(path)
    plt.close(fig)


def fig_real(res: dict, path: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    real = res["real"]["graphs"]
    fig, axes = plt.subplots(1, 4, figsize=(11.2, 3.5), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.25, 1, 1, 1]})
    ax = axes[0]
    for d in GRAPHS:
        x, gap = _gap_to_final(real[d]["elbo_trace"])
        ax.plot(x, gap / real[d]["nodes"], color=GRAPH_COLOUR[d], lw=1.5, label=GRAPH_NAME[d])
    ax.set_yscale("log")
    ax.set_xlabel("iteration")
    ax.set_ylabel("final ELBO − ELBO, per node")
    ax.set_title("Distance to the final bound")
    ax.legend(fontsize=7.5)
    _tag(ax, "a")
    ax = axes[1]
    x = np.arange(len(GRAPHS))
    ax.bar(x, [real[d]["effective_k"] for d in GRAPHS], color=[GRAPH_COLOUR[d] for d in GRAPHS], width=0.62)
    ax.axhline(64, color=INK, lw=1.0, ls="--")
    pri = [real[d]["prior_atoms_nhdp"] for d in GRAPHS]
    ax.errorbar(x, [p["mean"] for p in pri], yerr=[[p["mean"] - p["q05"] for p in pri], [p["q95"] - p["mean"] for p in pri]],
                fmt="D", ms=4, color=INK, mfc="white", capsize=2, lw=1.0)
    ax.set_xticks(x, [GRAPH_NAME[d] for d in GRAPHS], rotation=30, ha="right")
    ax.set_ylim(0, 92)
    ax.set_ylabel("atoms with ≥ 1 node")
    ax.set_title("Atoms in use: fit and prior")
    ax.legend(handles=[Patch(color="#9a9a9a", label="fitted (≥ 1 expected node)"),
                       Line2D([], [], color=INK, ls="--", label="truncation K = 64"),
                       Line2D([], [], color=INK, marker="D", mfc="white", ls="none", label="prior, 5-95%")],
              loc="upper center", fontsize=7, ncol=1, bbox_to_anchor=(0.5, 1.0))
    _tag(ax, "b")
    ax = axes[2]
    width = 0.38
    ax.bar(x - width / 2, [real[d]["purity"]["louvain_super_communities"] for d in GRAPHS], width, color="#9a9a9a",
           label="Louvain super-communities")
    ax.bar(x + width / 2, [real[d]["purity"]["nhdp_hard_clusters"] for d in GRAPHS], width, color=COLOUR["n-HDP"],
           label="n-HDP atoms (argmax)")
    ax.set_xticks(x, [GRAPH_NAME[d] for d in GRAPHS], rotation=30, ha="right")
    ax.set_ylim(0, 1.25)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("class purity")
    ax.set_title("Class purity of the clusters")
    ax.legend(loc="upper left", fontsize=7)
    _tag(ax, "c")
    ax = axes[3]
    ax.bar(x - width / 2, [real[d]["gates"]["mean_same"] for d in GRAPHS], width, color=COLOUR["n-HDP"],
           label="same-class edges")
    ax.bar(x + width / 2, [real[d]["gates"]["mean_cross"] for d in GRAPHS], width, color=COLOUR["n-HDP"], alpha=0.4,
           hatch="///", edgecolor="white", label="cross-class edges")
    ax.set_xticks(x, [GRAPH_NAME[d] for d in GRAPHS], rotation=30, ha="right")
    ax.set_ylim(0, 0.5)
    ax.set_ylabel(r"mean gate $\langle \pi_i, \pi_j \rangle$ (top-4)")
    ax.set_title("The gate on real edges")
    ax.legend(loc="upper right", fontsize=7)
    _tag(ax, "d")
    fig.savefig(path)
    plt.close(fig)


def fig_restarts(res: dict, path: Path) -> None:
    import matplotlib.pyplot as plt

    rs = res["restarts"]
    starts = tuple(START_COLOUR)
    fig = plt.figure(figsize=(11.2, 6.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 3)
    order = [0, 3, 1, 4, 2, 5]                            # super-communities grouped by class (s and s + 3)
    for k, name in enumerate(("k-means", "DP fit")):
        ax = fig.add_subplot(gs[0, k])
        M = np.array(rs["drawn"][name]["counts"])[:, order]
        cls = rs["drawn"][name]["majority_class"]
        ax.imshow(M, cmap="Greys", aspect="auto", vmin=0, vmax=max(M.max(), 1))
        for i, c in enumerate(cls):
            ax.add_patch(plt.Rectangle((-1.0, i - 0.5), 0.4, 1.0, color=CLASS_HEX[c], clip_on=False))
        for b in (1.5, 3.5):
            ax.axvline(b, color="white", lw=2.5)
        ax.set_xticks(range(6), [f"s{s}" for s in order])
        for j, c in enumerate((0, 0, 1, 1, 2, 2)):
            ax.get_xticklabels()[j].set_color(CLASS_HEX[c])
        ax.set_yticks([])
        ax.set_xlim(-1.05, 5.5)
        ax.set_xlabel("super-community (pairs share a class)")
        ax.set_ylabel(f"{len(cls)} atoms (strip: majority class)")
        ax.set_title(f"n-HDP from {'k-means (stage B)' if name == 'k-means' else 'the DP fit'}: nodes per cell")
        _tag(ax, "ab"[k])
    ax = fig.add_subplot(gs[0, 2])
    for j, name in enumerate(("DP fit", "planted classes")):
        for i, npc in enumerate(SIZES):
            c = rs["cells"][f"{npc}|{name}"]["elbo_gain_over_kmeans"]
            xs = np.full(len(c["values"]), i + (j - 0.5) * 0.3) + np.linspace(-0.07, 0.07, len(c["values"]))
            ax.plot(xs, c["values"], ".", ms=4, color=START_COLOUR[name], alpha=0.6)
            ax.errorbar([i + (j - 0.5) * 0.3], [c["mean"]], yerr=[c["ci95"]], fmt="o", ms=5, color=START_COLOUR[name],
                        capsize=2, label=f"from the {name}" if i == 0 else None)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(range(len(SIZES)), [str(s) for s in SIZES])
    ax.set_xlabel("nodes per community")
    ax.set_ylabel("ELBO per node minus the k-means start's")
    ax.set_title("Same model, same K = 64: the bound by start")
    ax.legend(loc="lower right", fontsize=7.5)
    ax.grid(True, axis="y", color=GRID, lw=0.6)
    _tag(ax, "c")
    labels = {"k-means": "k-means start (stage B)", "DP fit": "start from the DP fit",
              "planted classes": "start from the planted classes"}
    for k, (key, label, title) in enumerate((("nmi", "NMI with the planted classes", "Recovery by start"),
                                             ("atoms_per_class", "atoms per planted class", "Copies by start"),
                                             ("effective_k", "atoms in use", "Atoms by start"))):
        ax = fig.add_subplot(gs[1, k])
        _line_panel(ax, SIZES, rs["cells"], starts, START_COLOUR, key, labels)
        if key != "nmi":
            ax.axhline(1 if key == "atoms_per_class" else 3, color=MUTED, lw=0.8, ls=":")
        ax.set_xlabel("nodes per community (960 nodes in all)")
        ax.set_ylabel(label)
        ax.set_title(title)
        if key == "atoms_per_class":
            ax.legend(loc="upper left", fontsize=7.5)
        _tag(ax, "def"[k])
    fig.savefig(path)
    plt.close(fig)


FIGURES = {"bnp_0_models.png": fig_models, "bnp_0_franchise.png": fig_franchise, "bnp_1_priors.png": fig_priors,
           "bnp_2_sharing.png": fig_sharing, "bnp_3_recovery.png": fig_recovery, "bnp_4_planted.png": fig_planted,
           "bnp_5_iterations.png": fig_iterations, "bnp_6_depth.png": fig_depth,
           "bnp_7_sensitivity.png": fig_sensitivity, "bnp_8_real_graphs.png": fig_real,
           "bnp_9_restarts.png": fig_restarts}
NO_DATA = {"bnp_0_models.png", "bnp_0_franchise.png"}


def draw(res: dict, out: Path) -> list[Path]:
    style()
    paths = []
    for name, f in FIGURES.items():
        path = out / name
        f(path) if name in NO_DATA else f(res, path)
        paths.append(path)
    return paths


# ============================================================================= main
def provenance(argv, started) -> dict:
    def git(*args):
        try:
            return subprocess.run(["git", *args], capture_output=True, text=True, check=True, cwd=ROOT).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    import scipy
    import sklearn

    return {"command": "python examples/bnp_demo.py " + " ".join(argv), "code_commit": git("rev-parse", "HEAD"),
            "uncommitted_changes": bool(git("status", "--porcelain", "--untracked-files=no", "--", "nhdp_gnn")),
            "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "sklearn": sklearn.__version__, "seconds": round(time.perf_counter() - started, 1),
            "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


PARTS = ("priors", "sharing", "recovery", "planted", "iterations", "depth", "sensitivity", "restarts", "real")


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--figures-only", action="store_true")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "results.json"
    started = time.perf_counter()
    if args.figures_only:
        res = json.loads(path.read_text())
    else:
        run = {"priors": lambda: part_priors(args.seeds), "sharing": lambda: part_sharing(args.seeds),
               "recovery": lambda: part_recovery(args.seeds), "planted": lambda: part_planted(args.seeds),
               "iterations": part_iterations, "depth": lambda: part_depth(min(args.seeds, 5)),
               "sensitivity": lambda: part_sensitivity(args.seeds), "restarts": lambda: part_restarts(args.seeds),
               "real": part_real}
        res = {"seeds": args.seeds}
        for name in PARTS:
            t = time.perf_counter()
            res[name] = run[name]()
            print(f"{name}: {time.perf_counter() - t:.0f} s", flush=True)
        res["provenance"] = provenance(argv, started)
        path.write_text(json.dumps(res) + "\n")
    for p in draw(res, args.out):
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
