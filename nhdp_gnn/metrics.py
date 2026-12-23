"""Evaluation metrics: over-smoothing diagnostics, clustering quality, statistics.

madgap           MADGap of Chen et al. (AAAI 2020): mean cosine distance over remote
                 pairs (>= remote_hops) minus over neighbour pairs (1..neighbor_hops).
centroid_gap     The class-separation statistic defined in the paper's Eq. (28):
                 inter-class centroid cosine distance minus intra-class spread on
                 L2-normalised embeddings.  Multi-label data: per label (positive vs
                 negative centroid), micro-averaged by positive count.
kmeans_nmi_ari   k-means on L2-normalised embeddings, k = #classes; NMI and ARI
                 against the labels (protocol of the paper's Table 5).
partition_purity Accuracy of the best predictor that is constant within each cell of a
                 partition.  For propagation confined to communities this bounds the
                 accuracy of the infinite-depth limit (see docs/METHOD.md).
class_scores     Macro-F1 and balanced accuracy, for classes of very different size.
planted_report   For a graph with planted topics (tag.py): what the assignment and the gate do, against the truth.
score            The reported metric: accuracy from logits or predicted classes, or the
                 mean ROC-AUC over labels for multi-label data.
mean_ci, paired_difference, holm, variance_components
                 Statistics of the tables: t-intervals, paired differences between two
                 models over the same seeds (interval, Cohen's d_z, wins and losses,
                 paired t and Wilcoxon p-values), Holm-Bonferroni adjustment, and the
                 split of the variance between split seeds, initialisation seeds and the rest.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse, stats
from scipy.sparse import csgraph
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def score(outputs: np.ndarray, y: np.ndarray, mask: np.ndarray, multilabel: bool) -> float:
    """Accuracy of ``outputs`` (logits, or predicted classes when 1-D) on ``mask``; mean ROC-AUC over the labels
    that have both classes on ``mask`` for multi-label data.  NaN on an empty mask."""
    if mask.sum() == 0:
        return float("nan")
    if multilabel:
        from sklearn.metrics import roc_auc_score

        yt, yp = y[mask], outputs[mask]
        cols = [c for c in range(yt.shape[1]) if 0 < yt[:, c].sum() < yt.shape[0]]
        return float(np.mean([roc_auc_score(yt[:, c], yp[:, c]) for c in cols])) if cols else float("nan")
    pred = outputs if outputs.ndim == 1 else outputs.argmax(1)
    return float((pred[mask] == y[mask]).mean())


def class_scores(outputs: np.ndarray, y: np.ndarray, mask: np.ndarray) -> dict:
    """Macro-F1 and balanced accuracy (mean recall) on ``mask`` over the classes that occur there."""
    pred = (outputs if outputs.ndim == 1 else outputs.argmax(1))[mask]
    true = np.asarray(y)[mask]
    n = int(max(pred.max(), true.max())) + 1
    hit = np.bincount(true[pred == true], minlength=n).astype(np.float64)
    n_true, n_pred = np.bincount(true, minlength=n), np.bincount(pred, minlength=n)
    seen = n_true > 0
    return {"macro_f1": float((2 * hit / np.maximum(n_true + n_pred, 1))[seen].mean()),
            "balanced_acc": float((hit / np.maximum(n_true, 1))[seen].mean())}


def planted_report(edge_index: np.ndarray, y: np.ndarray, topic: np.ndarray | None, R: np.ndarray | None,
                   gate: np.ndarray | None = None) -> dict:
    """The assignment R (N x K) and its gate on the edges against the classes and, where they are known, the planted
    topics (``topic`` is None for a real graph).

    ``homophily`` is the share of the edges that join one class, ``homophily_gated`` the same share with every edge
    weighted by its gate: what the gate changes in the messages.  ``gate_same_class`` and ``gate_cross_class`` are
    the mean gate of the two kinds of edges, ``gate_auc`` the probability that an edge inside a class has the
    larger gate of the two (ties count half)."""
    src, dst = np.asarray(edge_index)
    same = np.asarray(y)[src] == np.asarray(y)[dst]
    out = {"homophily": float(same.mean())}
    if R is None:
        return out
    g = np.clip(np.einsum("ek,ek->e", R[src], R[dst]), 0.0, 1.0) if gate is None else np.asarray(gate)
    out.update({
        "homophily_gated": float(g[same].sum() / max(g.sum(), 1e-12)), "gate_mean": float(g.mean()),
        "gate_same_class": float(g[same].mean()) if same.any() else float("nan"),
        "gate_cross_class": float(g[~same].mean()) if (~same).any() else float("nan"),
        "gate_auc": _auc(g, same)})
    if (R < 0).any():                                    # the cosine control: directions, not clusters
        return out
    lab = R.argmax(1)
    size = np.sort(np.bincount(lab))[::-1]
    out.update({
        "atoms": int((size > 0).sum()), "atoms_90": int(np.searchsorted(np.cumsum(size), 0.9 * lab.size) + 1),
        "nmi_class": float(normalized_mutual_info_score(y, lab)), "purity_class": partition_purity(lab, np.asarray(y))})
    if topic is not None:
        t = np.asarray(topic)
        out.update({"gate_same_topic": float(g[t[src] == t[dst]].mean()), "purity_topic": partition_purity(lab, t),
                    "nmi_topic": float(normalized_mutual_info_score(t, lab))})
    return out


def _auc(score_: np.ndarray, positive: np.ndarray) -> float:
    n1, n0 = int(positive.sum()), int((~positive).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = stats.rankdata(score_)
    return float((r[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _l2n(H: np.ndarray) -> np.ndarray:
    H = np.asarray(H, dtype=np.float64)
    return H / np.maximum(np.linalg.norm(H, axis=1, keepdims=True), 1e-12)


def _sym_adjacency(edge_index: np.ndarray, num_nodes: int) -> sparse.csr_matrix:
    src, dst = np.asarray(edge_index)
    keep = src != dst
    A = sparse.csr_matrix((np.ones(int(keep.sum())), (src[keep], dst[keep])), shape=(num_nodes, num_nodes))
    return ((A + A.T) > 0).astype(np.float64).tocsr()


def madgap_pairs(edge_index: np.ndarray, num_nodes: int, neighbor_hops: int = 3, remote_hops: int = 8,
                 max_sources: int = 1000, max_targets: int = 20000, seed: int = 0, budget: float = 5e7) -> dict:
    """Seeded source/target sample and its neighbour/remote masks; reusable across embeddings of one graph."""
    rng = np.random.default_rng(seed)
    A = _sym_adjacency(edge_index, num_nodes)
    n_src = int(min(max_sources, num_nodes, max(16, budget // num_nodes)))
    sources = np.sort(rng.choice(num_nodes, size=n_src, replace=False))
    targets = (np.arange(num_nodes) if num_nodes <= max_targets
               else np.sort(rng.choice(num_nodes, size=max_targets, replace=False)))
    hops = csgraph.shortest_path(A, directed=False, unweighted=True, indices=sources)[:, targets]
    return {"sources": sources, "targets": targets, "remote": hops >= remote_hops,
            "neighbor": (hops >= 1) & (hops <= neighbor_hops)}


def madgap_from_pairs(H: np.ndarray, pairs: dict) -> float:
    Hn = _l2n(H)
    D = np.clip(1.0 - Hn[pairs["sources"]] @ Hn[pairs["targets"]].T, 0.0, 2.0)

    def mad(mask: np.ndarray) -> float:
        Dm = D * mask
        cnt = (Dm > 0).sum(1)
        node = np.where(cnt > 0, Dm.sum(1) / np.maximum(cnt, 1), 0.0)
        return float(node[node > 0].mean()) if (node > 0).any() else 0.0

    return mad(pairs["remote"]) - mad(pairs["neighbor"])


def madgap(H: np.ndarray, edge_index: np.ndarray, num_nodes: int, neighbor_hops: int = 3,
           remote_hops: int = 8, max_sources: int = 1000, max_targets: int = 20000,
           seed: int = 0, budget: float = 5e7) -> float:
    """Topological MADGap (Chen et al. 2020) on a seeded sample of source/target nodes.

    Unreachable pairs count as remote, as in the original mask construction.
    """
    return madgap_from_pairs(H, madgap_pairs(edge_index, num_nodes, neighbor_hops, remote_hops, max_sources,
                                             max_targets, seed, budget))


def centroid_gap(H: np.ndarray, y: np.ndarray) -> float:
    """Paper Eq. (28): inter-class centroid distance minus intra-class spread (cosine)."""
    Hn = _l2n(H)
    y = np.asarray(y)
    if y.ndim == 1:
        classes, yi = np.unique(y, return_inverse=True)
        if classes.size < 2:
            return 0.0
        mu = _l2n(np.stack([Hn[yi == c].mean(0) for c in range(classes.size)]))
        cos = mu @ mu.T
        iu = np.triu_indices(classes.size, 1)
        inter = float(np.mean(1.0 - cos[iu]))
        intra = float(np.mean(1.0 - np.einsum("nd,nd->n", Hn, mu[yi])))
        return inter - intra
    gaps, weights = [], []
    for l in range(y.shape[1]):
        pos = y[:, l] > 0
        n_pos = int(pos.sum())
        if n_pos == 0 or n_pos == y.shape[0]:
            continue
        mu = _l2n(np.stack([Hn[pos].mean(0), Hn[~pos].mean(0)]))
        inter = 1.0 - float(mu[0] @ mu[1])
        own = np.where(pos[:, None], mu[0][None, :], mu[1][None, :])
        intra = float(np.mean(1.0 - np.einsum("nd,nd->n", Hn, own)))
        gaps.append(inter - intra)
        weights.append(n_pos)
    return float(np.average(gaps, weights=weights)) if gaps else 0.0


def kmeans_nmi_ari(H: np.ndarray, y: np.ndarray, seed: int = 0, n_init: int = 10) -> dict:
    """k-means (k = #classes) on L2-normalised embeddings; NMI/ARI vs labels.

    Multi-label: ``micro`` uses one k-means with k = #labels and averages per-label
    NMI/ARI weighted by positives; ``dominant`` assigns each node its globally most
    frequent positive label (nodes without labels form one extra class).
    """
    Hn = _l2n(H)
    y = np.asarray(y)
    if y.ndim == 1:
        k = np.unique(y).size
        pred = KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit_predict(Hn)
        return {"nmi": float(normalized_mutual_info_score(y, pred)), "ari": float(adjusted_rand_score(y, pred))}
    yb = (y > 0).astype(np.int64)
    pos = yb.sum(0)
    valid = np.flatnonzero((pos > 0) & (pos < yb.shape[0]))
    pred = KMeans(n_clusters=max(2, valid.size), n_init=n_init, random_state=seed).fit_predict(Hn)
    nmi = [normalized_mutual_info_score(yb[:, l], pred) for l in valid]
    ari = [adjusted_rand_score(yb[:, l], pred) for l in valid]
    w = pos[valid]
    rank = np.argsort(np.argsort(-pos))                   # 0 = most frequent label
    masked = np.where(yb > 0, rank[None, :], yb.shape[1])
    dom = masked.min(1)
    k_dom = np.unique(dom).size
    pred_dom = KMeans(n_clusters=max(2, k_dom), n_init=n_init, random_state=seed).fit_predict(Hn)
    return {"nmi": float(np.average(nmi, weights=w)), "ari": float(np.average(ari, weights=w)),
            "nmi_dominant": float(normalized_mutual_info_score(dom, pred_dom)),
            "ari_dominant": float(adjusted_rand_score(dom, pred_dom))}


def partition_purity(cells: np.ndarray, y: np.ndarray) -> float:
    """sum over cells of the majority-class count, divided by N."""
    cells, y = np.asarray(cells), np.asarray(y)
    _, ci = np.unique(cells, return_inverse=True)
    _, yi = np.unique(y, return_inverse=True)
    table = sparse.csr_matrix((np.ones(y.size), (ci, yi))).toarray()
    return float(table.max(1).sum() / y.size)


def edge_homophily(edge_index: np.ndarray, y: np.ndarray) -> float:
    src, dst = np.asarray(edge_index)
    keep = src != dst
    return float(np.mean(np.asarray(y)[src[keep]] == np.asarray(y)[dst[keep]])) if keep.any() else 0.0


def mean_ci(values, conf: float = 0.95) -> tuple[float, float]:
    """Mean and half-width of the t-based confidence interval."""
    v = np.asarray(values, dtype=np.float64)
    if v.size < 2:
        return (float(v.mean()) if v.size else float("nan")), float("nan")
    h = stats.t.ppf(0.5 + conf / 2.0, v.size - 1) * v.std(ddof=1) / np.sqrt(v.size)
    return float(v.mean()), float(h)


def paired_wilcoxon(a, b) -> float:
    """Two-sided Wilcoxon signed-rank p-value for paired runs (same seeds)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.size != b.size or a.size < 2 or np.allclose(a, b):
        return float("nan")
    return float(stats.wilcoxon(a, b).pvalue)


def paired_difference(a, b, conf: float = 0.95) -> dict:
    """``a - b`` over paired runs (the same seeds): the mean difference and the half-width of its t-interval, Cohen's
    d_z (the mean difference over the standard deviation of the differences), the numbers of seeds on which ``a``
    is above, equal to and below ``b``, and the two-sided p-values of the paired t-test and of the Wilcoxon
    signed-rank test.  A quantity that is undefined (fewer than two pairs; differences that do not vary) is NaN."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    d = a - b
    out = {"n": int(d.size), "mean": float("nan"), "ci95": float("nan"), "dz": float("nan"),
           "wins": int((d > 0).sum()), "ties": int((d == 0).sum()), "losses": int((d < 0).sum()),
           "p_t": float("nan"), "p_wilcoxon": float("nan")}
    if d.size == 0:
        return out
    out["mean"] = float(d.mean())
    if d.size >= 2:
        sd = float(d.std(ddof=1))
        out["ci95"] = float(stats.t.ppf(0.5 + conf / 2.0, d.size - 1) * sd / np.sqrt(d.size))
        if sd > 0:
            out["dz"] = out["mean"] / sd
            out["p_t"] = float(stats.ttest_rel(a, b).pvalue)
        out["p_wilcoxon"] = paired_wilcoxon(a, b)
    return out


def holm(pvalues) -> list:
    """Holm-Bonferroni adjusted p-values, in the order given; NaN entries stay NaN and are not counted in the family."""
    p = np.asarray(pvalues, dtype=np.float64)
    out = np.full(p.shape, np.nan)
    finite = np.flatnonzero(np.isfinite(p))
    m, running = finite.size, 0.0
    for rank, i in enumerate(finite[np.argsort(p[finite], kind="stable")]):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out.tolist()


def variance_components(values: dict) -> dict:
    """Split the variance of runs indexed by (split seed, initialisation seed) into a split part, an initialisation
    part and a residual: the ANOVA estimators of a two-way crossed random-effects model with one run per pair, in
    which the residual holds the interaction and everything else (CPU model included) that one run per pair cannot
    separate.  Only a complete grid is used: split seeds or initialisation seeds with a missing run are dropped (the
    one with the most missing runs first) and listed.  A negative estimate is reported as 0 and named in
    ``truncated``."""
    rows = sorted({k[0] for k in values})
    cols = sorted({k[1] for k in values})
    dropped = {"split": [], "init": []}
    while rows and cols:
        miss_r = {r: sum((r, c) not in values for c in cols) for r in rows}
        miss_c = {c: sum((r, c) not in values for r in rows) for c in cols}
        if not any(miss_r.values()):
            break
        r_worst, c_worst = max(miss_r, key=miss_r.get), max(miss_c, key=miss_c.get)
        if miss_r[r_worst] / len(cols) >= miss_c[c_worst] / len(rows):
            rows.remove(r_worst)
            dropped["split"].append(r_worst)
        else:
            cols.remove(c_worst)
            dropped["init"].append(c_worst)
    out = {"n_split": len(rows), "n_init": len(cols), "dropped": dropped, "truncated": []}
    if len(rows) < 2 or len(cols) < 2:
        return {**out, "split": float("nan"), "init": float("nan"), "residual": float("nan")}
    Y = np.array([[values[(r, c)] for c in cols] for r in rows], dtype=np.float64)
    n_r, n_c = Y.shape
    grand, rm, cm = Y.mean(), Y.mean(1), Y.mean(0)
    resid = Y - rm[:, None] - cm[None, :] + grand
    ms_r = n_c * ((rm - grand) ** 2).sum() / (n_r - 1)
    ms_c = n_r * ((cm - grand) ** 2).sum() / (n_c - 1)
    ms_e = (resid ** 2).sum() / ((n_r - 1) * (n_c - 1))
    comp = {"split": (ms_r - ms_e) / n_c, "init": (ms_c - ms_e) / n_r, "residual": ms_e}
    for name in ("split", "init"):
        if comp[name] < 0:
            out["truncated"].append(name)
            comp[name] = 0.0
    total = sum(comp.values())
    out.update({k: float(v) for k, v in comp.items()})
    out["total_sd"] = float(np.sqrt(total))
    out["shares"] = {k: (float(v / total) if total > 0 else float("nan")) for k, v in comp.items()}
    out["residuals"] = {(r, c): float(resid[i, j]) for i, r in enumerate(rows) for j, c in enumerate(cols)}
    return out

