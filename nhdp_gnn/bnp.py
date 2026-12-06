"""The priors behind stage B, as code (torch-free): the Dirichlet process, the hierarchical DP and the nested HDP.

These functions draw from the priors that ``nhdp.py`` fits, so their behaviour can be shown and compared (README,
"The statistical model"; ``examples/bnp_demo.py``):

stick_breaking        a draw of GEM(alpha) truncated at K sticks (the last stick takes the rest)
expected_clusters     E[number of occupied tables after n customers of a CRP(alpha)] = sum_i alpha / (alpha + i - 1)
crp_occupied          one path of that number: the tables are opened by independent Bernoulli(alpha / (alpha + i - 1))
truncation_mass       E[weight beyond the first K sticks of GEM(alpha)] = (alpha / (1 + alpha))^K
dirichlet             a Dirichlet draw that stays exact for very small parameters (log-space gamma variates)
tree                  a community tree: community of every node and super-community of every community
sample_labels         atom labels of the nodes of a tree under the DP, HDP or nested-HDP prior with K atoms
sample_features       Gaussian features around one mean per atom, the likelihood ``nhdp.py`` assumes
community_measures    each community's distribution over the K atoms under the HDP or nested-HDP prior

With a base measure of K atoms with weights beta, DP(a, beta) gives Dirichlet(a beta) on those atoms exactly, so the
group-level draws below are exact for the K-atom truncation:

    DP      beta ~ GEM(gamma);                              z_i ~ Cat(beta)
    HDP     beta ~ GEM(gamma); pi_j ~ Dir(alpha0 beta);     z_i ~ Cat(pi_j(i))
    n-HDP   beta ~ GEM(gamma); pi_s ~ Dir(alpha1 beta); pi_j ~ Dir(alpha0 pi_s(j)); z_i ~ Cat(pi_j(i))

``nhdp.py`` represents the same model with a finite number of slots per group (T1, T2) mapped to atoms, the
Chinese-restaurant-franchise representation that makes the variational updates closed-form.
"""
from __future__ import annotations

import numpy as np


def stick_breaking(alpha: float, K: int, rng: np.random.Generator) -> np.ndarray:
    """w ~ GEM(alpha) truncated at K: v_k ~ Beta(1, alpha) for k < K, v_K = 1, w_k = v_k prod_{l<k} (1 - v_l)."""
    v = rng.beta(1.0, alpha, size=K)
    v[-1] = 1.0
    rest = np.concatenate([[1.0], np.cumprod(1.0 - v[:-1])])
    return v * rest


def expected_clusters(alpha: float, n) -> np.ndarray:
    """E[K_n] of a CRP(alpha) after n customers, for every n in ``n`` (array-like of positive integers)."""
    n = np.atleast_1d(np.asarray(n, dtype=np.int64))
    top = int(n.max())
    cum = np.cumsum(alpha / (alpha + np.arange(top)))
    return cum[n - 1]


def crp_occupied(alpha: float, n: int, rng: np.random.Generator) -> np.ndarray:
    """K_1..K_n of one CRP(alpha) run: customer i opens a table with probability alpha / (alpha + i - 1)."""
    p = alpha / (alpha + np.arange(n))
    return np.cumsum(rng.random(n) < p)


def truncation_mass(alpha: float, K) -> np.ndarray:
    """E[sum_{k>K} w_k] for w ~ GEM(alpha)."""
    return (alpha / (1.0 + alpha)) ** np.asarray(K, dtype=np.float64)


def dirichlet(conc: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One Dirichlet(conc) draw (1-D), exact for tiny parameters.

    numpy's sampler underflows to 0/0 when every parameter is very small; here log G_k = log Gamma(c_k + 1) +
    log(U_k) / c_k (the Gamma(c) = Gamma(c + 1) U^(1/c) identity) and the draw is a softmax of the logs.  Entries
    with a zero parameter get zero weight.  When every log is -inf (parameters near the smallest float), the draw
    is a vertex chosen with probability c_k / sum(c), the limit of the Dirichlet as all parameters go to 0.
    """
    conc = np.asarray(conc, dtype=np.float64)
    if conc.ndim != 1:
        raise ValueError("dirichlet draws one vector: conc must be 1-D")
    out = np.zeros_like(conc)
    pos = conc > 0
    c = conc[pos]
    with np.errstate(over="ignore", divide="ignore"):
        logg = np.log(rng.gamma(c + 1.0)) + np.log(np.maximum(rng.random(c.size), 1e-300)) / c
    top = logg.max()
    if np.isfinite(top):
        w = np.exp(logg - top)
    else:
        w = np.zeros(c.size)
        w[rng.choice(c.size, p=c / c.sum())] = 1.0
    out[pos] = w / w.sum()
    return out


def tree(num_super: int, comm_per_super: int, nodes_per_comm: int) -> tuple[np.ndarray, np.ndarray]:
    """(community of every node, super-community of every community) of a balanced tree."""
    J = num_super * comm_per_super
    return np.repeat(np.arange(J), nodes_per_comm), np.repeat(np.arange(num_super), comm_per_super)


def community_measures(model: str, super_of: np.ndarray, K: int, gamma: float, alpha1: float, alpha0: float,
                       rng: np.random.Generator) -> np.ndarray:
    """(J, K): each community's weights over the K global atoms, drawn from the HDP or the nested-HDP prior."""
    beta = stick_breaking(gamma, K, rng)
    J = super_of.size
    if model == "hdp":
        return np.stack([dirichlet(alpha0 * beta, rng) for _ in range(J)])
    if model != "nhdp":
        raise ValueError(f"model must be 'hdp' or 'nhdp', not {model!r}")
    pis = np.stack([dirichlet(alpha1 * beta, rng) for _ in range(int(super_of.max()) + 1)])
    return np.stack([dirichlet(alpha0 * pis[s], rng) for s in super_of])


def sample_labels(model: str, community: np.ndarray, super_of: np.ndarray, K: int, rng: np.random.Generator,
                  gamma: float = 1.0, alpha1: float = 1.0, alpha0: float = 1.0) -> np.ndarray:
    """Atom label of every node under the 'dp', 'hdp' or 'nhdp' prior (K-atom truncation)."""
    n = community.size
    if model == "dp":
        beta = stick_breaking(gamma, K, rng)
        return rng.choice(K, size=n, p=beta)
    W = community_measures(model, super_of, K, gamma, alpha1, alpha0, rng)
    u = rng.random(n)
    cdf = np.cumsum(W[community], axis=1)
    return np.minimum((u[:, None] > cdf).sum(1), K - 1)


def sample_features(labels: np.ndarray, dim: int, separation: float, rng: np.random.Generator,
                    K: int | None = None) -> np.ndarray:
    """x_i = mu_{label_i} + N(0, I): atom means drawn from N(0, separation^2 I)."""
    K = int(labels.max()) + 1 if K is None else K
    means = rng.normal(scale=separation, size=(K, dim))
    return means[labels] + rng.normal(size=(labels.size, dim))
