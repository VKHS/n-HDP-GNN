"""nhdp_gnn.bnp: draws from the DP, HDP and nested-HDP priors, and the iteration callback of the n-HDP fit."""
import numpy as np
import pytest

from nhdp_gnn import bnp
from nhdp_gnn.nhdp import NHDPConfig, fit_nhdp, make_shards


def test_stick_breaking_sums_to_one_and_shrinks_on_average():
    rng = np.random.default_rng(0)
    draws = np.stack([bnp.stick_breaking(2.0, 30, rng) for _ in range(4000)])
    assert np.allclose(draws.sum(1), 1.0) and (draws >= 0).all()
    expected = (1 / 3) * (2 / 3) ** np.arange(5)                       # E[w_k] = 1/(1+a) (a/(1+a))^(k-1)
    assert np.allclose(draws[:, :5].mean(0), expected, atol=0.01)


def test_expected_clusters_matches_the_closed_form_and_simulation():
    assert bnp.expected_clusters(1.0, [1, 2, 3]) == pytest.approx([1.0, 1.5, 1.5 + 1 / 3])
    rng = np.random.default_rng(1)
    runs = np.stack([bnp.crp_occupied(5.0, 2000, rng) for _ in range(400)])
    assert runs[:, -1].mean() == pytest.approx(bnp.expected_clusters(5.0, 2000)[0], rel=0.03)
    assert bnp.truncation_mass(1.0, 64) == pytest.approx(0.5 ** 64)


def test_dirichlet_stays_exact_for_tiny_parameters():
    rng = np.random.default_rng(2)
    w = bnp.dirichlet(np.full(50, 1e-12), rng)
    assert np.isfinite(w).all() and w.sum() == pytest.approx(1.0) and w.max() > 0.999   # one atom takes it all
    big = np.stack([bnp.dirichlet(np.array([2.0, 3.0, 5.0]), rng) for _ in range(20000)])
    assert big.mean(0) == pytest.approx([0.2, 0.3, 0.5], abs=0.01)
    assert bnp.dirichlet(np.array([0.0, 1.0, 1.0]), rng)[0] == 0.0
    with pytest.raises(ValueError):
        bnp.dirichlet(np.ones((2, 3)), rng)


def test_the_nested_prior_ties_communities_of_one_super_community():
    community, super_of = bnp.tree(4, 6, 10)
    assert community.size == 240 and super_of.size == 24
    rng = np.random.default_rng(3)

    def within_minus_between(model):
        diffs = []
        for _ in range(60):
            W = bnp.community_measures(model, super_of, 40, 2.0, 1.0, 1.0, rng)
            W = W / np.linalg.norm(W, axis=1, keepdims=True)
            S = W @ W.T
            same = super_of[:, None] == super_of[None, :]
            off = ~np.eye(len(super_of), dtype=bool)
            diffs.append(S[same & off].mean() - S[~same].mean())
        return float(np.mean(diffs))

    assert within_minus_between("nhdp") > 0.1 > abs(within_minus_between("hdp"))
    labels = bnp.sample_labels("nhdp", community, super_of, 40, rng)
    assert labels.shape == (240,) and labels.max() < 40
    x = bnp.sample_features(labels, 8, 3.0, rng, K=40)
    assert x.shape == (240, 8)


def test_the_callback_sees_every_iteration_and_the_final_state():
    rng = np.random.default_rng(4)
    community, super_of = bnp.tree(3, 4, 20)
    labels = bnp.sample_labels("dp", community, super_of, 6, rng, gamma=2.0)
    X = bnp.sample_features(labels, 4, 4.0, rng, K=6)
    cfg = NHDPConfig(K=8, T1=4, T2=2, max_iter=30, seed=0)
    seen = []
    res = fit_nhdp(make_shards(X, community, super_of, cfg), cfg,
                   callback=lambda it, R, elbo: seen.append((it, R.copy(), elbo)))
    assert [s[0] for s in seen] == list(range(1, res.n_iter + 1)) and seen[0][2] is None
    assert np.allclose(seen[-1][1], res.R) and seen[-1][2] == res.elbo_trace[-1]


def test_the_fit_can_start_from_given_labels():
    rng = np.random.default_rng(5)
    community, super_of = bnp.tree(2, 3, 30)
    labels = np.repeat([0, 1], 90)                                        # two well-separated clusters
    X = np.where(labels[:, None] == 0, -5.0, 5.0) + rng.normal(size=(180, 3))
    cfg = NHDPConfig(K=6, T1=3, T2=2, max_iter=50, seed=0)
    start = np.where(labels == 0, 4, 2)                                    # any two of the six atoms
    first = []
    res = fit_nhdp(make_shards(X, community, super_of, cfg), cfg, init_labels=start,
                   callback=lambda it, R, elbo: first.append(R.argmax(1)) if it == 1 else None)
    assert set(np.unique(first[0])) == {2, 4} and set(np.unique(res.R.argmax(1))) == {2, 4}
    assert res.effective_k == 2
    with pytest.raises(ValueError):
        fit_nhdp(make_shards(X, community, super_of, cfg), cfg, init_labels=np.full(180, 6))
