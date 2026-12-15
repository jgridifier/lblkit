"""Gromov-Wasserstein across representations (lblkit.ot.gw)."""

import numpy as np

from lblkit.ot import gw as GW


def _two_views(n=60, d=8, seed=0):
    """The same points seen through two unrelated linear maps plus noise: no shared coordinates."""
    rng = np.random.default_rng(seed)
    Z = np.vstack([rng.normal(c, 0.3, size=(n // 4, d)) for c in rng.normal(0, 2, size=(4, d))])
    X = Z @ rng.normal(size=(d, 12)) + 0.05 * rng.normal(size=(len(Z), 12))
    perm = rng.permutation(len(Z))
    Y = (Z @ rng.normal(size=(d, 20)))[perm] + 0.05 * rng.normal(size=(len(Z), 20))
    truth = np.argsort(perm)  # source i is target truth[i]
    return X, Y, truth


def test_gw_grad_matches_brute_force():
    rng = np.random.default_rng(1)
    C1 = rng.random((4, 4)); C1 = C1 + C1.T
    C2 = rng.random((5, 5)); C2 = C2 + C2.T
    T = rng.random((4, 5))
    G = GW._kernel_gw_grad(C1, C2, T)
    B = np.array([[sum((C1[i, k] - C2[j, l]) ** 2 * T[k, l] for k in range(4) for l in range(5))
                   for j in range(5)] for i in range(4)])
    assert np.allclose(G, B)


def test_geodesic_is_a_metric_on_a_line():
    X = np.c_[np.cos(np.linspace(0, 1.2, 30)), np.sin(np.linspace(0, 1.2, 30))]
    D = GW._kernel_geodesic(GW.cosine_distance(X), 2)
    assert np.allclose(D, D.T) and (np.diag(D) == 0).all()
    assert D[0, -1] >= D[0, 15] >= D[0, 1]


def test_anchors_plus_shape_beat_anchors_alone():
    wins = []
    for seed in range(3):
        X, Y, truth = _two_views(seed=seed)
        rng = np.random.default_rng(seed)
        A = rng.choice(len(X), 6, replace=False)
        anchors = [(int(i), int(truth[i])) for i in A]
        rest = np.setdiff1d(np.arange(len(X)), A)
        rel = -GW.relative_cost(X, Y, anchors)
        res = GW.align_spaces(X, Y, anchors, GW.GWConfig(knn=6))
        S = res.similarity()
        acc = lambda M: np.mean(M[rest].argmax(1) == truth[rest])  # noqa: E731
        wins.append(acc(S) - acc(rel))
        assert np.allclose(res.plan.sum(1), 1 / len(X), atol=1e-3)  # source side keeps its mass
    assert np.mean(wins) > 0


def test_kill_random_space_is_near_chance():
    X, Y, truth = _two_views(seed=4)
    Xr = np.random.default_rng(9).normal(size=X.shape)
    anchors = [(i, int(truth[i])) for i in range(4)]
    S = GW.align_spaces(Xr, Y, anchors, GW.GWConfig(knn=6)).similarity()
    acc = np.mean(S[4:].argmax(1) == truth[4:])
    assert acc < 0.25


def test_backend_numpy_forced(monkeypatch):
    monkeypatch.setenv("LBLKIT_OT_BACKEND", "numpy")
    X, Y, truth = _two_views(n=24, seed=2)
    res = GW.align_spaces(X, Y, [(0, int(truth[0])), (1, int(truth[1]))], GW.GWConfig(knn=4, outer=5))
    assert res.backend == "numpy" and np.isfinite(res.plan).all()


def test_readout_follows_the_anchors():
    # one-to-one anchors keep the plan; anchors that share targets switch to the cost readout
    assert GW.choose_readout([(0, 0), (1, 1), (2, 2)]) == "plan"
    assert GW.choose_readout([(0, 0), (1, 0), (2, 0), (3, 1)]) == "cost"
    assert GW.choose_readout([]) == "plan"
    rng = np.random.default_rng(0)
    C1, C2 = GW.intra_distance(rng.normal(size=(12, 4)), knn=4), GW.intra_distance(rng.normal(size=(8, 4)), knn=4)
    res = GW.fused_gw(C1, C2, rng.normal(size=(12, 8)), cfg=GW.GWConfig(outer=5, anneal_steps=3))
    for how in ("plan", "cost"):
        S = res.similarity(how)
        assert S.shape == (12, 8) and np.allclose(S.sum(1), 1)
