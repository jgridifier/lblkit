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


# ----------------------------------------------------------------------------- round 2: structure, pins, partial, distortion


def test_id_paths_and_refs_parse_common_numbering():
    assert GW.id_path("us:§ 23.152(b)(1)") == ("23", "152", "b", "1")
    assert GW.id_path("eu:Article 11(2)") == ("11", "2")
    assert GW.id_path("53:ac-2.3") == ("ac", "2", "3")
    assert GW.id_path("171:03.01.04") == ("3", "1", "4")
    refs = GW.find_refs("as in Article 11(2), paragraph 1 and § 23.152(b); see AC-16.")
    assert ("11", "2") in refs and ("1",) in refs and ("23", "152", "b") in refs and ("ac", "16") in refs


def test_structural_distance_follows_tree_and_citations():
    ids = ["Article 1(1)", "Article 1(2)", "Article 2(1)", "Article 3(1)"]
    D0 = GW.structural_distance(ids)
    assert D0[0, 1] < D0[0, 2]  # siblings closer than cousins
    assert np.isclose(D0[0, 2], D0[0, 3])
    texts = ["", "", "", "as referred to in Article 1(1)"]
    D = GW.structural_distance(ids, texts)
    assert D[3, 0] < D[2, 0]  # the citation pulls Article 3(1) next to Article 1(1)
    assert np.allclose(D, D.T) and (np.diag(D) == 0).all()


def test_relative_reference_resolves_inside_its_own_article():
    ids = ["Article 1(1)", "Article 2(1)", "Article 2(2)", "Article 2(3)"]
    texts = ["", "", "", "subject to paragraph 1"]
    D = GW.structural_distance(ids, texts)
    assert D[3, 1] < D[3, 2]  # 'paragraph 1' in Article 2 means Article 2(1), not Article 1(1)


def test_pinned_rows_stay_fixed_and_others_sum_to_their_mass():
    X, Y, truth = _two_views(seed=4)
    anchors = [(i, int(truth[i])) for i in range(0, 60, 6)]
    res = GW.align_spaces(X, Y, anchors, GW.GWConfig(pin=True, readout="plan"))
    for i, j in anchors:
        assert res.plan[i].argmax() == j and np.isclose(res.plan[i].sum(), 1 / 60)
    free = [i for i in range(60) if i not in dict(anchors)]
    assert np.allclose(res.plan[free].sum(1), 1 / 60, atol=1e-3)


def test_partial_moves_only_the_asked_mass():
    X, Y, truth = _two_views(seed=5)
    anchors = [(i, int(truth[i])) for i in range(0, 60, 6)]
    res = GW.align_spaces(X, Y, anchors, GW.GWConfig(mass=0.7, readout="plan"))
    assert abs(res.plan.sum() - 0.7) < 1e-3


def test_structure_option_needs_ids():
    X, Y, _ = _two_views(seed=6)
    try:
        GW.align_spaces(X, Y, [(0, 0)], GW.GWConfig(structure="tree"))
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError without ids")


def test_distortion_flags_a_point_with_no_counterpart():
    rng = np.random.default_rng(7)
    # target: the source shape exactly; the source gets one extra far-away point
    C = rng.random((20, 2))
    Xs = np.vstack([C, [[6.0, 6.0]]])
    C1 = np.linalg.norm(Xs[:, None] - Xs[None], axis=2)
    C2 = np.linalg.norm(C[:, None] - C[None], axis=2)
    res = GW.fused_gw(C1 / C1.mean(), C2 / C2.mean(), cfg=GW.GWConfig(tau=0.5))
    d = res.distortion()
    assert d.argmax() == 20


def test_mirror_score_sees_isometry_and_its_absence():
    rng = np.random.default_rng(8)
    P = rng.random((30, 2))
    C = np.linalg.norm(P[:, None] - P[None], axis=2)
    links = [(i, i) for i in range(30)]
    assert GW.mirror_score(C, C, links) > 0.99
    q = rng.permutation(30)
    assert abs(GW.mirror_score(C, C[np.ix_(q, q)], links)) < 0.3
