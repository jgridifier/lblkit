import numpy as np
import polars as pl
import pytest

from lblkit.ot import OTConfig, transport
from lblkit.ot.hier import (HierConfig, cluster_costs, hier_link_scores, hier_transport, lsa_embedding,
                            memberships, shuffle_memberships, spectral_embedding)


def _blocks(seed=0, n_con=4, per=5, noise=0.05):
    """Concepts with 5 sources and 5 targets each; the last concept has no targets (a gap)."""
    rng = np.random.default_rng(seed)
    c = rng.normal(size=(n_con, 16))
    c /= np.linalg.norm(c, axis=1, keepdims=True)
    X = np.repeat(c, per, 0) + noise * rng.normal(size=(n_con * per, 16))
    Y = np.repeat(c[:-1], per, 0) + noise * rng.normal(size=((n_con - 1) * per, 16))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    Y /= np.linalg.norm(Y, axis=1, keepdims=True)
    S = np.clip(X @ Y.T, 0, None)
    gap = np.repeat(np.arange(n_con) == n_con - 1, per)
    return S, gap


def test_one_cluster_is_flat_ot():
    S, _ = _blocks()
    flat = transport(S, OTConfig())
    h = hier_transport(S, HierConfig(k=1))
    assert np.allclose(h.plan, flat.plan, atol=1e-10)
    assert np.allclose(h.source_gap, flat.source_gap, atol=1e-10)


@pytest.mark.parametrize("combine", ["product", "normalise", "prior"])
@pytest.mark.parametrize("cost", ["chamfer", "mean", "w"])
def test_gap_concept_is_left_home(combine, cost):
    S, gap = _blocks()
    h = hier_transport(S, HierConfig(k=4, cluster_cost=cost, combine=combine))
    assert h.plan.shape == S.shape and np.isfinite(h.plan).all() and (h.plan >= 0).all()
    assert h.source_gap[gap].min() > h.source_gap[~gap].max()


def test_cluster_plan_matches_concepts():
    S, gap = _blocks()
    h = hier_transport(S, HierConfig(k=4, soft=1))
    U, V, P = h.src_members, h.tgt_members, h.cluster_plan
    assert U.shape[0] == S.shape[0] and V.shape[0] == S.shape[1]
    assert np.allclose(U.sum(1), 1) and np.allclose(V.sum(1), 1)
    # the gap concept's sources sit in clusters that place less of their mass
    cg = U @ h.cluster_source_gap
    assert cg[gap].mean() > cg[~gap].mean() + 0.3
    assert np.isclose(P.sum(), (h.a * (1 - U @ h.cluster_source_gap)).sum())


def test_soft_memberships_and_shuffle_keep_sizes():
    S, _ = _blocks()
    Z = spectral_embedding(S, 4)
    U, V = memberships(Z, S.shape[0], 4, soft=2, seed=0)
    assert np.allclose(U.sum(1), 1) and ((U > 0).sum(1) == 2).all()
    U2, V2 = shuffle_memberships(U, V, 3)
    assert np.allclose(np.sort(U.sum(0)), np.sort(U2.sum(0))) and np.allclose(U.sum(0), U2.sum(0))
    assert np.allclose(V.sum(0), V2.sum(0))


def test_random_clusters_lose_the_concept_signal():
    S, gap = _blocks()
    real = hier_transport(S, HierConfig(k=4))
    rand = hier_transport(S, HierConfig(k=4, shuffle=1))
    sep = lambda g: g[gap].mean() - g[~gap].mean()  # noqa: E731
    assert sep(real.source_gap) > sep(rand.source_gap)


def test_cluster_costs_diagonal_is_cheapest():
    S, _ = _blocks()
    C = 1 - S
    U = np.repeat(np.eye(4), 5, 0)
    V = np.repeat(np.eye(3), 5, 0)
    for how in ("chamfer", "mean", "w"):
        D = cluster_costs(C, np.ones(20), np.ones(15), U, V, how)
        assert (D[:3].argmin(1) == np.arange(3)).all()


def test_lsa_embedding_and_link_scores():
    src = pl.DataFrame({"clause_id": ["s1", "s2", "s3"],
                        "text": ["margin collateral posted daily", "segregation of customer funds",
                                 "capital requirement for dealers"]})
    tgt = pl.DataFrame({"clause_id": ["t1", "t2", "t3"],
                        "text": ["collateral posted as margin each day", "customer funds kept segregated",
                                 "dealers must hold capital"]})
    Z = lsa_embedding(src["text"].to_list(), tgt["text"].to_list(), dim=4)
    assert Z.shape[0] == 6 and np.allclose(np.linalg.norm(Z, axis=1), 1, atol=1e-6)
    mp = pl.DataFrame({"source_id": ["s1", "s2", "s3"], "target_id": ["t1", "t3", "t3"]})
    pairs, sc = hier_link_scores(src, tgt, mp, HierConfig(k=2, cluster="lsa", marginals="breadth", lsa_dim=4))
    assert len(sc) == 3 and np.all((sc >= 0) & (sc <= 1))
    assert sc[1] > sc[0]  # s2 -> t3 is the wrong link


def test_plugin_registered():
    from lblkit.methods import get

    m = get("ot_concept_clusters")
    assert m.kind == "link_scorer" and m.status == "experimental"
