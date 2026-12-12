import numpy as np
import polars as pl
import pytest

from lblkit.methods import get
from lblkit.ot import OTConfig, transport
from lblkit.ot.mapstruct import (MapStructConfig, adjacency, gw_rows, mapstruct_scores, redundancy,
                                 rewire_mapping, score_links)


def _blocks(k=3, size=3, seed=0):
    """k element blocks, each `size` sources fully linked to `size` targets. Source s0's first
    link is swapped to a target of block 1 that reads more like s0 than its own targets do."""
    rng = np.random.default_rng(seed)
    n = m = k * size
    sids = [f"s{i}" for i in range(n)]
    tids = [f"t{j}" for j in range(m)]
    S = 0.2 + 0.05 * rng.random((n, m))
    for b in range(k):
        S[b * size:(b + 1) * size, b * size:(b + 1) * size] += 0.3
    rows = [(f"s{i}", f"t{j}") for b in range(k) for i in range(b * size, (b + 1) * size)
            for j in range(b * size, (b + 1) * size)]
    wrong = ("s0", f"t{size}")
    rows[0] = wrong
    S[0, size] = S[0].max() + 0.2  # the look-alike: the best text match of s0
    mp = pl.DataFrame({"source_id": [r[0] for r in rows], "target_id": [r[1] for r in rows]})
    return S, sids, tids, mp, wrong


def test_adjacency_and_redundancy():
    S, sids, tids, mp, _ = _blocks()
    A = adjacency(sids, tids, mp)
    assert A.sum() == mp.height
    assert redundancy(A) > 0.8
    one_to_one = adjacency(sids, tids, pl.DataFrame({"source_id": sids, "target_id": tids}))
    assert redundancy(one_to_one) == 0.0


def test_rewire_keeps_degrees_and_moves_edges():
    _, sids, tids, mp, _ = _blocks()
    A = adjacency(sids, tids, mp)
    R = rewire_mapping(A, np.random.default_rng(0))
    assert set(np.unique(R)) <= {0.0, 1.0}
    assert np.array_equal(R.sum(1), A.sum(1)) and np.array_equal(R.sum(0), A.sum(0))
    assert (R != A).any()


def test_leave_one_out_row_ignores_the_source_s_own_links():
    _, sids, tids, mp, _ = _blocks()
    A = adjacency(sids, tids, mp)
    ctx = A[0].copy()
    ctx[3] = 0.0
    B = A.copy()
    B[0] = 0.0
    B[0, 7] = 1.0  # change source 0's own links: its LOO row must not move
    cfg = MapStructConfig(steps=1)
    g1 = gw_rows(A, [(0, ctx)], cfg)
    g2 = gw_rows(B, [(0, ctx)], cfg)
    assert np.allclose(g1, g2)


@pytest.mark.parametrize("score", ["plan", "cost"])
def test_structure_flags_the_lookalike_that_text_prefers(score):
    S, sids, tids, mp, wrong = _blocks()
    cfg = MapStructConfig(alpha=0.85, score=score, steps=1)
    m, sc, info = mapstruct_scores(S, sids, tids, mp, cfg)
    is_wrong = (m["source_id"] == wrong[0]) & (m["target_id"] == wrong[1])
    assert info["alpha_effective"] > 0.5
    assert sc[is_wrong.to_numpy()][0] > np.max(sc[~is_wrong.to_numpy()])
    # text alone ranks the look-alike as the best link of s0
    m0, sc0, _ = mapstruct_scores(S, sids, tids, mp, MapStructConfig(alpha=0.0, score=score))
    s0 = (m0["source_id"] == "s0").to_numpy()
    assert sc0[is_wrong.to_numpy()][0] <= np.min(sc0[s0])


def test_kill_tests_remove_the_signal_on_blocks():
    S, sids, tids, mp, wrong = _blocks()
    A = adjacency(sids, tids, mp)
    cfg = MapStructConfig(alpha=1.0, adapt=False, score="cost", steps=1)
    m, sc, _ = mapstruct_scores(S, sids, tids, mp, cfg)
    w = ((m["source_id"] == wrong[0]) & (m["target_id"] == wrong[1])).to_numpy()
    flat = np.eye(len(sids))
    _, sc_text, _ = mapstruct_scores(S, sids, tids, mp, MapStructConfig(alpha=1.0, adapt=False, score="cost", beta=1.0),
                                     text_src=flat, text_tgt=np.eye(len(tids)))
    assert np.mean(sc[w]) - np.mean(sc[~w]) > np.mean(sc_text[w]) - np.mean(sc_text[~w])
    _, sc_rw, _ = mapstruct_scores(S, sids, tids, mp, cfg, geometry_mapping=rewire_mapping(A, np.random.default_rng(1)))
    assert np.isfinite(sc_rw).all()


def test_alpha_zero_is_text_only_unbalanced_ot():
    S, sids, tids, mp, _ = _blocks()
    m, sc, _ = mapstruct_scores(S, sids, tids, mp, MapStructConfig(alpha=0.0))
    al = transport(S, OTConfig(marginals="breadth"), sids=sids, tids=tids, mapping=mp)
    si = {c: i for i, c in enumerate(sids)}
    tj = {c: j for j, c in enumerate(tids)}
    ref = al.link_score(np.array([si[s] for s in m["source_id"]]), np.array([tj[t] for t in m["target_id"]]))
    assert np.allclose(sc, ref, atol=1e-8)


def test_one_to_one_mapping_falls_back_to_text():
    S, sids, tids, _, _ = _blocks()
    mp = pl.DataFrame({"source_id": sids, "target_id": tids})
    _, sc, info = mapstruct_scores(S, sids, tids, mp, MapStructConfig(alpha=0.85))
    _, sc0, _ = mapstruct_scores(S, sids, tids, mp, MapStructConfig(alpha=0.0))
    assert info["alpha_effective"] == 0.0 and np.allclose(sc, sc0)


def test_plugin_registered_and_scores_text_corpora():
    m = get("ot_mapping_structure")
    assert m.kind == "link_scorer" and m.status == "experimental"
    src = pl.DataFrame({"clause_id": ["a", "b", "c"], "text": ["margin must be posted daily", "collateral haircuts apply",
                                                               "initial margin model approval"]})
    tgt = pl.DataFrame({"clause_id": ["x", "y", "z"], "text": ["post variation margin every day", "haircut on collateral",
                                                               "approve the initial margin model"]})
    mp = pl.DataFrame({"source_id": ["a", "a", "b", "c"], "target_id": ["x", "z", "y", "z"]})
    out = score_links(src, tgt, mp)
    assert out.columns == ["source_id", "target_id", "score"] and out.height == 4
    assert out["score"].is_between(0, 1).all()
    assert m.fn(src, tgt, mp).height == 4
    assert score_links(src, tgt, mp, rewire_seed=0).height == 4
