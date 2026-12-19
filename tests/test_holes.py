"""lblkit.holes: region statistic, merge-tree search, permutation calibration, ring and shore."""

import math

import numpy as np
import polars as pl

from lblkit.holes import HolesConfig, find_holes, gamma_logsf, merge_tree_candidates, region_stat
from lblkit.methods import get


def test_gamma_tail_matches_closed_forms():
    # k = 1: P(Exp >= x) = e^-x
    assert np.allclose(gamma_logsf(np.array([1, 1]), np.array([0.0, 2.5])), [0.0, -2.5])
    # k = 2: e^-x (1 + x)
    x = 3.0
    assert math.isclose(gamma_logsf(np.array([2]), np.array([x]))[0], -x + math.log(1 + x), rel_tol=1e-9)
    # more clauses at the same total evidence is weaker evidence
    s = region_stat(np.array([1, 2, 5]), np.array([6.0, 6.0, 6.0]))
    assert s[0] > s[1] > s[2]


def test_merge_tree_grows_islands():
    # path 0-1-2-3-4; peaks at 0 and 4, valley at 2
    A = np.zeros((5, 5), bool)
    for i in range(4):
        A[i, i + 1] = A[i + 1, i] = True
    e = np.array([3.0, 2.0, 0.5, 2.0, 3.0])
    cands = merge_tree_candidates(e, A, np.arange(5))
    sets = [set(m.tolist()) for m, _, _ in cands]
    assert {0, 1} in sets and {3, 4} in sets and {0, 1, 2, 3, 4} in sets


def _chain_case(block=(10, 15), scattered=(3, 25, 33), seed=0, block_sim=0.47):
    """40 source clauses on a path graph; each linked clause i has its own target i. A block of
    neighbours is unlinked with weak best matches (a topic the other side lacks); a few scattered
    clauses are unlinked but their target is still there (missing links)."""
    rng = np.random.default_rng(seed)
    n = 40
    sids = [f"S:{i:02d}" for i in range(n)]
    tids = [f"T:{i:02d}" for i in range(n)]
    S = rng.uniform(0.0, 0.3, (n, n))
    for i in range(n):
        S[i, i] = rng.uniform(0.45, 0.75)
    gap = set(range(*block))
    for i in gap:
        S[i, i] = rng.uniform(0.0, 0.2)
        S[i, :] = np.minimum(S[i, :], block_sim)
        S[i, (i + 20) % n] = block_sim  # something on the other side reads a little alike
    unl = gap | set(scattered)
    links = [(sids[i], tids[i]) for i in range(n) if i not in unl]
    A = np.zeros((n, n), bool)
    for i in range(n - 1):
        A[i, i + 1] = A[i + 1, i] = True
    src = pl.DataFrame({"clause_id": sids, "text": ["x"] * n})
    tgt = pl.DataFrame({"clause_id": tids, "text": ["y"] * n})
    mp = pl.DataFrame(links, schema=["source_id", "target_id"], orient="row")
    return src, tgt, mp, S, A, gap


def test_topic_hole_is_found_with_ring_and_shore():
    src, tgt, mp, S, A, gap = _chain_case()
    r = find_holes(src, tgt, mp, HolesConfig(n_perm=199), similarity=S, graph=A)
    top = r.holes.sort("stat", descending=True).row(0, named=True)
    members = {int(m.split(":")[1]) for m in top["members"]}
    assert members == gap
    assert top["q"] <= 0.1
    # the ring is the covered neighbours on each side; the shore is where their links land
    assert set(top["ring"]) == {"S:09", "S:15"}
    assert set(top["shore"]) == {"T:09", "T:15"}
    res = r.to_result()
    assert any(f.kind == "coverage_hole" and set(f.source) == {f"S:{i:02d}" for i in gap} for f in res.findings)


def test_pooling_flags_what_single_clauses_cannot():
    # each block clause alone is only mildly strange; together they are a hole
    src, tgt, mp, S, A, gap = _chain_case(block_sim=0.48)
    r = find_holes(src, tgt, mp, HolesConfig(), similarity=S, graph=A)
    c = r.clauses.filter(pl.col("source_id").is_in([f"S:{i:02d}" for i in gap]))
    assert (c["clause_q"] > 0.1).all()  # per-clause BH flags none of them
    assert c["in_hole"].all()  # the hole holds all of them
    assert not c["flag"].any()  # and clause verdicts are left alone


def test_hole_layer_never_changes_clause_verdicts():
    src, tgt, mp, S, A, _ = _chain_case(seed=3)
    r = find_holes(src, tgt, mp, HolesConfig(n_perm=19), similarity=S, graph=A)
    c = r.clauses
    assert ((c["clause_q"] <= 0.1) == c["flag"]).all()
    assert (c.filter(pl.col("linked"))["e"] == 0).all()
    assert not c.filter(pl.col("linked"))["in_hole"].any()


def test_scattered_misses_make_no_hole():
    rng = np.random.default_rng(5)
    hits = 0
    for seed in range(5):
        src, tgt, mp, S, A, _ = _chain_case(block=(0, 0), scattered=tuple(rng.choice(40, 6, replace=False)), seed=seed)
        r = find_holes(src, tgt, mp, HolesConfig(n_perm=99, seed=seed), similarity=S, graph=A)
        hits += int((r.holes["q"] <= 0.1).sum()) if r.holes.height else 0
    assert hits <= 1


def test_rewired_graph_loses_the_hole():
    src, tgt, mp, S, A, gap = _chain_case()
    n = A.shape[0]
    perm = np.random.default_rng(1).permutation(n)
    B = A[np.ix_(perm, perm)]  # same graph shape, clauses moved around
    r = find_holes(src, tgt, mp, HolesConfig(), similarity=S, graph=B)
    top = r.holes.sort("stat", descending=True)
    found = {int(m.split(":")[1]) for m in top.row(0, named=True)["members"]} if top.height else set()
    assert len(found & gap) < len(gap)


def test_balls_ablation_runs():
    src, tgt, mp, S, A, gap = _chain_case()
    r = find_holes(src, tgt, mp, HolesConfig(search="balls", n_perm=19), similarity=S, graph=A)
    assert r.holes.height >= 1


def test_text_graph_and_registration():
    src = pl.DataFrame({"clause_id": ["a:1.1", "a:1.2", "a:2.1", "a:2.2"],
                        "text": ["margin call daily", "margin call weekly", "collateral haircut", "collateral eligible"]})
    tgt = pl.DataFrame({"clause_id": ["t1", "t2"], "text": ["margin call daily", "collateral haircut"]})
    mp = pl.DataFrame({"source_id": ["a:1.1", "a:2.1"], "target_id": ["t1", "t2"]})
    r = find_holes(src, tgt, mp, HolesConfig(n_perm=9))
    assert r.clauses.height == 4 and r.clauses["linked"].sum() == 2
    m = get("coverage_holes")
    assert m.kind == "other" and m.status == "experimental"
