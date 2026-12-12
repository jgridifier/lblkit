"""lblkit.judges: dependence tests and dependence-aware fusion on simulated panels."""

import math

import numpy as np
import polars as pl
import pytest

from lblkit.judges import (SCENARIOS, as_panel, bvr, copy_detect, decoy_coaccept, decoy_rates, detect, fuse, groups,
                           majority, simulate, structure)
from lblkit.judges import ds
from lblkit.judges.detect import fisher_greater


def _truth(sp, p):
    return np.array([sp.truth[i] for i in p.items])


def _acc(post, y, mask):
    return float(((post[mask] >= 0.5) == y[mask]).mean())


def test_votes_validation():
    with pytest.raises(ValueError, match="0 or 1"):
        as_panel(pl.DataFrame({"item_id": ["a"], "judge_id": ["x"], "vote": [2]}))
    with pytest.raises(ValueError, match="more than one vote"):
        as_panel(pl.DataFrame({"item_id": ["a", "a"], "judge_id": ["x", "x"], "vote": [1, 0]}))
    p = as_panel(pl.DataFrame({"item_id": ["a", "b", "b"], "judge_id": ["x", "x", "y"], "vote": [1, 0, 1],
                               "is_decoy": [False, True, True]}), gold={"item_id": ["a"], "truth": [1]})
    assert p.V.shape == (2, 2) and p.V[0, 1] == -1
    assert p.known.tolist() == [1, 0] and p.decoy.tolist() == [False, True]


def test_fisher_matches_hypergeometric_tail():
    # table [[3, 1], [1, 5]]: P(X >= 3) with margins 4, 4, n = 10
    p = fisher_greater(3, 4, 4, 10)
    tail = sum(math.comb(4, x) * math.comb(6, 4 - x) for x in (3, 4)) / math.comb(10, 4)
    assert p == pytest.approx(tail)
    assert fisher_greater(0, 4, 4, 10) == 1.0


def test_dawid_skene_recovers_independent_judges():
    sp = simulate(SCENARIOS["independent"], seed=3, n_decoys=0)
    p = as_panel(sp.votes)
    f = ds.fit(p.V)
    y = _truth(sp, p)
    assert _acc(f.post, y, np.ones(len(y), bool)) > 0.9
    # estimated sensitivity close to the empirical one
    j = 0
    emp = p.V[y == 1, j].mean()
    assert abs(f.theta[j][1, 1] - emp) < 0.06


def test_clamped_items_keep_their_truth():
    sp = simulate(SCENARIOS["independent"], seed=1, n_decoys=20)
    p = as_panel(sp.votes)
    f = ds.fit(p.V, p.known)
    assert np.all(f.post[p.decoy] == 0)


def test_decoy_test_finds_rubber_stamps_and_spares_independent_judges():
    sp = simulate(SCENARIOS["rubber_stamps"], seed=2, n_decoys=60)
    t = decoy_coaccept(sp.votes)
    flagged = {frozenset(x) for x in t.filter(pl.col("flagged")).select("judge_a", "judge_b").iter_rows()}
    assert flagged, "no pair flagged"
    assert flagged <= sp.dependent  # no independent pair flagged
    assert frozenset(("independent0", "stamp0")) in flagged
    r = decoy_rates(sp.votes)
    assert set(r.columns) >= {"judge_id", "decoys_seen", "approved", "rate", "lo", "hi"}


def test_decoy_test_is_quiet_on_independent_panels():
    false = 0
    for seed in range(5):
        sp = simulate(SCENARIOS["independent"], seed=seed, n_decoys=60)
        false += decoy_coaccept(sp.votes)["flagged"].sum()
    assert false <= 1  # 105 pair tests at q = 0.1


def test_copy_detection_finds_copies_and_direction():
    sp = simulate([{"kind": "independent", "n": 4}, {"kind": "stamp", "follows": "independent0", "p": 0.9,
                                                      "acc": (0.55, 0.65)}], seed=4, n_decoys=40)
    t = copy_detect(sp.votes)
    row = t.filter((pl.col("judge_a") == "independent0") & (pl.col("judge_b") == "stamp0")).row(0, named=True)
    assert row["flagged"] and row["log_bf"] > 10
    assert row["c_hat"] > 0.6
    others = t.filter(~((pl.col("judge_a") == "independent0") & (pl.col("judge_b") == "stamp0")))
    assert others["flagged"].sum() == 0


def test_bvr_and_structure_rank_family_pairs_first():
    sp = simulate(SCENARIOS["family_minority"], seed=5, n_items=500, n_decoys=0)
    for t, col in ((bvr(sp.votes, n_boot=19), "bvr"), (structure(sp.votes), "strength")):
        lab = np.array([frozenset(x) in sp.dependent for x in t.select("judge_a", "judge_b").iter_rows()])
        s = t[col].to_numpy()
        assert s[lab].min() > np.median(s[~lab])


def test_detect_joins_tests_and_groups():
    sp = simulate(SCENARIOS["mixed"], seed=2, n_decoys=40)
    t = detect(sp.votes, methods=("decoy", "copy"), combine="decoy_or_copy")
    assert {"decoy_flag", "copy_flag", "flagged", "n_flags"} <= set(t.columns)
    g = groups(t)
    assert all(len(x) > 1 for x in g)


def test_fuse_beats_dawid_skene_when_a_family_is_the_majority():
    gains = []
    for seed in range(4):
        sp = simulate(SCENARIOS["family_majority"], seed=seed, n_decoys=40, acc=(0.65, 0.85))
        p = as_panel(sp.votes)
        y = _truth(sp, p)
        real = ~p.decoy
        plain = ds.fit(p.V).post
        fused = fuse(sp.votes, n_boot=19).fit.post
        gains.append(_acc(fused, y, real) - _acc(plain, y, real))
    assert np.mean(gains) > 0.05


def test_fuse_does_no_harm_on_independent_panels():
    for seed in range(3):
        sp = simulate(SCENARIOS["independent"], seed=seed, n_decoys=40)
        p = as_panel(sp.votes)
        y = _truth(sp, p)
        real = ~p.decoy
        r = fuse(sp.votes, n_boot=19)
        assert r.groups == []
        assert _acc(r.fit.post, y, real) >= _acc(majority(sp.votes)["p_right"].to_numpy(), y, real) - 0.02


def test_fuse_with_known_groups_and_strategies():
    sp = simulate(SCENARIOS["rubber_stamps"], seed=1, n_decoys=40)
    known = [b for b in sp.blocks if len(b) > 1]
    for strategy in ("joint", "downweight"):
        r = fuse(sp.votes, groups=known, strategy=strategy)
        assert r.groups == known and r.items.height == as_panel(sp.votes).n_items
        assert r.items["p_right"].is_between(0, 1).all()
    with pytest.raises(ValueError):
        fuse(sp.votes, strategy="nope")


def test_fuse_without_decoys_warns():
    sp = simulate(SCENARIOS["independent"], seed=0, n_decoys=0)
    r = fuse(sp.votes, n_boot=9)
    assert any("anchors" in n for n in r.notes)


def test_registered_methods():
    from lblkit.methods import methods

    names = {m.name for m in methods()}
    assert {"decoy_coaccept", "copy_detection", "bvr_residual", "dependency_structure", "dependence_aware_fusion"} <= names
