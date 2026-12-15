"""Capture-recapture over gap finders (lblkit.judges.recapture)."""

import numpy as np
import polars as pl
import pytest

from lblkit.judges import recapture as R


def test_pattern_counts_and_chapman():
    H = np.array([[1, 0], [1, 1], [0, 1], [1, 1]])
    c = R.pattern_counts(H)
    assert c.tolist() == [0, 1, 1, 2]
    missed, lo, hi = R.chapman(H)
    # n1 = 3, n2 = 3, m = 2: (4 * 4 / 3) - 1 = 4.33 total, 4 found
    assert missed == pytest.approx(4 * 4 / 3 - 1 - 4)
    assert lo <= missed <= hi


def test_independent_finders_recover_the_truth():
    cov, err = [], []
    for seed in range(8):
        H, s, n = R.simulate_finders(n_gaps=150, seed=seed)
        e = R.estimate_missed(H)
        miss = n - len(H)
        cov.append(e.lo <= miss <= e.hi)
        err.append(abs(e.total - n) / n)
    assert np.mean(cov) >= 0.75
    assert np.mean(err) < 0.08


def test_seeds_fix_dependent_finders_where_independence_fails():
    """An agent family finds the same gaps: Mt (independent finders) undercounts, seeded log-linear does not."""
    cr, mt = [], []
    for seed in range(6):
        H, s, n = R.simulate_finders(family=3, rho=0.6, het=1.0, n_seeds=30, seed=seed)
        miss = n - int((~s).sum())
        e = R.estimate_missed(H, s)
        m = R.independent(H[~s])
        cr.append(e.lo <= miss <= e.hi)
        mt.append(m[1] <= miss <= m[2])
    assert np.mean(cr) >= 0.8
    assert np.mean(mt) <= 0.4


def test_codetect_flags_the_family():
    H, s, _ = R.simulate_finders(family=3, rho=0.7, n_seeds=80, seed=3)
    pairs = set(R.codetect_pairs(H[s]))
    assert {(0, 1), (0, 2), (1, 2)} & pairs


def test_table_front_end_and_names():
    H, s, _ = R.simulate_finders(n_gaps=60, n_seeds=20, seed=1)
    rows = [(f"g{i}", f"finder{j}", int(H[i, j]), bool(s[i])) for i in range(len(H)) for j in range(H.shape[1])]
    df = pl.DataFrame(rows, schema=["item_id", "finder_id", "found", "seeded"], orient="row")
    e = R.estimate(df)
    assert e.found == int((~s).sum())
    assert e.lo <= e.missed <= e.hi and e.recall <= 1
    assert all(isinstance(a, str) for p in e.dependent for a in p)
    # judge-style column names work too
    e2 = R.estimate(df.rename({"finder_id": "judge_id", "found": "vote", "seeded": "is_decoy"}))
    assert e2.missed == pytest.approx(e.missed)


def test_rejects_unfound_natural_items():
    with pytest.raises(ValueError):
        R.estimate_missed(np.array([[1, 0], [0, 0]]))


def test_kill_independent_noise_invents_no_dependence():
    """Kill test: finders that flag at random, independently, must not get pair terms, and the
    estimate must agree with the independent-finders model."""
    rng = np.random.default_rng(0)
    H = (rng.random((400, 5)) < 0.3).astype(int)
    H = H[H.sum(1) > 0]
    e = R.estimate_missed(H)
    mt = R.independent(H)
    assert len(e.dependent) <= 1
    assert mt[1] <= e.missed <= mt[2]
