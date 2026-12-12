"""Checks for the OT eval harness (eval/suite/ot.py) and its stand-in solvers."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.suite import ot as E  # noqa: E402
from eval.suite import ot_ref as R  # noqa: E402


def _toy(n=12, m=15, seed=0):
    rng = np.random.default_rng(seed)
    return rng.random((n, m)), np.full(n, 1 / n), np.full(m, 1 / m)


def test_stand_in_marginals():
    C, a, b = _toy()
    T = R.balanced(C, a, b, eps=0.05)
    assert np.allclose(T.sum(1), a, atol=1e-8) and np.allclose(T.sum(0), b, atol=1e-8)
    P = R.partial(C, a, b, mass=0.7, eps=0.05)
    assert abs(P.sum() - 0.7) < 1e-9
    assert (P.sum(1) <= a + 1e-9).all() and (P.sum(0) <= b + 1e-9).all()
    U = R.unbalanced(C, a, b, eps=0.05, rho=0.1)
    assert 0 < U.sum() < 1


def test_stand_in_matches_pot():
    ot = pytest.importorskip("ot")
    C, a, b = _toy(30, 40)
    assert np.abs(R.balanced(C, a, b, eps=0.05)
                  - ot.sinkhorn(a, b, C, 0.05, method="sinkhorn_log", numItermax=5000, stopThr=1e-12)).max() < 1e-8
    assert np.abs(R.unbalanced(C, a, b, eps=0.05, rho=0.5)
                  - ot.unbalanced.sinkhorn_unbalanced(a, b, C, 0.05, 0.5, method="sinkhorn_stabilized",
                                                      numItermax=5000, stopThr=1e-12, reg_type="kl")).max() < 1e-8
    assert np.abs(R.partial(C, a, b, 0.7, eps=0.05)
                  - ot.partial.entropic_partial_wasserstein(a, b, C, 0.05, m=0.7, numItermax=5000, stopThr=1e-14)).max() < 1e-8


def test_unplaced_mass_finds_planted_gap():
    # three sources with an exact twin among the targets, one with nothing close
    S = np.array([[0.9, 0.1, 0.1], [0.1, 0.9, 0.1], [0.1, 0.1, 0.9], [0.15, 0.12, 0.1]])
    c = E.Case("toy", "T0", 0, S, np.array([0, 0, 0, 1], bool), np.ones(4, bool), [{0}, {1}, {2}, set()])
    g = E.m_unbalanced(c)["gap"]
    assert g.argmax() == 3


def test_sim_settings_have_gaps_and_truth():
    for s in E.SIM_SETTINGS:
        c = E.sim_case(s, 0)
        assert 0.05 < c.gap.mean() < 0.4
        assert all((len(t) == 0) == g for t, g in zip(c.truth, c.gap))
        assert c.S.shape == (len(c.gap), len(c.tgt_fam))


def test_bh_and_conformal():
    p = np.array([0.001, 0.002, 0.5, 0.9, np.nan])
    assert E.bh(p, 0.1).tolist() == [True, True, False, False, False]
    score = np.array([0.0, 0.1, 0.2, 5.0])
    pv = E.conformal_p(score, np.array([1, 1, 1, 0], bool))
    assert pv[3] == pytest.approx(1 / 4)
    assert E.avg_precision(np.array([3.0, 2.0, 1.0]), np.array([1, 0, 1], bool)) == pytest.approx((1 + 2 / 3) / 2)
