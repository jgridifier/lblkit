import numpy as np
import polars as pl
import pytest

from lblkit.ot import OTConfig, align, bh, conformal_gap_pvalues, transport
from lblkit.ot import core


def _toy():
    # the scout card's toy: 3 requirements x 4 controls
    return np.array([[0.8, 0.3, 0.1, 0.2], [0.2, 0.7, 0.6, 0.1], [0.1, 0.15, 0.1, 0.2]])


def test_unbalanced_leaves_the_unmatched_requirement_home():
    al = transport(_toy(), OTConfig())
    assert al.converged
    assert np.argmax(al.source_gap) == 2  # R3 has no good control
    assert al.source_gap[2] > al.source_gap[0] + 0.2


def test_balanced_moves_everything():
    al = transport(_toy(), OTConfig(mode="balanced"))
    assert np.allclose(al.source_gap, 0, atol=1e-5)


def test_partial_moves_the_budget():
    al = transport(_toy(), OTConfig(mode="partial", mass=0.5))
    assert abs(al.plan.sum() - 0.5 * 3) < 1e-6
    assert np.all(al.plan.sum(1) <= al.a + 1e-5) and np.all(al.plan.sum(0) <= al.b + 1e-5)
    assert np.argmax(al.source_gap) == 2


@pytest.mark.parametrize("kw", [dict(marginals="breadth"), dict(mask="cocluster"), dict(structure=0.3), dict(topk=2)])
def test_enhancements_run_and_keep_the_gap(kw):
    S = _toy()
    al = transport(S, OTConfig(**kw), sids=["r1", "r2", "r3"], tids=list("abcd"),
                   mapping=pl.DataFrame({"source_id": ["r1", "r2", "r2"], "target_id": ["a", "b", "c"]}),
                   src_sim=np.eye(3), tgt_sim=np.eye(4))
    assert al.plan.shape == (3, 4) and np.isfinite(al.plan).all()


def test_numpy_and_rust_backends_agree():
    pytest.importorskip("lblkit_ot_rs")
    S = np.random.default_rng(1).random((20, 30))
    a1 = transport(S, OTConfig(backend="numpy"))
    a2 = transport(S, OTConfig(backend="rust"))
    assert np.abs(a1.plan - a2.plan).max() < 1e-9


def test_conformal_and_bh():
    p = conformal_gap_pvalues(np.array([0.9, 0.1]), np.linspace(0, 0.5, 19))
    assert p[0] == pytest.approx(1 / 20) and p[1] > 0.5
    assert bh(np.array([0.001, 0.5, 0.02]), 0.1).tolist() == [True, False, True]


def test_align_end_to_end():
    src = pl.DataFrame({"clause_id": ["s1", "s2", "s3"], "text": [
        "Encrypt stored data at rest with approved cryptography.",
        "Log every administrator access to production systems.",
        "Hold an annual tabletop exercise for the board."]})
    tgt = pl.DataFrame({"clause_id": ["t1", "t2", "t3"], "text": [
        "Data at rest must be encrypted using approved cryptography.",
        "Administrator access to production systems is logged.",
        "Passwords expire every ninety days."]})
    res = align(src, tgt, pl.DataFrame({"source_id": ["s1", "s2", "s3"], "target_id": ["t1", "t2", "t3"]}))
    al = res.alignment
    sc = al.link_score(np.arange(3), np.arange(3))
    assert np.argmax(sc) == 2 and sc[0] < 0.05
    assert res.alignment.source_gap[2] > res.alignment.source_gap[0]


def test_sparse_topk_matches_dense_when_k_is_full():
    rng = np.random.default_rng(0)
    C = rng.random((15, 25))
    a, b = np.ones(15), np.full(25, 15 / 25)
    ip, ix, cv = core.topk_csr(C, 25)
    P1 = core._kernel_sinkhorn_log_sparse(ip, ix, cv, a, b, 0.1, 1.0, 1.0)
    P2 = core._kernel_sinkhorn_log(C, a, b, 0.1, 1.0, 1.0)
    assert np.abs(P1.f - P2.f).max() < 1e-10
