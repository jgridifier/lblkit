"""lblkit.calib: decoy two-groups calibration, few-label recalibration, prediction-powered error rate."""

import numpy as np
import polars as pl

from lblkit.calib import TwoGroups, calibrate, classical_mean, confirm_by_mean, make_decoys, ppi_mean, recalibrate, storey_pi0
from lblkit.gaps.calibrate import expected_calibration_error


def _mixture(rng, n=2000, pi0=0.15):
    """Scores where higher = more likely wrong: wrong links ~ the decoy law, right links lower."""
    y = rng.random(n) < pi0
    x = np.where(y, rng.beta(5, 2, n), rng.beta(2, 5, n))
    d = rng.beta(5, 2, 3000)
    return x, y.astype(int), d


def test_two_groups_recovers_share_and_calibrates():
    rng = np.random.default_rng(1)
    x, y, d = _mixture(rng)
    tg = TwoGroups().fit(x, d)
    assert abs(tg.pi0 - y.mean()) < 0.05
    p = tg.predict(x)
    assert ((0 <= p) & (p <= 1)).all()
    assert expected_calibration_error(p, y) < 0.05
    assert tg.separation > 0.85 and not tg.diagnose()


def test_two_groups_warns_when_decoys_do_not_separate():
    rng = np.random.default_rng(2)
    x = rng.random(500)
    tg = TwoGroups().fit(x, rng.random(800))
    assert any("decoy" in w.lower() or "separ" in w.lower() for w in tg.diagnose())


def test_confirm_sets_keep_wrong_share_near_alpha():
    rng = np.random.default_rng(3)
    fdp = []
    for _ in range(20):
        x, y, d = _mixture(rng, n=800)
        tg = TwoGroups().fit(x, d)
        keep = tg.confirmed(0.05)
        assert keep.sum() > 0.5 * (y == 0).sum()
        fdp.append(y[keep].mean())
    assert np.mean(fdp) < 0.08


def test_storey_pi0_on_uniform_and_mixed_pvalues():
    rng = np.random.default_rng(4)
    assert abs(storey_pi0(rng.random(5000)) - 1) < 0.08
    p = np.concatenate([rng.random(300), rng.random(2700) * 0.01])
    assert abs(storey_pi0(p) - 0.1) < 0.04


def test_make_decoys_avoids_real_links():
    pairs = [("a", "x"), ("b", "y"), ("c", "z")]
    dec = make_decoys(pairs, ["x", "y", "z", "w"], np.random.default_rng(0), 20)
    assert dec and not set(dec) & set(pairs)
    assert {s for s, _ in dec} <= {"a", "b", "c"}


def test_recalibrate_and_ppi():
    rng = np.random.default_rng(5)
    truth = np.where(rng.random(4000) < 0.15, 0.85, 0.03)  # links are mostly clear-cut
    y = (rng.random(4000) < truth).astype(int)
    biased = np.clip(truth * 1.15 + 0.03, 0, 1)  # the label-free probability, a bit pessimistic
    idx = rng.choice(4000, 60, replace=False)
    f = recalibrate(biased[idx], y[idx])
    assert abs(f(biased).mean() - y.mean()) < abs(biased.mean() - y.mean())
    q = f(biased)  # PPI on the recalibrated guess, as calibrate() does
    est, lo, hi = ppi_mean(q, q[idx], y[idx])
    assert lo <= y.mean() <= hi
    _, clo, chi = classical_mean(y[idx])
    assert hi - lo < chi - clo  # the model's guess narrows the interval
    keep = confirm_by_mean(truth, 0.1)
    assert truth[keep].mean() <= 0.1 + 1e-9


def _toy(rng, n=60):
    words = [f"w{i}" for i in range(400)]
    src, tgt = [], []
    for i in range(n):
        core = list(rng.choice(words, 12, replace=False))
        src.append({"clause_id": f"s{i}", "text": " ".join(core)})
        tgt.append({"clause_id": f"t{i}", "text": " ".join(core[:9] + list(rng.choice(words, 4)))})
    for j in range(n, n + 40):
        tgt.append({"clause_id": f"t{j}", "text": " ".join(rng.choice(words, 12))})
    wrong = set(rng.choice(n, 8, replace=False).tolist())
    # wrong links go to random other targets, the error the random decoys model. (A fixed shift
    # of 17 places, used before the order evidence, is a systematic error that decoys do not
    # imitate: the order evidence makes such links look less wrong than decoys, and the
    # label-free probability then underestimates them. See lblkit.gaps.combine's docstring.)
    shift = {i: int(rng.integers(1, n)) for i in wrong}
    links = [(f"s{i}", f"t{(i + shift[i]) % n}" if i in wrong else f"t{i}") for i in range(n)]
    return (pl.DataFrame(src), pl.DataFrame(tgt),
            pl.DataFrame({"source_id": [s for s, _ in links], "target_id": [t for _, t in links]}), wrong)


def test_calibrate_end_to_end_flags_planted_wrong_links():
    rng = np.random.default_rng(6)
    src, tgt, mp, wrong = _toy(rng)
    res = calibrate(src, tgt, mp, rounds=10, seed=0)
    assert res.tool == "calib" and len(res.findings) == mp.height
    p = {f.source[0]: f.score for f in res.findings}
    wrong_p = np.mean([p[f"s{i}"] for i in wrong])
    right_p = np.mean([v for k, v in p.items() if int(k[1:]) not in wrong])
    assert wrong_p > 0.5 > right_p
    assert 0.03 <= res.summary["estimated_wrong_share"] <= 0.35
    lab = mp.head(20).with_columns(pl.Series("correct", [i not in wrong for i in range(20)]))
    res2 = calibrate(src, tgt, mp, labelled=lab, rounds=10, seed=0)
    lo, hi = res2.metrics["error_rate_ppi"]["ci95"]
    assert lo <= len(wrong) / mp.height <= hi


def test_auc_counts_ties_half_like_the_pairwise_definition():
    from lblkit.gaps.calibrate import auc

    rng = np.random.default_rng(3)
    for _ in range(50):
        s = np.round(rng.normal(size=int(rng.integers(5, 60))), 1)
        y = rng.random(s.size) < 0.4
        if y.all() or not y.any():
            continue
        pos, neg = s[y], s[~y]
        ref = ((pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])).mean()
        assert abs(auc(s, y) - ref) < 1e-12
def test_calibrate_with_the_learned_combiner():
    rng = np.random.default_rng(6)
    src, tgt, mp, wrong = _toy(rng)
    res = calibrate(src, tgt, mp, rounds=10, seed=0, combine="learned")
    assert res.params["combine_used"] == "learned" and len(res.findings) == mp.height
    p = {f.source[0]: f.score for f in res.findings}
    assert np.mean([p[f"s{i}"] for i in wrong]) > np.mean([v for k, v in p.items() if int(k[1:]) not in wrong])
    fixed = calibrate(src, tgt, mp, rounds=10, seed=0, combine="fixed")
    assert fixed.params["combine_used"] == "fixed"


def test_confirmed_right_is_tested_against_look_alike_decoys():
    import pytest
    from lblkit.calib import calibrate

    src, tgt, mp, _ = _toy(np.random.default_rng(6))
    near = calibrate(src, tgt, mp, rounds=10, seed=0)
    rnd = calibrate(src, tgt, mp, rounds=10, seed=0, confirm_against="random")
    assert near.params["confirm_against"] == "near" and rnd.params["confirm_against"] == "random"
    n_near = sum(f.label == "confirmed right" for f in near.findings)
    n_rnd = sum(f.label == "confirmed right" for f in rnd.findings)
    assert n_near <= n_rnd  # on this toy the harder comparison confirms fewer (not a theorem in general)
    f0 = near.findings[0]
    assert "confirm_decoy_p" in f0.evidence and near.summary["confirm_decoys"] >= 20
    assert rnd.findings[0].evidence["confirm_decoy_p"] == rnd.findings[0].evidence["decoy_p"]
    # the probabilities do not depend on what the label is tested against
    assert [f.score for f in near.findings] == pytest.approx([f.score for f in rnd.findings])
    with pytest.raises(ValueError):
        calibrate(src, tgt, mp, confirm_against="hard")


def test_too_few_look_alikes_confirms_nothing_instead_of_failing():
    from lblkit.calib import calibrate

    src, tgt, mp, _ = _toy(np.random.default_rng(6), n=12)
    res = calibrate(src, tgt, mp, rounds=4, seed=0, combine="fixed", kind="random")
    if res.summary["confirm_decoys"] < 20:
        assert not any(f.label == "confirmed right" for f in res.findings)
        assert any("look-alike decoys" in w for w in res.warnings)
