"""lblkit.twosample: the card's toy numbers, test size, the enhancements, and two known failures."""

from __future__ import annotations

import random

import numpy as np
import pytest

from lblkit.twosample import compare, core as C

# ----------------------------------------------------------------------------- toy from the scout card


def _toy():
    us = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    eu = np.array([0.15, 0.25, 0.35, 2.0, 2.1])
    Z = np.r_[us, eu][:, None]
    is_b = np.r_[np.zeros(5, bool), np.ones(5, bool)]
    return Z, is_b


def test_toy_mmd_matches_card():
    Z, is_b = _toy()
    K = C._kernel_gauss(Z, Z, 0.5)
    assert C.mmd2(K, is_b) == pytest.approx(0.2998, abs=5e-4)
    # exact answer is 96 of the 252 relabellings; 2000 random ones land near it
    p = C.permutation_test(K, is_b, 2000, seed=0).p
    assert 0.33 < p < 0.43


def test_chi2_tail():
    for x, k in ((3.841, 1), (5.991, 2), (9.488, 4), (11.070, 5)):
        assert C.chi2_sf(x, k) == pytest.approx(0.05, abs=1e-3)


# ----------------------------------------------------------------------------- synthetic rulebooks

TOPICS = {
    "margin": "margin collateral exchange variation initial posting threshold haircut eligible counterparty",
    "report": "report submit notify supervisor annual record disclose filing deadline template",
    "capital": "capital buffer ratio leverage tier common equity requirement surplus deduction",
    "custody": "custody segregate account client asset safekeep omnibus third party record",
    "governance": "board committee oversight policy review approve senior management charter independent",
    "liquidity": "liquidity coverage outflow stress horizon funding stable buffer cash inflow",
}
SHARED = "the firm shall ensure that each entity must apply within days".split()


def _clauses(topic, n, rng, swap=None):
    words = TOPICS[topic].split()
    out = []
    for _ in range(n):
        w = rng.sample(words, 6) + rng.sample(SHARED, 4)
        if swap:
            w = [swap.get(x, x) for x in w]
        rng.shuffle(w)
        out.append(" ".join(w))
    return out


def _book(rng, per=25, drop=(), swap=None):
    texts, tags = [], []
    for t in TOPICS:
        if t in drop:
            continue
        cs = _clauses(t, per, rng, swap)
        texts += cs
        tags += [t] * len(cs)
    return texts, tags


def test_size_on_identical_rulebooks():
    rej = 0
    for s in range(30):
        rng = random.Random(s)
        a, _ = _book(rng, per=12)
        b, _ = _book(rng, per=12)
        r = compare(a, b, permutations=200, me=False, stratified=False, seed=s)
        rej += r.summary["mmd"]["reject"]
    assert rej <= 5  # expected 1.5 at alpha 0.05


def test_missing_topic_found_and_named():
    rng = random.Random(1)
    a, ta = _book(rng)
    b, tb = _book(rng, drop=("custody",))
    r = compare(a, b, strata_a=ta, strata_b=tb, permutations=300, seed=1)
    assert r.summary["mmd"]["reject"]
    flagged = [f for f in r.findings if f.kind == "thin_concept"]
    assert [f.evidence["concept"] for f in flagged] == ["custody"]
    assert flagged[0].label == "thinner_in_b"
    # two-sided witness: the peaks sit on A's custody clauses
    peaks = [f for f in r.findings if f.kind == "thin_region"]
    assert peaks and all(f.label == "only_in_a" for f in peaks)


def test_blocked_permutations_keep_stratum_counts():
    rng = np.random.default_rng(0)
    is_b = rng.random(200) < 0.4
    blocks = rng.integers(0, 5, 200)
    L = C._kernel_perm_labels(is_b, 50, rng, blocks)
    for g in range(5):
        assert (L[:, blocks == g].sum(1) == is_b[blocks == g].sum()).all()


def test_weighted_bh_with_flat_weights_is_bh():
    p = np.random.default_rng(3).uniform(0, 0.2, 40)
    assert (C.weighted_bh(p, np.ones(40), 0.1) == C.bh(p, 0.1)).all()


# ----------------------------------------------------------------------------- known failures (card kill tests)


def test_known_failure_drafting_style_reads_as_content():
    """Same rules, different words: B uses another drafting vocabulary. Nothing is missing, yet the
    test rejects. This is why lblkit warns that a rejection is not a gap by itself."""
    swap = {"shall": "is required to", "firm": "institution", "ensure": "make certain", "must": "is obliged to",
            "report": "return", "submit": "lodge", "record": "register", "board": "management body",
            "capital": "own funds", "account": "ledger"}
    rng = random.Random(2)
    a, _ = _book(rng)
    b, _ = _book(rng, swap=swap)
    r = compare(a, b, permutations=300, me=False, seed=2)
    assert r.summary["mmd"]["reject"]
    assert any("drafting style" in w for w in r.warnings)


def test_known_failure_meaning_flipped_lookalikes_hide_a_gap():
    """B drops the custody duties but keeps look-alikes that say the opposite ("shall not").
    The words are all still there, so the kernel sees no hole: the test cannot find this gap."""
    rng = random.Random(4)
    a, ta = _book(rng)
    b, tb = _book(rng, drop=("custody",))
    flipped = [c.replace("shall", "shall not") if "shall" in c else "not " + c for c in _clauses("custody", 25, rng)]
    b, tb = b + flipped, tb + ["custody"] * 25
    r = compare(a, b, strata_a=ta, strata_b=tb, permutations=300, seed=4)
    assert not any(f.kind == "thin_concept" and f.evidence["concept"] == "custody" for f in r.findings)
