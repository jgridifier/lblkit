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


# ----------------------------------------------------------------------------- the five fixes


def test_fix1_text_shares_ignore_split_clauses():
    """B says the same as A, but its custody clauses are each split in two. Counting clauses makes
    custody look twice as big in B; counting text does not."""
    rng = random.Random(5)
    a, ta = _book(rng, per=50)
    b, tb = _book(rng, per=50)
    b2, tb2 = [], []
    for t, g in zip(b, tb):
        if g == "custody":
            w = t.split()
            b2 += [" ".join(w[:5]), " ".join(w[5:])]
            tb2 += [g, g]
        else:
            b2.append(t)
            tb2.append(g)
    is_b = np.r_[np.zeros(len(a), bool), np.ones(len(b2), bool)]
    tags = np.array(ta + tb2, dtype=object)
    by_count = C.concept_test(is_b, tags, 300, seed=0)
    by_text = C.concept_test(is_b, tags, 300, seed=0, mass=C.text_mass(a + b2))
    assert "custody" in by_count.flagged
    assert "custody" not in by_text.flagged


def test_fix2_cca_style_map_removes_drafting_style():
    """Fitted on mapped pairs from a third set of clauses, CCA lines up the two vocabularies:
    the reworded rulebook no longer rejects, and a dropped topic is still flagged."""
    swap = {"shall": "is required to", "firm": "institution", "ensure": "make certain", "must": "is obliged to",
            "report": "return", "submit": "lodge", "record": "register", "board": "management body",
            "capital": "own funds", "account": "ledger", "margin": "collateral buffer", "liquidity": "cash"}
    rng = random.Random(6)
    tr = [c for t in TOPICS for c in _clauses(t, 30, rng)]
    tr2 = [" ".join(swap.get(x, x) for x in c.split()) for c in tr]
    res = {}
    for case, drop in (("null", ()), ("gone", ("custody",))):
        a, ta = _book(rng, per=25)
        b, tb = _book(rng, per=25, drop=drop, swap=swap)
        texts = a + b + tr + tr2
        Z = C.embed_texts(texts, "lsa", 64, seed=0)
        n0 = len(a) + len(b)
        pairs = [(n0 + i, n0 + len(tr) + i) for i in range(len(tr))]
        sm = C.fit_style_map(Z, Z, pairs, "cca", 16, 0.1)
        Za, _ = sm.transform(Z[: len(a)], Z[:1])
        _, Zb = sm.transform(Z[:1], Z[len(a):n0])
        raw = compare(a, b, permutations=300, me=False, stratified=False, seed=6)
        al = compare(a, b, embeddings=(Za, Zb), strata_a=ta, strata_b=tb, permutations=300, me=False, seed=6)
        res[case] = (raw, al)
    assert res["null"][0].summary["mmd"]["reject"]  # without the map: style reads as content
    assert not res["null"][1].summary["mmd"]["reject"]
    assert any(f.kind == "thin_concept" and f.evidence["concept"] == "custody" for f in res["gone"][1].findings)


def test_fix4_polarity_kernel_sees_flipped_lookalikes():
    rng = random.Random(4)
    a, ta = _book(rng)
    b, tb = _book(rng, drop=("custody",))
    flipped = [c.replace("shall", "shall not") if "shall" in c else "not " + c for c in _clauses("custody", 25, rng)]
    b, tb = b + flipped, tb + ["custody"] * 25
    F = C.polarity_features(["The firm shall keep records.", "The firm shall not keep records.",
                             "The firm may keep records."])
    assert len({tuple(r) for r in F}) == 3
    r = compare(a, b, strata_a=ta, strata_b=tb, permutations=300, polarity=True, seed=4)
    assert any(f.kind == "thin_concept" and f.evidence["concept"] == "custody" for f in r.findings)


def test_fix3_peaks_inside_a_flagged_concept_find_the_missing_part():
    """Half of custody (the segregation duties) is missing from B; the rest is there. Peaks are
    tested inside custody only and land on A's segregation clauses."""
    rng = random.Random(8)
    seg = "segregate omnibus client asset safekeep account".split()
    oth = "custody third party record bank statement reconcile".split()

    def cl(words, n):
        return [" ".join(rng.sample(words, 5) + rng.sample(SHARED, 3)) for _ in range(n)]

    a_seg, a_oth = cl(seg, 20), cl(oth, 20)
    is_seg = np.r_[np.ones(20, bool), np.zeros(20, bool)]
    texts = a_seg + a_oth + cl(oth, 20)
    is_b = np.r_[np.zeros(40, bool), np.ones(20, bool)]
    Z = C.embed_texts(texts, "tfidf")
    K = C._kernel_gauss(Z, Z, C.median_bandwidth(Z))
    out = C.concept_peaks(K, is_b, np.array(["custody"] * 60, dtype=object), {"custody": "b"}, 500, seed=0)
    hit = np.array(out["custody"]["clauses"])
    assert hit.size >= 5 and is_seg[hit].mean() >= 0.9


def test_fix5_concentration_weights():
    groups = np.array(["x"] * 10 + ["y"] * 10, dtype=object)
    unc = np.zeros(20, bool)
    unc[:6] = True  # six misses in x: a block
    unc[15] = True  # one in y: a lone miss
    w = C.concentration_weights(groups, unc)
    assert w.mean() == pytest.approx(1.0)
    assert w[0] > 1 > w[-1]


def test_encoder_plug():
    calls = []

    def enc(texts):
        calls.append(len(texts))
        rng = np.random.default_rng(len(texts))
        return rng.normal(size=(len(texts), 8))

    rng = random.Random(9)
    a, _ = _book(rng, per=8)
    b, _ = _book(rng, per=8)
    r = compare(a, b, embed=enc, permutations=50, me=False, seed=0)
    assert calls == [len(a) + len(b)]
    assert r.params["embed"] == "enc"
    with pytest.raises(ValueError):
        compare(a, b, embed=lambda t: np.zeros((3, 2)), permutations=10, me=False)


def test_embeddings_extra_is_opt_in(monkeypatch, tmp_path):
    """Without the [embeddings] extra, asking for a sentence encoder says what to install;
    the base install keeps working with TF-IDF."""
    import sys as _sys

    from lblkit.twosample import cli

    monkeypatch.setitem(_sys.modules, "sentence_transformers", None)  # simulate: extra not installed
    rng = random.Random(5)
    a, _ = _book(rng, per=8)
    b, _ = _book(rng, per=8)
    with pytest.raises(ImportError, match=r"lblkit\[embeddings\]"):
        compare(a, b, embed="sentence-transformers", permutations=10, me=False)
    assert compare(a, b, permutations=10, me=False).summary["mmd"]["p"] is not None
    fa, fb = tmp_path / "a.md", tmp_path / "b.md"
    fa.write_text("\n\n".join(a))
    fb.write_text("\n\n".join(b))
    p = cli.argparse.ArgumentParser()
    cli._args(p)
    assert cli.run(p.parse_args([str(fa), str(fb), "--embed", "sentence-transformers", "--no-me"])) == 2


def test_concept_finding_names_its_words_and_clauses():
    rng = random.Random(1)
    a, ta = _book(rng)
    b, tb = _book(rng, drop=("custody",))
    r = compare(a, b, strata_a=ta, strata_b=tb, permutations=300, seed=1, a_name="EU", b_name="US")
    f = next(f for f in r.findings if f.kind == "thin_concept")
    custody = set(TOPICS["custody"].split())
    assert set(f.evidence["terms"][:4]) & custody and set(f.evidence["thick_only_terms"]) & custody
    assert f.source and not f.target and f.evidence["thinner_in"] == "US"
    assert "US hardly uses" in f.reason and f.severity == "high"  # a real gap is not called style
    assert f.evidence["matched_in_shared_words"] < 0.5


def test_style_check_tells_a_reworded_topic_from_a_missing_one():
    """B words half of one topic's vocabulary its own way (style), or drops the topic (content).
    The clusters flag both, but only the missing topic stays high: the reworded one is matched on
    the words both sides use and is reported as possible style."""
    syn = dict(zip(TOPICS["report"].split()[:5], "lodge forward inform regulator yearly".split()))
    styled, gaps = [], []
    for seed in (3, 4, 6, 8):
        rng = random.Random(seed)
        a, _ = _book(rng)
        b = [" ".join(syn.get(w, w) for w in t.split()) if tag == "report" else t for t, tag in zip(*_book(rng))]
        styled += [f for f in compare(a, b, permutations=300, seed=seed).findings if f.kind == "thin_concept"]
        a2, _ = _book(random.Random(seed))
        b2, _ = _book(random.Random(seed + 50), drop=("report",))
        gaps += [f for f in compare(a2, b2, permutations=300, seed=seed).findings if f.kind == "thin_concept"]
    assert styled and gaps
    assert all(f.severity == "medium" and "drafting style" in f.reason for f in styled)
    assert all(f.severity == "high" and f.evidence["matched_in_shared_words"] < 0.5 for f in gaps)


def test_ids_from_paths_match_the_other_tools(tmp_path):
    p, q = tmp_path / "eu.md", tmp_path / "us.md"
    p.write_text("# Article 1\n\nMargin must be posted daily.\n\n# Article 2\n\nReports go to the supervisor.\n")
    q.write_text("# Section 1\n\nMargin must be posted daily.\n")
    r = compare(p, q, permutations=50, me=False, stratified=False, seed=0)
    ids = {i for f in r.findings for i in f.source + f.target}
    assert all(i.startswith(("eu:", "us:")) for i in ids)


def test_thin_concept_reports_what_the_mapping_links():
    import polars as pl

    from lblkit.twosample import compare

    a = [f"Initial margin shall be collected daily from the counterparty {i}." for i in range(12)]
    a += [f"Collateral credit quality shall be assessed using rating step {i}." for i in range(12)]
    b = [f"Initial margin shall be collected daily from the counterparty {i}." for i in range(12)]
    b += ["Collateral credit quality shall be assessed."]
    A = pl.DataFrame({"clause_id": [f"x:{i}" for i in range(len(a))], "text": a})
    B = pl.DataFrame({"clause_id": [f"y:{i}" for i in range(len(b))], "text": b})
    tags_a = ["margin"] * 12 + ["quality"] * 12
    tags_b = ["margin"] * 12 + ["quality"]
    # the mapping names ids without the document prefixes; they are matched like the audit's
    m = pl.DataFrame({"source_id": [f"src:{i}" for i in range(12, 24)], "target_id": ["tgt:12"] * 12})
    res = compare(A, B, strata_a=tags_a, strata_b=tags_b, mapping=m, seed=0, permutations=200, me=False)
    thin = {f.evidence["concept"]: f for f in res.findings if f.kind == "thin_concept"}
    assert thin["quality"].evidence["linked_in_mapping"] == 1.0
    assert "The mapping links 12 of its 12 clauses" in thin["quality"].reason
    if "margin" in thin:  # the margin clauses are not mapped at all
        assert thin["margin"].evidence["linked_in_mapping"] == 0.0


def test_near_miss_concepts_come_back_as_info_not_findings():
    # a topic absent from the small side; alpha set so low that nothing passes, so it can only be a near miss
    import random

    from lblkit.twosample import compare

    rng = random.Random(0)
    common = ["access control policy account review", "audit log record event", "incident response report team",
              "configuration baseline change control", "media sanitize storage disposal"]
    a = [f"{rng.choice(common)} {i}" for i in range(80)]
    b = [f"{rng.choice(common)} {i}" for i in range(340)] + [f"automated mechanisms monitor alert {i}" for i in range(60)]
    kw = dict(a_name="small", b_name="big", strata_a=[x.split()[0] for x in a], strata_b=[x.split()[0] for x in b],
              permutations=200, alpha=1e-4)
    res = compare(a, b, near_q=0.5, **kw)
    near = [f for f in res.findings if (f.label or "").startswith("not_significant")]
    assert [f.evidence["concept"] for f in near][:1] == ["automated"]
    assert all(f.severity == "info" and f.reason.startswith("Not significant") for f in near)
    assert res.summary["concepts_flagged"] == 0
    assert not [f for f in compare(a, b, **kw).findings if f.kind == "thin_concept"]  # off by default
