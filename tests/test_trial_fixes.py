"""Fixes for what an agent trial on the EU-US margin pair tripped over (2026-12-21)."""
import numpy as np
import polars as pl

from lblkit.gaps import audit
from lblkit.gaps.core import _parents
from lblkit.gaps.text import is_general, is_placeholder, terms


def _pair():
    src = pl.DataFrame({"clause_id": ["eu:Art 1", "eu:Art 1(a)", "eu:Art 1(b)", "eu:Art 2", "eu:Annex ¶1", "eu:Art 3"],
                        "text": ["Initial margin shall be exchanged daily between counterparties using approved models.",
                                 "(a) other.",
                                 "(b) variation margin collateral transfers settle within two business days.",
                                 "Variation margin shall be calculated and collected daily on uncleared swaps.",
                                 "[Table skipped: Table 1, haircut schedule]",
                                 "Concentration limits apply to collateral held by the corresponding associated equal party."]})
    tgt = pl.DataFrame({"clause_id": ["us:a", "us:b", "us:c"],
                        "text": ["Initial margin must be exchanged each business day using an approved model.",
                                 "Variation margin is calculated and collected each business day for uncleared swaps.",
                                 "Collateral concentration limits apply to eligible collateral."]})
    mp = pl.DataFrame({"source_id": ["eu:Art 1", "eu:Art 2", "eu:Art 3"], "target_id": ["us:a", "us:b", "us:c"]})
    return src, tgt, mp


def test_placeholders_and_general_words():
    assert is_placeholder("[Table skipped: Table 1, long-dated swaps]")
    assert is_placeholder("  [Figure 3]  ")
    assert not is_placeholder("Table 1 sets out the haircuts.")
    assert [is_general(t) for t in terms("corresponding margin last collateral")] == [True, False, True, False]


def test_parents_from_clause_ids():
    p = _parents(["a:Article 4(1)", "a:Article 4(1)(e)", "a:Annex II(2)", "a:Annex II(2) ¶1", "b:ac-4", "b:ac-4.1"])
    assert p == {"a:Article 4(1)(e)": "a:Article 4(1)", "a:Annex II(2) ¶1": "a:Annex II(2)", "b:ac-4.1": "b:ac-4"}


def test_stubs_get_info_findings_not_gap_verdicts():
    src, tgt, mp = _pair()
    r = audit(src, tgt, mp, checks=("weak", "uncovered", "partial", "jsm"))
    by = {f.source[0]: f for f in r.findings if f.kind == "uncovered"}
    assert by["eu:Annex ¶1"].label == "placeholder" and by["eu:Annex ¶1"].severity == "info"
    assert by["eu:Art 1(a)"].label == "covered_by_parent" and "eu:Art 1" in by["eu:Art 1(a)"].reason
    assert by["eu:Art 1(b)"].label not in ("placeholder", "covered_by_parent", "too_short")
    for f in r.findings:
        if f.kind == "partial_coverage":
            assert not any(w in f.reason for w in ("corresponding", "associated", "equal"))
        assert "eu:Annex ¶1" not in f.source or f.severity == "info"


def test_ot_shares_stay_in_unit_range():
    from lblkit.ot import align

    src, tgt, mp = _pair()
    dup = pl.concat([tgt, pl.DataFrame({"clause_id": ["us:dup"], "text": [src["text"][0]]})])
    r = align(src, dup, mp)
    assert 0.0 <= r.summary["transported_share_source"] <= 1.0
    assert 0.0 <= r.summary["transported_share_target"] <= 1.0
    assert r.summary["mass_moved_ratio"] > 0


def test_calib_never_confirms_a_likely_wrong_link():
    from lblkit.calib import calibrate

    rng = np.random.default_rng(0)
    words = [f"w{k}" for k in range(300)]
    src = pl.DataFrame({"clause_id": [f"s{i}" for i in range(60)],
                        "text": [" ".join(rng.choice(words[i * 4:i * 4 + 12], 8)) for i in range(60)]})
    tgt = pl.DataFrame({"clause_id": [f"t{i}" for i in range(60)],
                        "text": [" ".join(rng.choice(words[i * 4:i * 4 + 12], 8)) for i in range(60)]})
    mp = pl.DataFrame({"source_id": [f"s{i}" for i in range(60)], "target_id": [f"t{(i if i % 7 else i + 20) % 60}" for i in range(60)]})
    r = calibrate(src, tgt, mp)
    for f in r.findings:
        assert not (f.label == "confirmed right" and f.score >= 0.5)


def test_gap_on_a_linked_clause_says_so():
    from lblkit.explain import explain

    src, tgt, mp = _pair()
    ex = explain(audit(src, tgt, mp, checks=("weak", "uncovered")))
    v = ex.gap("eu:Art 2")["verdict"]
    assert v.startswith("Not a gap") or v.startswith("Its only links")


def test_gap_findings_carry_their_explanation():
    src, tgt, mp = _pair()
    r = audit(src, tgt, mp, checks=("weak", "uncovered"))
    tested = [f for f in r.findings if f.kind == "uncovered" and f.label in ("likely_gap", "missing_link", "undetermined")]
    for f in tested:
        assert "sim_to_read_as_missing_link" in f.evidence
        c = f.evidence["candidates"][0]
        assert {"shared", "lacks"} <= set(c)


def test_thin_concepts_name_their_clauses_and_terms():
    from lblkit.twosample import compare

    rng = np.random.default_rng(1)
    a_words, b_words, shared = [f"alpha{k}" for k in range(20)], [f"beta{k}" for k in range(20)], [f"gamma{k}" for k in range(20)]
    a = [" ".join(rng.choice(a_words if i < 30 else shared, 10)) for i in range(60)]
    b = [" ".join(rng.choice(b_words if i < 5 else shared, 10)) for i in range(60)]
    r = compare(a, b, a_name="EU", b_name="US")
    for f in r.findings:
        if f.kind == "thin_concept":
            assert f.source or f.target
            assert f.evidence["thinner_in"] in ("EU", "US")


def test_ot_marks_placeholders_instead_of_testing_them():
    from lblkit.ot import align

    src, tgt, mp = _pair()
    r = align(src, tgt, mp)
    ph = [f for f in r.findings if "eu:Annex ¶1" in f.source]
    assert ph and all(f.label == "placeholder" and f.severity == "info" for f in ph)
