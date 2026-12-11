"""Regression tests for behaviour found on real rulebook text (EU RTS 2016/2251 vs 17 CFR 23)."""

import polars as pl

from lblkit import split_text
from lblkit.gaps import audit, natlog
from lblkit.gaps.lattice import combination_gap
from lblkit.gaps.text import modal_actions, modality, numbers, quantities


def ids(text, doc="x"):
    return [c.split(":", 1)[1] for c in split_text(text, doc)["clause_id"].to_list()]


# ----------------------------------------------------------------------------- clause ids


def test_cfr_nesting_down_to_italic_level():
    text = "# § 23.160 Cross-border application.\n\n(b) X.\n\n(2) Y.\n\n(ii) Z.\n\n(A) W.\n\n(1) V.\n\n(2) U.\n\n(B) T.\n\n(c) S."
    assert ids(text) == [
        "§ 23.160(b)", "§ 23.160(b)(2)", "§ 23.160(b)(2)(ii)", "§ 23.160(b)(2)(ii)(A)",
        "§ 23.160(b)(2)(ii)(A)(1)", "§ 23.160(b)(2)(ii)(A)(2)", "§ 23.160(b)(2)(ii)(B)", "§ 23.160(c)",
    ]


def test_compound_label_and_letter_i():
    text = "# § 23.159 Affiliates\n\n(a) A.\n\n(1) B.\n\n(ii) C.\n\n(2)(i) D.\n\n(ii) E."
    assert ids(text)[-2:] == ["§ 23.159(a)(2)(i)", "§ 23.159(a)(2)(ii)"]
    letters = "# § 1 Defs\n\n" + "\n\n".join(f"({c}) item." for c in "abcdefghij")
    assert ids(letters)[-2:] == ["§ 1(i)", "§ 1(j)"]  # (i) after (h) is a letter


def test_eu_paragraph_points_and_unlabelled():
    text = "# Article 2 General\n\n1. A shall.\n\n(a) B;\n\n(b) C.\n\nThe first subparagraph applies.\n\n2. D shall."
    assert ids(text, "eu") == ["Article 2(1)", "Article 2(1)(a)", "Article 2(1)(b)", "Article 2(1) ¶1", "Article 2(2)"]


def test_definitions_get_term_ids():
    text = '# § 23.151 Definitions.\n\n"Business day" means any day.\n\n(1) Except Saturday.\n\n"Broker" has the meaning given.'
    assert ids(text) == ['§ 23.151 "Business day"', '§ 23.151 "Business day"(1)', '§ 23.151 "Broker"']


def test_markdown_heading_ending_with_full_stop():
    assert ids("# § 23.150 Scope.\n\n(a) Applies.") == ["§ 23.150(a)"]


# ----------------------------------------------------------------------------- modality, numbers


def test_limits_and_relief_are_not_prohibitions():
    assert modality("The minimum transfer amount shall not exceed EUR 500 000.") == "must"
    assert modality("A covered swap entity is not required to collect initial margin.") == "may"
    assert modality("Counterparties shall not reuse initial margin.") == "must_not"
    assert "reuse" in modal_actions("Counterparties shall not reuse initial margin.")["must_not"]


def test_numbers_eu_formats():
    assert numbers("shall not exceed EUR 500 000.") == [("eur", 500000.0)]
    assert numbers("PD up to 0,10 %") == [("%", 0.1)]
    assert numbers("EUR 50 million") == [("eur", 50e6)]
    assert quantities("a 99 percent one-tailed confidence interval")[0][2] >= {"confidence"}


def view(t):
    return natlog.PairView.of(t, [])


def test_conflict_needs_same_action_and_same_measure():
    # same action: conflict
    a = view("The custodian shall not rehypothecate or reuse collateral posted.")
    b = view("The custodian may rehypothecate or reuse collateral posted.")
    assert natlog.compare(a, b, {})["conflicts"]
    # opposite cues on different actions: no conflict
    c = view("Counterparties shall not exchange assets of low credit quality.")
    d = view("Each entity shall apply haircuts to every asset.")
    assert not natlog.compare(c, d, {})["conflicts"]
    # same unit, different measure (stress share vs confidence level): no conflict
    e = view("At least 25 % of the data shall come from a period of stress.")
    f = view("The model shall use a 99 % one-tailed confidence interval.")
    assert not natlog.compare(e, f, {})["conflicts"]
    # same measure, different value: conflict
    g = view("The model shall use a 97.5 % one-tailed confidence interval.")
    assert natlog.compare(f, g, {})["conflicts"]


def test_currency_difference_is_a_note_not_a_conflict():
    a = view("The minimum transfer amount shall not exceed EUR 500 000.")
    b = view("The minimum transfer amount is $500,000.")
    r = natlog.compare(a, b, {})
    assert not r["conflicts"]
    assert any("different currencies" in x for x in r["reasons"])


def test_undetermined_when_nothing_in_common():
    a = natlog.PairView.of("alpha beta gamma", ["alpha", "beta", "gamma"])
    b = natlog.PairView.of("delta epsilon zeta", ["delta", "epsilon", "zeta"])
    assert natlog.compare(a, b, {})["label"] == "undetermined"


# ----------------------------------------------------------------------------- lattice, vocabulary


def test_combination_gap_needs_most_elements_together():
    ctx = [frozenset("a b c".split()), frozenset("d x".split())]
    assert combination_gap("a b c d".split(), ctx, min_fraction=0.5)["covered_fraction"] == 0.75
    scattered = [frozenset("a x".split()), frozenset("b y".split()), frozenset("c z".split()), frozenset("d w".split())]
    assert combination_gap("a b c d".split(), scattered, min_fraction=0.5) is None


def test_shared_vocabulary_ignores_style_words():
    src = pl.DataFrame({"clause_id": ["s1", "s2"], "text": [
        "The competent authority shall receive the notification of reconciliation results.",
        "Counterparties shall post variation margin daily.",
    ]})
    tgt = pl.DataFrame({"clause_id": ["t1", "t2"], "text": [
        "The Commission shall receive the notification of reconciliation results.",
        "Entities shall post variation margin each business day.",
    ]})
    m = pl.DataFrame({"source_id": ["s1", "s2"], "target_id": ["t1", "t2"]})
    shared = audit(src, tgt, m, direction="all").link_table
    every = audit(src, tgt, m, direction="all", vocabulary="all").link_table
    assert shared["missing_weight"][0] < every["missing_weight"][0]
