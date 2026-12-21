"""Core redline behaviour on small hand-made texts (no files, no network)."""

from __future__ import annotations

import pytest

pl = pytest.importorskip("polars")

from lblkit.redline import compare, deontic_profile, find_numbers  # noqa: E402
from lblkit.redline.classify import classify_modified, defined_terms  # noqa: E402
from lblkit.redline.text import leading_markers, norm_key  # noqa: E402
from lblkit.schema import validate  # noqa: E402

OLD = """§ 1.1 Purpose.
(a) A covered bank shall maintain capital of at least 8 percent of risk-weighted assets.
(b) The bank shall report quarterly by January 30, 2020.
(c) Definitions. For this part:
(1) Bank means any insured depository institution.
(2) Affiliate means any company that controls the bank.
(d) The Board may grant an exemption.
"""
NEW = """§ 1.1 Purpose.
(a) A covered bank shall maintain capital of at least 10.5 percent of risk-weighted assets.
(b) The bank may report quarterly by March 31, 2021.
(c) Definitions. For this part:
(1) Affiliate means any company that controls the bank.
(2) Bank means any insured depository institution, other than a savings association.
(3) Holding company means a company that controls a bank.
(d) The Board may grant an exemption.
(e) A covered bank shall not pay dividends without prior approval.
"""


@pytest.fixture(scope="module")
def res():
    return compare(OLD, NEW, old_id="v1", new_id="v2")


def kinds_at(res, path):
    return {f.kind for f in res.findings if (f.evidence.get("new_path") or f.evidence.get("old_path")) == path}


def test_result_matches_shared_schema(res):
    doc = res.to_dict()
    assert doc["tool"] == "redline"
    assert validate(doc) == []
    assert all(0.0 <= f["score"] <= 1.0 for f in doc["findings"])


def test_shall_to_may_is_a_weakening(res):
    f = next(f for f in res.findings if f.kind == "deontic_shift")
    assert f.evidence["new_path"] == "§ 1.1(b)"
    assert f.severity == "high"
    assert "weakened" in f.evidence["summary"]
    assert "date_changed" in f.evidence["categories"]


def test_threshold_change(res):
    f = next(f for f in res.findings if f.kind == "threshold_changed")
    assert f.evidence["summary"] == "8 percent → 10.5 percent"
    assert f.evidence["triggers"]["threshold_changed"][0]["direction"] == "up"


def test_new_prohibition_is_an_obligation_added(res):
    assert "obligation_added" in kinds_at(res, "§ 1.1(e)")


def test_reordered_definitions_align_by_content(res):
    # "Bank" moved from (1) to (2) and gained a carve-out: compared with its real counterpart
    f = next(f for f in res.findings if f.evidence.get("new_path") == "§ 1.1(c)(2)")
    assert f.evidence["old_path"] == "§ 1.1(c)(1)"
    assert f.kind == "scope_changed"
    assert "narrowed" in f.evidence["summary"]


def test_new_definition(res):
    f = next(f for f in res.findings if f.evidence.get("new_path") == "§ 1.1(c)(3)")
    assert f.kind == "definition_added"
    assert f.evidence["triggers"]["definition_added"][0]["term"] == "Holding company"


def test_unchanged_clause_has_no_finding(res):
    assert not kinds_at(res, "§ 1.1(d)")


def test_change_table_is_polars(res):
    df = res.changes()
    assert isinstance(df, pl.DataFrame)
    assert {"kind", "severity", "old_path", "new_path", "summary", "confidence"} <= set(df.columns)
    assert df.height == len(res.findings)


def test_identical_documents_have_no_material_findings():
    r = compare(OLD, OLD)
    assert [f for f in r.findings if f.severity in ("high", "medium")] == []
    assert r.summary["clauses"]["modified"] == 0


def test_pure_renumbering_is_info_only():
    old = "§ 2.1 Scope.\n(a) Alpha applies to banks.\n(b) Beta applies to thrifts.\n(c) Gamma applies to credit unions.\n"
    new = "§ 2.1 Scope.\n(a) Zero applies to insurers.\n(b) Alpha applies to banks.\n(c) Beta applies to thrifts.\n(d) Gamma applies to credit unions.\n"
    r = compare(old, new)
    assert r.summary["clauses"]["renumbered"] == 3
    assert r.summary["clauses"]["modified"] == 0
    material = {f.kind for f in r.findings if f.severity != "info"}
    assert material <= {"clause_added"}


def test_moved_paragraph_detected():
    paras = [f"({chr(97 + k)}) Paragraph number {k} talks about topic {k} with enough distinct words {k * 7}." for k in range(8)]
    moved = paras[:2] + paras[3:6] + [paras[2]] + paras[6:]
    r = compare("\n".join(["§ 3.1 Test."] + paras), "\n".join(["§ 3.1 Test."] + moved))
    assert any(f.kind == "clause_moved" for f in r.findings)


def test_resegmented_text_is_not_a_change():
    old = "§ 4.1 Test.\n(a) The first sentence of the rule. The second sentence continues here with more words.\n"
    new = "§ 4.1 Test.\n(a) The first sentence of the rule.\nThe second sentence continues here with more words.\n"
    r = compare(old, new)
    assert [f for f in r.findings if f.severity in ("high", "medium")] == []


@pytest.mark.parametrize(
    "old,new,expected",
    [
        ("A bank shall file the report.", "A bank may file the report.", "deontic_shift"),
        ("A bank may file the report.", "A bank shall file the report.", "deontic_shift"),
        ("A bank shall file the report.", "A bank shall not file the report.", "deontic_shift"),
        ("The bank should publish the data.", "The bank must publish the data.", "deontic_shift"),
        ("within 30 days after the quarter", "within 45 days after the quarter", "threshold_changed"),
        ("assets of $10 billion or more", "assets of $50 billion or more", "threshold_changed"),
        ("due on April 30, 2025.", "due on July 31, 2026.", "date_changed"),
        ("applies to any bank.", "applies to any bank, except a savings association.", "scope_changed"),
        ("A bank shall file the report, quarterly.", "A bank shall file the report; quarterly.", "editorial"),
    ],
)
def test_classify_modified(old, new, expected):
    assert expected in classify_modified(old, new).categories


def test_definitional_shall_is_not_an_obligation():
    assert deontic_profile("Bank shall mean any insured institution.") == {}
    assert deontic_profile("This section shall apply to covered banks.") == {}
    assert deontic_profile("The creditor shall apply the payment first.") == {"obligation": 1}


def test_find_numbers_scales_units():
    (n,) = find_numbers("total assets of $50 billion or more")
    assert n["value"] == 50e9 and n["unit"] == "billion" and n["comparative"]


def test_defined_terms():
    assert defined_terms('The term "bank" means x.') == ["bank"]
    assert defined_terms("(3) Holding company means a company.") == ["Holding company"]
    assert defined_terms("A covered bank shall maintain capital.") == []


def test_text_helpers():
    # case, curly quotes, spacing and in-word hyphens (line-break hyphenation) do not count
    assert norm_key("Self-testing  “program”") == norm_key('selftesting "program"')
    assert [t for _, t in leading_markers("(a)(1)(ii) Text here")[0]] == ["a", "1", "ii"]


def test_meaning_flips_with_no_duty_word():
    from lblkit.redline import compare

    pairs = {
        "condition_changed": [
            ("Counterparties must apply at least the haircuts in Table 1.", "Counterparties must apply at most the haircuts in Table 1."),
            ("Notice must be given before the transfer is made.", "Notice must be given after the transfer is made."),
            ("Margin is posted if the counterparty defaults.", "Margin is posted unless the counterparty defaults."),
            ("The firm is exempt when it is small and it is domestic.", "The firm is exempt when it is small or it is domestic."),
        ],
        "party_changed": [
            ("Collateral is returned to the posting counterparty if the collecting counterparty defaults.",
             "Collateral is returned to the collecting counterparty if the posting counterparty defaults."),
        ],
    }
    for kind, cases in pairs.items():
        for old, new in cases:
            res = compare(["Unrelated first clause.", old], ["Unrelated first clause.", new])
            kinds = {f.kind for f in res.findings}
            assert kind in kinds, (old, new, kinds)
            assert all(f.severity == "high" for f in res.findings if f.kind == kind)


def test_list_reorder_and_added_list_or_are_not_flips():
    from lblkit.redline import compare

    res = compare(["Fees and taxes must be disclosed."], ["Taxes and fees must be disclosed."])
    assert not {"party_changed", "condition_changed"} & {f.kind for f in res.findings}
    res = compare(["(a) the account is closed;"], ["(a) the account is closed; or"])
    assert "condition_changed" not in {f.kind for f in res.findings}


def test_no_earlier_than_is_the_opposite_of_no_later_than():
    from lblkit.redline.classify import condition_change

    old = "calculated under Article 11 no later than the business day after the event"
    got = condition_change(old, old.replace("no later", "no earlier"))
    assert got and got["changes"][0]["what"] == "time"


def test_party_swaps_and_list_reorders():
    from lblkit.redline.classify import party_change

    assert party_change("The bank shall notify the customer.", "The customer shall notify the bank.")
    # possessives and a long stretch between the two names
    assert party_change("across all of the counterparty's accounts with the covered swap entity.",
                        "across all of the covered swap entity's accounts with the counterparty.")
    assert party_change("provides the bank the right to accelerate, terminate, and close out upon default of "
                        "the customer, provided", "provides the customer the right to accelerate, terminate, "
                        "and close out upon default of the bank, provided")
    # two names trading slots, with unequal word counts
    assert party_change("Each covered swap entity shall hold margin at custodians that are not the covered swap "
                        "entity, the counterparty, or affiliates of the covered swap entity or the counterparty.",
                        "Each counterparty shall hold margin at custodians that are not the counterparty, the "
                        "covered swap entity, or affiliates of the counterparty or the covered swap entity.")
    # list reorders and a plain rename are not swaps
    assert party_change("The bank or the dealer shall notify the customer.",
                        "The dealer or the bank shall notify the customer.") is None
    assert party_change("Fees, charges and penalties apply.", "Penalties, fees and charges apply.") is None
    assert party_change("not the covered swap entity, the counterparty, or affiliates",
                        "not the counterparty, the covered swap entity, or affiliates") is None
    assert party_change("Prepaid account acting as a vehicle. A prepaid account must hold funds. Such a product "
                        "is not a prepaid account.", "Product acting as a vehicle. A prepaid account must hold "
                        "funds. Such a product is not a prepaid account.") is None


def test_weakened_quantifier_and_softened_clock_are_condition_changes():
    from lblkit.redline.classify import classify_modified

    f = classify_modified("The firm shall report all breaches to the authority.",
                          "The firm shall report some breaches to the authority.")
    assert "condition_changed" in f.categories
    f = classify_modified("The firm shall notify the authority promptly of any breach.",
                          "The firm shall notify the authority within a reasonable period of any breach.")
    assert "condition_changed" in f.categories
    # "any" is not a quantifier here, and adding "certain" without losing "all" is not a flip
    f = classify_modified("The firm shall report any of the following breaches.",
                          "The firm shall report some of the following breaches.")
    assert "condition_changed" not in f.categories
    f = classify_modified("The firm shall report all breaches.", "The firm shall report all breaches in certain markets.")
    assert "condition_changed" not in f.categories


SIBLINGS = ("§ 23.157 Custodial arrangements.\n\n"
            "(a) Initial margin posted. Each covered swap entity that posts initial margin with respect to an uncleared "
            "swap shall require that all funds or other property that it provides as initial margin be held by one or "
            "more custodians that are not the covered swap entity or the counterparty.\n\n"
            "(b) Initial margin collected. Each covered swap entity that collects initial margin with respect to an "
            "uncleared swap shall require that such initial margin be held by one or more custodians that are not the "
            "covered swap entity or the counterparty.\n\n"
            "(c) Custodial agreement. Each covered swap entity shall enter into an agreement with each custodian.\n")


def test_deleting_a_sibling_clause_is_a_removal_not_a_merge():
    # (b) shares nearly every word with (a), which is unchanged: (b)'s duty is gone, not folded into (a)
    new = SIBLINGS.replace(SIBLINGS[SIBLINGS.index("(b)"):SIBLINGS.index("(c)")], "")
    r = compare(SIBLINGS, new)
    kinds = {f.kind for f in r.findings}
    assert "obligation_removed" in kinds and "content_merged" not in kinds


def test_a_real_merge_is_still_a_merge():
    a, b = SIBLINGS.index("(a)"), SIBLINGS.index("(b)")
    end_b = SIBLINGS.index("(c)")
    merged = (SIBLINGS[:a] + SIBLINGS[a:b].rstrip() + " " + SIBLINGS[b:end_b].split(". ", 1)[1].strip()
              + "\n\n" + SIBLINGS[end_b:])
    r = compare(SIBLINGS, merged)
    assert "content_merged" in {f.kind for f in r.findings}


def test_an_ordinal_deadline_change_is_a_date_change():
    old = "§ 1 Timing.\n\n(a) On or before the business day after execution, the entity shall collect margin.\n"
    new = old.replace("the business day after", "the third business day after")
    f = next(f for f in compare(old, new).findings if f.kind == "date_changed")
    assert "later" in f.reason and f.severity in ("medium", "high")
