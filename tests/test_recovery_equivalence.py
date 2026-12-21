"""Tests for lblkit.recovery.equivalence: restated figures and reworded text are not changes,
and real changes are still caught (kill tests). Sentences here are invented for the tests and
differ from both frozen held-out sets in eval/recovery/."""

from __future__ import annotations

import pytest

from lblkit.recovery import compare
from lblkit.recovery import equivalence as E


def verdict(a, b, **kw):
    return E.compare_sentences(a, b, **kw)


# ----------------------------------------------------------------- quantities

@pytest.mark.parametrize("a,b", [
    ("$4.5 billion", "USD 4,500 million"),
    ("150 bps", "1.5%"),
    ("12.5 percent", "12.5 per cent"),
    ("two weeks", "14 days"),
    ("3 years", "36 months"),
    ("€800m", "EUR 800 million"),
])
def test_same_quantity_written_differently(a, b):
    qa, qb = E.quantities(a), E.quantities(b)
    assert qa and qb and qa[0].same_as(qb[0])


@pytest.mark.parametrize("a,b", [
    ("10 business days", "10 days"),      # business days are not calendar days
    ("2 percentage points", "2%"),        # points are not a rate
    ("$4.5 billion", "$4.6 billion"),
    ("50 bps", "50%"),
])
def test_different_quantities_stay_different(a, b):
    qa, qb = E.quantities(a), E.quantities(b)
    assert qa and qb and not qa[0].same_as(qb[0])


def test_rounding_only_counts_with_enough_digits():
    # 3 significant figures in the shorter form: rounding is a restatement
    assert E.quantities("$1.24 billion")[0].same_as(E.quantities("$1,237 million")[0])
    # 1 significant figure: "$1 billion" vs "$1.4 billion" is a change, not rounding
    assert not E.quantities("$1 billion")[0].same_as(E.quantities("$1.4 billion")[0])


def test_company_name_is_not_a_number():
    assert E.quantities("Northwind One Bank holds the buffer.") == []


# ----------------------------------------------------------------- same substance

SAME = [
    ("The treasurer must replenish the liquidity buffer within 30 days.",
     "The treasurer must replenish the liquidity buffer within thirty days."),
    ("The board shall approve the plan prior to submission.",
     "The board shall approve the plan before submission."),
    ("Capital headroom stood at $3.2 billion at 31 March 2026.",
     "Capital headroom stood at USD 3,200 million at 2026-03-31."),
    ("In the event that the trigger is breached, the CFO must convene the committee.",
     "If the trigger is breached, the CFO must convene the committee."),
    ("The LCR floor is 110 percent, as set out in Exhibit 4.",
     "The LCR floor is 110%, as set out in Exhibit 7."),
    ("The committee will commence the review in accordance with the escalation policy.",
     "The committee will begin the review under the escalation policy."),
]


@pytest.mark.parametrize("a,b", SAME)
def test_same_substance(a, b):
    v = verdict(a, b)
    assert v.same_substance, (v.kind, v.changes)


# ----------------------------------------------------------------- kill tests: real changes must be caught

CHANGED = [
    ("negation", "The treasurer must sell the bond portfolio.", "The treasurer must not sell the bond portfolio."),
    ("modal weakened", "The board must approve the plan.", "The board may approve the plan."),
    ("obligation to expectation", "The board must approve the plan.", "The board should approve the plan."),
    ("figure", "The buffer must cover 45 days of outflows.", "The buffer must cover 60 days of outflows."),
    ("unit", "The buffer must cover 45 days of outflows.", "The buffer must cover 45 hours of outflows."),
    ("date", "The test runs on 30 June 2026.", "The test runs on 30 September 2026."),
    ("frequency", "The committee reviews the indicators monthly.", "The committee reviews the indicators quarterly."),
    ("bound flip", "Leverage must stay at least 4 percent.", "Leverage must stay at most 4 percent."),
    ("opposite word", "The firm will increase its liquidity buffer.", "The firm will decrease its liquidity buffer."),
    ("condition", "The CFO must act if the trigger is breached.", "The CFO must act unless the trigger is breached."),
    ("quantifier", "All subsidiaries must report breaches.", "Some subsidiaries must report breaches."),
    ("role", "The CRO must escalate breaches to the board.", "The CFO must escalate breaches to the board."),
    ("party reversal", "The CRO reports to the board.", "The board reports to the CRO."),
    ("and to or", "The plan covers capital and liquidity.", "The plan covers capital or liquidity."),
    ("content added", "The board approves the plan.",
     "The board approves the plan after an independent review of every recovery option and its funding."),
    ("domain term", "The firm will draw on its liquidity reserve.", "The firm will draw on its capital reserve."),
]


@pytest.mark.parametrize("name,a,b", CHANGED, ids=[c[0] for c in CHANGED])
def test_real_change_is_caught(name, a, b):
    v = verdict(a, b)
    assert not v.same_substance, f"{name}: {v.kind}"
    assert v.changes


def test_identical():
    s = "The board approves the plan annually."
    assert verdict(s, s).kind == "identical"


# ----------------------------------------------------------------- known limits (documented, not hidden)

def test_monitor_ignore_now_listed():
    v = verdict("The committee monitors the indicators.", "The committee ignores the indicators.")
    assert not v.same_substance


@pytest.mark.xfail(reason="known limit: an opposite word outside the built-in pole list reads as a swap", strict=True)
def test_known_limit_unlisted_opposite():
    v = verdict("The committee escalates the breach.", "The committee conceals the breach.")
    assert not v.same_substance


@pytest.mark.xfail(reason="known limit: a one-word swap where only one side is a known domain term, "
                          "and neither plan uses the other word elsewhere, reads as rewording", strict=True)
def test_known_limit_unlisted_term_swap():
    v = verdict("The firm will sell the mortgage portfolio.", "The firm will sell the trading portfolio.")
    assert not v.same_substance


def test_term_swap_caught_when_both_plans_use_both_words():
    # both plans mention mortgage loans and trading assets elsewhere
    vocab = E.plan_vocab(["Mortgage loans are pledged.", "Trading assets are marked daily."])
    v = verdict("The firm will sell the mortgage portfolio.", "The firm will sell the trading portfolio.",
                vocab_a=vocab, vocab_b=vocab)
    assert not v.same_substance


def test_expected_to_is_kept_as_a_change():
    # deliberate: "is expected to" can be a supervisory expectation, so it is not read as "would"
    v = verdict("The sale would generate $2 billion.", "The sale is expected to generate $2 billion.")
    assert not v.same_substance


# ----------------------------------------------------------------- end to end through compare()

def _plan(body: str) -> str:
    return f"# Recovery plan\n\n## Liquidity actions\n\n{body}\n"


def _non_info(res):
    return [f for f in res.findings if f.severity != "info" and f.kind not in ("section_matched", "text_moved")]


def test_compare_reports_restatement_as_info():
    a = _plan("The firm holds a liquidity buffer of $6.4 billion. The treasurer must restore it within 30 days.")
    b = _plan("The firm holds a liquidity buffer of USD 6,400 million. The treasurer must restore it within thirty days.")
    res = compare(a, b)
    assert not _non_info(res), [(f.kind, f.reason) for f in _non_info(res)]
    assert any(f.kind in ("text_restated", "text_reworded") for f in res.findings)


def test_compare_still_flags_a_changed_figure():
    a = _plan("The firm holds a liquidity buffer of $6.4 billion. The treasurer must restore it within 30 days.")
    b = _plan("The firm holds a liquidity buffer of $6.4 billion. The treasurer must restore it within 45 days.")
    kinds = {f.kind for f in _non_info(compare(a, b))}
    assert kinds & {"figure_changed", "threshold_changed", "text_modified"}


def test_heldout3_generalisations():
    from lblkit.recovery.equivalence import compare_sentences as cs

    same = [
        ("The early warning threshold sits 150 basis points above the minimum.",
         "The early warning threshold sits 1.5 percentage points above the minimum."),
        ("The CRO chairs the RMC.", "The Chief Risk Officer chairs the RMC."),
        ("Bank AG transfers liquidity to its branch.", "Bank Aktiengesellschaft transfers liquidity to its branch."),
    ]
    changed = [
        ("The playbook is tested in the second quarter.", "The playbook is tested in the fourth quarter."),
        ("The bank would sell its Polish retail business.", "The bank would sell its Czech retail business."),
        ("Liquidity is held at Bank AG.", "Liquidity is held at Bank Holdings Ltd."),
        ("The Risk function monitors breaches.", "The Risk function disregards breaches."),
    ]
    for a, b in same:
        assert cs(a, b).same_substance, (a, b, cs(a, b))
    for a, b in changed:
        assert not cs(a, b).same_substance, (a, b)
