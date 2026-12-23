"""Tests for lblkit.recovery (fast, no network)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from lblkit.cli import main
from lblkit.recovery import align, check, compare, list_catalogs, load_catalog, sections, tables
from lblkit.recovery import extract as X
from lblkit.recovery import kernels as K
from lblkit.schema import validate

DATA = Path(__file__).parent / "data" / "recovery"
V1, V2 = DATA / "plan_v1.md", DATA / "plan_v2.md"
LABELS = json.loads((DATA / "plan_v1_v2_labels.json").read_text())


# ----------------------------------------------------------------- extraction helpers

def test_sentences_keep_abbreviations_but_end_on_suffix():
    s = X.sentences("JPMorgan Chase Bank, N.A. is the bank. Example Services Ltd. The plan is approved. Assets in the U.S. grew.")
    assert s == ["JPMorgan Chase Bank, N.A. is the bank.", "Example Services Ltd.", "The plan is approved.", "Assets in the U.S. grew."]


def test_figures_units_and_years():
    f = X.figures("CET1 of 10.5% and $2.3 billion, 25 bps, by 2025, within 30 days")
    keys = [x.key for x in f]
    assert (10.5, "%") in keys and (2.3, "USD billion") in keys and (25.0, "bps") in keys and (30.0, "days") in keys
    assert all(k[0] != 2025 for k in keys)


def test_short_terms_are_whole_words():
    assert X.category("Option 4 is a securitisation of residential mortgages.") == "recovery_options"
    assert X.term_re("sec").search("the SEC") and not X.term_re("sec").search("securities")


def test_entities_skip_roles():
    e = X.entities("The Chief Financial Officer of Example Bank AG and Example Digital Services Ltd. met the Risk Committee.")
    assert "Example Bank AG" in e and "Example Digital Services Ltd" in e
    assert not any("Chief" in x for x in e)


def test_items_and_indicators():
    assert "covered_bond" in X.find_items("issuance of covered bonds", X.OPTIONS)
    m = X.indicator_mentions("The CET1 ratio recovery threshold is 10.5%.")
    assert m and m[0].indicator == "cet1_ratio" and m[0].trigger_context and m[0].figures[0].value == 10.5


# ----------------------------------------------------------------- kernels

def test_assign_matches_brute_force():
    rng = np.random.default_rng(0)
    from itertools import permutations
    for _ in range(20):
        s = rng.random((4, 5))
        got = sum(s[i, j] for i, j in K._kernel_assign(s))
        best = max(sum(s[i, p[i]] for i in range(4)) for p in permutations(range(5), 4))
        assert got == pytest.approx(best)


def test_tfidf_rows_normalised():
    x, vocab = K._kernel_tfidf([["a", "b"], ["b", "c"], []])
    assert np.allclose(np.linalg.norm(x[:2], axis=1), 1.0) and np.allclose(x[2], 0)


# ----------------------------------------------------------------- catalogs

def test_catalogs_load_and_union():
    ids = {c["id"] for c in list_catalogs()}
    assert {"us-165d-public", "us-165d-full", "eu-brrd-annex-a", "eu-rts-2016-1075", "eu-eba-gl-2021-11"} <= ids
    u = load_catalog("brrd+eba-indicators")
    assert len(u["requirements"]) == len(load_catalog("brrd")["requirements"]) + len(load_catalog("eba-indicators")["requirements"])
    with pytest.raises(KeyError):
        load_catalog("no-such-catalog")


def test_custom_catalog_dict():
    cat = {"id": "mine", "title": "t", "source": "s", "requirements": [{"id": "R1", "text": "Describe the playbook testing."}]}
    res = check(V2, cat)
    assert res.findings[0].evidence["requirement_id"] == "R1"


# ----------------------------------------------------------------- sections and alignment

def test_sections_from_markdown():
    s = sections(V1)
    assert s["title"].to_list()[1:] == ["Governance", "Recovery indicators", "Recovery options", "Scenarios", "Communication plan", "Preparatory measures"]


def test_alignment_matches_labels():
    df = align(V1, V2)
    got = {(r["a_title"], r["b_title"]) for r in df.filter(pl.col("status") == "matched").iter_rows(named=True)}
    want = {tuple(x) for x in LABELS["alignment"]}
    assert want <= got
    assert set(df.filter(pl.col("status") == "only_in_b")["b_title"].to_list()) == set(LABELS["only_in_b"])


# ----------------------------------------------------------------- differences

def _key(f):
    ev = f.evidence
    return ev.get("item") or ev.get("indicator") or ev.get("entity") or ""


@pytest.fixture(scope="module")
def result():
    return compare(V1, V2, requirements="brrd")


def test_compare_finds_labelled_changes(result):
    fs = result.findings
    for want in LABELS["changes"]:
        k = want["kind"]
        hits = [f for f in fs if f.kind == k]
        if k in ("option_removed", "option_added", "scenario_added", "indicator_added", "threshold_changed"):
            assert any(_key(f) == want["key"] for f in hits), want
        elif k == "entity_added":
            assert any(_key(f) == want["key"] for f in hits), want
        elif k == "responsibility_changed":
            assert any(want["key"] in f.reason.lower() for f in hits), want
        elif k == "figure_changed":
            assert any(want["key"] in f.evidence.get("old_figures", []) for f in hits), want
        elif k == "section_added":
            assert any(want["key"] in f.reason for f in hits), want
        assert all(f.label == want["category"] for f in hits if want["key"] in (_key(f) + f.reason)), want


def test_compare_avoids_labelled_non_changes(result):
    fs = result.findings
    for bad in LABELS["not_changes"]:
        kind, _, key = bad.partition(":")
        assert not any(f.kind == kind and (not key or key in (_key(f) + f.reason)) for f in fs), bad


def test_unchanged_plan_has_no_differences():
    res = compare(V1, V1)
    kinds = {f.kind for f in res.findings}
    assert kinds == {"section_matched"}


def test_result_is_valid_lblkit_json(result):
    doc = json.loads(result.to_json())
    assert validate(doc) == []
    assert doc["tool"] == "recovery" and doc["summary"]["alignment"]["only_in_b"] == 1


def test_raw_text_input_without_headings():
    a = "The CET1 ratio recovery threshold is 10.5%. The plan includes a rights issue."
    b = "The CET1 ratio recovery threshold is 11%. The plan includes a rights issue and asset sales of loan portfolios."
    res = compare(a, b)
    kinds = {f.kind for f in res.findings}
    assert "threshold_changed" in kinds and "option_added" in kinds


# ----------------------------------------------------------------- checklist

def test_checklist_against_labels(result):
    cl = tables(result)["checklist"].filter(pl.col("plan") == "Plan B")
    got = dict(zip(cl["requirement_id"].to_list(), cl["status"].to_list()))
    want = LABELS["checklist_brrd_plan_b"]
    agree = sum(got[k] == v for k, v in want.items())
    assert agree / len(want) >= 0.7, {k: (got[k], v) for k, v in want.items() if got[k] != v}


def test_check_single_plan():
    res = check(V2, "eba-indicators")
    st = {f.evidence["requirement_id"]: f.evidence["status"] for f in res.findings}
    assert st["EBA-IND-CET1"] == "covered" and st["EBA-IND-LCR"] == "covered"
    assert st["EBA-IND-CDS"] == "missing"


# ----------------------------------------------------------------- CLI

def test_cli_compare_and_check(tmp_path, capsys):
    out = tmp_path / "r.json"
    assert main(["recovery", "compare", str(V1), str(V2), "-r", "brrd", "-o", str(out), "--table", str(tmp_path / "f.csv"),
                 "--alignment", str(tmp_path / "a.csv"), "--report", str(tmp_path / "r.html")]) == 0
    doc = json.loads(out.read_text())
    assert validate(doc) == [] and doc["findings"]
    assert (tmp_path / "r.html").read_text().startswith("<!doctype html>")
    assert pl.read_csv(tmp_path / "a.csv").height >= 8
    assert main(["recovery", "check", str(V2), "-r", "us-public", "-o", str(tmp_path / "c.json")]) == 0
    assert main(["recovery", "catalogs"]) == 0
    assert "eu-brrd-annex-a" in capsys.readouterr().out


# ---------------------------------------------------------------- helpers added after the real-plan evaluation

def test_dates_and_citations_are_not_figures():
    from lblkit.recovery import extract as X
    s = "As of June 30, 2025 under 12 CFR Part 243 and Section 165(d), the CET1 ratio was 13.5%."
    raws = [f.raw for f in X.figures(s)]
    assert raws == ["13.5%"], raws


def test_reported_ratio_is_not_a_threshold():
    from lblkit.recovery import extract as X
    reported = "The CET1 ratio was 13.5% compared with 12.1% a year earlier."
    trigger = "The CET1 ratio has a recovery threshold of 11%."
    assert X.threshold_figures(reported, X.figures(reported)) == []
    assert [f.raw for f in X.threshold_figures(trigger, X.figures(trigger))] == ["11%"]


def test_entities_keep_legal_names_only():
    from lblkit.recovery import extract as X
    s = ("The Chief Financial Officer of Example Bank AG reports to the Board. "
         "Material entities are Capital One, National Association and Capital One Services, LLC. "
         "Total Available for Sale Securities rose.")
    names = {X.norm_entity(e) for e in X.entities(s)}
    assert "example bank" in names
    assert "capital one" in names and "capital one services" in names
    assert not any("officer" in n or "sale securities" in n for n in names), names


def test_table_rows_and_labels():
    from lblkit.recovery import extract as X
    assert X.is_table_row("Total Long-Term Debt 49,913.")
    assert not X.is_table_row("The Company issued debt of 500 million.")
    assert X.row_label("Total Short-Term Borrowings (FHLB) 1,087.") == X.row_label("Total Short-Term Borrowings 1,201.")


def test_defined_terms_and_bullet_labels():
    from lblkit.recovery import extract as X
    al = X.defined_terms('Capital One, National Association ("CONA") is the bank. Discover Bank ("DB") is too.')
    assert al.get("CONA", "").lower().startswith("capital one")
    a = X.bullet_label('- Discover Products Inc. ("DPI"): provides card services.', al)
    b = X.bullet_label("- Discover Products Inc: provides network services.", al)
    assert a and a == b


def test_passing_mention_is_partial_not_covered():
    from lblkit.recovery import check
    filler = " ".join(f"The bank sells product number {i} to retail customers." for i in range(15))
    text = ("# Plan\n\n## Strategy\n\n" + filler +
            " Any sale would need approval from the relevant regulator such as the FDIC.\n")
    r = check(text, "us-165d-public")
    st = {f.evidence["requirement_id"]: f.evidence["status"] for f in r.findings}
    assert st["243.11(c)(2)(vii)"] != "covered"


def test_a_year_closing_a_date_is_not_a_table_row():
    from lblkit.recovery.extract import is_table_row

    assert not is_table_row("Testing finished in Q4 2025.")
    assert not is_table_row("The next full test is planned for June 2027.")
    assert is_table_row("Total assets 658,968.")


def test_figure_changes_say_which_way():
    from lblkit.recovery.diff import _direction

    assert _direction(["EUR 800 million"], ["EUR 650 million"]) == "lower"
    assert _direction(["11.5%", "10.5%"], ["12%", "11%"]) == "higher"
    assert _direction(["11.5%", "10.5%"], ["12%", "10%"]) is None  # mixed
    assert _direction(["EUR 800 million"], ["15%"]) is None  # not the same kind of figure
