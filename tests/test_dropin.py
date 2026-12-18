"""Pair-at-a-time calls, quote targets and reasons-only output."""

from __future__ import annotations

import json
import re

import polars as pl
import pytest

import lblkit
from lblkit.cli import main
from lblkit.gaps import audit, natlog
from lblkit.lexicon import Background
from lblkit.quotes import QuoteIndex, locate, resolve, to_mapping
from lblkit.schema import Finding, Result, plain_reason, validate

# --------------------------------------------------------------------------- natlog pair mode

M = "The covered entity must collect initial margin from each counterparty within 2 business days."


@pytest.mark.parametrize(
    "target, verdict",
    [
        (M, "equivalent"),
        (M.replace("2 business", "3 business"), "conflict"),
        ("The covered entity must not collect initial margin from each counterparty.", "conflict"),
        (M.replace("must", "may"), "narrower"),
        (M[:-1] + ", unless the counterparty is a sovereign.", "narrower"),
        ("The covered entity must collect initial margin.", "equivalent"),
    ],
)
def test_natlog_pair_on_plain_text(target, verdict):
    r = natlog.compare(M, target)
    assert r["verdict"] == verdict == r["label"]
    assert isinstance(r["reasons"], list)


def test_natlog_pair_reasons_only_has_no_numbers_but_scores():
    r = natlog.compare(M, M.replace("2 business", "3 business"), output="reasons")
    assert set(r) == set(natlog.REASON_KEYS)
    assert "score" not in r and "missing_weight" not in r
    assert any("2 business" in x for x in r["conflicts"])  # facts of the text stay


def test_natlog_pair_top_level_alias_and_corpus_mode_unchanged():
    assert lblkit.natlog.compare is natlog.compare
    with pytest.raises(TypeError):
        natlog.compare(natlog.PairView.of("a", []), natlog.PairView.of("b", []))


def test_background_changes_what_counts(tmp_path):
    a = "Each firm must keep margin records and report margin breaches."
    b = "Each firm must keep margin records."
    domain = [f"Margin rule {i}: margin must be posted." for i in range(30)]
    bg = Background.from_texts(domain)
    assert bg.idf("margin") < bg.idf("breach") and bg.idf("unseen") > bg.idf("margin")
    path = bg.save(tmp_path / "bg.json")
    assert Background.load(path).df == bg.df
    r1 = natlog.compare(a, b)
    r2 = natlog.compare(a, b, background=str(path))
    assert r1["verdict"] in ("narrower", "equivalent") and r2["verdict"] in ("narrower", "equivalent")
    assert Background.resolve(None).idf("x") == Background.resolve(None).idf("y")


# --------------------------------------------------------------------------- redline on clause lists


def test_redline_compare_on_clause_lists():
    res = lblkit.redline.compare(["Each firm must report within 10 days."], ["Each firm may report within 15 days."])
    kinds = {f.kind for f in res.findings} | {c for f in res.findings for c in f.evidence.get("categories", [])}
    assert "deontic_shift" in kinds
    assert res.findings[0].source == ["old:1"] and res.findings[0].target == ["new:1"]


def test_redline_compare_on_dicts_keeps_ids():
    res = lblkit.redline.compare({"r1": "Records must be kept for 5 years.", "r2": "Firms must report trades."},
                                 {"r1": "Records must be kept for 7 years.", "r2": "Firms must report trades."})
    f = [f for f in res.findings if f.kind != "renumbered"]
    assert f and f[0].source == ["r1"] and "5 years" in f[0].reason


# --------------------------------------------------------------------------- quotes

CORPUS = pl.DataFrame({
    "clause_id": ["us:a", "us:b", "us:c", "us:d", "us:e"],
    "text": [
        "A covered swap entity shall collect initial margin from each counterparty on or before the end of the business day after execution.",
        "Variation margin shall be exchanged daily, in cash or eligible collateral.",
        "The term “eligible collateral” means cash, U.S. Treasuries and certain debt securities.",
        "This section does not apply to a counterparty that is a sovereign.",
        "This section does not apply to a counterparty that is a sovereign.",
    ],
})


@pytest.mark.parametrize(
    "quote, clause, method",
    [
        ("shall collect initial margin from each counterparty", "us:a", "exact"),
        ('the term "eligible collateral" means cash', "us:c", "normalized"),
        ("Variation  margin shall be ex-\nchanged daily", "us:b", "normalized"),
        ("shall collect initial margin ... end of the business day", "us:a", "ellipsis"),
        ("variation margin must be exchanged every day in cash or eligible collateral", "us:b", "fuzzy"),
    ],
)
def test_locate_methods(quote, clause, method):
    m = locate(quote, CORPUS)
    assert (m.clause_id, m.method) == (clause, method)
    text = CORPUS.filter(pl.col("clause_id") == clause)["text"][0]
    assert 0 <= m.start < m.end <= len(text) and m.matched_text == text[m.start:m.end]
    assert m.reason().startswith("found in")


def test_locate_refuses_to_guess_and_reports_misses():
    idx = QuoteIndex(CORPUS)
    amb = idx.locate("does not apply to a counterparty that is a sovereign")
    assert amb.ambiguous and [a["clause_id"] for a in amb.alternatives] == ["us:e"]
    miss = idx.locate("the moon is made of cheese")
    assert not miss.found and miss.method == "none"


def test_locate_quote_spanning_two_clauses():
    m = locate("in cash or eligible collateral. The term “eligible collateral” means cash", CORPUS)
    assert m.clause_ids == ["us:b", "us:c"]


def test_resolve_and_to_mapping():
    links = pl.DataFrame({"source": ["eu:1", "eu:2"], "quote": ["collect initial margin from each counterparty", "zz no such text"],
                          "label": ["equivalent", "narrower"]})
    r = resolve(links, CORPUS)
    assert r["target_id"].to_list() == ["us:a", None] and "label" in r.columns
    assert "confidence" not in resolve(links, CORPUS, output="reasons").columns
    mp = to_mapping(r)
    assert mp.select("source_id", "target_id").rows() == [("eu:1", "us:a")] and "label" in mp.columns


def test_audit_accepts_quotes_as_targets():
    src = pl.DataFrame({"clause_id": ["eu:1", "eu:2"],
                        "text": ["Counterparties shall exchange variation margin daily.",
                                 "Initial margin shall be collected from each counterparty."]})
    links = pl.DataFrame({"source_id": ["eu:1", "eu:2", "eu:2"],
                          "quote_text": ["variation margin shall be exchanged daily",
                                         "collect initial margin from each counterparty", "not in the target"]})
    res = audit(src, CORPUS, links)
    assert set(zip(res.link_table["source_id"], res.link_table["target_id"])) == {("eu:1", "us:b"), ("eu:2", "us:a")}
    assert res.quote_table.height == 3 and res.inputs["mapping"]["quotes_found"] == 2
    assert any("matched no target clause" in w for w in res.warnings)


# --------------------------------------------------------------------------- reasons-only output

_STATS = re.compile(r"(similarity|overlap|p=|q=)\s*\d|\d+% of random", re.I)


def test_plain_reason_strips_statistics_keeps_facts():
    s = ("No credible link, but us:a looks like a match (similarity 0.41, typical of real matches; p=0.03). "
         "Weak link: similarity 0.12 is no higher than 40% of random pairs; source 10 days, target 5 days.")
    out = plain_reason(s)
    assert not _STATS.search(out) and "10 days" in out and "us:a" in out


def test_result_reasons_output_and_validate():
    res = Result(tool="gaps", findings=[Finding(kind="weak_link", score=0.9, calibrated=True, interval=[0.8, 0.95],
                                                method="weak", reason="Weak link: x (overlap 0.20).", source=["a"], target=["b"],
                                                evidence={"sim": 0.1, "missing_terms": "margin", "reasons": ["target adds a condition"]})],
                 summary={"coverage": 0.5, "links": 3}, metrics={"auc": 0.9}).finalize()
    d = res.to_dict(output="reasons")
    f = d["findings"][0]
    assert d["output"] == "reasons" and "metrics" not in d and "coverage" not in d["summary"] and d["summary"]["links"] == 3
    assert {"score", "interval", "calibrated", "evidence"}.isdisjoint(f) and f["reason"] == "Weak link: x."
    assert f["details"] == {"missing_terms": "margin", "reasons": ["target adds a condition"]}
    assert validate(d) == [] and validate(res.to_dict()) == []
    assert "score" not in res.to_frame(output="reasons").columns


def test_audit_reasons_output_has_no_statistics():
    src = pl.DataFrame({"clause_id": [f"s{i}" for i in range(8)],
                        "text": [f"Firms must report trade type {w} within {i + 1} days." for i, w in enumerate("abcdefgh")]
                        + []})
    tgt = pl.DataFrame({"clause_id": [f"t{i}" for i in range(8)],
                        "text": [f"Dealers shall keep {w} records for {i + 2} years." for i, w in enumerate("abcdefgh")]})
    mp = pl.DataFrame({"source_id": [f"s{i}" for i in range(6)], "target_id": [f"t{(i + 3) % 8}" for i in range(6)]})
    d = audit(src, tgt, mp).to_dict(output="reasons")
    text = json.dumps(d["findings"])
    assert d["findings"] and not _STATS.search(text) and '"score"' not in text


def test_cli_pair_quotes_and_reasons_only(tmp_path, capsys):
    assert main(["pair", "natlog", M, M.replace("must", "may"), "--reasons-only"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["verdict"] == "narrower" and "score" not in out
    assert main(["pair", "redline", '["Fees are 5%."]', '["Fees are 7%."]', "--reasons-only"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["output"] == "reasons" and doc["findings"] and "score" not in doc["findings"][0]
    lk = tmp_path / "links.csv"
    pl.DataFrame({"source_id": ["e1"], "quote": ["exchanged daily, in cash"]}).write_csv(lk)
    tg = tmp_path / "target.csv"
    CORPUS.write_csv(tg)
    assert main(["quotes", str(lk), str(tg), "--mapping"]) == 0
    assert "e1,us:b" in capsys.readouterr().out
    from lblkit import schema

    assert schema.DEFAULT_OUTPUT == "full"  # the flag does not leak past the command


def test_locate_accepts_plain_clause_strings_and_dicts():
    from lblkit.quotes import locate

    m = locate("posted within two days", ["Margin must be posted within two days of the call.", "Other text."])
    assert m.clause_id == "t:1" and m.method == "exact"
    m = locate("posted within two days", {"art-9": "Margin must be posted within two days."})
    assert m.clause_id == "art-9"
