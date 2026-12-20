"""Agent-facing behaviour: structured errors, id reconciliation, compact output, limits."""

import json
import shutil
from pathlib import Path

import polars as pl
import pytest

from lblkit import Finding, Result, validate
from lblkit.cli import main
from lblkit.errors import ERROR_SCHEMA, IdMismatch, LblkitError, error_doc
from lblkit.io import load_mapping, reconcile_ids
from lblkit.schema import select_findings

TOY = Path(__file__).resolve().parents[1] / "examples" / "toy"


def _toy_renamed(tmp_path):
    """The toy corpora under other file names, so their ids no longer carry the mapping's prefix."""
    shutil.copy(TOY / "eu.md", tmp_path / "eu_rules_v2.md")
    shutil.copy(TOY / "us.md", tmp_path / "us_rules_v2.md")
    return tmp_path / "eu_rules_v2.md", tmp_path / "us_rules_v2.md"


def test_reconcile_by_local_part_when_unique():
    links = pl.DataFrame({"source_id": ["eu:Art 1", "eu:Art 2"], "target_id": ["us:§ 1", "us:§ 9"]})
    w: list[str] = []
    out = reconcile_ids(links, ["eu_v2:Art 1", "eu_v2:Art 2"], ["us_v2:§ 1"], w)
    assert out.rows() == [("eu_v2:Art 1", "us_v2:§ 1")]
    assert any("ignoring the document prefix" in x for x in w)
    assert any("'us:§ 9'" in x for x in w)


def test_reconcile_never_guesses_between_two_candidates():
    links = pl.DataFrame({"source_id": ["x:Art 1"], "target_id": ["y:1"]})
    with pytest.raises(IdMismatch) as e:
        reconcile_ids(links, ["a:Art 1", "b:Art 1"], ["y:1"])
    assert e.value.details["examples"][0]["problem"] == "ambiguous"


def test_reconcile_normalises_case_and_quotes():
    links = pl.DataFrame({"source_id": ["us:§ 23.151 “Swap”"], "target_id": ["eu:ARTICLE 3"]})
    out = reconcile_ids(links, ['us:§ 23.151 "Swap"'], ["eu:Article 3"])
    assert out.rows() == [('us:§ 23.151 "Swap"', "eu:Article 3")]


def test_audit_survives_renamed_files_and_finds_the_same_problems(tmp_path):
    from lblkit.gaps import audit

    base = audit(TOY / "eu.md", TOY / "us.md", TOY / "mapping.csv")
    eu, us = _toy_renamed(tmp_path)
    moved = audit(eu, us, TOY / "mapping.csv")
    assert moved.summary["links"] == base.summary["links"] > 0
    assert moved.summary["by_kind"] == base.summary["by_kind"]
    assert any("document prefix" in w for w in moved.warnings)


def test_audit_raises_when_no_link_matches(tmp_path):
    from lblkit.gaps import audit

    bad = tmp_path / "m.csv"
    bad.write_text("source_id,target_id\neu:Article 999,us:§ 0\n")
    with pytest.raises(IdMismatch) as e:
        audit(TOY / "eu.md", TOY / "us.md", bad)
    assert e.value.code == "ids_not_found" and "lblkit split" in e.value.hint
    assert isinstance(e.value, ValueError)  # old `except ValueError` callers still work


def test_bad_mapping_columns_have_a_code(tmp_path):
    p = tmp_path / "m.csv"
    p.write_text("left_col,right_col\na,b\n")
    with pytest.raises(LblkitError) as e:
        load_mapping(p)
    assert error_doc(e.value)["error"]["code"] == "bad_mapping"


def _many_findings():
    fs = [Finding(kind="uncovered", score=0.9 - i / 1000, reason="r", method="m", source=[f"s{i}"]) for i in range(50)]
    fs += [Finding(kind="weak_link", score=0.6, reason="w", method="m", source=["s"], target=["t"]),
           Finding(kind="conflict", score=0.55, reason="c", method="m", source=["s"], target=["t"],
                   evidence={"big": list(range(100))})]
    return Result(tool="gaps", findings=fs).finalize()


def test_limit_keeps_every_kind_and_reports_what_was_left_out():
    r = _many_findings()
    d = r.to_dict(output="compact", limit=6)
    kinds = {f["kind"] for f in d["findings"]}
    assert kinds == {"uncovered", "weak_link", "conflict"} and len(d["findings"]) == 6
    assert d["truncated"] == {"shown": 6, "total": 52, "left_out_by_kind": {"uncovered": 46}}
    assert d["summary"]["findings"] == 52
    assert "evidence" not in d["findings"][0]
    assert validate(d) == []
    assert select_findings(r.findings, None) == r.findings


def test_limit_applies_to_every_output_mode():
    r = _many_findings()
    for out in ("full", "reasons", "compact"):
        d = r.to_dict(output=out, limit=3)
        assert len(d["findings"]) == 3 and d["truncated"]["total"] == 52
        assert validate(d) == []


def test_created_respects_source_date_epoch(monkeypatch):
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "1700000000")
    assert Result(tool="gaps").created == "2023-11-14T22:13:20Z"


def test_cli_errors_are_json_with_exit_code(capsys, monkeypatch):
    monkeypatch.setenv("LBLKIT_JSON_ERRORS", "1")
    rc = main(["gaps", "no-such-file.md", "x.md", "m.csv"])
    out = capsys.readouterr()
    doc = json.loads(out.out)
    assert rc == 2 and doc["schema"] == ERROR_SCHEMA and doc["error"]["code"] == "input_not_found"
    assert "hint:" in out.err


def test_cli_compact_and_limit(capsys):
    assert main(["gaps", str(TOY / "eu.md"), str(TOY / "us.md"), str(TOY / "mapping.csv"), "--compact", "--limit", "2"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["output"] == "compact" and len(d["findings"]) == 2 and d["truncated"]["total"] > 2
