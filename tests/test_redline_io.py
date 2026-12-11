"""File formats, outputs and the command line, on the small fixture in tests/data/redline."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

pytest.importorskip("polars")

from lblkit.redline import compare  # noqa: E402
from lblkit.schema import validate  # noqa: E402

DATA = Path(__file__).parent / "data" / "redline"
EXPECTED = {
    ("deontic_shift", "§ 900.3(b)"),  # shall maintain -> may maintain
    ("deontic_shift", "§ 900.4(c)"),  # should publish -> shall publish
    ("threshold_changed", "§ 900.1(b)"),  # $10 billion -> $50 billion
    ("threshold_changed", "§ 900.4(a)"),  # 30 days -> 45 days
    ("date_changed", "§ 900.4(b)"),
    ("obligation_added", "§ 900.3(d)"),
    ("obligation_removed", "§ 900.5"),
    ("definition_added", "§ 900.2(d)"),
    ("clause_moved", "§ 900.2(c)"),
}


def found(res):
    return {(f.kind, f.evidence.get("new_path") or f.evidence.get("old_path")) for f in res.findings}


def _needs(fmt):
    if fmt == "docx":
        pytest.importorskip("docx")
    if fmt == "pdf":
        try:
            import pdfplumber  # noqa: F401
        except ImportError:
            pytest.importorskip("pypdf")


@pytest.mark.parametrize("fmt", ["txt", "html", "docx", "pdf"])
def test_same_findings_in_every_format(fmt):
    _needs(fmt)
    res = compare(DATA / f"old.{fmt}", DATA / f"new.{fmt}")
    assert EXPECTED <= found(res), EXPECTED - found(res)
    assert validate(res.to_dict()) == []
    assert res.inputs["old"]["file"] == f"old.{fmt}"


def test_scope_carve_out_reported_with_threshold():
    res = compare(DATA / "old.txt", DATA / "new.txt")
    f = next(f for f in res.findings if f.evidence.get("new_path") == "§ 900.1(b)")
    assert "scope_changed" in f.evidence["categories"]
    assert f.evidence["summary"] == "$10 billion → $50 billion"


def test_clause_table_input(tmp_path):
    from lblkit.io import load_corpus

    old = load_corpus(DATA / "old.txt")
    new = load_corpus(DATA / "new.txt")
    res = compare(old, new)
    assert ("deontic_shift", "§ 900.3(b)") in found(res)


def test_html_report(tmp_path):
    res = compare(DATA / "old.txt", DATA / "new.txt")
    out = res.write_html(tmp_path / "r.html")
    page = out.read_text(encoding="utf-8")
    assert "<ins>" in page and "<del>" in page
    assert "deontic_shift" in page and "§ 900.3(b)" in page


def test_word_tracked_changes(tmp_path):
    pytest.importorskip("docx")
    res = compare(DATA / "old.txt", DATA / "new.txt")
    out = res.write_docx(tmp_path / "r.docx")
    xml = zipfile.ZipFile(out).read("word/document.xml").decode("utf-8")
    assert xml.count("<w:ins ") >= 5 and xml.count("<w:del ") >= 5
    assert "w:delText" in xml
    assert "commentRangeStart" in xml
    import docx

    doc = docx.Document(str(out))  # re-opens cleanly
    assert any("Material changes" in p.text for p in doc.paragraphs)


def test_cli_json_html_docx_table(tmp_path):
    from lblkit.redline.cli import main

    rc = main([str(DATA / "old.txt"), str(DATA / "new.txt"), "-o", str(tmp_path / "r.json"),
               "--html", str(tmp_path / "r.html"), "--table", str(tmp_path / "r.csv"),
               "--min-severity", "medium", "-q"])
    assert rc == 0
    doc = json.loads((tmp_path / "r.json").read_text())
    assert validate(doc) == []
    assert {f["severity"] for f in doc["findings"]} <= {"high", "medium"}
    assert (tmp_path / "r.html").exists()
    import polars as pl

    assert pl.read_csv(tmp_path / "r.csv").height == len(doc["findings"])


def test_cli_is_registered_with_lblkit():
    from lblkit.cli import build_parser

    parser = build_parser()
    args = parser.parse_args(["redline", str(DATA / "old.txt"), str(DATA / "new.txt")])
    assert args.func.__module__ == "lblkit.redline.cli"


def test_cli_missing_file(tmp_path, capsys):
    from lblkit.redline.cli import main

    assert main([str(tmp_path / "nope.txt"), str(DATA / "new.txt")]) == 2
