import polars as pl
import pytest

from lblkit.io import CLAUSE_SCHEMA, load_corpus, load_mapping, split_text


def test_split_text_labels_and_headings():
    df = split_text("# Article 5 Principles\n\n1. Data shall be processed lawfully.\n\n2. The controller shall be responsible.", "eu")
    assert df.schema == pl.Schema(CLAUSE_SCHEMA)
    assert df["clause_id"].to_list() == ["eu:Article 5(1)", "eu:Article 5(2)"]
    assert df["heading"].to_list() == ["Article 5 Principles"] * 2


def test_split_sub_paragraphs_and_unique_ids():
    df = split_text("§ 23.152 Margin\n\n(a) Collect.\n(b) Post.\n\n(a) Again.", "us")
    ids = df["clause_id"].to_list()
    assert ids[:2] == ["us:§ 23.152(a)", "us:§ 23.152(b)"]
    assert len(set(ids)) == len(ids)


def test_html(tmp_path):
    p = tmp_path / "x.html"
    p.write_text("<nav>skip</nav><h2>Section 3</h2><p>(a) Shall report.</p><p>(b) May waive.</p>")
    df = load_corpus(p)
    assert df["clause_id"].to_list() == ["x:Section 3(a)", "x:Section 3(b)"]
    assert "skip" not in " ".join(df["text"])


def test_docx(tmp_path):
    docx = pytest.importorskip("docx")
    d = docx.Document()
    d.add_heading("Article 9", level=2)
    d.add_paragraph("1. Counterparties shall reconcile portfolios.")
    p = tmp_path / "r.docx"
    d.save(p)
    df = load_corpus(p)
    assert df["clause_id"].to_list() == ["r:Article 9(1)"]


def test_table_and_mapping(tmp_path):
    p = tmp_path / "c.csv"
    p.write_text("id,text\nA1,first\nA2,second\n")
    df = load_corpus(p)
    assert df["clause_id"].to_list() == ["A1", "A2"]
    m = tmp_path / "m.csv"
    m.write_text("from,to,confidence,relation\nA1,B1,0.9,equal\nA1,B1,0.5,dup\nA2,B2,,\n")
    mm = load_mapping(m)
    assert mm.height == 2 and mm["score"].to_list() == [0.9, None] and mm["label"][0] == "equal"
