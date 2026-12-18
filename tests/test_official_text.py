"""The official-text converters for the CFTC/EU margin benchmark, on small hand-made samples of each format."""

import importlib.util
from pathlib import Path

from lblkit import load_corpus

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("fetch_official", ROOT / "benchmarks" / "cftc_eu_margin" / "fetch_official.py")
F = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(F)

ECFR = """<?xml version="1.0"?>
<DIV5 N="23" TYPE="PART"><DIV6 N="E" TYPE="SUBPART">
<DIV8 N="§ 23.150" TYPE="SECTION"><HEAD>§ 23.150 Scope.</HEAD>
<P>(a) The margin requirements in §§ 23.150 through 23.161 apply to <I>uncleared swaps.</I></P>
<P>(b) The requirements do not apply to a swap if the counterparty:</P>
<P>(1) Qualifies for an exception.</P>
<CITA>[81 FR 674, Jan. 6, 2016]</CITA></DIV8>
<DIV8 N="§ 23.154" TYPE="SECTION"><HEAD>§ 23.154 Calculation of initial margin.</HEAD>
<P>(c) <I>Table-based method.</I> Initial margin shall be calculated as follows.</P>
<DIV><GPOTABLE><TTITLE>Table 1 to § 23.154(c)(1)</TTITLE>
<BOXHD><CHED>Asset class</CHED><CHED>Gross initial margin</CHED></BOXHD>
<ROW><ENT>Commodity</ENT><ENT>15</ENT></ROW></GPOTABLE></DIV></DIV8>
<DIV8 N="§ 23.170" TYPE="SECTION"><HEAD>§ 23.170 Other.</HEAD><P>(a) Not in scope.</P></DIV8>
</DIV6></DIV5>"""

EURLEX_OLD = """<html><body><p class="doc-ti">COMMISSION DELEGATED REGULATION (EU) 2016/2251</p>
<p class="normal">Whereas: (1) a recital that must be left out.</p>
<p class="ti-art">Article 1</p><p class="sti-art">Definitions</p>
<p class="normal">For the purposes of this Regulation<a href="#ntr1-L_2016340EN.01000901-E0001">(<span class="super">1</span>)</a>:</p>
<table><tr><td><p class="normal">(1)</p></td><td><p class="normal">\u2018initial margin\u2019 means collateral collected.</p></td></tr></table>
<p class="ti-art">Article 2</p><p class="sti-art">General requirements</p>
<p class="normal">1. Counterparties shall establish procedures.</p>
<table><tr><td>(a)</td><td>the eligibility of collateral;</td></tr></table>
<p class="final">This Regulation shall be binding in its entirety.</p>
<p class="signatory">For the Commission</p>
<p class="doc-ti">ANNEX I</p><p class="doc-ti">Correspondence of PD to credit quality steps</p>
<table><tr><td>Credit quality step</td><td>PD</td></tr><tr><td>1</td><td>0,10 %</td></tr></table>
<p class="note">(1) OJ L 201, 27.7.2012, p. 1.</p></body></html>"""

EURLEX_OJ = """<div class="eli-subdivision" id="art_9"><p class="oj-ti-art">Article 9</p>
<div class="eli-title"><p class="oj-sti-art">Frequency of calculation</p></div>
<p class="oj-normal">1. Counterparties shall calculate initial margin no later than the business day following execution.</p>
<table><tr><td><p class="oj-normal">(a)</p></td><td><p class="oj-normal">the execution of a new contract;</p></td></tr></table></div>"""


def test_ecfr_to_md_keeps_sections_paragraphs_and_tables():
    md, found = F.ecfr_to_md(ECFR)
    assert found == ["23.150", "23.154"]  # 23.170 is outside the benchmark's range
    assert md.startswith("# § 23.150 Scope.")
    assert "(a) The margin requirements in §§ 23.150 through 23.161 apply to uncleared swaps." in md
    assert "81 FR" not in md  # citations are left out
    assert "| Asset class | Gross initial margin |" in md and "| Commodity | 15 |" in md
    df = load_corpus(md and _tmp(md, "us.md"), doc_id="us")
    assert "us:§ 23.150(b)(1)" in df["clause_id"].to_list()


def test_eurlex_to_md_old_layout_skips_recitals_notes_and_signatures():
    md, found = F.eurlex_to_md(EURLEX_OLD)
    assert found == ["Article 1", "Article 2", "Annex I"]
    assert "# Article 1 Definitions" in md and "# Article 2 General requirements" in md
    assert "# Annex I Correspondence of PD to credit quality steps" in md
    assert "(1) \u2018initial margin\u2019 means collateral collected." in md
    assert "(a) the eligibility of collateral;" in md
    for gone in ("recital", "binding in its entirety", "For the Commission", "OJ L 201", "Regulation(1)"):
        assert gone not in md
    assert "For the purposes of this Regulation:" in md  # footnote marker removed
    assert "| Credit quality step | PD |" in md


def test_eurlex_to_md_current_oj_layout():
    md, found = F.eurlex_to_md(EURLEX_OJ)
    assert found == ["Article 9"]
    assert md.splitlines()[0] == "# Article 9 Frequency of calculation"
    assert "(a) the execution of a new contract;" in md


def test_fetch_official_from_saved_files(tmp_path):
    x, h = tmp_path / "e.xml", tmp_path / "e.html"
    x.write_text(ECFR.replace("§ 23.154", "§ 23.151"))  # still incomplete: most sections absent
    h.write_text(EURLEX_OLD)
    assert F.main(["--from-files", str(x), str(h), "--out", str(tmp_path)]) == 1  # refuses a partial US text
    full = "".join(f'<DIV8 N="§ {s}" TYPE="SECTION"><HEAD>§ {s} T.</HEAD><P>(a) Text {s}.</P></DIV8>' for s in F.SECTIONS)
    x.write_text(f"<DIV5>{full}</DIV5>")
    assert F.main(["--from-files", str(x), str(h), "--out", str(tmp_path)]) == 0
    import json

    prov = json.loads((tmp_path / "official_provenance.json").read_text())
    assert prov["us"]["verbatim"] and len(prov["us"]["sha256"]) == 64 and prov["eu"]["units_found"][0] == "Article 1"
    assert (tmp_path / "eu_official.md").read_text().startswith("# Article 1 Definitions")


def _tmp(text, name):
    import tempfile

    p = Path(tempfile.mkdtemp()) / name
    p.write_text(text, encoding="utf-8")
    return p
