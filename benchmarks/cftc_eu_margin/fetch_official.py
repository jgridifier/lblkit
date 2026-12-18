"""Fetch the official texts for this benchmark and convert them to the benchmark's Markdown layout.

    python benchmarks/cftc_eu_margin/fetch_official.py            # download both, write data/*_official.md
    python benchmarks/cftc_eu_margin/fetch_official.py --from-files ecfr.xml eurlex.html   # convert saved copies

Sources (official publishers, raw text, no summarising step in between):

- US: 17 CFR 23.150-23.161 (CFTC margin for uncleared swaps), the eCFR versioner API's XML for
  title 17, part 23, subpart E, at the latest issue date the API reports.
- EU: Commission Delegated Regulation (EU) 2016/2251, the EUR-Lex HTML of the Official Journal
  text (CELEX 32016R2251, OJ L 340, 15.12.2016), as adopted. Pass --eu-celex for a consolidated
  version (for example 02016R2251-20240709).

Each run writes data/us_official.md, data/eu_official.md and data/official_provenance.json with the
URL, the UTC retrieval time, the SHA-256 of the downloaded bytes and the sections found. Nothing in
the converted files is reworded: text is whitespace-normalised, tables become Markdown rows, and the
preamble (recitals), footnotes and signature block are left out.

Then run the benchmark on it: ``python benchmarks/cftc_eu_margin/run.py --text official``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
SECTIONS = tuple(f"23.{n}" for n in range(150, 162))
ECFR_TITLES = "https://www.ecfr.gov/api/versioner/v1/titles.json"
ECFR_XML = "https://www.ecfr.gov/api/versioner/v1/full/{date}/title-17.xml?part=23&subpart=E"
EURLEX_HTML = "https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:{celex}"
UA = "lblkit-benchmark/1.0 (official-text fetch)"


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "*/*"})
    with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310  fixed https hosts above
        return r.read()


def _ws(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("\xa0", " ")).strip()


# ============================================================================= eCFR XML -> Markdown


def _table_rows(rows: list[list[str]]) -> list[str]:
    rows = [r for r in rows if any(c for c in r)]
    if not rows:
        return []
    out = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])]
    return out + ["| " + " | ".join(r) + " |" for r in rows[1:]]


def ecfr_to_md(xml_text: str | bytes, sections=SECTIONS) -> tuple[str, list[str]]:
    """eCFR versioner XML -> '# § 23.150 Scope.' blocks, one paragraph per line. Returns (md, sections found)."""
    root = ET.fromstring(xml_text)
    out, found = [], []
    for div in root.iter():
        if div.get("TYPE") != "SECTION":
            continue
        num = (div.get("N") or "").replace("§", "").strip()
        if num not in sections:
            continue
        found.append(num)
        head = div.find("HEAD")
        out.append(f"# {_ws(''.join(head.itertext())) if head is not None else '§ ' + num}")
        for el in div:
            tag = el.tag.upper()
            if tag in ("HEAD", "CITA", "AUTH", "SOURCE", "SECAUTH", "EDNOTE", "FTNT", "EFFDNOT"):
                continue
            tables = [t for t in el.iter() if t.tag.upper() in ("GPOTABLE", "TABLE")]
            if tables:
                for t in tables:
                    title = t.find("TTITLE")
                    if title is not None and _ws("".join(title.itertext())):
                        out.append(_ws("".join(title.itertext())))
                    rows = []
                    for r in t.iter():
                        if r.tag.upper() in ("BOXHD", "ROW", "TR"):
                            cells = [c for c in r if c.tag.upper() in ("CHED", "ENT", "TD", "TH")]
                            rows.append([_ws("".join(c.itertext())) for c in cells])
                    out.extend(_table_rows(rows))
                continue
            text = _ws("".join(el.itertext()))
            if text:
                out.append(text)
    return "\n\n".join(out) + "\n", found


# ============================================================================= EUR-Lex HTML -> Markdown


class _Blocks(HTMLParser):
    """Flatten EUR-Lex HTML into (class, text) blocks: one per <p>, one per table row."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.blocks: list[tuple[str, str]] = []
        self._p: list[str] | None = None
        self._cls = ""
        self._row: list[str] | None = None
        self._cell: list[str] | None = None
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag in ("script", "style") or (tag == "a" and _is_note_ref(a)):
            self._skip += 1  # footnote markers are not part of the rule's words
        elif tag == "tr":
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            self._cell = []
        elif tag == "p" and self._cell is None:
            self._p, self._cls = [], a.get("class") or ""
        elif tag == "br" and self._p is not None:
            self._p.append(" ")

    def handle_endtag(self, tag):
        if tag in ("script", "style") or (tag == "a" and self._skip):
            self._skip = max(0, self._skip - 1)
        elif tag in ("td", "th") and self._cell is not None and self._row is not None:
            self._row.append(_ws("".join(self._cell)))
            self._cell = None
        elif tag == "tr" and self._row is not None:
            cells = [c for c in self._row if c]
            if cells:
                self.blocks.append(("row", " ".join(cells) if _is_point(cells[0]) else "| " + " | ".join(cells) + " |"))
            self._row = None
        elif tag == "p" and self._p is not None:
            t = _ws("".join(self._p))
            if t:
                self.blocks.append((self._cls, t))
            self._p = None

    def handle_data(self, data):
        if self._skip:
            return
        if self._cell is not None:
            self._cell.append(data)
        elif self._p is not None:
            self._p.append(data)


def _is_note_ref(a: dict) -> bool:
    return "note" in (a.get("class") or "") or (a.get("href") or "").startswith(("#ntr", "#E0"))


def _is_point(s: str) -> bool:
    """'(a)', '(ii)', '1.', '(1)' or '—': the label cell of a EUR-Lex list table."""
    return bool(re.fullmatch(r"\(?[0-9a-z]{1,5}[.)]|[—–-]", s.strip()))


def _cls(c: str, *names: str) -> bool:
    return any(re.search(rf"(^|\s|-){n}(\s|$)", c) for n in names)


def eurlex_to_md(html_text: str | bytes) -> tuple[str, list[str]]:
    """EUR-Lex OJ HTML -> '# Article 1 Definitions' / '# Annex I <title>' blocks. Returns (md, units found)."""
    if isinstance(html_text, bytes):
        html_text = html_text.decode("utf-8", errors="replace")
    p = _Blocks()
    p.feed(html_text)
    out, found, started, pending_title = [], [], False, None
    for cls, text in p.blocks:
        if _cls(cls, "ti-art"):
            started, pending_title = True, len(out)
            found.append(text)
            out.append(f"# {text}")
            continue
        if _cls(cls, "doc-ti") and re.fullmatch(r"ANNEX\s+[IVXLC]+", text, re.I):
            started, pending_title = True, len(out)
            name = "Annex " + text.split()[1].upper()
            found.append(name)
            out.append(f"# {name}")
            continue
        if not started:
            continue  # title, citations and recitals
        if _cls(cls, "sti-art") or (_cls(cls, "doc-ti") and pending_title is not None):
            if pending_title is not None:
                out[pending_title] += f" {text}"
                pending_title = None
            continue
        if _cls(cls, "note", "signatory", "final", "ti-section-1", "ti-section-2", "ti-grseq-1", "hd-date", "hd-ti"):
            continue
        pending_title = None
        out.append(text)
    return "\n\n".join(out) + "\n", found


# ============================================================================= main


def _stamp(url: str, raw: bytes, found: list[str]) -> dict:
    return {"url": url, "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw), "units_found": found,
            "verbatim": True, "notes": "whitespace normalised; tables as Markdown rows; recitals, footnotes, signatures left out"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--eu-celex", default="32016R2251", help="EUR-Lex CELEX number (default: the OJ text as adopted)")
    ap.add_argument("--ecfr-date", help="eCFR issue date YYYY-MM-DD (default: latest for title 17)")
    ap.add_argument("--from-files", nargs=2, metavar=("ECFR_XML", "EURLEX_HTML"),
                    help="convert copies saved by hand instead of downloading")
    ap.add_argument("--out", default=str(DATA))
    a = ap.parse_args(argv)
    out = Path(a.out)
    if a.from_files:
        us_url, eu_url = (f"file:{Path(f).name}" for f in a.from_files)
        us_raw, eu_raw = (Path(f).read_bytes() for f in a.from_files)
    else:
        date = a.ecfr_date or next(t["latest_issue_date"] for t in json.loads(_get(ECFR_TITLES))["titles"] if t["number"] == 17)
        us_url, eu_url = ECFR_XML.format(date=date), EURLEX_HTML.format(celex=a.eu_celex)
        us_raw, eu_raw = _get(us_url), _get(eu_url)
    us_md, us_found = ecfr_to_md(us_raw)
    eu_md, eu_found = eurlex_to_md(eu_raw)
    missing = sorted(set(SECTIONS) - set(us_found))
    if missing or not eu_found:
        print(f"conversion incomplete: US missing {missing}, EU units found {len(eu_found)}", file=sys.stderr)
        return 1
    (out / "us_official.md").write_text(us_md, encoding="utf-8")
    (out / "eu_official.md").write_text(eu_md, encoding="utf-8")
    prov = {"us": _stamp(us_url, us_raw, us_found), "eu": _stamp(eu_url, eu_raw, eu_found)}
    (out / "official_provenance.json").write_text(json.dumps(prov, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"US: {len(us_found)} sections, EU: {len(eu_found)} articles and annexes -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
