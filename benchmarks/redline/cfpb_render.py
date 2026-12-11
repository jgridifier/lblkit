"""Render CFPB eRegs RegML (github.com/cfpb/regulations-xml) into plain documents.

Each version of a regulation becomes text / HTML / DOCX / PDF with no labels in it, plus a
sidecar truth table (label, kind, text) so the redline can be scored against the XML.

    python cfpb_render.py REG_XML OUT_STEM [--formats txt,html,docx,pdf]
"""

from __future__ import annotations

import argparse
import html
import json
import re
import subprocess
from pathlib import Path

from lxml import etree

NS = "{eregs}"


def _local(el) -> str:
    return etree.QName(el).localname


def _text(el) -> str:
    """Text of an element, without nested paragraph children."""
    if el is None:
        return ""
    parts = []

    def walk(e):
        if e.text:
            parts.append(e.text)
        for c in e:
            if _local(c) in ("paragraph", "interpParagraph"):
                if c.tail:
                    parts.append(c.tail)
                continue
            if _local(c) == "graphic":
                alt = c.find(f"{NS}altText")
                parts.append(f" [graphic: {(alt.text or '').strip()}] " if alt is not None else " [graphic] ")
            else:
                walk(c)
            if c.tail:
                parts.append(c.tail)

    walk(el)
    return re.sub(r"\s+", " ", "".join(parts)).strip()


def lines_of(xml_path: str | Path) -> list[dict]:
    """Ordered rows: {label, kind: heading|para, level, text}."""
    root = etree.parse(str(xml_path)).getroot()
    part = root.find(f"{NS}part")
    content = part.find(f"{NS}content")
    out: list[dict] = []
    seen: dict[str, int] = {}

    def add(label, kind, level, text):
        if not text:
            return
        base = label or f"anon-{len(out)}"
        k = seen.get(base, 0)
        seen[base] = k + 1
        out.append({"label": base if k == 0 else f"{base}#{k}", "kind": kind, "level": level, "text": text})

    def para(el, level, parent_label, k=0):
        marker = (el.get("marker") or "").strip()
        title = el.find(f"{NS}title")
        cont = el.find(f"{NS}content")
        bits = [marker] if marker else []
        if title is not None:
            t = _text(title)
            if t:
                bits.append(t)
        c = _text(cont) if cont is not None else ""
        if c:
            bits.append(c)
        if cont is None:  # some paragraphs hold text directly
            c2 = _text(el) if not bits else ""
            if c2:
                bits.append(c2)
        label = el.get("label") or f"{parent_label}-u{k}"
        add(label, "para", level, " ".join(bits))
        kk = 0
        for ch in el:
            if _local(ch) in ("paragraph", "interpParagraph"):
                para(ch, level + 1, label, kk)
                kk += 1

    def walk(el, level=0):
        name = _local(el)
        if name in ("section", "appendixSection"):
            subj = el.find(f"{NS}subject")
            add(el.get("label"), "heading", level, _text(subj) if subj is not None else "")
            kk = 0
            for ch in el:
                if _local(ch) == "paragraph":
                    para(ch, level + 1, el.get("label"), kk)
                    kk += 1
                elif _local(ch) in ("section", "appendixSection"):
                    walk(ch, level + 1)
        elif name == "interpSection":
            t = el.find(f"{NS}title")
            add(el.get("label"), "heading", level, _text(t) if t is not None else "")
            kk = 0
            for ch in el:
                if _local(ch) == "interpParagraph":
                    para(ch, level + 1, el.get("label"), kk)
                    kk += 1
                elif _local(ch) == "interpSection":
                    walk(ch, level + 1)
        elif name in ("appendix", "interpretations", "subpart"):
            t = el.find(f"{NS}appendixTitle")
            if t is None:
                t = el.find(f"{NS}title")
            if t is not None:
                add((el.get("label") or name) + "-title", "heading", level, _text(t))
            for ch in el:
                walk(ch, level)
        elif name in ("content",):
            for ch in el:
                walk(ch, level)
        elif name == "paragraph":
            para(el, level + 1, "top", len(out))
        else:
            for ch in el:
                if _local(ch) in ("section", "appendixSection", "interpSection", "appendix", "interpretations", "subpart", "content"):
                    walk(ch, level)

    for ch in content:
        walk(ch, 0)
    return out


def write_txt(rows, path: Path) -> None:
    path.write_text("\n\n".join(r["text"] for r in rows) + "\n", encoding="utf-8")


def write_html(rows, path: Path) -> None:
    body = []
    for r in rows:
        tag = "h2" if r["kind"] == "heading" else "p"
        body.append(f"<{tag}>{html.escape(r['text'])}</{tag}>")
    path.write_text("<!doctype html><html><body>\n" + "\n".join(body) + "\n</body></html>\n", encoding="utf-8")


def write_docx(rows, path: Path) -> None:
    import docx

    d = docx.Document()
    for r in rows:
        if r["kind"] == "heading":
            d.add_heading(r["text"], level=2)
        else:
            d.add_paragraph(r["text"])
    d.save(str(path))


def write_pdf(docx_path: Path, outdir: Path) -> Path:
    subprocess.run(
        ["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(outdir), str(docx_path)],
        check=True, capture_output=True, timeout=600,
    )
    return outdir / (docx_path.stem + ".pdf")


def render(xml_path: str | Path, out_stem: str | Path, formats=("txt", "html", "docx")) -> dict[str, Path]:
    rows = lines_of(xml_path)
    stem = Path(out_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    out = {}
    (stem.parent / (stem.name + ".truth.json")).write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    if "txt" in formats:
        out["txt"] = stem.with_suffix(".txt")
        write_txt(rows, out["txt"])
    if "html" in formats:
        out["html"] = stem.with_suffix(".html")
        write_html(rows, out["html"])
    if "docx" in formats or "pdf" in formats:
        out["docx"] = stem.with_suffix(".docx")
        write_docx(rows, out["docx"])
    if "pdf" in formats:
        out["pdf"] = write_pdf(out["docx"], stem.parent)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("xml")
    ap.add_argument("out_stem")
    ap.add_argument("--formats", default="txt,html,docx")
    a = ap.parse_args()
    print(render(a.xml, a.out_stem, a.formats.split(",")))
