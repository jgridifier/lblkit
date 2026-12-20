"""Markdown reader: the heading tree and the links are markup; paragraphs and list items are units.

Links to a heading (``[see](#scope)``, ``[x](other.md#scope)``) become ``cites`` edges that resolve
across every file read together. A list item or paragraph keeps the heading it sits under.
"""

from __future__ import annotations

import re
from pathlib import Path

import polars as pl

from ..graph import EDGE_SCHEMA, UNIT_SCHEMA, CorpusGraph, infer_role, infer_terms
from ..io import normalize

_HEAD = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_ITEM = re.compile(r"^\s*(?:[-*+]|\d{1,3}[.)])\s+")
_LINK = re.compile(r"\[([^\]]*)\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
_FENCE = re.compile(r"^\s*(```|~~~)")


def slug(text: str) -> str:
    """GitHub-style heading anchor."""
    t = re.sub(r"[^\w\s-]", "", text.lower()).strip()
    return re.sub(r"\s+", "-", t)


def _blocks(lines: list[str]):
    """Yield ('head', level, text) and ('text', text) blocks."""
    buf: list[str] = []
    fence = False
    for line in lines + [""]:
        if _FENCE.match(line):
            fence = not fence
            buf.append(line)
            continue
        if fence:
            buf.append(line)
            continue
        m = _HEAD.match(line)
        if m or not line.strip() or (_ITEM.match(line) and buf):
            if buf:
                yield ("text", normalize(" ".join(buf)))
                buf = []
            if m:
                yield ("head", len(m.group(1)), m.group(2))
            elif line.strip():
                buf.append(line.strip())
            continue
        buf.append(line.strip())


def read_markdown(paths: list[Path]) -> CorpusGraph:
    units, edges, refs = [], [], []
    index: dict[str, str] = {}
    for path in paths:
        did = re.sub(r"[^A-Za-z0-9_.-]+", "-", path.stem)
        root = f"{did}:doc"
        units.append({"clause_id": root, "doc_id": did, "ordinal": 0, "text": "", "parent_id": None,
                      "kind": "document", "depth": 0, "is_unit": False, "heading": did})
        index[path.name] = root
        stack: list[tuple[int, str, str]] = []   # (level, node id, heading)
        seen: dict[str, int] = {}
        n = 0
        for blk in _blocks(path.read_text(encoding="utf-8", errors="replace").splitlines()):
            n += 1
            if blk[0] == "head":
                _, level, text = blk
                while stack and stack[-1][0] >= level:
                    stack.pop()
                s = slug(text)
                k = seen.get(s, 0)
                seen[s] = k + 1
                s = s if k == 0 else f"{s}-{k}"
                nid = f"{did}:{s}"
                parent = stack[-1][1] if stack else root
                units.append({"clause_id": nid, "doc_id": did, "ordinal": n, "text": "", "heading": text,
                              "heading_level": level, "parent_id": parent, "kind": "heading", "depth": len(stack) + 1,
                              "native_id": s, "is_unit": False})
                edges.append({"src": parent, "dst": nid, "type": "contains", "provenance": "markup", "raw": None})
                index[s] = nid
                index[f"{path.name}#{s}"] = nid
                stack.append((level, nid, text))
            else:
                text = _LINK.sub(r"\1", _ITEM.sub("", blk[1]))
                parent = stack[-1][1] if stack else root
                nid = f"{did}:p{n}"
                units.append({"clause_id": nid, "doc_id": did, "ordinal": n, "text": text,
                              "heading": stack[-1][2] if stack else None, "heading_level": len(stack) or None,
                              "parent_id": parent, "kind": "item" if _ITEM.match(blk[1]) else "paragraph",
                              "depth": len(stack) + 1, "role": infer_role(text), "is_unit": True})
                edges.append({"src": parent, "dst": nid, "type": "contains", "provenance": "markup", "raw": None})
                for _, href in _LINK.findall(blk[1]):
                    if "#" in href or href.endswith((".md", ".markdown")):
                        refs.append((nid, path.name, href))
    for src, fname, href in refs:
        file, _, frag = href.partition("#")
        key = f"{Path(file).name}#{frag}" if file and frag else (frag or Path(file).name)
        dst = index.get(key)
        edges.append({"src": src, "dst": dst, "type": "cites", "provenance": "markup", "raw": href})
    u = [x for x in units if x["is_unit"]]
    edges += infer_terms([x["clause_id"] for x in u], [x["text"] for x in u])
    return CorpusGraph(pl.DataFrame(units, schema=UNIT_SCHEMA), pl.DataFrame(edges, schema=EDGE_SCHEMA),
                       {"format": "markdown", "sources": [str(p) for p in paths]})


from . import Reader  # noqa: E402

READER = Reader("markdown", (".md", ".markdown"), read_markdown)
