"""Readers: any corpus in, one CorpusGraph out.

    from lblkit.readers import read
    g = read("manuals/")                 # a folder of S1000D data modules -> one graph
    g = read("title12.xml")              # USLM, detected from the root element
    g = read("policy.md")                # Markdown: heading tree + links
    g = read("contract.pdf")             # anything load_corpus reads: structure inferred from text
    g.clauses()                          # the clause table every lblkit tool takes
    g.structural_distance()              # tree + cross-reference distances for structure-aware methods

Formats: ``uslm``, ``akn``, ``s1000d``, ``dita`` (XML, structure from markup), ``markdown``
(headings and links from markup), ``text`` (PDF, DOCX, HTML, plain text, clause tables: everything
inferred). ``read(..., format=...)`` forces one; otherwise XML is sniffed from its root element.

Third-party readers register under the ``lblkit.readers`` entry-point group with a module that
defines ``PROFILE = XMLProfile(...)`` (an XML vocabulary) or ``READER = Reader(...)`` (anything else).
See MODULES.md.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from ..graph import CorpusGraph
from .profiles import PROFILES
from .xmlengine import XMLProfile, local, read_xml


@dataclass(frozen=True)
class Reader:
    """A non-XML reader: fn(paths) -> CorpusGraph for files with these suffixes."""
    name: str
    suffixes: tuple[str, ...]
    fn: Callable[[list[Path]], CorpusGraph]


_READERS: dict[str, Reader] = {}
_LOADED = False


def register(obj: XMLProfile | Reader) -> None:
    """Add a format at run time (entry points do the same at import)."""
    if isinstance(obj, XMLProfile):
        PROFILES[obj.name] = obj
    else:
        _READERS[obj.name] = obj


def _load_plugins() -> None:
    global _LOADED
    if _LOADED:
        return
    _LOADED = True
    from .markdown import READER as MD
    register(MD)
    try:
        from importlib.metadata import entry_points
        eps = entry_points(group="lblkit.readers")
    except Exception:  # pragma: no cover
        return
    for ep in eps:
        try:
            mod = ep.load()
            obj = getattr(mod, "PROFILE", None) or getattr(mod, "READER", None) or mod
            register(obj)
        except Exception as e:  # pragma: no cover - a broken plug-in never breaks the built-ins
            print(f"lblkit: reader plug-in {ep.name!r} failed to load: {e}", file=sys.stderr)


def formats() -> dict[str, str]:
    """Format name -> where its structure comes from."""
    _load_plugins()
    out = {n: "markup (XML)" for n in PROFILES}
    out.update({n: "markup" for n in _READERS})
    out["text"] = "inferred from the words (PDF, DOCX, HTML, text, clause tables)"
    return out


def sniff(path: str | Path) -> str:
    """Name of the format a file is in. XML is read up to its root element only."""
    _load_plugins()
    p = Path(path)
    suf = p.suffix.lower()
    for r in _READERS.values():
        if suf in r.suffixes:
            return r.name
    if suf in (".xml", ".dita", ".sgm", ".akn", ".uslm"):
        root = _root_tag(p)
        if root:
            for prof in PROFILES.values():
                if prof.matches(root):
                    return prof.name
    return "text"


def _root_tag(p: Path) -> str | None:
    import xml.etree.ElementTree as ET
    try:
        for _, el in ET.iterparse(str(p), events=("start",)):
            return el.tag
    except ET.ParseError:
        return None
    return None


def _files(path: Path) -> list[Path]:
    if path.is_dir():
        return sorted(q for q in path.rglob("*") if q.is_file() and not q.name.startswith("."))
    return [path]


def read(source: str | Path | list[str | Path], format: str | None = None,
         doc_id: str | None = None) -> CorpusGraph:
    """Read a file, a folder or a list of files into one CorpusGraph.

    Files of the same structured format are read together, so references between them resolve
    (a ``<dmRef>`` from one data module to another, a DITA ``xref`` to another topic). Files in
    other formats in the same folder are added as their own documents with inferred structure."""
    _load_plugins()
    paths = [Path(s) for s in source] if isinstance(source, list) else [Path(source)]
    files = [f for p in paths for f in _files(p)]
    if not files:
        raise FileNotFoundError(f"nothing to read in {source}")
    groups: dict[str, list[Path]] = {}
    for f in files:
        groups.setdefault(format or sniff(f), []).append(f)
    graphs = []
    single = len(files) == 1
    for fmt, fs in groups.items():
        ids = [doc_id] if (doc_id and single) else None
        if fmt in PROFILES:
            graphs.append(read_xml(fs, PROFILES[fmt], ids))
        elif fmt in _READERS:
            graphs.append(_READERS[fmt].fn(fs))
        elif fmt == "text":
            from ..io import load_corpus
            for f in fs:
                did = doc_id if single else None
                g = CorpusGraph.from_clauses(load_corpus(f, doc_id=did), doc_id=did or _stem(f))
                g.meta["sources"] = [str(f)]
                graphs.append(g)
        else:
            raise ValueError(f"unknown format {fmt!r}; known: {sorted(formats())}")
    return graphs[0] if len(graphs) == 1 else merge(graphs)


def _stem(p: Path) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", p.stem)


def merge(graphs: list[CorpusGraph]) -> CorpusGraph:
    """One graph from several (ids must not clash; each reader prefixes ids with the document)."""
    import polars as pl
    units = pl.concat([g.units for g in graphs], how="vertical")
    edges = pl.concat([g.edges for g in graphs], how="vertical")
    fmts = sorted({str(g.meta.get("format")) for g in graphs})
    srcs = [s for g in graphs for s in g.meta.get("sources", [])]
    return CorpusGraph(units, edges, {"format": fmts[0] if len(fmts) == 1 else "mixed", "formats": fmts,
                                      "sources": srcs})


def load_graph(source, format: str | None = None, doc_id: str | None = None) -> CorpusGraph:
    """Alias of read(); also accepts a folder written by CorpusGraph.save()."""
    p = Path(source) if not isinstance(source, list) else None
    if p is not None and p.is_dir() and (p / "units.parquet").exists():
        return CorpusGraph.load(p)
    return read(source, format=format, doc_id=doc_id)


__all__ = ["read", "load_graph", "sniff", "formats", "register", "merge", "Reader", "XMLProfile", "PROFILES",
           "local"]
