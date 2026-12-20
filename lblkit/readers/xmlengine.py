"""One engine for structured XML, driven by a short declarative profile per format.

A format is described, not programmed: which elements nest (the tree), which carry a number and a
heading, which are references and where they point, which mark a defined term, and which state a
role (a warning, a procedural step). The engine walks the document once and builds a CorpusGraph
whose structure is all ``provenance="markup"``. Cross-references are resolved across every file
read together, so a folder of S1000D data modules or DITA topics becomes one connected graph.

Adding a format is one ``XMLProfile(...)``: see lblkit/readers/profiles.py and MODULES.md.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import polars as pl

from ..graph import CorpusGraph, EDGE_SCHEMA, UNIT_SCHEMA, infer_role, infer_terms, term_id
from ..io import normalize

try:  # parse untrusted XML safely when defusedxml is installed
    from defusedxml import ElementTree as ET  # type: ignore
except ImportError:  # pragma: no cover - stdlib fallback; ElementTree does not fetch external entities
    import xml.etree.ElementTree as ET  # noqa: N817


def _parse(path: Path):
    """Parse with defusedxml when installed: no external entities or DTD fetches. Unparsed entity
    declarations (S1000D graphics, ``<!ENTITY ICN-... SYSTEM "x.png" NDATA png>``) are allowed;
    expat itself caps entity expansion."""
    try:
        return ET.parse(str(path), forbid_entities=False, forbid_external=True).getroot()  # type: ignore[call-arg]
    except TypeError:  # stdlib ElementTree has no forbid_* keywords
        return ET.parse(str(path)).getroot()


def local(tag: Any) -> str:
    """'{ns}section' -> 'section'."""
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


@dataclass(frozen=True)
class XMLProfile:
    """How one XML vocabulary maps into the corpus graph.

    name         format id (``lblkit read --format NAME``)
    roots        root element local names that identify the format
    namespaces   namespace substrings that identify the format (either test is enough)
    containers   elements that form the tree; each becomes a node
    units        elements that each become their own text unit inside the nearest container
                 (S1000D ``para``); empty = a container's own text is its unit
    skip         elements dropped with everything inside them (metadata, tables of contents)
    num          elements holding the number or label ("(a)", "Article 5")
    heading      elements holding the heading or title
    id_attrs     attributes that give a node's native id, first found wins
    refs         (element, attribute) pairs for cross-references; attribute "" = custom target()
    target       optional fn(element) -> native id a reference points to (for refs with "")
    native_id    optional fn(element) -> native id for an element that has no id attribute
    doc_heading  optional fn(root) -> the document's title, when it is not a plain heading element
    aliases      optional fn(root) -> other names the document goes by (URIs), for resolving
                 'that-document#fragment' references between files
    defs         elements that mark a definition; the unit holding one defines its ``terms``
    terms        elements holding the defined term's words
    roles        element (or element@attr=value) -> role stated by the markup
    """

    name: str
    roots: tuple[str, ...] = ()
    namespaces: tuple[str, ...] = ()
    containers: frozenset[str] = frozenset()
    units: frozenset[str] = frozenset()
    skip: frozenset[str] = frozenset()
    num: tuple[str, ...] = ("num",)
    heading: tuple[str, ...] = ("heading", "title")
    id_attrs: tuple[str, ...] = ("id",)
    refs: tuple[tuple[str, str], ...] = ()
    target: Callable[[Any], str | None] | None = None
    native_id: Callable[[Any], str | None] | None = None
    doc_heading: Callable[[Any], str | None] | None = None
    aliases: Callable[[Any], list[str]] | None = None
    defs: tuple[str, ...] = ()
    terms: tuple[str, ...] = ()
    roles: dict[str, str] = field(default_factory=dict)
    suffixes: tuple[str, ...] = (".xml",)

    def matches(self, root_tag: str) -> bool:
        ns = root_tag[1:].split("}", 1)[0] if root_tag.startswith("{") else ""
        return local(root_tag) in self.roots or any(n in ns for n in self.namespaces if ns)


@dataclass
class _Node:
    nid: str
    parent: str | None
    kind: str
    depth: int
    label: str | None = None
    heading: str | None = None
    native: str | None = None
    text_parts: list[str] = field(default_factory=list)
    role: str | None = None        # stated by this element's own markup (or an inline note in it)
    inherit: str | None = None     # stated by an enclosing element (a para inside a <warning>)
    is_unit: bool = False
    terms: list[str] = field(default_factory=list)
    has_def: bool = False


def _text(el, skip: set[str]) -> str:
    """All text inside el, dropping skipped elements (and their text) but keeping tails."""
    out: list[str] = []

    def walk(e):
        if local(e.tag) in skip:
            return
        if e.text:
            out.append(e.text)
        for c in e:
            walk(c)
            if c.tail:
                out.append(c.tail)

    walk(el)
    return _join(out)


def _join(parts: list[str]) -> str:
    """Inline markup splits words into pieces ('the <term>Act</term>.'), so glue the pieces as they
    stand; where two blocks touch with no space ('end.Next'), add one."""
    s = "".join(parts)
    s = re.sub(r"(?<=[a-z0-9][.;:!?])(?=[A-Z‘“(][a-z])", " ", s)
    return normalize(s)


def _strip_label(s: str | None) -> str | None:
    if not s:
        return None
    s = normalize(s).rstrip(".:")
    return s or None


class _Builder:
    def __init__(self, prof: XMLProfile, doc_id: str):
        self.p, self.doc_id = prof, doc_id
        self.nodes: list[_Node] = []
        self.refs: list[tuple[str, str]] = []   # (src node id, raw target)
        self.ids: set[str] = set()
        self.native_index: dict[str, str] = {}
        self._labels_skip = set(prof.num) | set(prof.heading) | set(prof.skip)

    def _new_id(self, base: str) -> str:
        nid, k = f"{self.doc_id}:{base}", 1
        while nid in self.ids:
            k += 1
            nid = f"{self.doc_id}:{base}~{k}"
        self.ids.add(nid)
        return nid

    def _native(self, el) -> str | None:
        for a in self.p.id_attrs:
            v = el.get(a)
            if v:
                return v
        return self.p.native_id(el) if self.p.native_id else None

    def _role(self, el) -> str | None:
        name = local(el.tag)
        for key, role in self.p.roles.items():
            tag, _, cond = key.partition("@")
            if tag != name:
                continue
            if not cond:
                return role
            attr, _, val = cond.partition("=")
            if (el.get(attr) or "").lower() == val.lower():
                return role
        return None

    def build(self, root) -> None:
        head = self.p.doc_heading(root) if self.p.doc_heading else self._first_text(root, self.p.heading)
        doc = _Node(self._new_id(self._native(root) or "doc"), None, local(root.tag), 0,
                    heading=head, native=self._native(root))
        self.nodes.append(doc)
        if doc.native:
            self.native_index.setdefault(doc.native, doc.nid)
        self._walk(root, doc, path=[], in_unit=None)

    def _first_text(self, el, tags) -> str | None:
        for c in el:
            if local(c.tag) in tags:
                return _text(c, set(self.p.skip)) or None
        return None

    def _walk(self, el, owner: _Node, path: list[str], in_unit: _Node | None) -> None:
        """Visit el's children. Text goes to in_unit (if inside a unit element) else to owner."""
        sink = in_unit or owner
        for c in el:
            name = local(c.tag)
            if name in self.p.skip or not isinstance(c.tag, str):
                if c.tail:
                    sink.text_parts.append(c.tail)
                continue
            self._collect_ref(c, sink)
            if name in self.p.containers or (name in self.p.units and in_unit is None):
                node = self._open(c, owner, path, is_container=name in self.p.containers)
                if name in self.p.containers:
                    self._walk(c, node, path + ([node.label] if node.label else []), None)
                else:   # a unit element: its words are its own unit
                    if name in self.p.defs:   # DITA <dd>, <glossdef>: the definition of the owner's term
                        owner.has_def, node.role = True, "definition"
                    if c.text:
                        node.text_parts.append(c.text)
                    self._walk(c, owner, path, node)
            else:
                if name in self.p.num or name in self.p.heading:
                    if name in self.p.terms:   # DITA <dt>: the heading of its entry is the defined term
                        t = _text(c, set(self.p.skip))
                        if t:
                            sink.terms.append(t)
                else:
                    if name in self.p.defs:
                        sink.has_def = True
                    if name in self.p.terms:
                        t = _text(c, set(self.p.skip))
                        if t:
                            sink.terms.append(t)
                    r = self._role(c)
                    if r and sink.role is None:
                        sink.role = r
                    if c.text:
                        sink.text_parts.append(c.text)
                    self._walk(c, owner, path, in_unit)
            if c.tail:
                sink.text_parts.append(c.tail)

    def _open(self, el, owner: _Node, path: list[str], is_container: bool) -> _Node:
        num = _strip_label(self._first_text(el, self.p.num))
        head = self._first_text(el, self.p.heading)
        native = self._native(el)
        label_path = path + ([num] if num else [])
        if native:
            base = native
        elif label_path:
            base = "/".join(re.sub(r"\s+", "_", x) for x in label_path)
        else:
            base = f"{local(el.tag)}{len(self.nodes)}"
        node = _Node(self._new_id(base), owner.nid, local(el.tag), owner.depth + 1, label=num,
                     heading=head or owner.heading, native=native,
                     role=self._role(el), inherit=owner.role or owner.inherit)
        self.nodes.append(node)
        if native:
            self.native_index.setdefault(native, node.nid)
        return node

    def _collect_ref(self, el, sink: _Node) -> None:
        name = local(el.tag)
        for tag, attr in self.p.refs:
            if tag != name:
                continue
            raw = el.get(attr) if attr else (self.p.target(el) if self.p.target else None)
            if raw:
                self.refs.append((sink.nid, raw))


def _resolve(raw: str, index: dict[str, str], aliases: dict[str, str]) -> str | None:
    """The node a reference points to, or None when it points outside what was read.

    Tried in order: the reference as a native id; a bare fragment ('#art_5', '~art_5'); a
    'document#fragment' whose document is one that was read (by file name or the document's own
    URI, e.g. an Akoma Ntoso FRBR work), looked up by fragment; a reference to one of those
    documents as a whole; and, for path-style ids ('/us/usc/t9/s202/a/1'), the longest marked-up
    prefix. A fragment is never matched inside a document that was not read, so a reference to
    'Article 3' of another act cannot land on Article 3 of this one."""
    r = raw.strip()
    if not r:
        return None
    if r in index:
        return index[r]
    if r[0] in "#~":
        return index.get(r[1:])
    path, _, frag = r.partition("#")
    doc = _doc_of(path, aliases)
    if frag:
        if doc is None:
            return None
        for c in (frag, frag.split("/")[-1], frag.split("/")[0]):
            if c in index:
                return index[c]
        return None
    if doc is not None:
        return doc
    s = path.rstrip("/")
    while s.count("/") > 3:
        s = s.rsplit("/", 1)[0]
        if s in index:
            return index[s]
    return None


def _doc_of(path: str, aliases: dict[str, str]) -> str | None:
    if not path:
        return None
    for key in (path, path.rsplit("/", 1)[-1]):
        if key in aliases:
            return aliases[key]
    return next((v for k, v in aliases.items() if k.startswith("/") and path.startswith(k + "/")), None)


def read_xml(paths: list[Path], prof: XMLProfile, doc_ids: list[str] | None = None) -> CorpusGraph:
    """Parse one or more files of the same format into one graph, resolving references across them."""
    builders = []
    aliases: dict[str, str] = {}
    for i, path in enumerate(paths):
        root = _parse(path)
        did = (doc_ids[i] if doc_ids else None) or re.sub(r"[^A-Za-z0-9_.-]+", "-", path.stem)
        b = _Builder(prof, did)
        b.build(root)
        builders.append(b)
        # names the document goes by: its file name, its native id, and any URIs the profile reads
        for a in [path.name, b.nodes[0].native] + (list(prof.aliases(root)) if prof.aliases else []):
            if a:
                aliases.setdefault(a, b.nodes[0].nid)
    index: dict[str, str] = {}
    for b in builders:
        for k, v in b.native_index.items():
            index.setdefault(k, v)
    units, edges = [], []
    known_terms: dict[str, str] = {}
    for b in builders:
        for ordn, n in enumerate(b.nodes):
            text = _join(n.text_parts)
            is_unit = bool(text)
            units.append({
                "clause_id": n.nid, "doc_id": b.doc_id, "ordinal": ordn, "label": n.label, "heading": n.heading,
                "page": None, "text": text, "heading_level": min(n.depth, 127), "parent_id": n.parent,
                "kind": n.kind, "role": n.role or n.inherit or (infer_role(text) if is_unit else None),
                "depth": n.depth,
                "native_id": n.native, "is_unit": is_unit,
            })
            if n.parent is not None:
                edges.append({"src": n.parent, "dst": n.nid, "type": "contains", "provenance": "markup", "raw": None})
            if n.has_def or n.terms and n.role == "definition":
                for t in n.terms:
                    key = normalize(t).strip("‘’'\"“”").lower()
                    if key and key not in known_terms:
                        known_terms[key] = n.nid
                        edges.append({"src": n.nid, "dst": term_id(key), "type": "defines", "provenance": "markup",
                                      "raw": t})
                units[-1]["role"] = "definition" if is_unit else units[-1]["role"]
        for src, raw in b.refs:
            dst = _resolve(raw, index, aliases)
            edges.append({"src": src, "dst": dst if dst != src else None, "type": "cites", "provenance": "markup",
                          "raw": raw})
    # terms used elsewhere (inferred: the markup rarely tags every use)
    uids = [u["clause_id"] for u in units if u["is_unit"]]
    utxt = [u["text"] for u in units if u["is_unit"]]
    extra = infer_terms(uids, utxt, known=known_terms)
    # keep inferred defines only for terms the markup did not define
    edges += [e for e in extra if e["type"] == "uses_term" or e["dst"] not in {term_id(k) for k in known_terms}]
    g = CorpusGraph(pl.DataFrame(units, schema=UNIT_SCHEMA),
                    pl.DataFrame(edges, schema=EDGE_SCHEMA),
                    {"format": prof.name, "sources": [str(p) for p in paths]})
    return g
