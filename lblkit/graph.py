"""The corpus graph: one shape every document type maps into, and every method can read.

What's ours
-----------
Most tools that compare two corpora either flatten each into a list of passages (and lose the
structure) or tie themselves to one markup language (and lose everything else). lblkit keeps one
graph for any corpus and records, for every piece of structure, **where it came from**:

* ``provenance="markup"``: the document said so (an ``<ref href>``, a ``<dmRef>``, an Akoma Ntoso
  ``<def>``). Trust it.
* ``provenance="inferred"``: lblkit worked it out from plain text (a "see Article 5" in the words,
  a numbering pattern in the clause ids, a ``"X" means`` sentence). Treat it as a guess.

Methods that use structure (GW section trees, sheaf consistency, co-citation, coverage holes) can
weight the two differently, and the same method runs unchanged on a law, an equipment manual, a
contract or a policy. Plain-text input still works: ``CorpusGraph.from_clauses`` infers the graph
exactly the way lblkit always has, so nothing that ran before changes its answer.

A second, smaller addition: every unit carries a ``role`` (requirement, definition, procedure,
warning, caution, note, info). Where the markup states it (S1000D ``<warning>``, a DITA ``<step>``)
the role comes from the markup; otherwise from modal verbs. A "shall" in a statute and a WARNING
in a maintenance manual then line up as the same kind of thing.

Shape
-----
``units``  one row per node. Text-bearing units have ``is_unit=True`` and are what methods compare;
           containers (a chapter, a data module, a section with no text of its own) have
           ``is_unit=False``. Columns: CLAUSE_SCHEMA (clause_id is the node id) + parent_id, kind,
           role, depth, native_id, is_unit.
           ``kind="continuation"`` marks a unit that carries on its parent's text under the same
           number (a long clause split in two); it sits at distance 0 from that parent.
``edges``  src, dst, type, provenance, raw. Types: ``contains`` (parent -> child), ``cites``
           (a cross-reference), ``defines`` (unit -> term node ``term:<name>``), ``uses_term``
           (unit -> term node). ``raw`` keeps the reference as written, resolved or not;
           unresolved references have ``dst = None``.
``meta``   format, source and reader notes.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import polars as pl

from .io import CLAUSE_SCHEMA, load_corpus, normalize

UNIT_SCHEMA: dict[str, pl.DataType] = {
    **CLAUSE_SCHEMA,
    "parent_id": pl.String,
    "kind": pl.String,
    "role": pl.String,
    "depth": pl.Int16,
    "native_id": pl.String,
    "is_unit": pl.Boolean,
}
EDGE_SCHEMA: dict[str, pl.DataType] = {
    "src": pl.String,
    "dst": pl.String,
    "type": pl.String,
    "provenance": pl.String,
    "raw": pl.String,
}
EDGE_TYPES = ("contains", "cites", "defines", "uses_term")
PROVENANCE = ("markup", "inferred")
ROLES = ("requirement", "definition", "procedure", "warning", "caution", "note", "info")

_MODAL_REQ = re.compile(r"\b(?:shall|must|is required to|are required to|may not|shall not|must not|"
                        r"is prohibited|are prohibited|ensure that|ensures that)\b", re.I)
_IMPERATIVE = re.compile(r"^(?:remove|install|check|inspect|apply|tighten|loosen|disconnect|connect|"
                         r"make sure|do not|record|replace|clean|turn|set|open|close|lift|lower|torque|"
                         r"verify|attach|detach|drain|fill|measure|adjust|press|release|run|start|stop)\b", re.I)
_DEFINED = re.compile(r'^\s*(?:\([a-z0-9]+\)\s*)?["“‘\']([^"”’\']{1,80})["”’\']\s+'
                      r'(?:means|has the meaning|shall mean|refers to|includes|is defined as)\b', re.I)


def infer_role(text: str) -> str:
    """Role from the words alone, for units whose markup says nothing."""
    t = text or ""
    if _DEFINED.match(t):
        return "definition"
    head = t.lstrip()[:12].upper()
    if head.startswith("WARNING"):
        return "warning"
    if head.startswith("CAUTION"):
        return "caution"
    if head.startswith("NOTE"):
        return "note"
    if _MODAL_REQ.search(t):
        return "requirement"
    if _IMPERATIVE.match(t.lstrip()):
        return "procedure"
    return "info"


def term_id(term: str) -> str:
    return "term:" + normalize(term).lower()


@dataclass
class CorpusGraph:
    units: pl.DataFrame
    edges: pl.DataFrame = field(default_factory=lambda: pl.DataFrame(schema=EDGE_SCHEMA))
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.units = _conform(self.units, UNIT_SCHEMA)
        self.edges = _conform(self.edges, EDGE_SCHEMA)
        ids = self.units["clause_id"]
        if ids.n_unique() != ids.len():
            dup = ids.filter(ids.is_duplicated()).unique().head(3).to_list()
            raise ValueError(f"unit ids must be unique; repeated: {dup}")

    # ------------------------------------------------------------------ views

    def clauses(self) -> pl.DataFrame:
        """The clause table every lblkit tool takes (CLAUSE_SCHEMA), text-bearing units only, in
        document order. This is how a graph plugs into everything that exists today."""
        return (self.units.filter(pl.col("is_unit")).select(list(CLAUSE_SCHEMA))
                .with_columns(pl.int_range(pl.len(), dtype=pl.Int64).alias("ordinal")))

    @property
    def ids(self) -> list[str]:
        return self.clauses()["clause_id"].to_list()

    def edges_of(self, type: str | None = None, provenance: str | None = None,
                 resolved: bool = True) -> pl.DataFrame:
        e = self.edges
        if type is not None:
            e = e.filter(pl.col("type") == type)
        if provenance is not None:
            e = e.filter(pl.col("provenance") == provenance)
        if resolved:
            e = e.filter(pl.col("dst").is_not_null())
        return e

    def text_of(self, clause_id: str) -> str:
        return self.units.filter(pl.col("clause_id") == clause_id)["text"][0]

    def parent(self) -> dict[str, str | None]:
        return dict(zip(self.units["clause_id"].to_list(), self.units["parent_id"].to_list()))

    def terms(self) -> pl.DataFrame:
        """Defined terms: term, unit that defines it, provenance."""
        d = self.edges_of("defines")
        return d.select(pl.col("dst").str.strip_prefix("term:").alias("term"), pl.col("src").alias("unit_id"),
                        "provenance")

    def summary(self) -> dict[str, Any]:
        e = self.edges
        by = (e.group_by("type", "provenance").agg(pl.len(), pl.col("dst").is_null().sum().alias("unresolved"))
              .sort("type", "provenance"))
        return {
            "format": self.meta.get("format"),
            "units": int(self.units["is_unit"].sum()),
            "containers": int((~self.units["is_unit"]).sum()),
            "max_depth": int(self.units["depth"].max() or 0),
            "roles": dict(self.units.filter(pl.col("is_unit")).group_by("role").len().sort("role").iter_rows()),
            "edges": [dict(r) for r in by.iter_rows(named=True)],
        }

    # ------------------------------------------------------------------ structure

    def structural_distance(self, ids: Iterable[str] | None = None, xref: bool = True,
                            xref_length: float = 1.0, provenance: str | None = None) -> np.ndarray:
        """Shortest-path distance between units on the containment tree (+ cross-references),
        scaled to mean 1. Same definition as ``lblkit.ot.gw.structural_distance``: on a graph from
        ``from_clauses`` it returns the same matrix. ``provenance`` limits the cross-references
        used (``"markup"`` to trust only what the document stated)."""
        ids = list(ids) if ids is not None else self.ids
        nodes = {n: i for i, n in enumerate(self.units["clause_id"].to_list())}
        V = len(nodes)
        W = np.full((V, V), np.inf)
        np.fill_diagonal(W, 0.0)
        for c, p, k in self.units.select("clause_id", "parent_id", "kind").iter_rows():
            if p is not None and p in nodes:   # a continuation is the same place as the clause it continues
                W[nodes[c], nodes[p]] = W[nodes[p], nodes[c]] = 0.0 if k == "continuation" else 1.0
        if xref:
            for s, d in self.edges_of("cites", provenance).select("src", "dst").iter_rows():
                if s in nodes and d in nodes and s != d:
                    u, v = nodes[s], nodes[d]
                    W[u, v] = W[v, u] = min(W[u, v], xref_length)
        from .ot.gw import _apsp

        G = _apsp(W)
        idx = np.array([nodes[i] for i in ids])
        D = G[np.ix_(idx, idx)]
        if not np.isfinite(D).all():
            fin = D[np.isfinite(D)]
            D[~np.isfinite(D)] = (fin.max() if fin.size else 0.0) + 1
        m = D[np.triu_indices(len(D), 1)].mean() if len(D) > 1 else 1.0
        return D / (m if m > 0 else 1.0)

    # ------------------------------------------------------------------ build

    @classmethod
    def from_clauses(cls, clauses: pl.DataFrame | str | Path, doc_id: str | None = None,
                     infer: bool = True) -> "CorpusGraph":
        """Graph from a clause table or any file ``load_corpus`` reads (PDF, DOCX, HTML, text,
        CSV, ...). Everything is inferred, the way lblkit has always read plain text:
        the tree from the clause ids' numbering (``lblkit.ot.gw.id_path``), cross-references from
        the words (``find_refs``), defined terms from ``"X" means`` sentences, roles from modal
        verbs. Every edge is marked ``provenance="inferred"``."""
        df = clauses if isinstance(clauses, pl.DataFrame) else load_corpus(clauses, doc_id=doc_id)
        if "clause_id" not in df.columns or "text" not in df.columns:
            from .io import table_to_clauses
            df = table_to_clauses(df, doc_id or "doc")
        df = _conform(df, CLAUSE_SCHEMA)
        from .ot.gw import find_refs, id_path

        ids = df["clause_id"].to_list()
        texts = df["text"].to_list()
        paths = [id_path(c) for c in ids]
        node_of: dict[tuple, str] = {}
        for c, p in zip(ids, paths):
            node_of.setdefault(p, c)
        rows: list[dict[str, Any]] = []
        containers: list[dict[str, Any]] = []
        root = "root:" + (doc_id or (df["doc_id"][0] if df.height and df["doc_id"][0] else "doc"))
        node_of.setdefault((), root)

        def ensure(p: tuple) -> str:
            if p not in node_of:
                node_of[p] = f"{root}/" + ".".join(p)
                containers.append({"clause_id": node_of[p], "text": "", "parent_id": ensure(p[:-1]),
                                   "kind": "section", "depth": len(p), "is_unit": False})
            return node_of[p]

        for r, p in zip(df.iter_rows(named=True), paths):
            # a clause's parent is the nearest proper prefix of its path
            par = ensure(p[:-1]) if p else root
            kind = "clause"
            if node_of[p] != r["clause_id"]:   # same number as an earlier clause: a continuation of it
                par, kind = node_of[p], "continuation"
            rows.append({**r, "parent_id": par, "kind": kind, "depth": len(p),
                         "role": infer_role(r["text"]), "native_id": None, "is_unit": True})
        if root not in {x["clause_id"] for x in rows}:
            containers.insert(0, {"clause_id": root, "text": "", "parent_id": None, "kind": "document",
                                  "depth": 0, "is_unit": False})
        edges: list[dict[str, Any]] = []
        for c, p, par in [(r["clause_id"], None, r["parent_id"]) for r in rows + containers]:
            if par is not None:
                edges.append({"src": par, "dst": c, "type": "contains", "provenance": "inferred", "raw": None})
        if infer:
            for c, p, t in zip(ids, paths, texts):
                for ref in find_refs(t):
                    hit = next((node_of[p[:d] + ref] for d in range(len(p) - 1, -1, -1)
                                if p[:d] + ref in node_of), None)
                    edges.append({"src": c, "dst": hit if hit != c else None, "type": "cites",
                                  "provenance": "inferred", "raw": " ".join(ref)})
            edges += infer_terms(ids, texts)
        units = pl.DataFrame(rows + containers, schema_overrides=UNIT_SCHEMA, infer_schema_length=None) \
            if rows or containers else pl.DataFrame(schema=UNIT_SCHEMA)
        return cls(units, pl.DataFrame(edges, schema=EDGE_SCHEMA), {"format": "clauses", "inferred": True})

    # ------------------------------------------------------------------ io

    def save(self, path: str | Path) -> Path:
        """Write units.parquet, edges.parquet and meta.json into a folder."""
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        self.units.write_parquet(p / "units.parquet")
        self.edges.write_parquet(p / "edges.parquet")
        (p / "meta.json").write_text(json.dumps(self.meta, indent=2, default=str), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "CorpusGraph":
        p = Path(path)
        meta = json.loads((p / "meta.json").read_text(encoding="utf-8")) if (p / "meta.json").exists() else {}
        return cls(pl.read_parquet(p / "units.parquet"), pl.read_parquet(p / "edges.parquet"), meta)

    def to_networkx(self):  # pragma: no cover - optional dependency
        try:
            import networkx as nx
        except ImportError as e:
            raise ImportError("CorpusGraph.to_networkx needs networkx: pip install networkx") from e
        G = nx.MultiDiGraph()
        for r in self.units.iter_rows(named=True):
            G.add_node(r["clause_id"], **r)
        for r in self.edges_of().iter_rows(named=True):
            G.add_edge(r["src"], r["dst"], key=r["type"], **r)
        return G


def infer_terms(ids: list[str], texts: list[str], provenance: str = "inferred",
                known: dict[str, str] | None = None) -> list[dict[str, Any]]:
    """``defines`` edges from ``"X" means`` sentences (plus any ``known`` term -> unit), and
    ``uses_term`` edges from every other unit whose words contain a defined term."""
    out: list[dict[str, Any]] = []
    defs: dict[str, str] = dict(known or {})
    for c, t in zip(ids, texts):
        m = _DEFINED.match(t or "")
        if m:
            term = normalize(m.group(1)).lower()
            if term not in defs:
                defs[term] = c
                out.append({"src": c, "dst": term_id(term), "type": "defines", "provenance": provenance,
                            "raw": m.group(1)})
    if not defs:
        return out
    pats = {term: re.compile(r"\b" + re.escape(term) + r"s?\b", re.I) for term in defs if len(term) > 2}
    for c, t in zip(ids, texts):
        for term, rx in pats.items():
            if defs[term] != c and rx.search(t or ""):
                out.append({"src": c, "dst": term_id(term), "type": "uses_term", "provenance": "inferred", "raw": term})
    return out


def _conform(df: pl.DataFrame, schema: dict[str, pl.DataType]) -> pl.DataFrame:
    """Add missing columns as nulls, cast, order."""
    cols = []
    for name, dtype in schema.items():
        if name in df.columns:
            cols.append(pl.col(name).cast(dtype, strict=False))
        elif name == "is_unit":
            cols.append(pl.lit(True, dtype).alias(name))
        elif name == "depth":
            cols.append(pl.lit(0, dtype).alias(name))
        elif name == "text":
            cols.append(pl.lit("", dtype).alias(name))
        else:
            cols.append(pl.lit(None, dtype).alias(name))
    out = df.select(cols) if df.height or df.columns else pl.DataFrame(schema=schema)
    if "text" in schema:
        out = out.with_columns(pl.col("text").fill_null(""))
    if "is_unit" in schema:
        out = out.with_columns(pl.col("is_unit").fill_null(True))
    return out


__all__ = ["CorpusGraph", "UNIT_SCHEMA", "EDGE_SCHEMA", "EDGE_TYPES", "ROLES", "infer_role", "infer_terms",
           "term_id"]
