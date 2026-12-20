"""lblkit: line-by-line comparison tools for regulation, policy and code.

One clause table (`lblkit.io`), one result format (`lblkit.schema`), one CLI (`lblkit`).
Each tool is a subpackage with a plain function that returns a `Result`, and a CLI
subcommand that writes the same Result as JSON:

    tool        function                                   CLI
    gaps        lblkit.gaps.audit(source, target, mapping)    lblkit gaps
    calib       lblkit.calib.calibrate(source, target, mapping)  lblkit calib
    ot          lblkit.ot.align(source, target, mapping=None)    lblkit ot
    twosample   lblkit.twosample.compare(a, b)                   lblkit twosample
    redline     lblkit.redline.compare(old, new)                 lblkit redline
    recovery    lblkit.recovery.compare(old, new) / check(plan)  lblkit recovery
    judges      lblkit.judges.detect(votes) / fuse(votes)        lblkit judges

One pair at a time, plain text in, no documents to load:

    lblkit.natlog.compare(source_text, quote_text)           lblkit pair natlog
    lblkit.redline.compare([old clauses], [new clauses])     lblkit pair redline
    lblkit.quotes.locate(quote, corpus) / resolve(links, corpus)  lblkit quotes

Any corpus as a graph (tree, cross-references, defined terms, roles), from markup where the
format has it (USLM, Akoma Ntoso, S1000D, DITA, Markdown) and inferred otherwise:

    g = lblkit.readers.read(path)  ->  CorpusGraph;  g.clauses() feeds every tool above
    lblkit graph PATH [--out DIR]

Any result in reasons-only form (verdicts and plain reasons, no scores):
    result.to_json(output="reasons"), natlog.compare(..., output="reasons"), CLI --reasons-only

Subpackages load on first use (`import lblkit; lblkit.gaps.audit(...)`), so the base
import stays light. Optional extras are listed by `lblkit doctor`.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

__version__ = "0.1.0"

from ._optional import MissingExtra  # noqa: E402
from .io import load_corpus, load_mapping, split_text  # noqa: E402
from .schema import Finding, Result, validate  # noqa: E402

TOOLS = ("gaps", "calib", "ot", "twosample", "redline", "recovery", "judges")
_LAZY = set(TOOLS) | {"methods", "io", "schema", "quotes", "lexicon", "natlog", "graph", "readers"}
_ALIAS = {"natlog": ".gaps.natlog"}

if TYPE_CHECKING:  # pragma: no cover
    from . import calib, gaps, graph, judges, lexicon, methods, ot, quotes, readers, recovery, redline, twosample  # noqa: F401
    from .gaps import natlog  # noqa: F401


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        mod = importlib.import_module(_ALIAS.get(name, f".{name}"), __name__)
        globals()[name] = mod
        return mod
    raise AttributeError(f"module 'lblkit' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | _LAZY)


__all__ = [
    "__version__",
    "TOOLS",
    "MissingExtra",
    "load_corpus",
    "load_mapping",
    "split_text",
    "Finding",
    "Result",
    "validate",
]
