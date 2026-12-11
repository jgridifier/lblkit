"""lblkit: line-by-line comparison tools for regulation, policy and code.

Modules
    lblkit.io        load PDF / DOCX / HTML / text / tables into one clause table
    lblkit.schema    the shared JSON result format (Result, Finding)
    lblkit.gaps      audit an existing mapping: gaps, weak links, conflicts, direction
    lblkit.redline   redlines and change extraction between document versions
    lblkit.recovery  recovery plan comparison

Every tool has a plain function API that returns a `Result` and a CLI subcommand
(`lblkit <tool> ...`) that writes the same Result as JSON.
"""

__version__ = "0.1.0"

from .io import load_corpus, load_mapping, split_text  # noqa: E402
from .schema import Finding, Result, validate  # noqa: E402

__all__ = [
    "__version__",
    "load_corpus",
    "load_mapping",
    "split_text",
    "Finding",
    "Result",
    "validate",
]
