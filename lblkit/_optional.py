"""Optional dependencies: one place that knows which extra brings which module.

The base install is Polars + NumPy. Everything else is an extra, imported only where it is
used. `require()` gives the same clear error everywhere a missing extra is hit, and
`status()` is what `lblkit doctor` prints.
"""

from __future__ import annotations

import importlib
import importlib.util
from dataclasses import dataclass
from types import ModuleType

# extra name -> (import names it provides, what it is for)
EXTRAS: dict[str, tuple[tuple[str, ...], str]] = {
    "pdf": (("pypdf", "pdfplumber"), "PDF input (pdfplumber adds layout-aware paragraphs)"),
    "xml": (("defusedxml",), "hardened XML parsing for the readers (stdlib ElementTree works without it)"),
    "docx": (("docx",), "Word input and Word redlines with tracked changes"),
    "charts": (("altair",), "charts in HTML reports"),
    "judges": (("crowdkit",), "crowd-kit baselines next to lblkit.judges fusion"),
    "embeddings": (("sentence_transformers",), "learned text encoders (brings PyTorch)"),
    "rust": (("lblkit_ot_rs",), "compiled kernels for lblkit.ot (NumPy is used without it)"),
}


class MissingExtra(ImportError):
    """An optional dependency is not installed. The message names the pip command."""


def install_hint(extra: str) -> str:
    return f"pip install 'lblkit[{extra}]'"


def require(module: str, extra: str, feature: str | None = None) -> ModuleType:
    """Import `module` or raise MissingExtra saying which extra to install."""
    try:
        return importlib.import_module(module)
    except ImportError as e:
        what = feature or EXTRAS.get(extra, ((), extra))[1]
        raise MissingExtra(f"{what} needs the '{extra}' extra: {install_hint(extra)}") from e


def has(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


@dataclass(frozen=True)
class ExtraStatus:
    extra: str
    installed: bool
    missing: tuple[str, ...]
    purpose: str


def status() -> list[ExtraStatus]:
    out = []
    for extra, (mods, purpose) in EXTRAS.items():
        missing = tuple(m for m in mods if not has(m))
        out.append(ExtraStatus(extra, not missing, missing, purpose))
    return out
