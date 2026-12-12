"""Method registry: how a new method plugs into lblkit.

A method is **one module** that defines ``METHOD = Method(...)``. lblkit finds it in two places:

1. a module inside ``lblkit/methods/`` (built-ins and methods contributed to this repo), and
2. any installed package that declares an entry point in the ``lblkit.methods`` group::

       [project.entry-points."lblkit.methods"]
       my_method = "my_package.my_method"

The ``kind`` fixes the function signature, which is what lets the eval suite score any method of
that kind without new code (``python -m eval.suite.score <name>``). See ``KINDS`` below and
MODULES.md for the full contract.
"""

from __future__ import annotations

import importlib
import pkgutil
import sys
from dataclasses import dataclass, field
from typing import Any, Callable

KINDS: dict[str, str] = {
    "similarity": (
        "fn(a: list[str], b: list[str]) -> numpy array of shape (len(a), len(b)); higher = more alike. "
        "Scored on retrieve (hit@1, hit@3, recall@10) and verify (AUC of 1 - similarity). "
        "Usable directly as lblkit.gaps.audit(similarity=fn)."
    ),
    "calibrator": (
        "fn() -> object with fit(scores, labels) -> self and predict(scores) -> (p, lo, hi) arrays in [0, 1]; "
        "labels are 1 for a wrong link. Scored on verify T5: fitted on one corpus pair, ECE on another, "
        "and the in-domain contrast. Optional: adapt(link_scores, decoy_scores) -> self, called on the "
        "pair being scored before predict, with decoy links (known wrong) scored the same way "
        "(lblkit.calib.scores_and_decoys); a calibrator with adapt may ignore fit's labels."
    ),
    "link_scorer": (
        "fn(src: pl.DataFrame, tgt: pl.DataFrame, mapping: pl.DataFrame[source_id, target_id]) -> "
        "pl.DataFrame[source_id, target_id, score]; higher = more likely a wrong link. "
        "Scored on verify (AUC on every tier)."
    ),
    "other": "any callable; listed and documented, but the eval suite has no generic hook for it yet.",
}

STATUSES = ("default", "experimental", "baseline")


@dataclass(frozen=True)
class Method:
    """One pluggable method.

    name       unique snake_case id, also the eval score file name (eval/scores/<name>.json)
    kind       one of KINDS
    fn         the callable, with the signature KINDS[kind] describes
    summary    one plain sentence: what it does, checkable by a reviewer
    reference  where it comes from (paper, book, standard), or "" for an in-house method
    status     "default" (what lblkit uses out of the box), "experimental" or "baseline"
    intuition  two or three sentences for the docs page, picture first, no formulas
    tags       free labels, e.g. ("lexical", "no-training")
    """

    name: str
    kind: str
    fn: Callable[..., Any]
    summary: str
    reference: str = ""
    status: str = "experimental"
    intuition: str = ""
    tags: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"{self.name}: kind must be one of {sorted(KINDS)}, not {self.kind!r}")
        if self.status not in STATUSES:
            raise ValueError(f"{self.name}: status must be one of {STATUSES}, not {self.status!r}")
        if not self.name.isidentifier() or self.name.lower() != self.name:
            raise ValueError(f"{self.name!r}: name must be a lower-case Python identifier")


_REGISTRY: dict[str, Method] = {}
_ERRORS: dict[str, str] = {}
_LOADED = False


def register(method: Method, *, replace: bool = False) -> Method:
    """Add a method at runtime (tests, notebooks). Modules normally just define METHOD."""
    if method.name in _REGISTRY and not replace and _REGISTRY[method.name] is not method:
        raise ValueError(f"a method named {method.name!r} is already registered")
    _REGISTRY[method.name] = method
    return method


def _load_module(modname: str) -> None:
    try:
        mod = importlib.import_module(modname)
    except Exception as e:  # one broken method never takes the others down
        _ERRORS[modname] = f"{type(e).__name__}: {e}"
        return
    m = getattr(mod, "METHOD", None)
    if isinstance(m, Method):
        try:
            register(m)
        except ValueError as e:
            _ERRORS[modname] = str(e)


def _discover() -> None:
    global _LOADED
    if _LOADED:
        return
    _LOADED = True
    for info in pkgutil.iter_modules(__path__, prefix=__name__ + "."):
        if not info.name.rsplit(".", 1)[-1].startswith("_"):
            _load_module(info.name)
    if sys.version_info >= (3, 10):
        from importlib.metadata import entry_points

        for ep in entry_points(group="lblkit.methods"):
            _load_module(ep.value.split(":")[0])


def get(name: str) -> Method:
    _discover()
    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError(f"no method named {name!r}; known: {', '.join(sorted(_REGISTRY))}") from None


def methods(kind: str | None = None, status: str | None = None) -> list[Method]:
    """Registered methods, sorted by kind then name, optionally filtered."""
    _discover()
    out = [m for m in _REGISTRY.values() if (kind is None or m.kind == kind) and (status is None or m.status == status)]
    return sorted(out, key=lambda m: (m.kind, m.name))


def load_errors() -> dict[str, str]:
    """Modules that failed to load, with the error (shown by `lblkit methods`)."""
    _discover()
    return dict(_ERRORS)


__all__ = ["KINDS", "STATUSES", "Method", "register", "get", "methods", "load_errors"]
