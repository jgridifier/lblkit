"""Errors an agent can act on.

Every error lblkit raises on purpose is an `LblkitError`: a stable `code`, a one-sentence
`message`, a `hint` that says what to change, and `details` (JSON-serialisable). The CLI prints
`error_doc(exc)` as JSON on stdout when its output goes to a program, so a calling agent reads
the same shape whatever went wrong:

    {"schema": "lblkit.error/v1",
     "error": {"code": "ids_not_found", "message": "...", "hint": "...", "details": {...}}}

`LblkitError` subclasses `ValueError`, so code that caught `ValueError` before still works.

Codes (stable; new ones may be added):

    input_not_found      a path does not exist
    bad_input            a file or argument could not be read or has the wrong shape
    bad_mapping          the mapping has no usable source/target columns
    ids_not_found        no link in the mapping names clause ids that exist in the corpora
    missing_extra        an optional dependency is not installed (hint gives the pip command)
    unknown_tool         an agent asked for a tool that does not exist
    internal_error       anything else (a bug: please report it with the details)
"""

from __future__ import annotations

from typing import Any

ERROR_SCHEMA = "lblkit.error/v1"

EXIT_INPUT = 2
EXIT_MISSING_EXTRA = 3
EXIT_INTERNAL = 1


class LblkitError(ValueError):
    """An error with a stable code and a hint that says what to change."""

    code = "bad_input"

    def __init__(self, message: str, *, hint: str | None = None, code: str | None = None,
                 details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint
        if code:
            self.code = code
        self.details = details or {}

    def __str__(self) -> str:
        return self.message + (f" {self.hint}" if self.hint else "")

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.hint:
            d["hint"] = self.hint
        if self.details:
            d["details"] = self.details
        return d


class IdMismatch(LblkitError):
    code = "ids_not_found"


def error_doc(exc: BaseException) -> dict[str, Any]:
    """Any exception as the lblkit.error/v1 document (never raises)."""
    from ._optional import MissingExtra

    if isinstance(exc, LblkitError):
        err = exc.to_dict()
    elif isinstance(exc, MissingExtra):
        msg = str(exc)
        hint = msg[msg.find("pip install"):] if "pip install" in msg else None
        err = {"code": "missing_extra", "message": msg.split(":")[0] if hint else msg}
        if hint:
            err["hint"] = f"Run: {hint.rstrip('.')}"
    elif isinstance(exc, FileNotFoundError):
        name = getattr(exc, "filename", None) or str(exc)
        err = {"code": "input_not_found", "message": f"No such file or folder: {name}",
               "hint": "Check the path; relative paths are read from the current directory."}
    elif isinstance(exc, (ValueError, KeyError, TypeError)):
        err = {"code": "bad_input", "message": str(exc) or type(exc).__name__}
    else:
        err = {"code": "internal_error", "message": f"{type(exc).__name__}: {exc}",
               "hint": "This is a bug in lblkit; please report it with the command you ran."}
    return {"schema": ERROR_SCHEMA, "error": err}


def exit_code(exc: BaseException) -> int:
    from ._optional import MissingExtra

    if isinstance(exc, MissingExtra):
        return EXIT_MISSING_EXTRA
    if isinstance(exc, (LblkitError, FileNotFoundError, ValueError, KeyError, TypeError)):
        return EXIT_INPUT
    return EXIT_INTERNAL


__all__ = ["ERROR_SCHEMA", "LblkitError", "IdMismatch", "error_doc", "exit_code"]
