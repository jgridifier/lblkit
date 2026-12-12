"""`lblkit` command line.

Built-in subcommands: `split`, `schema`, `methods`, `validate`, `doctor`.
Tool subcommands are plugged in by modules: any module listed in TOOL_MODULES (or
registered under the "lblkit.commands" entry-point group) that exposes

    def register(subparsers) -> None

gets to add its own subparser. The subparser must set `func=<callable(args) -> int>`.
A module that fails to import is skipped with a note in `lblkit --help`, so one broken
tool never takes the others down.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

from . import __version__

# One entry per tool; the order is the order in `lblkit --help`.
TOOL_MODULES = [
    "lblkit.gaps.cli",
    "lblkit.calib.cli",
    "lblkit.ot.cli",
    "lblkit.twosample.cli",
    "lblkit.redline.cli",
    "lblkit.recovery.cli",
    "lblkit.judges.cli",
]


def _cmd_split(args: argparse.Namespace) -> int:
    from .io import load_corpus, write_clauses

    df = load_corpus(args.input if len(args.input) > 1 else args.input[0], doc_id=args.doc_id)
    if args.output:
        write_clauses(df, args.output)
        print(f"{df.height} clauses -> {args.output}", file=sys.stderr)
    else:
        for row in df.iter_rows(named=True):
            print(json.dumps(row, ensure_ascii=False))
    return 0


def _cmd_schema(args: argparse.Namespace) -> int:
    from .schema import json_schema

    print(json.dumps(json_schema(), indent=2))
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    from .schema import validate

    doc = json.loads(Path(args.result).read_text(encoding="utf-8"))
    problems = validate(doc)
    for p in problems:
        print(p)
    print("ok" if not problems else f"{len(problems)} problem(s)", file=sys.stderr)
    return 0 if not problems else 1


def _cmd_methods(args: argparse.Namespace) -> int:
    from .methods import load_errors, methods

    ms = methods(kind=args.kind)
    if args.json:
        print(json.dumps([{"name": m.name, "kind": m.kind, "status": m.status, "summary": m.summary,
                           "reference": m.reference, "tags": list(m.tags)} for m in ms], indent=1))
    else:
        for m in ms:
            print(f"{m.name:<22} {m.kind:<12} {m.status:<13} {m.summary}")
    for mod, err in load_errors().items():
        print(f"(could not load {mod}: {err})", file=sys.stderr)
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    """What is installed: version, optional extras, OT backend, methods that failed to load."""
    import platform

    from ._optional import install_hint, status
    from .methods import load_errors, methods

    print(f"lblkit {__version__} on Python {platform.python_version()} ({platform.system()} {platform.machine()})")
    print("optional extras:")
    for st in status():
        mark = "yes" if st.installed else "no "
        hint = "" if st.installed else f"   -> {install_hint(st.extra)}"
        print(f"  {st.extra:<11} {mark}  {st.purpose}{hint}")
    try:
        from .ot import backend

        print(f"ot backend: {backend.name()}")
    except Exception as e:  # noqa: BLE001
        print(f"ot backend: unavailable ({e})")
    print(f"methods registered: {len(methods())}")
    errs = load_errors()
    for mod, err in errs.items():
        print(f"  could not load {mod}: {err}")
    return 1 if errs else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lblkit", description="Line-by-line comparison tools.")
    parser.add_argument("--version", action="version", version=f"lblkit {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    p = sub.add_parser("split", help="split documents into clauses (JSONL/CSV/Parquet)")
    p.add_argument("input", nargs="+", help="PDF, DOCX, HTML, text, folder or clause table")
    p.add_argument("--doc-id", help="document id (default: file stem)")
    p.add_argument("-o", "--output", help="output .jsonl/.csv/.parquet (default: JSONL to stdout)")
    p.set_defaults(func=_cmd_split)

    p = sub.add_parser("schema", help="print the JSON Schema of tool results")
    p.set_defaults(func=_cmd_schema)

    p = sub.add_parser("methods", help="list pluggable methods (similarity, calibrators, link scorers)")
    p.add_argument("--kind", help="only this kind")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_methods)

    p = sub.add_parser("validate", help="check a result JSON against the shared schema")
    p.add_argument("result")
    p.set_defaults(func=_cmd_validate)

    p = sub.add_parser("doctor", help="show the version, which optional extras are installed and the OT backend")
    p.set_defaults(func=_cmd_doctor)

    skipped: list[str] = []
    for name in TOOL_MODULES:
        try:
            mod = importlib.import_module(name)
        except ModuleNotFoundError as e:
            if e.name and name.startswith(e.name):  # module simply not there yet
                continue
            skipped.append(f"{name}: {e}")
            continue
        except Exception as e:  # noqa: BLE001
            skipped.append(f"{name}: {e}")
            continue
        if hasattr(mod, "register"):
            mod.register(sub)
    try:
        from importlib.metadata import entry_points

        for ep in entry_points(group="lblkit.commands"):
            try:
                ep.load()(sub)
            except Exception as e:  # noqa: BLE001
                skipped.append(f"{ep.name}: {e}")
    except Exception:  # noqa: BLE001
        pass
    if skipped:
        parser.epilog = "Tools not loaded: " + "; ".join(skipped)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 2
    from ._optional import MissingExtra

    try:
        return int(args.func(args) or 0)
    except MissingExtra as e:  # a clear one-line fix, not a traceback
        print(f"lblkit: {e}", file=sys.stderr)
        return 3


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
