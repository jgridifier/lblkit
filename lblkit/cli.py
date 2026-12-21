"""`lblkit` command line.

Built-in subcommands: `split`, `graph`, `schema`, `methods`, `validate`, `doctor`, `pair natlog`,
`pair redline`, `quotes`, and for AI agents `mcp` (MCP server), `tools` (tool definitions) and
`call` (run one tool). Every command takes `--reasons-only` (no scores in the output).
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
import os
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


def _cmd_graph(args: argparse.Namespace) -> int:
    from .readers import formats, read

    if args.formats:
        print(json.dumps(formats(), indent=2))
        return 0
    if not args.input:
        print("lblkit graph: give a file or folder (or --formats)", file=sys.stderr)
        return 2
    g = read(args.input if len(args.input) > 1 else args.input[0], format=args.format, doc_id=args.doc_id)
    if args.output:
        g.save(args.output)
        print(f"graph -> {args.output}/ (units.parquet, edges.parquet, meta.json)", file=sys.stderr)
    print(json.dumps(g.summary(), indent=2))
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


def _text_arg(x: str) -> str:
    """A literal string, or @path to read it from a file."""
    return Path(x[1:]).read_text(encoding="utf-8") if x.startswith("@") else x


def _clauses_arg(x: str) -> list[str] | dict[str, str]:
    """Clauses from a JSON list / {id: text} object, or a text file with one clause per line."""
    p = Path(x)
    raw = p.read_text(encoding="utf-8") if p.exists() else x
    try:
        val = json.loads(raw)
        if isinstance(val, (list, dict)):
            return val
    except json.JSONDecodeError:
        pass
    return [ln.strip() for ln in raw.splitlines() if ln.strip()]


def _cmd_pair_natlog(args: argparse.Namespace) -> int:
    from .gaps.natlog import compare

    out = "reasons" if args.reasons_only else "full"
    r = compare(_text_arg(args.source), _text_arg(args.target), background=args.background, output=out)
    print(json.dumps(r, indent=2, ensure_ascii=False))
    return 0


def _cmd_pair_redline(args: argparse.Namespace) -> int:
    from .redline import compare

    res = compare(_clauses_arg(args.old), _clauses_arg(args.new), threshold=args.threshold)
    print(res.to_json())
    return 0


def _cmd_quotes(args: argparse.Namespace) -> int:
    from .quotes import resolve, to_mapping

    out = "reasons" if args.reasons_only else "full"
    rq = resolve(args.links, args.target, min_confidence=args.min_confidence, fuzzy=not args.no_fuzzy, output=out)
    tbl = to_mapping(rq) if args.mapping else rq
    if args.output:
        (tbl.write_parquet if args.output.endswith(".parquet") else tbl.write_csv)(args.output)
        found = rq["target_id"].is_not_null().sum()
        print(f"{found} of {rq.height} quotes found -> {args.output}", file=sys.stderr)
    else:
        print(tbl.write_csv(), end="")
    return 0


def _cmd_mcp(args: argparse.Namespace) -> int:
    from .agent.mcp import serve
    from .agent.tools import Workspace

    return serve(Workspace(args.root, confine=not args.allow_any_path))


def _cmd_describe(args: argparse.Namespace) -> int:
    from .agent import call

    a = ({"topic": args.topic} if args.topic else {}) | ({"tool": args.tool} if args.tool else {}) | ({"catalog": args.catalog} if args.catalog else {})
    out = call("describe", a)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 2 if out.get("schema") == "lblkit.error/v1" else 0


def _cmd_tools(args: argparse.Namespace) -> int:
    from .agent import tool_schemas

    # compact by default: these definitions go into a model's context (about 20 KB, against 36 KB indented)
    print(json.dumps(tool_schemas(args.format), indent=2 if args.pretty else None, ensure_ascii=False,
                     separators=None if args.pretty else (",", ":")))
    return 0


def _cmd_call(args: argparse.Namespace) -> int:
    from .agent import call
    from .agent.tools import Workspace

    raw = _text_arg(args.args) if args.args else "{}"
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as e:
        from .errors import LblkitError

        raise LblkitError(f"Arguments are not valid JSON: {e}.", code="bad_input",
                          hint="Give one JSON object, e.g. '{\"source\": \"eu.md\"}', or @file.json.") from e
    cache = None if args.no_cache else (os.environ.get("LBLKIT_CACHE_DIR") or Path.home() / ".cache" / "lblkit")
    out = call(args.tool, payload, workspace=Workspace(args.root, cache_dir=cache))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 2 if out.get("schema") == "lblkit.error/v1" else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lblkit", description="Line-by-line comparison tools.")
    parser.add_argument("--version", action="version", version=f"lblkit {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    p = sub.add_parser("split", help="split documents into clauses (JSONL/CSV/Parquet)")
    p.add_argument("input", nargs="+", help="PDF, DOCX, HTML, text, folder or clause table")
    p.add_argument("--doc-id", help="document id (default: file stem)")
    p.add_argument("-o", "--output", help="output .jsonl/.csv/.parquet (default: JSONL to stdout)")
    p.set_defaults(func=_cmd_split)

    p = sub.add_parser("graph", help="read documents into a corpus graph (tree, cross-references, terms, roles)")
    p.add_argument("input", nargs="*", help="files or folders (USLM, Akoma Ntoso, S1000D, DITA, Markdown, PDF, ...)")
    p.add_argument("--format", default=None, help="force a format (see --formats); default: detect")
    p.add_argument("--doc-id", default=None, help="document id for a single file")
    p.add_argument("-o", "--output", default=None, help="folder to save the graph in")
    p.add_argument("--formats", action="store_true", help="list the formats and where their structure comes from")
    p.set_defaults(func=_cmd_graph)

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

    p = sub.add_parser("pair", help="compare one pair of clauses given as plain text (no documents needed)")
    psub = p.add_subparsers(dest="pair_command", metavar="<check>")
    q = psub.add_parser("natlog", help="direction and conflict verdict for one linked pair: SOURCE TARGET (text or @file)")
    q.add_argument("source", help="source clause text, or @file")
    q.add_argument("target", help="target clause or quoted passage, or @file")
    q.add_argument("--background", help="clauses of your domain (document, clause table or saved background .json) "
                                         "so common words count for less")
    q.set_defaults(func=_cmd_pair_natlog)
    q = psub.add_parser("redline", help="material changes between two clause lists: OLD NEW "
                                        "(JSON list or {id: text}, or a file with one clause per line)")
    q.add_argument("old")
    q.add_argument("new")
    q.add_argument("--threshold", type=float, default=0.42)
    q.set_defaults(func=_cmd_pair_redline)

    p = sub.add_parser("quotes", help="find the clause each quoted passage comes from: LINKS TARGET")
    p.add_argument("links", help="CSV/JSON/Parquet with a source column and a quote column")
    p.add_argument("target", help="target corpus the quotes were taken from")
    p.add_argument("-o", "--output", help="write CSV or Parquet here (default: CSV to stdout)")
    p.add_argument("--mapping", action="store_true", help="write plain source_id,target_id links (found quotes only)")
    p.add_argument("--min-confidence", type=float, default=0.7, help="lowest fuzzy-match score to accept (default 0.7)")
    p.add_argument("--no-fuzzy", action="store_true", help="exact and punctuation-insensitive matches only")
    p.set_defaults(func=_cmd_quotes)

    p = sub.add_parser("mcp", help="run the MCP server on stdio (tools for AI agents; no extra dependencies)")
    p.add_argument("--root", default=None, help="folder that relative paths are read from (default: current directory)")
    p.add_argument("--allow-any-path", action="store_true", help="also read paths outside --root")
    p.set_defaults(func=_cmd_mcp, agent_command=True)

    p = sub.add_parser("describe", help="what lblkit's finding kinds mean, its workflows, catalogs and tools "
                                        "(the describe agent tool): describe [TOPIC] [--tool T] [--catalog C]")
    p.add_argument("topic", nargs="?", default=None,
                   help="kinds (default), workflows, outputs, methods, catalogs or tools")
    p.add_argument("--tool", default=None, help="with kinds: only the kinds this tool returns")
    p.add_argument("--catalog", default=None, help="with catalogs: one catalog's requirements")
    p.set_defaults(func=_cmd_describe, agent_command=True)

    p = sub.add_parser("tools", help="print the agent tool definitions (for function calling)")
    p.add_argument("--format", choices=("mcp", "anthropic", "openai"), default="mcp")
    p.add_argument("--pretty", action="store_true", help="indent the JSON for reading")
    p.set_defaults(func=_cmd_tools, agent_command=True)

    p = sub.add_parser("call", help="run one agent tool with JSON arguments: TOOL '{...}' (or @args.json)")
    p.add_argument("tool", help="tool name (see `lblkit tools`)")
    p.add_argument("args", nargs="?", default=None, help="JSON object of arguments, or @file")
    p.add_argument("--root", default=None, help="folder that relative paths are read from")
    p.add_argument("--no-cache", action="store_true",
                   help="do not keep audits in LBLKIT_CACHE_DIR (default ~/.cache/lblkit) between calls")
    p.set_defaults(func=_cmd_call, agent_command=True)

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
    # every command takes --reasons-only: verdicts and plain reasons, no scores
    def _add_reasons(sp: argparse._SubParsersAction) -> None:
        for name, cmd in sp.choices.items():
            nested = [a for a in cmd._actions if isinstance(a, argparse._SubParsersAction)]
            for n in nested:
                _add_reasons(n)
            if cmd.get_default("agent_command"):
                continue
            if not nested and not any(o == "--reasons-only" for a in cmd._actions for o in a.option_strings):
                cmd.add_argument("--reasons-only", action="store_true",
                                 help="verdicts and plain-language reasons only; no scores, probabilities or similarity numbers")

    _add_reasons(sub)

    # and --compact / --limit: findings without evidence, at most N of them (for agents)
    def _add_agent_flags(sp: argparse._SubParsersAction) -> None:
        for name, cmd in sp.choices.items():
            nested = [a for a in cmd._actions if isinstance(a, argparse._SubParsersAction)]
            for n in nested:
                _add_agent_flags(n)
            if cmd.get_default("agent_command"):
                continue
            opts = {o for a in cmd._actions for o in a.option_strings}
            if not nested and "--compact" not in opts:
                cmd.add_argument("--compact", action="store_true",
                                 help="findings without evidence, sized for an AI agent's context")
            if not nested and "--limit" not in opts:
                cmd.add_argument("--limit", type=int, default=None, metavar="N",
                                 help="at most N findings, an even share per kind first; the summary still counts all")

    _add_agent_flags(sub)
    if skipped:
        parser.epilog = "Tools not loaded: " + "; ".join(skipped)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 2
    from . import schema
    from ._optional import MissingExtra

    from .errors import error_doc, exit_code

    before, before_limit = schema.DEFAULT_OUTPUT, schema.DEFAULT_LIMIT
    if getattr(args, "compact", False):
        schema.DEFAULT_OUTPUT = "compact"
        from .agent.guide import install

        install()  # compact findings carry `next`: the follow-up tool calls
    if getattr(args, "reasons_only", False):
        schema.DEFAULT_OUTPUT = "reasons"
    if getattr(args, "limit", None) is not None:
        schema.DEFAULT_LIMIT = args.limit
    try:
        return int(args.func(args) or 0)
    except BrokenPipeError:  # `lblkit split ... | head`: the reader stopped, that is fine
        try:
            sys.stdout = open(os.devnull, "w")  # noqa: SIM115
        except OSError:
            pass
        return 0
    except KeyboardInterrupt:
        return 130
    except Exception as e:  # noqa: BLE001  one clear error, never a traceback
        if os.environ.get("LBLKIT_DEBUG"):
            raise
        doc = error_doc(e)
        err = doc["error"]
        print(f"lblkit: {err['message']}" + (f"\n  hint: {err['hint']}" if err.get("hint") else ""), file=sys.stderr)
        if _json_errors():
            print(json.dumps(doc, indent=2, ensure_ascii=False))
        return exit_code(e) if not isinstance(e, MissingExtra) else 3
    finally:
        schema.DEFAULT_OUTPUT, schema.DEFAULT_LIMIT = before, before_limit


def _json_errors() -> bool:
    """Errors also go to stdout as lblkit.error/v1 JSON when a program reads the output
    (stdout is not a terminal). LBLKIT_JSON_ERRORS=1/0 forces it on or off."""
    flag = os.environ.get("LBLKIT_JSON_ERRORS")
    if flag is not None:
        return flag not in ("0", "", "false", "no")
    try:
        return not sys.stdout.isatty()
    except (AttributeError, ValueError):
        return True


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
