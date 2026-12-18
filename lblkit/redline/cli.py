"""`lblkit redline OLD NEW` : clause-aligned redline and table of material changes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def register(subparsers) -> None:
    p = subparsers.add_parser(
        "redline",
        help="compare two versions of a document clause by clause and list material changes",
        description="Align two versions of a regulation, contract or policy clause by clause (robust to "
        "renumbering and moved text), then list material changes: obligations added or removed, "
        "shall/may shifts, thresholds, numbers, dates, scope and definitions. Inputs: PDF, DOCX, HTML, "
        "text, or a clause table (.csv/.jsonl/.parquet).",
    )
    p.add_argument("old", help="older version (file or clause table)")
    p.add_argument("new", help="newer version (file or clause table)")
    p.add_argument("-o", "--output", help="write the result JSON here (default: stdout)")
    p.add_argument("--html", help="also write a readable HTML redline")
    p.add_argument("--docx", help="also write a Word file with tracked changes and comments")
    p.add_argument("--table", help="also write the change table (.csv or .parquet)")
    p.add_argument("--min-severity", choices=["high", "medium", "low", "info"], default="info",
                   help="drop findings below this severity from the JSON and table")
    p.add_argument("--threshold", type=float, default=0.42, help="alignment similarity needed to pair two clauses")
    p.add_argument("--no-editorial", action="store_true", help="drop punctuation/case-only findings")
    p.add_argument("--no-renumbering", action="store_true", help="drop renumbering-only findings")
    p.add_argument("--old-id", help="document id for the old version (default: file stem)")
    p.add_argument("--new-id", help="document id for the new version (default: file stem)")
    p.add_argument("-q", "--quiet", action="store_true", help="no summary on stderr")
    p.set_defaults(func=run)


_SEV = ["high", "medium", "low", "info"]


def run(args: argparse.Namespace) -> int:
    from . import compare

    for src in (args.old, args.new):
        if not Path(src).exists():
            print(f"lblkit redline: no such file: {src}", file=sys.stderr)
            return 2
    res = compare(args.old, args.new, old_id=args.old_id, new_id=args.new_id, threshold=args.threshold,
                  include_editorial=not args.no_editorial, include_renumbering=not args.no_renumbering)
    if args.html:
        res.write_html(args.html)
    if args.docx:
        res.write_docx(args.docx)
    keep = set(_SEV[: _SEV.index(args.min_severity) + 1])
    if args.table:
        df = res.changes()
        df = df.filter(df["severity"].is_in(list(keep)))
        if getattr(args, "reasons_only", False):
            df = df.drop("score", "confidence")
        if args.table.endswith(".parquet"):
            df.write_parquet(args.table)
        else:
            df.write_csv(args.table)
    doc = res.to_dict()
    doc["findings"] = [f for f in doc["findings"] if f["severity"] in keep]
    doc["params"]["min_severity"] = args.min_severity
    text = json.dumps(doc, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    else:
        sys.stdout.write(text + "\n")
    if not args.quiet:
        s = res.summary
        cl = s.get("clauses", {})
        sev = s.get("by_severity", {})
        print(f"redline: {cl.get('modified', 0)} modified, {cl.get('added', 0)} added, {cl.get('deleted', 0)} deleted, "
              f"{cl.get('moved', 0)} moved; findings high {sev.get('high', 0)}, medium {sev.get('medium', 0)}, "
              f"low {sev.get('low', 0)}, info {sev.get('info', 0)}", file=sys.stderr)
        for w in res.warnings:
            print(f"warning: {w}", file=sys.stderr)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m lblkit.redline")
    sub = parser.add_subparsers(dest="command")
    register(sub)
    args = parser.parse_args(["redline", *(sys.argv[1:] if argv is None else argv)])
    return args.func(args)
