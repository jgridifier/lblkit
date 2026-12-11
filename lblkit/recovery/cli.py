"""`lblkit recovery compare|check|align|catalogs ...`"""

from __future__ import annotations

import argparse
import sys


def register(subparsers) -> None:
    p = subparsers.add_parser(
        "recovery",
        help="compare recovery/resolution plans and check them against requirements",
        description="Compare two recovery or resolution plans (or two versions of one) section by section, "
        "list what changed, and check plans against a requirement catalog.",
    )
    sub = p.add_subparsers(dest="recovery_cmd", metavar="<action>")

    c = sub.add_parser("compare", help="differences between plan A and plan B (+ optional requirements checklist)")
    c.add_argument("plan_a")
    c.add_argument("plan_b")
    c.add_argument("-r", "--requirements", help="catalog id/alias, JSON file, or ids joined with '+' (see `lblkit recovery catalogs`)")
    c.add_argument("-o", "--output", help="write result JSON here (default: stdout)")
    c.add_argument("--table", help="also write the findings table (.csv or .parquet)")
    c.add_argument("--alignment", help="also write the section alignment table (.csv or .parquet)")
    c.add_argument("--report", help="also write a readable HTML report")
    c.add_argument("--min-severity", choices=["high", "medium", "low", "info"], default="info")
    c.add_argument("--no-text", action="store_true", help="skip sentence-level differences")
    c.add_argument("--align-threshold", type=float, default=0.22)
    c.set_defaults(func=run_compare)

    k = sub.add_parser("check", help="requirements checklist for one plan")
    k.add_argument("plan")
    k.add_argument("-r", "--requirements", required=True)
    k.add_argument("-o", "--output")
    k.add_argument("--table", help="also write the checklist table (.csv or .parquet)")
    k.add_argument("--report", help="also write a readable HTML report")
    k.set_defaults(func=run_check)

    a = sub.add_parser("align", help="section alignment table only")
    a.add_argument("plan_a")
    a.add_argument("plan_b")
    a.add_argument("-o", "--output", help=".csv or .parquet (default: CSV to stdout)")
    a.set_defaults(func=run_align)

    g = sub.add_parser("catalogs", help="list the built-in requirement catalogs")
    g.set_defaults(func=run_catalogs)
    p.set_defaults(func=lambda args: (p.print_help(), 2)[1])


def _write_table(df, path: str) -> None:
    if path.endswith(".parquet"):
        df.write_parquet(path)
    else:
        df.write_csv(path)


def _emit(res, args) -> None:
    from ..schema import SEVERITIES

    keep = SEVERITIES[: SEVERITIES.index(getattr(args, "min_severity", "info")) + 1]
    res.findings = [f for f in res.findings if f.severity in keep]
    for k in ("findings", "by_kind", "by_severity"):
        res.summary.pop(k, None)
    res.finalize()
    if args.output:
        res.write(args.output)
        print(f"{len(res.findings)} findings -> {args.output}", file=sys.stderr)
    else:
        print(res.to_json())


def run_compare(args: argparse.Namespace) -> int:
    from . import align, compare, tables
    from .report import html_report

    res = compare(args.plan_a, args.plan_b, requirements=args.requirements, include_text=not args.no_text,
                  align_threshold=args.align_threshold)
    if args.report:
        html_report(res, args.report)
    _emit(res, args)
    if args.table:
        _write_table(tables(res)["findings"], args.table)
    if args.alignment:
        _write_table(align(args.plan_a, args.plan_b, threshold=args.align_threshold), args.alignment)
    return 0


def run_check(args: argparse.Namespace) -> int:
    from . import check, tables
    from .report import html_report

    res = check(args.plan, args.requirements)
    if args.report:
        html_report(res, args.report)
    _emit(res, args)
    if args.table:
        _write_table(tables(res)["checklist"], args.table)
    return 0


def run_align(args: argparse.Namespace) -> int:
    from . import align

    df = align(args.plan_a, args.plan_b)
    if args.output:
        _write_table(df, args.output)
    else:
        sys.stdout.write(df.write_csv())
    return 0


def run_catalogs(args: argparse.Namespace) -> int:
    from .catalogs import ALIASES, list_catalogs

    inv = {v: k for k, v in ALIASES.items()}
    for c in list_catalogs():
        alias = f" (alias {inv[c['id']]})" if c["id"] in inv else ""
        print(f"{c['id']}{alias}: {c['title']} [{c['n']} requirements] - {c['source']}")
    return 0
