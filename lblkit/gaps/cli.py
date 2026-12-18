"""`lblkit gaps SOURCE TARGET MAPPING [options]`"""

from __future__ import annotations

import argparse
import sys

from .core import ALL_CHECKS


def register(subparsers) -> None:
    p = subparsers.add_parser(
        "gaps",
        help="audit a mapping: uncovered clauses, weak links, conflicts, direction",
        description="Audit an existing mapping between two corpora and write findings as JSON.",
    )
    p.add_argument("source", help="source corpus (requirements): PDF, DOCX, HTML, text, folder or clause table")
    p.add_argument("target", help="target corpus (what should cover the source)")
    p.add_argument("mapping", help="CSV/JSON/Parquet links with source and target columns (+ score, label)")
    p.add_argument("-o", "--output", help="write result JSON here (default: stdout)")
    p.add_argument("--links-out", help="also write the per-link feature table (CSV or Parquet)")
    p.add_argument("--labelled", help="links with a known verdict (source_id, target_id, correct) to calibrate weak-link scores")
    p.add_argument("--reverse", help="target -> source mapping for the round-trip check")
    p.add_argument("--via", nargs=2, metavar=("SOURCE_TO_MIDDLE", "MIDDLE_TO_TARGET"), help="mappings for the triangle check")
    p.add_argument("--checks", default=",".join(ALL_CHECKS), help=f"comma list, default all: {','.join(ALL_CHECKS)}")
    p.add_argument("--orphans", action="store_true", help="also list target clauses nothing maps to")
    p.add_argument("--alpha", type=float, default=0.1, help="false discovery rate for gap and weak-link flags (default 0.1)")
    p.add_argument("--weak-threshold", type=float, default=0.6)
    p.add_argument("--partial-threshold", type=float, default=0.5)
    p.add_argument("--direction", choices=["all", "issues", "none"], default="issues")
    p.add_argument("--min-severity", choices=["high", "medium", "low", "info"], default="info")
    p.add_argument("--table", action="store_true", help="print a readable table instead of JSON")
    p.set_defaults(func=run)


def run(args: argparse.Namespace) -> int:
    from ..schema import SEVERITIES
    from .core import audit

    res = audit(
        args.source,
        args.target,
        args.mapping,
        labelled=args.labelled,
        reverse=args.reverse,
        via=tuple(args.via) if args.via else None,
        checks=[c.strip() for c in args.checks.split(",") if c.strip()],
        orphans=args.orphans,
        alpha=args.alpha,
        weak_threshold=args.weak_threshold,
        partial_threshold=args.partial_threshold,
        direction=args.direction,
    )
    keep = SEVERITIES[: SEVERITIES.index(args.min_severity) + 1]
    res.findings = [f for f in res.findings if f.severity in keep]
    res.summary.pop("findings", None)
    res.summary.pop("by_kind", None)
    res.summary.pop("by_severity", None)
    res.finalize()
    if args.links_out:
        lt = res.link_table  # type: ignore[attr-defined]
        (lt.write_parquet if args.links_out.endswith(".parquet") else lt.write_csv)(args.links_out)
    if args.table:
        import polars as pl

        with pl.Config(tbl_rows=60, fmt_str_lengths=90, tbl_width_chars=200):
            tf = res.to_frame(output="reasons" if args.reasons_only else None)
            print(tf.select(*[c for c in ("severity", "kind", "score", "source", "target", "reason") if c in tf.columns]))
    elif args.output:
        res.write(args.output)
        print(f"{len(res.findings)} findings -> {args.output}", file=sys.stderr)
    else:
        print(res.to_json())
    return 0
