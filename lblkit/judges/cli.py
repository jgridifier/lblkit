"""`lblkit judges detect|fuse VOTES`: judges that do not vote independently, and fused verdicts."""

from __future__ import annotations

import argparse
import json
import sys


def register(subparsers) -> None:
    p = subparsers.add_parser(
        "judges",
        help="find judges (agents, analysts) whose votes on links are not independent, and fuse verdicts",
        description="VOTES is a table (CSV/Parquet/JSONL) with item_id, judge_id, vote (1 approve, 0 reject), "
                    "optional is_decoy and truth columns.",
    )
    sub = p.add_subparsers(dest="judges_command", metavar="<detect|fuse>", required=True)

    d = sub.add_parser("detect", help="pairs of judges that agree more than independent judges would")
    d.add_argument("votes")
    d.add_argument("--methods", default="decoy,bvr,copy", help="comma list of decoy, bvr, copy, structure")
    d.add_argument("--alpha", type=float, default=0.1)
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("-o", "--output", help="write the pair table here (CSV/Parquet); default: print it")
    d.set_defaults(func=run_detect)

    f = sub.add_parser("fuse", help="dependence-aware Dawid-Skene: each detected group of judges counts once")
    f.add_argument("votes")
    f.add_argument("--strategy", default="joint")
    f.add_argument("--group", action="append", default=None, metavar="J1,J2",
                   help="a group of judges known to be dependent (repeatable); skips detection")
    f.add_argument("--alpha", type=float, default=0.1)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("-o", "--output", help="write per-item verdicts here (CSV/Parquet); default: print them")
    f.set_defaults(func=run_fuse)


def _read(path: str):
    """Votes table from CSV/TSV/JSONL/JSON/Parquet, with vote, truth and is_decoy typed."""
    from pathlib import Path

    import polars as pl

    from ..io import _read_table

    df = _read_table(Path(path))
    casts = [pl.col("vote").cast(pl.Int64)] if "vote" in df.columns else []
    if "truth" in df.columns:
        casts.append(pl.col("truth").cast(pl.Int64, strict=False))
    if "is_decoy" in df.columns and df.schema["is_decoy"] != pl.Boolean:
        casts.append(pl.col("is_decoy").cast(pl.String).str.to_lowercase().is_in(["1", "true", "yes", "t"]))
    return df.with_columns(casts)


def _write(df, path: str | None) -> None:
    if path is None:
        import polars as pl

        with pl.Config(tbl_rows=40, tbl_width_chars=160):
            print(df)
    elif path.endswith(".parquet"):
        df.write_parquet(path)
    else:
        df.write_csv(path)


def run_detect(args: argparse.Namespace) -> int:
    from .detect import detect

    pairs = detect(_read(args.votes), methods=tuple(m.strip() for m in args.methods.split(",") if m.strip()),
                   alpha=args.alpha, seed=args.seed)
    _write(pairs, args.output)
    return 0


def run_fuse(args: argparse.Namespace) -> int:
    from .fuse import fuse

    groups = [[j.strip() for j in g.split(",") if j.strip()] for g in args.group] if args.group else None
    res = fuse(_read(args.votes), strategy=args.strategy, groups=groups, alpha=args.alpha, seed=args.seed)
    _write(res.items, args.output)
    print(json.dumps({"groups": res.groups, "notes": res.notes}), file=sys.stderr)
    return 0
