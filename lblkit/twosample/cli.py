"""`lblkit twosample A B` : do two rulebooks cover the same ground, and where is one thinner?

Not wired into `lblkit` yet: adding it to cli.TOOL_MODULES is a shared-file change, proposed in
proposals/twosample-cli.md. Until then: python -m lblkit.twosample A B
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def register(subparsers) -> None:
    p = subparsers.add_parser(
        "twosample",
        help="test whether two corpora cover the same ground and show where one is thinner",
        description="Kernel two-sample test (MMD) with a two-sided witness, per-concept tests with BH and the "
        "ME test's test locations. Inputs: any document or clause table lblkit reads. Optional --tags-a/--tags-b: "
        "a CSV of clause_id,concept to test per shared concept instead of per cluster.",
    )
    _args(p)
    p.set_defaults(func=run)


def _args(p):
    p.add_argument("a", help="first corpus (file or clause table)")
    p.add_argument("b", help="second corpus (file or clause table)")
    p.add_argument("-o", "--output", help="write the result JSON here (default: stdout)")
    p.add_argument("--tags-a", help="CSV clause_id,concept for A")
    p.add_argument("--tags-b", help="CSV clause_id,concept for B")
    p.add_argument("--permutations", type=int, default=1000)
    p.add_argument("--base", action="store_true", help="the plain method: one-sided witness, no concept tests")
    p.add_argument("--blocked", action="store_true", help="also run the within-concept (blocked) test")
    p.add_argument("--no-me", action="store_true", help="skip the ME test")
    p.add_argument("--mapping", help="mapping CSV (source_id in A, target_id in B); with --align, fits a style map on it")
    p.add_argument("--align", choices=("cca", "procrustes", "shift"),
                   help="test in a space where mapped pairs line up, so drafting style stops reading as content")
    p.add_argument("--polarity", action="store_true", help="also tell 'shall' from 'shall not' and 'may' (look-alikes)")
    p.add_argument("--step-down", action="store_true", help="flag concepts one at a time, retesting the rest")
    p.add_argument("--embed", default="tfidf",
                   help="tfidf (default), lsa, or sentence-transformers[:model] (pip install \"lblkit[embeddings]\")")
    p.add_argument("--seed", type=int, default=0)


def _tags(path, ids):
    if not path:
        return None
    import polars as pl

    t = pl.read_csv(path)
    m = dict(zip(t["clause_id"].cast(str), t["concept"].cast(str)))
    return [m.get(i, "untagged") for i in ids]


def run(args: argparse.Namespace) -> int:
    from lblkit.io import load_corpus

    if args.align and not args.mapping:
        print("lblkit twosample: --align needs --mapping", file=sys.stderr)
        return 2
    for src in (args.a, args.b):
        if not Path(src).exists():
            print(f"lblkit twosample: no such file: {src}", file=sys.stderr)
            return 2
    A, B = load_corpus(args.a), load_corpus(args.b)
    try:
        res = _compare(args, A, B)
    except ImportError as e:  # an optional extra that is not installed
        print(f"lblkit twosample: {e}", file=sys.stderr)
        return 2
    return _report(args, res)


def _compare(args, A, B):
    from . import BASE, DEFAULT, compare

    o = BASE if args.base else DEFAULT
    return compare(A, B, a_name=Path(args.a).stem, b_name=Path(args.b).stem, options=o,
                  strata_a=_tags(args.tags_a, A["clause_id"].to_list()), strata_b=_tags(args.tags_b, B["clause_id"].to_list()),
                  permutations=args.permutations, blocked=args.blocked, me=not args.no_me, seed=args.seed,
                  mapping=args.mapping, align=args.align, polarity=args.polarity, step_down=args.step_down,
                  embed=args.embed)


def _report(args, res) -> int:
    if args.output:
        res.write(args.output)
    else:
        print(res.to_json())
    s = res.summary["mmd"]
    print(f"MMD p={s['p']:.3f} ({'differ' if s['reject'] else 'no difference found'}), "
          f"{res.summary['concepts_flagged']} concept(s) flagged, {len(res.findings)} finding(s)", file=sys.stderr)
    for w in res.warnings:
        print("note:", w, file=sys.stderr)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m lblkit.twosample")
    _args(p)
    return run(p.parse_args(argv))
