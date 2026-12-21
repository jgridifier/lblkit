"""`lblkit calib SOURCE TARGET MAPPING`: label-free P(link is wrong) for each link."""

from __future__ import annotations

import argparse
import sys


def register(subparsers) -> None:
    p = subparsers.add_parser(
        "calib",
        help="label-free probability that each link in a mapping is wrong (decoy two-groups)",
        description="Score each link of an existing mapping with P(wrong), calibrated on decoy links "
                    "made in this corpus pair, so no labels are needed. Writes a Result JSON.",
    )
    p.add_argument("source", help="source corpus: PDF, DOCX, HTML, text, folder or clause table")
    p.add_argument("target", help="target corpus")
    p.add_argument("mapping", help="CSV/JSON/Parquet links with source and target columns")
    p.add_argument("--labelled", help="optional checked links (source_id, target_id, correct)")
    p.add_argument("--decoys", default="random", choices=["random", "near", "mixed"], help="kind of decoy links")
    p.add_argument("--confirm-against", default="near", choices=["random", "near", "mixed"],
                   help="decoys the 'confirmed right' test compares each link with (default: look-alikes)")
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--alpha", type=float, default=0.1, help="error rate for 'confirmed right' calls")
    p.add_argument("--no-context", action="store_true", help="turn off the mapping-context check")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("-o", "--output", help="write result JSON here (default: stdout)")
    p.set_defaults(func=run)


def run(args: argparse.Namespace) -> int:
    from .api import calibrate

    res = calibrate(args.source, args.target, args.mapping, labelled=args.labelled, kind=args.decoys,
                    confirm_against=args.confirm_against, rounds=args.rounds, alpha=args.alpha, context=not args.no_context, seed=args.seed)
    if args.output:
        res.write(args.output)
        print(f"{len(res.findings)} links scored -> {args.output}", file=sys.stderr)
    else:
        print(res.to_json())
    return 0
