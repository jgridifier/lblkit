"""`lblkit ot SOURCE TARGET [-m MAPPING]`: align two corpora by optimal transport."""

from __future__ import annotations

import argparse
import sys


def register(sub) -> None:
    p = sub.add_parser("ot", help="align two corpora by partial/unbalanced optimal transport; gaps on both sides")
    p.add_argument("source")
    p.add_argument("target")
    p.add_argument("-m", "--mapping", help="existing links (source_id, target_id) to score and calibrate on")
    p.add_argument("--mode", default="unbalanced", choices=["unbalanced", "partial", "balanced"])
    p.add_argument("--marginals", default=None, choices=["uniform", "breadth"],
                   help="default: breadth when a mapping is given, else uniform")
    p.add_argument("--mask", default=None, choices=["cocluster"])
    p.add_argument("--structure", type=float, default=0.0, help="fused Gromov-Wasserstein weight (0 = off)")
    p.add_argument("--topk", type=int, default=None, help="solve on each clause's k cheapest pairs only")
    p.add_argument("--eps", type=float, default=None)
    p.add_argument("--tau", type=float, default=None)
    p.add_argument("--mass", type=float, default=None, help="partial: share of mass that must move")
    p.add_argument("--alpha", type=float, default=0.1, help="false-discovery target for likely-gap calls")
    p.add_argument("--backend", default="auto", choices=["auto", "rust", "numpy"])
    p.add_argument("-o", "--output")
    p.set_defaults(func=run)


def run(args: argparse.Namespace) -> int:
    from . import OTConfig, align

    cfg = OTConfig(mode=args.mode, mask=args.mask, structure=args.structure, topk=args.topk, backend=args.backend,
                   marginals=args.marginals or ("breadth" if args.mapping else "uniform"))
    for k in ("eps", "tau", "mass"):
        if getattr(args, k) is not None:
            setattr(cfg, k, getattr(args, k))
    res = align(args.source, args.target, args.mapping, cfg, alpha=args.alpha, keep_alignment=False)
    out = res.to_json()
    if args.output:
        with open(args.output, "w") as fh:
            fh.write(out)
        print(f"{len(res.findings)} findings -> {args.output}", file=sys.stderr)
    else:
        print(out)
    return 0
