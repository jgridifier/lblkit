"""Kill tests for OT as a weak-link scorer: does competition for target mass do the work?

    python benchmarks/ot_dev/link_controls.py          # seeds 0-2, same cells as eval.suite.score

Every variant is scored exactly like a registered link_scorer (eval.suite.score._link_scorer):
AUC of wrong links vs right links on each verify tier. Controls:

  no competition     the same plan with the target-side penalty near zero, so targets take any
                     amount of mass: each source just spreads over its cheap targets
  nearest neighbour  1 - S_ij / max_j S_ij, the text-only score
  mapping-only       fair share of the source's links with every target equally cheap: only the
                     mapping's structure, no text

If the full method does no better than "no competition", the gain is smoothing, not transport.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from eval.suite import board as B  # noqa: E402
from eval.suite import data as D  # noqa: E402
from eval.suite import methods as SM  # noqa: E402
from eval.suite.score import _link_scorer  # noqa: E402
from lblkit.ot import OTConfig, align  # noqa: E402


@dataclass
class M:
    name: str
    fn: object


def _ids(src, tgt, mapping):
    si = {c: i for i, c in enumerate(src["clause_id"].to_list())}
    tj = {c: j for j, c in enumerate(tgt["clause_id"].to_list())}
    m = mapping.select("source_id", "target_id").filter(
        pl.col("source_id").is_in(list(si)) & pl.col("target_id").is_in(list(tj)))
    return m, np.array([si[s] for s in m["source_id"]], int), np.array([tj[t] for t in m["target_id"]], int)


def ot_scorer(cfg: OTConfig, similarity=None):
    def fn(src, tgt, mapping):
        res = align(src, tgt, mapping, cfg, **({"similarity": similarity} if similarity is not None else {}))
        m, a, b = _ids(src, tgt, mapping)
        return m.with_columns(pl.Series("score", res.alignment.link_score(a, b)))
    return fn


def nearest(src, tgt, mapping):
    S = SM.similarity("tfidf_word", src["text"].to_list(), tgt["text"].to_list())
    m, a, b = _ids(src, tgt, mapping)
    return m.with_columns(pl.Series("score", 1 - S[a, b] / np.maximum(S.max(1)[a], 1e-12)))


def mapping_only(src, tgt, mapping):
    """Breadth marginals and a flat cost: transport sees only the mapping's degrees."""
    flat = lambda x, y: np.ones((len(x), len(y)))  # noqa: E731
    return ot_scorer(OTConfig(marginals="breadth"), similarity=flat)(src, tgt, mapping)


VARIANTS = [
    M("unbalanced + breadth (default)", ot_scorer(OTConfig(marginals="breadth"))),
    M("unbalanced, uniform marginals", ot_scorer(OTConfig())),
    M("balanced, breadth", ot_scorer(OTConfig(mode="balanced", marginals="breadth"))),
    M("partial 0.8, breadth", ot_scorer(OTConfig(mode="partial", marginals="breadth"))),
    M("+ cocluster mask", ot_scorer(OTConfig(marginals="breadth", mask="cocluster"))),
    M("+ fused GW 0.3", ot_scorer(OTConfig(marginals="breadth", structure=0.3))),
    M("top-10 sparse", ot_scorer(OTConfig(marginals="breadth", topk=10))),
    M("control: no competition", ot_scorer(OTConfig(marginals="breadth", tau_b=1e-6))),
    M("control: nearest neighbour", nearest),
]


def main(seeds: int = 3):
    lds = D.link_datasets()
    b = B.Board()
    for v in VARIANTS:
        print("scoring", v.name, flush=True)
        _link_scorer(b, v, lds, seeds)
    df = b.frame().filter(pl.col("metric") == "auc")
    df = df.with_columns(key=pl.col("dataset") + "/" + pl.col("variant").str.split(":").list.first())
    df = df.unique(["method", "key"], keep="first")
    w = df.pivot(on="key", index="method", values="value").with_columns(pl.selectors.numeric().round(3))
    out = Path(__file__).with_name("link_controls.csv")
    df.select("method", "dataset", "variant", "value", "lo", "hi", "n").write_csv(out)
    with pl.Config(tbl_rows=50, tbl_width_chars=250, fmt_str_lengths=40, tbl_cols=30):
        print(w)
    print("wrote", out)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
