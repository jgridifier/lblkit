"""Wrong-link eval of concept-cluster OT, mirroring link_controls.py.

    python benchmarks/ot_dev/hier_links.py          # seeds 0-2, the same cells as eval.suite.score

Every variant is scored exactly like a registered link_scorer (eval.suite.score._link_scorer):
AUC of wrong links vs right links on each verify tier. Settings were chosen on seeds 100-104 only
(hier_tune.py links). Variants:

  concept clusters (plug-in)   lblkit/methods/ot_concept_clusters.py
  kill: random clusters        the same, cluster memberships permuted (same cluster sizes)
  flat OT (hier k=1)           one cluster: must equal unbalanced + breadth
  unbalanced + breadth         lblkit/methods/unbalanced_ot.py
  nearest neighbour            1 - S_ij / max_j S_ij
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hier_common as H  # noqa: E402
from link_controls import nearest  # noqa: E402

from eval.suite import board as B  # noqa: E402
from eval.suite import data as D  # noqa: E402
from eval.suite.score import _link_scorer  # noqa: E402
from lblkit.methods.ot_concept_clusters import CONFIG, ot_concept_clusters  # noqa: E402
from lblkit.methods.unbalanced_ot import unbalanced_ot  # noqa: E402
from lblkit.ot.hier import HierConfig  # noqa: E402

TIMES: dict[str, float] = {}


@dataclass
class M:
    name: str
    fn: object


def timed(name, fn):
    def run(src, tgt, mapping):
        t = time.perf_counter()
        out = fn(src, tgt, mapping)
        TIMES[name] = TIMES.get(name, 0.0) + time.perf_counter() - t
        return out
    return M(name, run)


def _random_clusters():
    calls = iter(range(10_000))
    inner = {}

    def fn(src, tgt, mapping):
        k = next(calls)
        if k not in inner:
            inner[k] = H.hier_link_fn(HierConfig(**CONFIG), shuffle_seed=20_000 + 97 * k)
        return inner[k](src, tgt, mapping)
    return fn


VARIANTS = [
    timed("concept clusters (plug-in)", ot_concept_clusters),
    timed("kill: random clusters", _random_clusters()),
    timed("flat OT (hier k=1)", H.hier_link_fn(HierConfig(k=1, marginals="breadth"))),
    timed("unbalanced + breadth (unbalanced_ot)", unbalanced_ot),
    timed("nearest neighbour", nearest),
]


def main(seeds: int = 3):
    lds = D.link_datasets()
    b = B.Board()
    for v in VARIANTS:
        print("scoring", v.name, flush=True)
        _link_scorer(b, v, lds, seeds)
    df = b.frame().filter((pl.col("metric") == "auc") & (pl.col("method") != "lblkit_weak"))
    df = df.with_columns(key=pl.col("dataset").str.replace("cftc_units", "cftc") + "/"
                         + pl.col("variant").str.split(":").list.first())
    df = df.unique(["method", "key"], keep="first")
    out = Path(__file__).with_name("hier_links.csv")
    df.select("method", "dataset", "variant", "value", "lo", "hi", "n").sort("method", "dataset", "variant").write_csv(out)
    w = df.with_columns(cell=pl.format("{} [{}, {}]", pl.col("value").round(3), pl.col("lo").round(2), pl.col("hi").round(2)))
    with pl.Config(tbl_rows=50, tbl_width_chars=400, fmt_str_lengths=40, tbl_cols=30):
        print(w.pivot(on="key", index="method", values="cell"))
    print("seconds per method (3 seeds x 7 tiers x 2 datasets):", {k: round(t, 1) for k, t in TIMES.items()})
    print("wrote", out)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
