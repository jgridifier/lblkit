"""Which evidence does the learned combiner trust on each corpus pair?

    python benchmarks/explain/weights.py      # writes benchmarks/explain/weights.csv

Fits lblkit.gaps.combine.DecoyGAM (audit(combine="learned")) on each pair's published mapping,
three seeds, and records each evidence's mean absolute push on the log-odds (EBM-style global
importance) and its weight. Uses NIST and the EU-US units from this repo, and the cross-domain
pairs when benchmarks/cross_domain/data exists (python benchmarks/cross_domain/build.py).
"""

from __future__ import annotations

import sys
from pathlib import Path

import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from eval.suite import data as D  # noqa: E402
from lblkit.explain import explain  # noqa: E402
from lblkit.gaps import audit  # noqa: E402

XDOMAIN = ("attack_nist", "kev_attack", "ics_mitigation", "dfars_far_hard", "cuad")


def datasets(xdomain_data: Path | None):
    out = [d for d in (D.nist(), D.cftc_units()) if d is not None]
    if xdomain_data is not None:
        for name in XDOMAIN:
            d = xdomain_data / name
            if (d / "gold.csv").exists():
                src = pl.read_csv(d / "source.csv").select("clause_id", "text")
                gold = pl.read_csv(d / "gold.csv").select("source_id", "target_id")
                src = src.filter(pl.col("clause_id").is_in(gold["source_id"].unique().to_list()))
                out.append(D.LinkData(name, "", src, pl.read_csv(d / "target.csv").select("clause_id", "text"), gold, str))
    return out


def main(argv=None):
    xd = Path(argv[0]) if argv else ROOT / "benchmarks" / "cross_domain" / "data"
    rows = []
    for d in datasets(xd if xd.exists() else None):
        for seed in range(3):
            res = audit(d.src, d.tgt, d.gold, checks=("weak",), combine="learned", seed=seed)
            ex = explain(res)
            gi = {r["feature"]: r["importance"] for r in ex.global_importance().iter_rows(named=True)}
            for f, w in res.summary["combiner"]["weights"].items():
                rows.append({"dataset": d.name, "seed": seed, "feature": f, "weight": w, "importance": gi.get(f, 0.0)})
        print(d.name, "done", flush=True)
    df = pl.DataFrame(rows).group_by("dataset", "feature").agg(pl.col("weight").mean(), pl.col("importance").mean())
    df.sort("dataset", "feature").write_csv(HERE / "weights.csv")


if __name__ == "__main__":
    main(sys.argv[1:])
