"""The learned shapes on real pairs, for the docs' shape plots.

    python benchmarks/shapes/curves.py benchmarks/shapes/curves.csv cuad,dfars_far_hard benchmarks/cross_domain/data

For each pair: the full mapping (no errors added), audit(combine="learned", shapes="monotone"),
and each clue's curve as its bend points (evidence value, push on the log-odds).
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import polars as pl
from lblkit.gaps import audit

OUT, PAIRS, XDIR = sys.argv[1], sys.argv[2].split(","), Path(sys.argv[3])
rows = []
for nm in PAIRS:
    d = XDIR / nm
    src = pl.read_csv(d / "source.csv").select("clause_id", "text")
    tgt = pl.read_csv(d / "target.csv").select("clause_id", "text")
    gold = pl.read_csv(d / "gold.csv").select("source_id", "target_id")
    src = src.filter(pl.col("clause_id").is_in(gold["source_id"].unique().to_list()))
    res = audit(src, tgt, gold, checks=("weak",), combine="learned", shapes="monotone", seed=100)
    for clue, pts in res.summary["combiner"]["curves"].items():
        for x, y in pts:
            rows.append({"dataset": nm, "clue": clue, "evidence": x, "push": y})
    print(nm, res.summary["combiner"]["weights"], flush=True)
pl.DataFrame(rows).write_csv(OUT)
