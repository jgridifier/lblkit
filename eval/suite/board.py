"""The scoreboard: one row per (component, check, dataset, tier, method, metric)."""

from __future__ import annotations

import polars as pl

from . import stats

TIERS = {
    "T0": "base: the documents as they are (today's usage, the yardstick)",
    "T1": "surface: OCR noise, line breaks, page furniture (meaning unchanged)",
    "T2": "wording: paraphrase and a third rulebook's vocabulary (meaning unchanged)",
    "T3": "structure: split, merged, moved and renumbered clauses",
    "T4": "adversarial: look-alike wrong links, near-duplicate decoys, meaning flips in other words",
    "T5": "held-out: documents or halves never used to build or tune the method",
}

SCHEMA = {
    "component": pl.String, "check": pl.String, "dataset": pl.String, "tier": pl.String, "variant": pl.String,
    "method": pl.String, "metric": pl.String, "value": pl.Float64, "lo": pl.Float64, "hi": pl.Float64,
    "chance": pl.Float64, "n": pl.Int64, "gate": pl.String, "passed": pl.Boolean, "note": pl.String,
}


class Board:
    def __init__(self):
        self.rows: list[dict] = []

    def add(self, component, check, dataset, tier, method, metric, vci, *, chance=None, n=0, variant="", note=""):
        v, lo, hi = vci
        g, ok = stats.gate(component, metric, lo, hi)
        self.rows.append({
            "component": component, "check": check, "dataset": dataset, "tier": tier, "variant": variant,
            "method": method, "metric": metric, "value": v, "lo": lo, "hi": hi,
            "chance": None if chance is None else float(chance), "n": int(n), "gate": g, "passed": ok, "note": note,
        })

    def frame(self) -> pl.DataFrame:
        return pl.DataFrame(self.rows, schema=SCHEMA)
