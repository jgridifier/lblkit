"""Does the twosample style check tell drafting style from missing content?

    python -m eval.suite.twosample_style --seeds 0,1,2          # the report (test seeds)
    python -m eval.suite.twosample_style --seeds 100,101 --dev  # sanity run (dev seeds)

Cases are eval.suite.twosample's half-splits with known truth: one rulebook split in two, one
concept deleted from each half ("gone"), concepts given as the rulebook's own tags. Tier T0 keeps
both halves in the same drafting style; T2 paraphrases side B into another rulebook's vocabulary,
so concepts can look thinner for style alone. Every concept the stratified test flags is either
planted (a real gap, on the right side) or not (a false flag). The style check should stay quiet on
planted flags and speak up on false ones, most of all in T2.

The thresholds (a word is drafting vocabulary when one side uses it in at least 3% of its clauses
and 8 times as often as the other; a concept is "may be style" when at least half of its top five
words are such words) were written before this ran and are not tuned on it.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from eval.suite import twosample as TS  # noqa: E402
from lblkit.twosample import compare  # noqa: E402


def run(seeds: list[int], tiers=("T0", "T2"), clusters: bool = True, log=print) -> pl.DataFrame:
    rows = []
    for c in [x for x in (TS.nist53(), TS.cftc_eu_clauses()) if x is not None]:
        for tier in tiers:
            for seed in seeds:
                cs = TS.half_split_case(c, tier, "gone", seed)
                A = pl.DataFrame({"clause_id": cs.ida, "text": cs.ta})
                B = pl.DataFrame({"clause_id": cs.idb, "text": cs.tb})
                kw = {} if clusters else {"strata_a": cs.ga, "strata_b": cs.gb}
                res = compare(A, B, seed=seed, permutations=300, me=False, **kw)
                tag = dict(zip(cs.ida + cs.idb, cs.ga + cs.gb))
                for f in res.findings:
                    if f.kind != "thin_concept":
                        continue
                    ev = f.evidence
                    side = ev["thinner_on"]
                    if clusters:  # a cluster is a planted gap when most of its clauses carry a planted tag
                        from collections import Counter

                        members = f.source + f.target
                        top = Counter(tag.get(m, "") for m in members).most_common(1)
                        true = bool(top) and cs.planted.get(top[0][0]) == side
                    else:
                        true = cs.planted.get(ev["concept"]) == side
                    rows.append((c.name, tier, seed, str(ev["concept"]), true, ev["matched_in_shared_words"] >= 0.5,
                                 ev["matched_in_shared_words"]))
            log(f"{c.name} {tier} done")
    return pl.DataFrame(rows, schema=["dataset", "tier", "seed", "concept", "planted", "style_flag", "style_share"],
                        orient="row")


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float | None, float | None]:
    if n == 0:
        return None, None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return round(c - h, 3), round(c + h, 3)


def summary(df: pl.DataFrame) -> pl.DataFrame:
    out = []
    for (ds, tier, planted), g in df.group_by("dataset", "tier", "planted", maintain_order=True):
        k, n = int(g["style_flag"].sum()), g.height
        lo, hi = _wilson(k, n)
        out.append((ds, tier, "planted gap" if planted else "false flag", n, k / n if n else None, lo, hi))
    return pl.DataFrame(out, schema=["dataset", "tier", "flag", "flags", "style_rate", "lo", "hi"],
                        orient="row").sort("dataset", "tier", "flag")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--dev", action="store_true", help="dev seeds: print only, write nothing")
    ap.add_argument("--tags", action="store_true", help="concepts from the rulebook's tags instead of clusters")
    a = ap.parse_args(argv)
    df = run([int(s) for s in a.seeds.split(",")], clusters=not a.tags)
    s = summary(df)
    with pl.Config(tbl_rows=40, tbl_cols=10):
        print(s)
    if not a.dev:
        out = ROOT / "eval" / "suite" / "results" / "twosample_style.csv"
        s.write_csv(out)
        print(f"-> {out}")


if __name__ == "__main__":
    main()
