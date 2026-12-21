"""Does following lblkit's `next` calls get an agent to the right answer?

    python -m eval.suite.agent_flow                     # seeds 0-4, both pairs
    python -m eval.suite.agent_flow --seeds 0 --pairs nist

A scripted agent, with no model in the loop, runs the review_mapping workflow on a real mapping
that has had errors planted in it:

    wrong    links re-pointed to a random other target of the same document
    deleted  the only link of a source removed (the source should come back as uncovered)

The agent does what the tools say:
  1. audit_mapping (focus=review, limit=20): the findings a reviewer sees first.
  2. For each weak_link or conflict among them, explain_link; keep it as "wrong" only if
     link_check says "likely wrong link". A second count also asks the transport plan's opinion
     (`transport.doubts_link`, a rule fixed before this was run) and keeps a link only when both agree.
  3. For each source flagged uncovered, and each link kept as wrong, suggest_targets (k=3) and
     check whether the planted link's true target is among the candidates.

It reports what share of planted wrong links reach the reviewer, how often the explain_link
check agrees, and how often the suggested fix is the true target. Nothing here is tuned:
it measures the agent layer as it ships, on mappings people wrote.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from lblkit import load_mapping  # noqa: E402
from lblkit.agent import Workspace, call  # noqa: E402

PAIRS = {
    "eu_us_margin": ("benchmarks/cftc_eu_margin/data/eu_paraphrase.md", "benchmarks/cftc_eu_margin/data/us_paraphrase.md",
                     "benchmarks/cftc_eu_margin/gold_mapping.csv"),
    "nist": ("benchmarks/nist_171_53/data/source.csv", "benchmarks/nist_171_53/data/target.csv",
             "benchmarks/nist_171_53/data/mapping.csv"),
}


def plant(mapping: pl.DataFrame, n_wrong: int, n_deleted: int, seed: int):
    rng = random.Random(seed)
    rows = [(s, t) for s, t in mapping.select("source_id", "target_id").unique(maintain_order=True).iter_rows()]
    targets = sorted({t for _, t in rows})
    per_source: dict[str, list[str]] = {}
    for s, t in rows:
        per_source.setdefault(s, []).append(t)
    singles = [s for s, ts in per_source.items() if len(ts) == 1]
    deleted = dict((s, per_source[s][0]) for s in rng.sample(singles, min(n_deleted, len(singles))))
    rest = [(s, t) for s, t in rows if s not in deleted]
    wrong = {}
    for k in rng.sample(range(len(rest)), min(n_wrong, len(rest))):
        s, t = rest[k]
        new = rng.choice([x for x in targets if x not in per_source[s]])
        rest[k] = (s, new)
        wrong[(s, new)] = t
    return [list(r) for r in rest], wrong, deleted


def _norm(i: str) -> str:
    return i.split(":", 1)[-1]


def run_one(name: str, seed: int, ws: Workspace) -> dict:
    src, tgt, mp = PAIRS[name]
    m = load_mapping(ROOT / mp)
    links, wrong, deleted = plant(m, 10, 10, seed)
    base = {"source": src, "target": tgt, "mapping": links}
    a = call("audit_mapping", {**base, "focus": "review", "limit": 20}, workspace=ws)
    if a.get("schema") == "lblkit.error/v1":
        raise RuntimeError(a)
    wrong_n = {(_norm(s), _norm(t)): _norm(true) for (s, t), true in wrong.items()}
    deleted_n = {_norm(s): _norm(t) for s, t in deleted.items()}
    shown_pairs, shown_unc = set(), set()
    for f in a["findings"]:
        if f["kind"] in ("weak_link", "conflict") and f.get("source") and f.get("target"):
            shown_pairs.add((f["source"][0], f["target"][0]))
        if f["kind"] == "uncovered" and f.get("source"):
            shown_unc.add(f["source"][0])
    kept, both, checked = set(), set(), 0
    for s, t in shown_pairs:
        ex = call("explain_link", {**base, "source_id": s, "target_id": t}, workspace=ws)
        checked += 1
        if "likely wrong" in str(ex.get("link_check", "")):
            kept.add((s, t))
            if (ex.get("transport") or {}).get("doubts_link", True):  # no plan share: keep on the audit alone
                both.add((s, t))
    planted_shown = {p for p in shown_pairs if (_norm(p[0]), _norm(p[1])) in wrong_n}
    planted_kept = {p for p in kept if (_norm(p[0]), _norm(p[1])) in wrong_n}
    planted_both = {p for p in both if (_norm(p[0]), _norm(p[1])) in wrong_n}
    unc_hit = {s for s in shown_unc if _norm(s) in deleted_n}
    fix_hit = fix_n = 0
    for s, t in planted_kept:
        sug = call("suggest_targets", {**base, "source_ids": [s], "k": 3}, workspace=ws)
        cands = [_norm(c["clause_id"]) for x in sug.get("suggestions", []) for c in x["candidates"]]
        fix_n += 1
        fix_hit += wrong_n[(_norm(s), _norm(t))] in cands
    for s in unc_hit:
        sug = call("suggest_targets", {**base, "source_ids": [s], "k": 3}, workspace=ws)
        cands = [_norm(c["clause_id"]) for x in sug.get("suggestions", []) for c in x["candidates"]]
        fix_n += 1
        fix_hit += deleted_n[_norm(s)] in cands
    return {"pair": name, "seed": seed, "findings_shown": len(a["findings"]), "links_shown": len(shown_pairs),
            "wrong_planted": len(wrong_n), "wrong_shown": len(planted_shown), "checked": checked,
            "kept_as_wrong": len(kept), "wrong_kept": len(planted_kept),
            "kept_by_both": len(both), "wrong_kept_by_both": len(planted_both),
            "deleted_planted": len(deleted_n), "deleted_shown": len(unc_hit),
            "fixes_tried": fix_n, "fix_in_top3": fix_hit}


def run(seeds: list[int], pairs: list[str]) -> pl.DataFrame:
    ws = Workspace(ROOT)
    return pl.DataFrame([run_one(p, s, ws) for p in pairs for s in seeds])


def summary(df: pl.DataFrame) -> pl.DataFrame:
    g = df.group_by("pair").agg(pl.col("wrong_planted", "wrong_shown", "links_shown", "kept_as_wrong", "wrong_kept",
                                       "kept_by_both", "wrong_kept_by_both",
                                       "deleted_planted", "deleted_shown", "fixes_tried", "fix_in_top3").sum())
    return g.with_columns(
        (pl.col("wrong_shown") / pl.col("wrong_planted")).round(2).alias("wrong_reach_reviewer"),
        (pl.col("wrong_shown") / pl.col("links_shown")).round(2).alias("shown_links_that_are_planted"),
        (pl.col("wrong_kept") / pl.col("kept_as_wrong")).round(2).alias("kept_that_are_planted"),
        (pl.col("wrong_kept") / pl.col("wrong_shown")).round(2).alias("planted_kept_by_check"),
        (pl.col("wrong_kept_by_both") / pl.col("kept_by_both")).round(2).alias("kept_by_both_that_are_planted"),
        (pl.col("wrong_kept_by_both") / pl.col("wrong_shown")).round(2).alias("planted_kept_by_both"),
        (pl.col("deleted_shown") / pl.col("deleted_planted")).round(2).alias("deleted_reach_reviewer"),
        (pl.col("fix_in_top3") / pl.col("fixes_tried")).round(2).alias("fix_in_top3_rate"),
    ).sort("pair")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="5,6,7,8,9", help="0-4 were looked at while building it; 5-9 are the report")
    ap.add_argument("--pairs", default=",".join(PAIRS))
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    df = run([int(x) for x in a.seeds.split(",")], a.pairs.split(","))
    s = summary(df)
    with pl.Config(tbl_cols=20, tbl_width_chars=250):
        print(s)
    if a.out:
        s.write_csv(a.out)


if __name__ == "__main__":
    main()
