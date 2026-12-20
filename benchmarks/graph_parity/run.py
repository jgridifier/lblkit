"""Does reading corpora through the corpus graph change any answer? And what do readers add?

Part 1, parity (must be exact). On every benchmark pair (NIST 800-171 -> 800-53, EU margin RTS ->
CFTC rules at article and clause level):
  * clauses   CorpusGraph.from_clauses -> save -> load -> clauses() gives back the same ids and texts,
              so every text method (all similarity, link-scorer and calibrator plug-ins) sees
              identical input;
  * methods   each default/experimental similarity plug-in gives the same matrix on both inputs;
  * structure the graph's tree + cross-reference distance equals lblkit.ot.gw.structural_distance,
              the structure GW, sheaf and coverage-hole checks use today;
  * gw        a structure-aware GW alignment gives the same plan through the graph.

Part 2, what markup adds (no truth needed). On public sample documents, how many of the
cross-references the markup states can text inference find? Pass the sample folder with
LBLKIT_READER_SAMPLES (see README.md); without it, part 2 runs on the repo's small fixtures.

    python benchmarks/graph_parity/run.py          # writes results.json next to this file
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from eval.suite import data  # noqa: E402
from lblkit.graph import CorpusGraph  # noqa: E402
from lblkit.methods import methods  # noqa: E402
from lblkit.ot.gw import GWConfig, align_spaces, structural_distance  # noqa: E402
from lblkit.readers import read  # noqa: E402

SIM_METHODS = [m for m in methods("similarity") if "embeddings" not in m.tags and "learned" not in m.tags]


def bow(texts_a, texts_b):
    """Plain bag-of-words rows for GW (no extra dependency)."""
    from lblkit.io import tokens
    vocab: dict[str, int] = {}
    rows = [[vocab.setdefault(t, len(vocab)) for t in tokens(x)] for x in list(texts_a) + list(texts_b)]
    X = np.zeros((len(rows), len(vocab)))
    for i, r in enumerate(rows):
        for j in r:
            X[i, j] += 1
    return X[: len(texts_a)], X[len(texts_a):]


def parity(name: str, d) -> dict:
    out: dict = {"dataset": name}
    sides = {}
    with tempfile.TemporaryDirectory() as tmp:
        for side in ("src", "tgt"):
            df = getattr(d, side)
            g = CorpusGraph.load(CorpusGraph.from_clauses(df).save(Path(tmp) / side))
            c = g.clauses()
            same = c["clause_id"].to_list() == df["clause_id"].cast(pl.String).to_list() and \
                c["text"].to_list() == df["text"].cast(pl.String).to_list()
            ids, texts = df["clause_id"].to_list(), df["text"].to_list()
            dmax = float(np.abs(structural_distance(ids, texts) - g.structural_distance(ids)).max())
            sides[side] = (g, c)
            out[side] = {"clauses": df.height, "containers": int((~g.units["is_unit"]).sum()),
                         "clauses_identical": same, "structure_max_abs_diff": dmax,
                         "edges": g.summary()["edges"]}
    a, b = d.src["text"].to_list(), d.tgt["text"].to_list()
    ga, gb = sides["src"][1]["text"].to_list(), sides["tgt"][1]["text"].to_list()
    out["methods"] = {}
    for m in SIM_METHODS:
        try:
            S1, S2 = np.asarray(m.fn(a, b)), np.asarray(m.fn(ga, gb))
            out["methods"][m.name] = float(np.abs(S1 - S2).max())
        except Exception as e:  # a method needing an extra that is not installed
            out["methods"][m.name] = f"skipped: {type(e).__name__}"
    if d.src.height * d.tgt.height <= 50_000:
        X, Y = bow(a, b)
        gold = d.gold
        si = {c: i for i, c in enumerate(d.src["clause_id"].to_list())}
        ti = {c: i for i, c in enumerate(d.tgt["clause_id"].to_list())}
        anchors = [(si[s], ti[t]) for s, t in gold.select("source_id", "target_id").iter_rows()
                   if s in si and t in ti][::3]
        cfg = GWConfig(structure="tree+xref", outer=10, anneal_steps=4)
        kw = dict(src_ids=d.src["clause_id"].to_list(), tgt_ids=d.tgt["clause_id"].to_list(),
                  src_texts=a, tgt_texts=b)
        r1 = align_spaces(X, Y, anchors, cfg, **kw)
        r2 = align_spaces(X, Y, anchors, cfg, **kw, src_graph=sides["src"][0], tgt_graph=sides["tgt"][0])
        out["gw_plan_max_abs_diff"] = float(np.abs(r1.plan - r2.plan).max())
    return out


def _below(g: CorpusGraph) -> dict[str, set[str]]:
    """Node -> the text units at or under it."""
    kids: dict[str, list[str]] = {}
    for c, p in g.units.select("clause_id", "parent_id").iter_rows():
        if p is not None:
            kids.setdefault(p, []).append(c)
    units = set(g.clauses()["clause_id"].to_list())
    memo: dict[str, set[str]] = {}

    def go(n: str) -> set[str]:
        if n not in memo:
            memo[n] = ({n} if n in units else set()).union(*[go(k) for k in kids.get(n, [])])
        return memo[n]

    for n in g.units["clause_id"].to_list():
        go(n)
    return memo


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")


def markup_vs_inferred(folder: Path) -> list[dict]:
    """For each document read with markup: (1) how well the section tree guessed from the clause ids
    matches the tree the markup states (rank correlation of tree distances between units), and
    (2) how many in-document cross-references stated in the markup inference from the words finds
    (same citing unit, and the cited node covers the same units)."""
    rows = []
    for f in sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in (".xml", ".dita", ".md")):
        try:
            g = read(f)
        except Exception as e:
            rows.append({"file": f.name, "error": str(e)[:120]})
            continue
        inf = CorpusGraph.from_clauses(g.clauses())
        ids = g.ids
        iu = np.triu_indices(len(ids), 1)
        Dm, Di = g.structural_distance(ids, xref=False)[iu], inf.structural_distance(ids, xref=False)[iu]
        tree_rho: float | str = "flat: no numbering to infer a tree from" if len(ids) > 2 and Di.std() == 0 \
            else (_spearman(Dm, Di) if len(ids) > 2 else float("nan"))
        bm, bi = _below(g), _below(inf)
        mk = g.edges_of("cites", "markup").select("src", "dst").rows()
        found = inf.edges_of("cites").select("src", "dst").rows()
        rec = sum(any(s2 == s and bm.get(t, set()) & bi.get(t2, set()) for s2, t2 in found) for s, t in mk)
        extra = sum(not any(s2 == s and bm.get(t2, set()) & bi.get(t2i, set()) for s2, t2 in mk) for s, t2i in found)
        rows.append({
            "file": f.name, "format": g.meta["format"], "units": len(ids),
            "tree_rank_agreement": tree_rho if isinstance(tree_rho, str) else
            (None if np.isnan(tree_rho) else round(tree_rho, 3)),
            "references_in_markup": g.edges_of("cites", "markup", resolved=False).height,
            "resolved_inside_read_set": len(mk),
            "inference_recovers": rec,
            "inference_links_not_in_markup": extra,
            "defined_terms_markup": g.edges_of("defines", "markup").height,
            "roles": g.summary()["roles"],
        })
    return rows


def main() -> None:
    res = {"parity": [], "markup_vs_inferred": []}
    for name in ("nist", "cftc_units", "cftc_clause"):
        d = getattr(data, name)()
        if d is None:
            print(f"{name}: data missing, skipped", file=sys.stderr)
            continue
        r = parity(name, d)
        res["parity"].append(r)
        print(name, json.dumps({k: v for k, v in r.items() if k not in ("src", "tgt")}), file=sys.stderr)
    samples = os.environ.get("LBLKIT_READER_SAMPLES")
    folder = Path(samples) if samples else ROOT / "tests" / "data" / "readers"
    res["markup_vs_inferred_source"] = "public samples (see README)" if samples else "repo fixtures"
    res["markup_vs_inferred"] = markup_vs_inferred(folder)
    for r in res["markup_vs_inferred"]:
        print(json.dumps(r), file=sys.stderr)
    (HERE / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
