"""Score one registered method and write its eval card: eval/scores/<name>.json.

    python -m eval.suite.score bm25                 # 3 seeds
    python -m eval.suite.score venn_abers --seeds 5
    python -m eval.suite.score --all --quick         # every registered method, 1 seed

The method's kind (lblkit.methods.KINDS) decides what it is scored on, so a new method needs no
new eval code. Every score card also carries the default method's and the chance rows for the
same cells, so the docs can show "this method vs what you get today vs a coin".

  similarity    retrieve (hit@1, hit@3, recall@10, tiers T0-T4) and verify (AUC of 1 - similarity)
  calibrator    verify T5: fitted on each corpus pair's labelled links, ECE on every other pair
                (the cross-corpus test), plus the in-domain contrast
  link_scorer   verify: AUC, wrong links vs right links, on every verify tier

Needs the NIST data (python benchmarks/nist_171_53/prepare.py); the CFTC-EU data ships in the repo.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from eval.suite import board as B  # noqa: E402
from eval.suite import data as D  # noqa: E402
from eval.suite import links as L  # noqa: E402
from eval.suite import methods as SM  # noqa: E402
from eval.suite import stats  # noqa: E402
from lblkit import __version__  # noqa: E402
from lblkit.gaps import audit  # noqa: E402
from lblkit.gaps.calibrate import expected_calibration_error  # noqa: E402
from lblkit.methods import Method, get, methods  # noqa: E402

SCORES = ROOT / "eval" / "scores"

# rows kept next to a method's own rows, so its card shows the default and chance for the same cells
REFERENCE = {
    "similarity": {"tfidf_word", "1-sim:tfidf_word", "random", "lblkit_weak"},
    "calibrator": {"venn_abers", "raw weak score"},
    "link_scorer": {"lblkit_weak", "random"},
}


# ----------------------------------------------------------------------------- per kind


def _similarity(b: B.Board, m: Method, lds, seeds: int) -> None:
    SM.SIMILARITY[m.name] = m.fn
    keep = L.RETRIEVE_METHODS
    try:
        L.RETRIEVE_METHODS = tuple(dict.fromkeys(("tfidf_word", m.name, "random")))
        L.retrieve(b, lds, 1)
    finally:
        L.RETRIEVE_METHODS = keep
    L.verify(b, lds, seeds, sims=tuple(dict.fromkeys(("tfidf_word", "tfidf_char", m.name))))


def _scored_links(d, seed: int, mode: str = "random"):
    rng = random.Random(seed * 17 + 1)
    mc = L._rewire(d.gold, d.tgt, d.family, rng, mode)
    res = audit(d.src, d.tgt, mc.select("source_id", "target_id"), checks=("weak",), seed=seed)
    lt = res.link_table.join(mc, on=["source_id", "target_id"])
    col = "weak_score" if "weak_score" in lt.columns else "weak_raw"  # the score audit reports (with mapping context)
    return lt[col].to_numpy(), (~lt["correct"]).cast(pl.Int8).to_numpy()


def _ece_ci(prob, y, rng):
    e = expected_calibration_error(prob, y)
    boots = [expected_calibration_error(prob[i], y[i]) for i in
             (rng.integers(0, len(y), len(y)) for _ in range(stats.N_BOOT))]
    return e, float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def _calibrator(b: B.Board, m: Method, lds, seeds: int) -> None:
    """Fit on every corpus pair, score on every other one. The in-domain fit is the contrast."""
    rng = np.random.default_rng(0)
    cache = {}

    def decoys(d, offset):
        """Decoy links (known wrong) for the pair being scored, one batch per seed's mapping."""
        from lblkit.calib import scores_and_decoys

        out = []
        for s in range(seeds):
            mc = L._rewire(d.gold, d.tgt, d.family, random.Random((s + offset) * 17 + 1), "random")
            out.append(scores_and_decoys(d.src, d.tgt, mc.select("source_id", "target_id"), rounds=10, frac=0.2,
                                         seed=s + offset, column="weak_score")[2])
        return np.concatenate(out)

    def draws(d, offset):
        key = (d.name, offset)
        if key not in cache:
            xs, ys = zip(*[_scored_links(d, s + offset) for s in range(seeds)])
            cache[key] = np.concatenate(xs), np.concatenate(ys)
        return cache[key]

    cals = [m] if m.name == "venn_abers" else [m, get("venn_abers")]
    for test in lds:
        xt, yt = draws(test, 1000)
        dt = decoys(test, 1000) if any(hasattr(c.fn(), "adapt") for c in cals) else None
        rows = [("raw weak score", xt, "no calibration")]
        for cal in cals:
            for train in lds:
                xf, yf = draws(train, 0 if train is not test else 2000)
                obj = cal.fn().fit(xf, yf)
                if hasattr(obj, "adapt"):
                    obj.adapt(xt, dt)
                p = np.clip(np.asarray(obj.predict(xt)[0], float), 0, 1)
                how = "in-domain contrast" if train is test else "cross-corpus"
                rows.append((cal.name, p, f"fit on {train.name}, scored on {test.name} ({how})"))
        for name, prob, variant in rows:
            b.add(L.COMPONENT_V, "calibrated wrong-link probability", test.name, "T5", name, "ece",
                  _ece_ci(prob, yt, rng), n=len(yt), variant=variant)


def _link_scorer(b: B.Board, m: Method, lds, seeds: int) -> None:
    for d in lds:
        for tier_key, (surf, mode) in L.VERIFY_TIERS.items():
            if tier_key.endswith("s"):  # thinned-mapping variants need links.verify's thinning; not replayed here
                continue
            sc, yy, base = [], [], []
            for seed in range(seeds):
                rng = random.Random(seed * 17 + 1)
                src, tgt = L.surface(d, surf, seed)
                S = SM.similarity("tfidf_word", src["text"].to_list(), tgt["text"].to_list())
                sidx = {c: i for i, c in enumerate(src["clause_id"].to_list())}
                mc = L._rewire(d.gold, tgt, d.family, rng, mode, S, sidx)
                out = m.fn(src, tgt, mc.select("source_id", "target_id"))
                j = mc.join(out.select("source_id", "target_id", "score"), on=["source_id", "target_id"], how="left")
                sc.extend(j["score"].fill_null(0.0).to_list())
                yy.extend((~j["correct"]).to_list())
                res = audit(src, tgt, mc.select("source_id", "target_id"), checks=("weak",), seed=seed)
                lt = res.link_table.join(mc, on=["source_id", "target_id"])
                base.append((lt["weak_raw"].to_list(), (~lt["correct"]).to_list()))
            tier = tier_key[:2]
            b.add(L.COMPONENT_V, "flag wrong links", d.name, tier, m.name, "auc", stats.auc_ci(sc, yy),
                  chance=0.5, n=len(yy), variant=f"{tier_key}: {mode}")
            bs = [x for s, _ in base for x in s]
            by = [x for _, y in base for x in y]
            b.add(L.COMPONENT_V, "flag wrong links", d.name, tier, "lblkit_weak", "auc", stats.auc_ci(bs, by),
                  chance=0.5, n=len(by), variant=f"{tier_key}: {mode}")


RUNNERS = {"similarity": _similarity, "calibrator": _calibrator, "link_scorer": _link_scorer}


# ----------------------------------------------------------------------------- card


def score(name: str, seeds: int = 3, out: Path = SCORES, log=print) -> Path | None:
    m = get(name)
    if m.kind not in RUNNERS:
        log(f"{name}: kind {m.kind!r} has no generic eval hook yet; nothing scored")
        return None
    lds = D.link_datasets()
    if not lds:
        raise SystemExit("no link datasets found: run python benchmarks/nist_171_53/prepare.py first")
    b = B.Board()
    RUNNERS[m.kind](b, m, lds, seeds)
    df = b.frame()
    mine = {name, f"1-sim:{name}"}
    df = df.filter(pl.col("method").is_in(list(mine | REFERENCE[m.kind])))
    df = df.with_columns(pl.col("method").is_in(list(mine)).alias("is_method"))
    card = {
        "schema": "lblkit.method-score/v1",
        "method": m.name, "kind": m.kind, "status": m.status, "summary": m.summary, "reference": m.reference,
        "lblkit_version": __version__, "seeds": seeds, "datasets": [d.name for d in lds],
        "when": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rows": [{k: (None if isinstance(v, float) and v != v else v) for k, v in r.items()} for r in df.to_dicts()],
    }
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{m.name}.json"
    path.write_text(json.dumps(card, indent=1))
    log(f"{m.name}: {df.filter(pl.col('is_method')).height} rows -> {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description="score one lblkit method and write eval/scores/<name>.json")
    ap.add_argument("names", nargs="*", help="registered method names (see `lblkit methods`)")
    ap.add_argument("--all", action="store_true", help="every registered method with an eval hook")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--quick", action="store_true", help="1 seed")
    ap.add_argument("--out", default=str(SCORES))
    a = ap.parse_args(argv)
    names = [m.name for m in methods() if m.kind in RUNNERS] if a.all else a.names
    if not names:
        ap.error("give a method name or --all")
    for n in names:
        score(n, 1 if a.quick else a.seeds, Path(a.out))


if __name__ == "__main__":
    main()
