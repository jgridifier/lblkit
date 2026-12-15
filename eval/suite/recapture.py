"""Capture-recapture (lblkit.judges.recapture): does the estimate of gaps nobody found hold up?

    python -m eval.suite.recapture            # test seeds, writes results/recapture.csv and the card
    python -m eval.suite.recapture --quick    # 3 seeds
    python -m eval.suite.recapture --dev      # the seeds looked at while building (100-111)

Two kinds of case, each with a known number of real gaps:

  simulated   finder panels from lblkit.judges.recapture.simulate_finders: independent finders,
              gaps of uneven difficulty, an agent family that shares training data, an analyst who
              rubber-stamps the agent, specialists that split the work, and all of it mixed; with
              no seeds, 30 seeded gaps as hard as the real ones, and 30 that are easier (stress).
  documents   NIST 800-171 -> 800-53, CFTC-EU units and clauses. links.uncovered_setup deletes the
              targets of some sources (real gaps) and hides the links of others (missing links,
              not gaps); with seeds, more sources lose their targets and we record which. Five
              finders rank every unlinked source by how gap-like it is (1 - best similarity under
              tfidf_word, bm25, tfidf_char, ncd, and the unbalanced-OT source gap) and each flags its
              top 40%; a reviewer keeps the real gaps. Three of the five are lexical cousins, so
              the finders are dependent by construction, not by assumption. Tiers T0 (as is), T2
              (target reworded) and T4 (each deleted target comes back as a near-identical decoy
              that says something else: the hard gaps).

Metrics per case, then mean with a 95% bootstrap interval over cases:
  coverage   share of cases whose 95% interval for the missed gaps contains the truth (target 0.95)
  rel_error  |estimated total - true total| / true total
  width      interval width / true total
Methods: capture_recapture (this, with and without seeds), Chao2, Mt (independent finders),
Mills (seed ratio, with seeds), and "observed" (assume nothing was missed; coverage only when
nothing was).

Nothing was tuned on these cases: the model set and its AIC rule were fixed while building on the
dev seeds (100-111, simulated only); every reported number comes from seeds 0+.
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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.suite import data as D  # noqa: E402
from eval.suite import links as L  # noqa: E402
from eval.suite.methods import similarity  # noqa: E402
from eval.suite.stats import mean_ci  # noqa: E402
from lblkit.judges import recapture as R  # noqa: E402

OUT = HERE / "results"
SCORES = ROOT / "eval" / "scores"
FINDERS = ("tfidf_word", "bm25", "tfidf_char", "ncd", "ot_gap")
BUDGET = 0.4
SEED_SETTINGS = {"no seeds": (0, 0.0), "30 seeds": (30, 0.0), "30 easier seeds": (30, 0.8)}


def _methods(H, s, n_found):
    out = {}
    nat = H[~s]
    e = R.estimate_missed(H, s if s.any() else None)
    out["capture_recapture"] = (e.missed, e.lo, e.hi)
    if s.any():
        e0 = R.estimate_missed(nat)
        out["capture_recapture, seeds ignored"] = (e0.missed, e0.lo, e0.hi)
        out["Mills (seed ratio)"] = R.mills(H, s)
    out["Chao2"] = R.chao2(nat)
    out["Mt (independent finders)"] = R.independent(nat)
    out["observed (nothing missed)"] = (0.0, 0.0, 0.0)
    return out


def _rows(case: dict, H, s, n_true: int):
    found = int((~s).sum())
    missed_true = n_true - found
    rows = []
    for m, (est, lo, hi) in _methods(H, s, found).items():
        if not np.isfinite(est):
            continue
        rows.append(dict(case, method=m, found=found, true_total=n_true, est_total=found + est,
                         covered=float(lo - 1e-9 <= missed_true <= hi + 1e-9),
                         rel_error=abs(found + est - n_true) / max(n_true, 1), width=(hi - lo) / max(n_true, 1)))
    return rows


# ----------------------------------------------------------------------------- simulated panels


def simulated(seeds) -> list[dict]:
    rows = []
    for sc, kw in R.FINDER_SCENARIOS.items():
        for label, (ns, ease) in SEED_SETTINGS.items():
            for seed in seeds:
                H, s, n = R.simulate_finders(seed=seed, n_seeds=ns, seed_ease=ease, **kw)
                rows += _rows(dict(kind="simulated", dataset=sc, tier=label, seed=seed), H, s, n)
    return rows


# ----------------------------------------------------------------------------- documents


def _gap_scores(src, tgt, finder: str) -> np.ndarray:
    if finder == "ot_gap":
        from lblkit.ot import OTConfig, transport

        S = similarity("tfidf_word", src["text"].to_list(), tgt["text"].to_list())
        al = transport(S, OTConfig())
        return np.asarray(al.source_gap, float)
    S = similarity(finder, src["text"].to_list(), tgt["text"].to_list())
    return None if S is None else 1.0 - S.max(1)  # ncd is skipped on pairs too large for it


def document_case(d: D.LinkData, tier: str, seed: int, n_seeds: int):
    """Capture histories of the real gaps (natural + seeded) under the five finders."""
    reqs = sorted(set(d.gold["source_id"]))
    n = len(reqs)
    n_gap, n_hidden = max(4, n // 8), max(4, n // 8)
    n_seed = n_seeds and max(4, n // 10)
    src, tgt, m, truth = L.uncovered_setup(d, tier, seed, n_hidden, n_gap + n_seed)
    linked = set(m["source_id"])
    unlinked = [x for x in src["clause_id"].to_list() if x not in linked and x in truth]
    gaps = [x for x in unlinked if not truth[x]]
    rng = random.Random(seed * 7 + 3)
    seeded = set(rng.sample(gaps, min(n_seed, len(gaps)))) if n_seed else set()
    natural = [g for g in gaps if g not in seeded]
    sidx = {c: i for i, c in enumerate(src["clause_id"].to_list())}
    rows_u = np.array([sidx[x] for x in unlinked])
    cols = []
    for fin in FINDERS:
        g = _gap_scores(src, tgt, fin)
        if g is None:
            continue
        top = np.argsort(-g[rows_u])[: int(np.ceil(BUDGET * len(unlinked)))]
        c = np.zeros(len(unlinked), np.int64)
        c[top] = 1
        cols.append(c)
    H = np.column_stack(cols)
    is_gap = np.array([x in set(gaps) for x in unlinked])
    is_seed = np.array([x in seeded for x in unlinked])
    keep = is_gap & ((H.sum(1) > 0) | is_seed)
    return H[keep], is_seed[keep], len(natural)


def documents(seeds, names=("nist", "cftc_units", "cftc_clause")) -> list[dict]:
    rows = []
    for d in D.link_datasets(names):
        for tier in ("T0", "T2", "T4"):
            for label, ns in (("no seeds", 0), ("seeded", 1)):
                for seed in seeds:
                    H, s, n = document_case(d, tier, seed, ns)
                    if n == 0:
                        continue
                    rows += _rows(dict(kind="documents", dataset=d.name, tier=f"{tier}, {label}", seed=seed), H, s, n)
    return rows


# ----------------------------------------------------------------------------- summary and card


def summarise(raw: pl.DataFrame) -> pl.DataFrame:
    out = []
    for (kind, ds, tier, m), g in raw.group_by("kind", "dataset", "tier", "method", maintain_order=True):
        for metric in ("coverage", "rel_error", "width"):
            col = "covered" if metric == "coverage" else metric
            v, lo, hi = mean_ci(g[col].to_numpy())
            out.append(dict(kind=kind, dataset=ds, tier=tier, method=m, metric=metric, value=v, lo=lo, hi=hi, n=g.height))
    return pl.DataFrame(out)


def write_card(summ: pl.DataFrame, seeds: int) -> Path:
    from lblkit import __version__
    from lblkit.methods import get

    m = get("capture_recapture")
    rows = [dict(component="gaps", check="gaps nobody found: 95% interval and error" if r["kind"] == "documents"
                 else "gaps nobody found, simulated finder panels", dataset=r["dataset"], tier=r["tier"], variant="",
                 method=r["method"], metric=r["metric"], value=r["value"], lo=r["lo"], hi=r["hi"],
                 chance=0.95 if r["metric"] == "coverage" else None, n=int(r["n"]), gate=None, passed=None,
                 note="chance column = target coverage" if r["metric"] == "coverage" else "",
                 is_method=r["method"] == "capture_recapture")
            for r in summ.iter_rows(named=True)]
    card = {"schema": "lblkit.method-score/v1", "method": m.name, "kind": m.kind, "status": m.status,
            "summary": m.summary, "reference": m.reference, "lblkit_version": __version__, "seeds": seeds,
            "datasets": sorted({r["dataset"] for r in rows}),
            "when": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source": "python -m eval.suite.recapture (simulated finder panels and planted gaps in NIST and CFTC-EU)",
            "rows": rows}
    SCORES.mkdir(parents=True, exist_ok=True)
    path = SCORES / "capture_recapture.json"
    path.write_text(json.dumps(card, indent=1, default=float) + "\n")
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--doc-seeds", type=int, default=10)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--no-documents", action="store_true")
    a = ap.parse_args(argv)
    if a.dev:
        sims, docs = list(range(100, 112)), list(range(100, 103))
    else:
        sims = list(range(3 if a.quick else a.seeds))
        docs = list(range(2 if a.quick else a.doc_seeds))
    raw = simulated(sims)
    if not a.no_documents:
        raw += documents(docs)
    raw = pl.DataFrame(raw, infer_schema_length=None)
    summ = summarise(raw)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "_dev" if a.dev else ""
    raw.write_parquet(OUT / f"recapture_raw{tag}.parquet")
    summ.write_csv(OUT / f"recapture{tag}.csv")
    print(summ.filter(pl.col("metric") != "width").pivot(on="metric", index=["kind", "dataset", "tier", "method"],
                                                         values="value"))
    if not a.dev and not a.quick:
        print("wrote", write_card(summ, len(sims)))
    return summ


if __name__ == "__main__":
    main()
