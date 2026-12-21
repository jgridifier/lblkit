"""`lblkit.calib.calibrate`: label-free wrong-link probabilities for any mapping."""

from __future__ import annotations

import numpy as np
import polars as pl

from ..gaps import core as G
from ..schema import Finding, Result
from .core import TwoGroups, make_decoys, ppi_mean, recalibrate

SCORE_COLUMNS = ("weak_score", "weak_raw", "weak_ctx")


def decoy_scores(ctx, links: pl.DataFrame, *, rounds: int = 20, frac: float = 0.1, kind: str = "random",
                 context: bool = True, seed: int = 0, column: str = "weak_score") -> np.ndarray:
    """Score decoy links with the same pipeline as the mapping's links. Each round adds about
    `frac` of the mapping's size in decoys to the real mapping (so mapping context sees them
    among real links), scores everything and keeps the decoys' scores."""
    from ..gaps.context import order_coherence, order_gap, redundancy

    rng = np.random.default_rng(seed)
    pairs = list(zip(links["source_id"].to_list(), links["target_id"].to_list()))
    lam_real = redundancy(pairs)  # decoys must not change how much context counts
    mu_real = order_coherence(order_gap(pairs, ctx.s_index, ctx.t_index), pairs=pairs, src_pos=ctx.s_index, tgt_pos=ctx.t_index)
    n = max(5, int(round(frac * len(pairs))))
    out = []
    base = links.select("source_id", "target_id", "score", "label")
    for _ in range(rounds):
        dec = make_decoys(pairs, ctx.tid, rng, n, kind, getattr(ctx, "S_cand", ctx.S), ctx.s_index)
        if not dec:
            continue
        ddf = pl.DataFrame({"source_id": [s for s, _ in dec], "target_id": [t for _, t in dec]}).with_columns(
            pl.lit(None, dtype=base["score"].dtype).alias("score"), pl.lit(None, dtype=base["label"].dtype).alias("label"))
        ctx.links = pl.concat([base, ddf]).unique(["source_id", "target_id"], keep="first", maintain_order=True)
        lt = G.add_context(G.annotate_links(ctx), use=context, ctx=ctx, lam=lam_real, mu=mu_real)
        got = lt.join(ddf.select("source_id", "target_id"), on=["source_id", "target_id"], how="semi")
        if column == "weak_raw" or (column == "weak_score" and not context):
            out.append(got["weak_raw"].to_numpy())
        else:
            out.append(got[column].to_numpy())
    ctx.links = links
    return np.concatenate(out) if out else np.array([])


def scores_and_decoys(source, target, mapping, *, kind: str = "random", rounds: int = 20, frac: float = 0.1,
                      similarity="tfidf", context: bool = True, seed: int = 0, column: str = "weak_score"):
    """The mapping's link table and the decoy scores for the same pair, scored the same way.

    Returns (link_table, link_scores, decoy_scores). Any calibrator with an ``adapt`` method
    (see lblkit.methods) takes the last two."""
    if column not in SCORE_COLUMNS:
        raise ValueError(f"column must be one of {SCORE_COLUMNS}")
    src = G._as_corpus(source, "source")
    tgt = G._as_corpus(target, "target")
    links = G._as_mapping(mapping).unique(["source_id", "target_id"], keep="first", maintain_order=True)
    ctx = G._Context(src, tgt, links, similarity, 6, seed)
    lt = G.add_context(G.annotate_links(ctx), use=context, ctx=ctx)
    d = decoy_scores(ctx, links, rounds=rounds, frac=frac, kind=kind, context=context, seed=seed, column=column)
    return lt, lt[column].to_numpy(), d


def calibrate(source, target, mapping, *, labelled=None, kind: str = "random", rounds: int = 20,
              alpha: float = 0.1, similarity="tfidf", context: bool = True, seed: int = 0,
              column: str = "weak_score", min_severity_prob: float = 0.5, combine: str = "auto",
              confirm_against: str = "near") -> Result:
    """Turn the gaps weak-link score into P(link is wrong) on this corpus pair, with no labels.

    combine     "auto" (default, as in gaps.audit): fit the decoy-trained combiner
                (lblkit.gaps.combine.DecoyGAM) and, where it separates held-out decoys clearly
                better than the fixed score, score links with it and use fresh decoys of `kind`
                swapped into the mapping, scored by the same combiner, as the known-wrong group.
                Otherwise, and with "fixed", the fixed weak score with `kind` decoys added to
                the mapping, as before. "learned" always uses the combiner.

    kind        decoys: "random" (careless wrong links), "near" (near-misses), "mixed"
    confirm_against  decoys the "confirmed right" test compares each link with. "near"
                (default): look-alike decoys, the hardest wrong links lblkit can make, so a
                confirmation means the link beats a plausible wrong target. "random"/"mixed":
                as `kind`. The probability always comes from `kind` decoys.
    labelled    optional checked links (source_id, target_id, correct). Used two ways:
                the probability is bent to them (`recalibrate`), and the mapping's error
                rate gets a prediction-powered interval (`ppi_mean`).
    Returns a Result: one `link_verdict` finding per link, summary with the estimated share
    of wrong links, the number confirmed at `alpha`, and the decoy count.
    """
    if confirm_against not in ("random", "near", "mixed"):
        raise ValueError("confirm_against must be 'random', 'near' or 'mixed'")
    if column not in SCORE_COLUMNS:
        raise ValueError(f"column must be one of {SCORE_COLUMNS}")
    src = G._as_corpus(source, "source")
    tgt = G._as_corpus(target, "target")
    links = G._as_mapping(mapping)
    warnings = []
    from ..io import reconcile_ids

    links = reconcile_ids(links, src["clause_id"].to_list(), tgt["clause_id"].to_list(), warnings)
    links = links.unique(["source_id", "target_id"], keep="first", maintain_order=True)
    if combine not in ("fixed", "learned", "auto"):
        raise ValueError("combine must be 'fixed', 'learned' or 'auto'")
    ctx = G._Context(src, tgt, links, similarity, 6, seed)
    lt = G.add_context(G.annotate_links(ctx), use=context, ctx=ctx)
    x = lt[column].to_numpy()
    used = "fixed"
    if combine != "fixed" and context and lt.height >= 20 and len(ctx.tid) >= 5:
        from ..gaps.combine import AUTO_MARGIN, EVIDENCE, DecoyGAM, fixed_from_evidence, swap_decoys

        fx = fixed_from_evidence(float(lt["context_lambda"][0]), float(lt["order_mu"][0])) if combine == "auto" else None
        gam = DecoyGAM(seed=seed).fit(ctx, lt, fixed_score=fx)
        if combine == "learned" or gam.decoy_auc.get("learned", 0) >= gam.decoy_auc.get("fixed", 1) + AUTO_MARGIN:
            used = "learned"
            x = gam.logit(lt)
            pairs = list(zip(lt["source_id"].to_list(), lt["target_id"].to_list()))
            rng = np.random.default_rng(seed + 7919)  # fresh decoys, not the ones the combiner was fitted on
            need = max(5, int(np.ceil(rounds * 20 / max(1.0, 0.1 * len(pairs)))))
            w = np.array([gam.weights[e] for e in EVIDENCE])
            kinds = {"random": ("random",), "near": ("near",), "mixed": ("random", "near")}[kind]
            d = np.concatenate([gam.contributions(swap_decoys(ctx, pairs, rng, kinds=kinds)).sum(1) + gam.intercept for _ in range(min(need, 20))])
            if confirm_against != kind:
                ck = {"random": ("random",), "near": ("near",), "mixed": ("random", "near")}[confirm_against]
                d_conf = np.concatenate([gam.contributions(swap_decoys(ctx, pairs, rng, kinds=ck)).sum(1) + gam.intercept
                                         for _ in range(min(need, 20))])
    if used == "fixed":
        d = decoy_scores(ctx, links, rounds=rounds, kind=kind, context=context, seed=seed, column=column)
        if confirm_against != kind:
            d_conf = decoy_scores(ctx, links, rounds=rounds, kind=confirm_against, context=context, seed=seed + 1,
                                  column=column)
    tg = TwoGroups().fit(x, d)
    warnings += tg.diagnose()
    p = tg.predict(x)
    pv = tg.pvalues(x)
    pv_conf, n_conf = pv, int(len(d))
    if confirm_against == kind:
        conf = tg.confirmed(alpha)
    elif len(d_conf) < 20:
        # a tiny pair may not yield enough look-alikes: confirm nothing rather than fall back to an
        # easier comparison without saying so
        conf, pv_conf, n_conf = np.zeros(len(x), bool), np.full(len(x), np.nan), int(len(d_conf))
        warnings.append(f"only {len(d_conf)} look-alike decoys could be made (20 needed), so no link is marked "
                        f"confirmed right; confirm_against='{kind}' tests against the probability's own decoys")
    else:
        # "confirmed right" claims the link beats wrong links of the hardest kind we can make:
        # test it against look-alike decoys, whatever kind the probability was fitted on
        tg_conf = TwoGroups().fit(x, d_conf)
        conf, pv_conf, n_conf = tg_conf.confirmed(alpha), tg_conf.pvalues(x), int(len(d_conf))
    method = f"decoy_two_groups[{kind}]"
    metrics: dict = {}
    if labelled is not None:
        lab = G._as_labelled(labelled)
        j = lt.with_row_index("k").join(lab, on=["source_id", "target_id"], how="inner")
        if j.height >= 5:
            idx = j["k"].to_numpy()
            yl = (~j["correct"]).cast(pl.Int8).to_numpy()
            f = recalibrate(p[idx], yl)
            p = f(p)
            method += "+recalibrated"
            est, lo, hi = ppi_mean(p, p[idx], yl)
            metrics["error_rate_ppi"] = {"estimate": est, "ci95": [lo, hi], "checked_links": int(j.height)}
            metrics["recalibration"] = {"intercept": f.params[0], "slope": f.params[1]}
        else:
            warnings.append("fewer than 5 checked links matched the mapping; probabilities left label-free")
    # the decoy test (BH on decoy p-values) and the probability come from different parts of the
    # model, and recalibration moves only the probability: never call a link both confirmed and
    # likely wrong
    conf = np.asarray(conf, bool) & (np.asarray(p) < 0.5)
    findings = []
    for k, r in enumerate(lt.iter_rows(named=True)):
        pk = float(p[k])
        sev = "high" if pk >= 0.8 else "medium" if pk >= min_severity_prob else "low" if pk >= 0.2 else "info"
        verdict = "confirmed right" if conf[k] else ("likely wrong" if pk >= 0.5 else "unsure")
        findings.append(Finding(
            kind="link_verdict", score=pk, calibrated=True, severity=sev,
            source=[r["source_id"]], target=[r["target_id"]], label=verdict, method=method,
            reason=(f"{100 * float(pv[k]):.0f}% of decoy links (known-wrong links made in this pair) score as low as "
                    f"this link; with about {100 * tg.pi0:.0f}% of the mapping estimated wrong, "
                    f"P(wrong) = {pk:.2f}."
                    + (f" Against look-alike decoys, {100 * float(pv_conf[k]):.0f}% score as low."
                       if confirm_against != kind and pv_conf[k] == pv_conf[k] else "")),
            evidence={"score": float(x[k]), "decoy_p": float(pv[k]), "confirmed_at_alpha": bool(conf[k]),
                      # the confirmation test's own p-value: share of `confirm_against` decoys scoring as low
                      "confirm_decoy_p": None if pv_conf[k] != pv_conf[k] else float(pv_conf[k])},
        ))
    res = Result(
        tool="calib",
        inputs={"source": G._describe(source, src), "target": G._describe(target, tgt), "mapping": G._describe(mapping, links)},
        params={"kind": kind, "rounds": rounds, "alpha": alpha, "context": context, "column": column, "seed": seed,
                "similarity": ctx.similarity_name, "combine": combine, "combine_used": used,
                "confirm_against": confirm_against},
        findings=findings, metrics=metrics, warnings=warnings,
    )
    res.summary = {"links": len(x), "decoys": int(len(d)), "confirm_decoys": n_conf, "separation": tg.separation, "estimated_wrong_share": tg.pi0,
                   "expected_wrong_links": float(p.sum()), f"confirmed_at_{alpha:g}": int(conf.sum()),
                   "likely_wrong": int((p >= 0.5).sum())}
    return res.finalize()
