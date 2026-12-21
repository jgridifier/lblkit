"""Why did the transport plan starve this link? An exact split of the plan's choice into text,
mapping structure and competition for the target.

What's ours
    An entropic (unbalanced or partial) plan is a softmax per source. With the KL reference used
    here, T_ij = a_i b_j exp((f_i + g_j - F_ij) / eps), so the share of source i's mass that goes
    to target j is

        share_ij = softmax_j(u_ij),   u_ij = - (1 - alpha) C_text[i, j] / eps     (text)
                                            - alpha Z[i, j] / eps                (mapping structure)
                                            + (g_j + eps log b_j) / eps           (target demand)

    f_i drops out, so the three terms are the whole story of where a source's mass goes, and they
    add up exactly (no sampling, no surrogate). For a link (s, t) and its strongest rival r (the
    target s does not link that takes the most of its mass), log(share_st / share_sr) is the sum
    of the three differences: each says by how many nats, or by what factor, that clue moved mass
    from t to r. g_j is the dual price of target j: it is high for a target other sources do not
    compete for and low for a contested one, so "demand" is the competition term.

    The wrong-link score is 1 - k * share_st * sent_s, clipped (k = links of s, sent_s = the share
    of a_s the plan moves at all), so the split carries straight over to the score.

    Counterfactuals hold the dual prices and sent_s fixed and drop one clue (ceteris paribus, as a
    partial-dependence read of a fitted model). They say what that clue did inside this plan; a
    fresh solve without it would also move the prices. ``benchmarks/ot_explain`` measures how far
    the two disagree.

Used by ``explain_links``; the parts come from ``lblkit.ot.mapstruct.mapstruct_scores(keep_parts=True)``.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from .mapstruct import MapStructConfig, mapstruct_scores

PARTS = ("text", "structure", "demand")


def _softmax(U: np.ndarray) -> np.ndarray:
    Z = U - U.max(1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(1, keepdims=True)


def utilities(parts: dict) -> dict[str, np.ndarray]:
    """Per link k: the three utility rows (len(I) x m) whose softmax is source I[k]'s plan row."""
    if parts.get("topk"):
        raise ValueError("explain_links needs a dense plan (OTConfig.topk=None)")
    I, eps, al = parts["I"], parts["eps"], parts["alpha"]
    return {
        "text": -(1.0 - al) * parts["text_cost"][I] / eps,
        "structure": -al * parts["structure"] / eps,
        "demand": parts["demand"] / eps,
    }


def explain_links(src: pl.DataFrame, tgt: pl.DataFrame, mapping: pl.DataFrame,
                  cfg: MapStructConfig | None = None, *, similarity=None) -> pl.DataFrame:
    """One row per link of `mapping` (score as ``ot_mapping_structure``) with the exact split.

    Columns: source_id, target_id, score, share (of the source's moved mass), fair (1 / k),
    sent, rival_id, rival_share, d_text, d_structure, d_demand (nats; they add up to
    log(share / rival_share)), score_without_text / _structure / _demand (one clue dropped,
    prices fixed) and reason."""
    from ..methods.ot_mapping_structure import CONFIG
    from ..methods.tfidf_word import tfidf_word

    cfg = cfg or CONFIG
    if cfg.score != "plan":
        raise ValueError("explain_links explains plan scores (MapStructConfig.score='plan')")
    sim = similarity or tfidf_word
    S = np.asarray(sim(src["text"].to_list(), tgt["text"].to_list()), float)
    sids, tids = src["clause_id"].to_list(), tgt["clause_id"].to_list()
    ts = tt = None
    if cfg.beta > 0:
        ts = np.asarray(sim(src["text"].to_list(), src["text"].to_list()), float)
        tt = np.asarray(sim(tgt["text"].to_list(), tgt["text"].to_list()), float)
    mp, score, info = mapstruct_scores(S, sids, tids, mapping, cfg, text_src=ts, text_tgt=tt, keep_parts=True)
    return _frame(mp, score, info["parts"], tids)


def _frame(mp: pl.DataFrame, score: np.ndarray, parts: dict, tids: list) -> pl.DataFrame:
    I, J = parts["I"], parts["J"]
    nlink = len(I)
    if nlink == 0:
        return mp.with_columns(pl.Series("score", score, dtype=pl.Float64))
    U = utilities(parts)
    total = U["text"] + U["structure"] + U["demand"]
    share = _softmax(total)
    k = np.bincount(I, minlength=I.max() + 1)[I].astype(float)
    sent = parts["row_mass"] / parts["a"][I]
    rows = np.arange(nlink)
    # rival: the target this source does not link that takes the most of its mass
    linked = np.zeros_like(share, dtype=bool)
    for kk in range(nlink):
        linked[kk, J[I == I[kk]]] = True
    masked = np.where(linked, -np.inf, share)
    R = masked.argmax(1)
    d = {p: U[p][rows, J] - U[p][rows, R] for p in PARTS}

    def score_with(drop: str) -> np.ndarray:
        sh = _softmax(total - U[drop])
        return 1.0 - np.clip(k * sh[rows, J] * sent, 0.0, 1.0)

    out = mp.with_columns(
        pl.Series("score", score, dtype=pl.Float64),
        pl.Series("share", share[rows, J]),
        pl.Series("fair", 1.0 / k),
        pl.Series("sent", sent),
        pl.Series("rival_id", [tids[r] for r in R]),
        pl.Series("rival_share", share[rows, R]),
        *[pl.Series(f"d_{p}", d[p]) for p in PARTS],
        *[pl.Series(f"score_without_{p}", score_with(p)) for p in PARTS],
    )
    return out.with_columns(pl.Series("reason", [_reason(r) for r in out.iter_rows(named=True)]))


_WORDS = {"text": "the wording", "structure": "the mapping's structure", "demand": "competition for the targets"}


def _times(x: float) -> str:
    return "over 1000x" if x >= 1000 else f"{x:.1f}x"


def _reason(r: dict) -> str:
    got = r["share"] / r["fair"] * r["sent"]
    head = f"The plan gives this link {min(got, 9.99):.0%} of its fair share of the source's mass."
    ratio = r["rival_share"] / max(r["share"], 1e-300)
    if ratio <= 1.0:
        return head + f" No target the source does not link takes more ({r['rival_id']} is next)."
    d = {p: r[f"d_{p}"] for p in PARTS}
    against = sorted((p for p in PARTS if d[p] < 0), key=lambda p: d[p])
    push = -sum(d[p] for p in against)
    shares = ", ".join(f"{-d[p] / push:.0%} {_WORDS[p]}" for p in against)
    favour = [_WORDS[p] for p in PARTS if d[p] > 0.05 * push]
    tail = f" ({' and '.join(favour)} favour{'s' if len(favour) == 1 else ''} this link)" if favour else ""
    return head + f" {r['rival_id']} takes {_times(ratio)} more; what tips it there: {shares}{tail}."
