"""audit(): check an existing mapping between two corpora and report gaps and issues.

    from lblkit.gaps import audit
    result = audit("eu.pdf", "us.html", "mapping.csv")
    print(result.to_json())

Checks (each can be switched off with `checks=`):
    uncovered      source clauses with no link, or only weak links. Split-conformal p-value
                   against the similarity of known matches, then Benjamini-Hochberg: a low
                   q-value means nothing in the target resembles the clause (a likely real gap);
                   a high one means a match probably exists and the link is just missing.
    partial        linked targets never mention some of the source's key elements.
    combination    FCA closure: every element appears somewhere in the target, never together.
    rough          neighbourhood rough sets: look-alike source clauses mapped, this one not.
    jsm            JSM method + dead-end tests: element combinations that are never covered.
    weak           links no better than a random pairing, ranked low, or missing elements;
                   blended with mapping context (do the source's other targets share
                   sources with this target?) when the mapping is many-to-many;
                   Venn-Abers calibrated when labelled links are given.
    direction      natural-logic label per link: equivalent / narrower / broader / overlap.
    conflict       linked clauses with opposite modality or different quantities.
    cycles         round-trip and triangle consistency with other mappings.
    orphans        target clauses that nothing maps to (off by default).
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import polars as pl

from ..io import load_corpus, load_mapping
from ..schema import Finding, Result, severity_for
from . import natlog
from .calibrate import VennAbers, adaptive_bh, benjamini_hochberg, conformal_pvalues
from .context import colink_support, context_weak, source_cohort, order_coherence, order_gap, ppr_support, redundancy, with_order
from .cycles import round_trip, triangle
from .lattice import combination_gap, jsm_hypotheses, rough_neighbourhoods
from .text import (Vectorizer, _kernel_cosine, _kernel_rank_desc, apply_synonyms, is_general, is_placeholder, key_terms,
                   surface, terms, unigram_idf)

ALL_CHECKS = ("uncovered", "partial", "combination", "rough", "jsm", "weak", "direction", "conflict", "cycles")
SimilarityFn = Callable[[list[str], list[str]], np.ndarray]

_DIRECTION_TEXT = {
    "equivalent": "Target says the same as the source",
    "narrower": "Target covers only part of the source",
    "broader": "Target covers the source and more",
    "overlap": "Target and source each cover things the other does not",
    "undetermined": "Source and target share too few key terms to compare word by word",
}

# default weights of the unsupervised weak-link score (documented in README)
WEAK_WEIGHTS = {"chance": 0.45, "rank": 0.35, "missing": 0.20}


def _as_corpus(x, doc_id: str) -> pl.DataFrame:
    if isinstance(x, pl.DataFrame) and "clause_id" in x.columns and "text" in x.columns:
        return x
    return load_corpus(x, doc_id=doc_id if not isinstance(x, (str, Path)) else None)


def _as_mapping(x) -> pl.DataFrame:
    """Links as MAPPING_SCHEMA."""
    return load_mapping(x)


def _as_mapping_quoted(x, tgt: pl.DataFrame | None = None, warnings: list[str] | None = None):
    """Links as MAPPING_SCHEMA plus the quote table (or None). A mapping whose target side is a
    quoted passage (a quote column, no target column) is resolved against the target corpus first
    (lblkit.quotes)."""
    try:
        return load_mapping(x), None
    except ValueError:
        from ..io import _TABLE_SUFFIXES, _read_table
        from ..quotes import quote_column, resolve, to_mapping

        if isinstance(x, pl.DataFrame):
            df = x
        else:
            path = Path(x)
            df = _read_table(path) if path.suffix.lower() in _TABLE_SUFFIXES else pl.read_csv(path, infer_schema_length=0)
        if tgt is None or quote_column(df) is None:
            raise
        rq = resolve(df, tgt)
        if warnings is not None:
            miss = rq.filter(pl.col("target_id").is_null()).height
            amb = rq.filter(pl.col("ambiguous")).height
            if miss:
                warnings.append(f"{miss} quoted passage(s) matched no target clause and were left out (see quote_table)")
            if amb:
                warnings.append(f"{amb} quoted passage(s) match more than one target clause equally; the first was used (see quote_table)")
        return load_mapping(to_mapping(rq)), rq


def _describe(x, df: pl.DataFrame) -> dict:
    name = str(x) if isinstance(x, (str, Path)) else type(x).__name__
    return {"name": name, "rows": df.height}


class _Context:
    """Everything the checks share: texts, similarities, key terms, link features."""

    def __init__(self, src: pl.DataFrame, tgt: pl.DataFrame, links: pl.DataFrame, similarity, k_terms: int, seed: int,
                 synonyms: dict[str, str] | None = None):
        self.src, self.tgt = src, tgt
        self.vec = self.A = self.B = None
        self.simfn = similarity if callable(similarity) else None
        self.sid = src["clause_id"].to_list()
        self.tid = tgt["clause_id"].to_list()
        self.s_index = {c: i for i, c in enumerate(self.sid)}
        self.t_index = {c: i for i, c in enumerate(self.tid)}
        stext = [apply_synonyms(t, synonyms) for t in src["text"].to_list()]
        ttext = [apply_synonyms(t, synonyms) for t in tgt["text"].to_list()]
        self.stext, self.ttext = stext, ttext
        if similarity is None or (isinstance(similarity, str) and similarity == "tfidf"):
            vec = Vectorizer().fit(stext + ttext)
            A, B = vec.transform(stext), vec.transform(ttext)
            self.vec, self.A, self.B = vec, A, B  # kept for exact term attribution (lblkit.explain)
            self.S = _kernel_cosine(A, B)
            self.SS = _kernel_cosine(A, A)
            self.similarity_name = "tfidf"
        elif isinstance(similarity, np.ndarray):
            self.S = similarity.astype(np.float32)
            vec = Vectorizer().fit(stext)
            A = vec.transform(stext)
            self.SS = _kernel_cosine(A, A)
            self.similarity_name = "precomputed"
        else:
            self.S = np.asarray(similarity(stext, ttext), dtype=np.float32)
            self.SS = np.asarray(similarity(stext, stext), dtype=np.float32)
            self.similarity_name = getattr(similarity, "__name__", "custom")
        if self.S.shape != (len(stext), len(ttext)):
            raise ValueError(f"similarity matrix must be {len(stext)} x {len(ttext)}, got {self.S.shape}")
        self.idf = unigram_idf(stext + ttext)
        self.skey = [key_terms(t, self.idf, k_terms) for t in stext]
        self.tkey = [key_terms(t, self.idf, k_terms) for t in ttext]
        self.sterms = [frozenset(terms(t)) for t in stext]
        self.tterms = [frozenset(terms(t)) for t in ttext]
        # corpus vocabularies; None = count every key term (vocabulary="all")
        self.svocab: frozenset[str] | None = frozenset().union(*self.sterms) if self.sterms else frozenset()
        self.tvocab: frozenset[str] | None = frozenset().union(*self.tterms) if self.tterms else frozenset()
        # stub targets: a lead-in or bare heading whose content sits in its sub-clauses ('"Major
        # currencies" means:', '(a) Initial margin.'), a list item with no topic ('(e) other.') or a
        # skipped table. They stay linkable, but never count as a rival or a candidate.
        self.t_stub = stub_targets(self.tid, ttext, self.tkey)
        self.S_cand = self.S.astype(np.float32, copy=True)
        if self.t_stub.any() and not self.t_stub.all():
            self.S_cand[:, self.t_stub] = -np.inf
        else:
            self.t_stub = np.zeros(len(self.tid), bool)
        self.rank_t = _rank_among_candidates(self.S, self.S_cand, self.t_stub)  # rank of each target within a source's row
        self.rank_s = _kernel_rank_desc(self.S.T)  # rank of each source within a target's row
        rng = np.random.default_rng(seed)
        n = self.S.size
        idx = rng.choice(n, size=min(n, 20000), replace=False)
        self.null = np.sort(self.S.ravel()[idx].astype(np.float64))
        self.links = links
        self.views_s = [natlog.PairView.of(t, k) for t, k in zip(stext, self.skey)]
        self.views_t = [natlog.PairView.of(t, k) for t, k in zip(ttext, self.tkey)]

    def chance(self, sims: np.ndarray) -> np.ndarray:
        """P(random pair at least as similar) = how indistinguishable from chance the link is."""
        ge = len(self.null) - np.searchsorted(self.null, sims, side="left")
        return (1.0 + ge) / (len(self.null) + 1.0)


def add_context(lt: pl.DataFrame, use: bool = True, ctx: "_Context | None" = None, *,
                lam: float | None = None, mu: float | None = None) -> pl.DataFrame:
    """Mapping-context columns (lblkit.gaps.context) and weak_score, the score the weak check uses.

    With `ctx` (positions of the clauses), the order evidence is added too: order_gap per link,
    order_mu for the mapping, and weak_score = with_order(weak_ctx, order_gap, order_mu).
    `lam` / `mu` fix the redundancy and order coherence (used when decoys are scored among the
    real links, so the decoys do not change how much each evidence counts)."""
    cols = ("colink", "ppr", "context_lambda", "weak_ctx", "order_gap", "order_mu", "weak_score", "cohort")
    if lt.height == 0:
        return lt.with_columns(*(pl.lit(None, dtype=pl.Float64).alias(c) for c in cols))
    pairs = list(zip(lt["source_id"], lt["target_id"]))
    col, _ = colink_support(pairs)
    lam = redundancy(pairs) if lam is None else lam
    wc = context_weak(lt["weak_raw"].to_numpy(), col, lam)
    if ctx is not None:
        og = order_gap(pairs, ctx.s_index, ctx.t_index)
        mu = order_coherence(og, pairs=pairs, src_pos=ctx.s_index, tgt_pos=ctx.t_index) if mu is None else mu
    else:
        og, mu = np.full(len(pairs), np.nan), 0.0
    coh = source_cohort(pairs, ctx.SS, ctx.s_index) if ctx is not None else np.full(len(pairs), 0.5)
    final = with_order(wc, np.nan_to_num(og, nan=0.0), mu) if use else lt["weak_raw"].to_numpy()
    return lt.with_columns(
        pl.Series("colink", col, dtype=pl.Float64),
        pl.Series("ppr", ppr_support(pairs), dtype=pl.Float64),
        pl.lit(lam, dtype=pl.Float64).alias("context_lambda"),
        pl.Series("weak_ctx", wc, dtype=pl.Float64),
        pl.Series("order_gap", og, dtype=pl.Float64),
        pl.lit(mu, dtype=pl.Float64).alias("order_mu"),
        pl.Series("weak_score", final, dtype=pl.Float64),
        pl.Series("cohort", coh, dtype=pl.Float64),
    )


def annotate_links(ctx: _Context) -> pl.DataFrame:
    """One row per link with the features every link check uses."""
    rows = []
    for r in ctx.links.iter_rows(named=True):
        i, j = ctx.s_index[r["source_id"]], ctx.t_index[r["target_id"]]
        sim = float(ctx.S[i, j])
        cmp = natlog.compare(ctx.views_s[i], ctx.views_t[j], ctx.idf, ctx.svocab, ctx.tvocab)
        rows.append(
            {
                "source_id": r["source_id"],
                "target_id": r["target_id"],
                "given_score": r["score"],
                "given_label": r["label"],
                "sim": sim,
                "rank_target": int(ctx.rank_t[i, j]),
                "rank_source": int(ctx.rank_s[j, i]),
                "missing_weight": cmp["missing_weight"],
                "extra_weight": cmp["extra_weight"],
                "direction": cmp["label"],
                "direction_score": cmp["score"],
                "direction_reasons": "; ".join(cmp["reasons"]),
                "conflicts": "; ".join(cmp["conflicts"]),
                "missing_terms": ", ".join(surface(t) for t in cmp["missing"]),
            }
        )
    schema = {
        "source_id": pl.String, "target_id": pl.String, "given_score": pl.Float64, "given_label": pl.String,
        "sim": pl.Float64, "rank_target": pl.Int64, "rank_source": pl.Int64, "missing_weight": pl.Float64,
        "extra_weight": pl.Float64, "direction": pl.String, "direction_score": pl.Float64,
        "direction_reasons": pl.String, "conflicts": pl.String, "missing_terms": pl.String,
    }
    df = pl.DataFrame(rows, schema=schema)
    if df.height == 0:
        return df.with_columns(pl.lit(None, dtype=pl.Float64).alias("chance"), pl.lit(None, dtype=pl.Float64).alias("weak_raw"))
    chance = ctx.chance(df["sim"].to_numpy())
    rank_term = np.minimum(1.0, np.log1p(df["rank_target"].to_numpy()) / math.log1p(50))
    raw = (
        WEAK_WEIGHTS["chance"] * chance
        + WEAK_WEIGHTS["rank"] * rank_term
        + WEAK_WEIGHTS["missing"] * df["missing_weight"].to_numpy()
    )
    given = df["given_score"].to_numpy()
    has_given = ~np.isnan(given.astype(np.float64)) if given.dtype != object else np.zeros(len(raw), bool)
    if has_given.any():
        g = np.clip(np.nan_to_num(given.astype(np.float64), nan=0.5), 0, 1)
        raw = np.where(has_given, 0.8 * raw + 0.2 * (1 - g), raw)
    return df.with_columns(pl.Series("chance", chance), pl.Series("weak_raw", raw))


MIN_TESTABLE_TERMS = 2  # fewer key terms than this (general words aside): too short to test alone
HEADING_WORDS = 6        # a clause with sub-clauses and at most this many words (enumerator aside) is a heading
LEADIN_WORDS = 12        # ... or a lead-in ending in ":" with at most this many words


def stub_targets(ids: list[str], texts: list[str], keys: list[list[str]]) -> np.ndarray:
    """True for target clauses with nothing of their own to match: placeholders, lead-ins and bare
    headings that have sub-clauses (their content is in the children), and list items under a
    parent with no key term of their own beyond general words. Structural on purpose: a corpus of
    short titles with no sub-clauses (a checklist's categories) has no stubs."""
    parent = _parents(ids)
    has_child = set(parent.values())
    out = np.zeros(len(ids), bool)
    for j, (c, t) in enumerate(zip(ids, texts)):
        if is_placeholder(t):
            out[j] = True
            continue
        body = re.sub(r"^\s*(\([^()]{1,6}\)\s*)+", "", t).strip()
        n_terms = len([k for k in keys[j] if not is_general(k)])
        words = len(body.split())
        # a bare title is one phrase: "Incident Monitoring. Track and document incidents." has a
        # sentence of its own and is a real (short) clause, not a heading
        title_only = len([x for x in re.split(r"[.;]\s+", body.rstrip(". ")) if x.strip()]) <= 1
        if c in has_child and ((words <= HEADING_WORDS and title_only) or (body.endswith(":") and words <= LEADIN_WORDS)):
            out[j] = True
        elif c in parent and n_terms == 0:  # "(e) other.": no topic at all
            out[j] = True
    return out


def _rank_among_candidates(S: np.ndarray, S_cand: np.ndarray, stub: np.ndarray) -> np.ndarray:
    """Rank (0 = best) of each target in its source's row, counting only non-stub targets as rivals."""
    R = _kernel_rank_desc(S_cand)
    if stub.any():
        Sc = np.where(np.isfinite(S_cand), S_cand, -np.inf)
        for j in np.flatnonzero(stub):
            R[:, j] = (Sc > S[:, j : j + 1]).sum(1)
    return R


def _parents(ids: list[str]) -> dict[str, str]:
    """Each clause id's nearest parent among the ids: the longest other id that it extends, as
    "Article 4(1)(e)" extends "Article 4(1)" or "...(2) ¶1" extends "...(2)"."""
    have = set(ids)
    out: dict[str, str] = {}
    for c in ids:
        cut = c
        while True:
            m = re.search(r"(\s*¶\s*\d+|\([^()]*\)|[.-][^.\-()\s]+)$", cut)
            if not m:
                break
            cut = cut[: m.start()].rstrip()
            if cut in have and cut != c:
                out[c] = cut
                break
    return out


def audit(
    source,
    target,
    mapping,
    *,
    labelled=None,
    reverse=None,
    via: tuple | None = None,
    similarity: str | np.ndarray | SimilarityFn | None = "tfidf",
    checks: Iterable[str] = ALL_CHECKS,
    orphans: bool = False,
    alpha: float = 0.1,
    weak_threshold: float = 0.6,
    partial_threshold: float = 0.5,
    rough_delta: float = 0.5,
    k_terms: int = 6,
    direction: str = "issues",
    synonyms: dict[str, str] | None = None,
    vocabulary: str = "shared",
    context: bool = True,
    combine: str = "auto",
    shapes: str = "linear",
    bridge: bool = True,
    gap_fdr: str = "adaptive",
    gap_statistic: str = "auto",
    seed: int = 0,
) -> Result:
    """Audit `mapping` (source -> target links) and return a Result of findings.

    source, target   path (PDF/DOCX/HTML/text/clause table) or clause DataFrame
    mapping          path or DataFrame with source/target columns (+ optional score, label).
                     The target side may be a quoted passage instead of a clause id (a
                     quote / quote_text / evidence_text column): each quote is looked up in
                     the target corpus (lblkit.quotes) and `result.quote_table` shows where
                     each landed and how.
    labelled         optional links with a known verdict: columns source_id, target_id,
                     correct (bool). Calibrates the weak-link score with Venn-Abers.
    reverse          optional target -> source mapping for the round-trip check
    via              optional (source -> middle, middle -> target) mappings for the triangle check
    similarity       "tfidf" (default), a precomputed source x target matrix, or a function
                     f(texts_a, texts_b) -> matrix (plug in embeddings here)
    synonyms         optional {phrase: canonical} rewrites applied before matching, e.g.
                     {"swap": "derivative", "covered swap entity": "counterparty"}
    direction        "all" emits a direction label for every link, "issues" only for
                     narrower/overlap links, "none" for none
    context          True (default): the weak check blends the text score with mapping
                     context (lblkit.gaps.context), which catches look-alike wrong links in
                     many-to-many mappings; one-to-one mappings are unaffected. False: text only.
    combine          how the weak check adds up its evidence. "fixed": the documented weights
                     (WEAK_WEIGHTS, then mapping context and reading order). "learned": a
                     non-negative additive model fitted on this pair alone, to tell the mapping's
                     links from decoy links swapped into it (random, look-alike and next-door
                     targets); no labels needed (lblkit.gaps.combine.DecoyGAM); its weights are
                     in summary["combiner"]. "auto" (default): fit the learned model, measure on
                     held-out decoys how well each score separates them from the mapping's links,
                     and use the learned one only if it is clearly better (summary["combine_auto"]
                     says which and why). Needs >= 20 links; context=False means "fixed".
                     lblkit.explain splits every score by evidence, whichever is used.
    shapes           for the learned model: "linear" (default) gives each evidence one weight;
                     "monotone" gives each evidence its own bendable curve that never goes down
                     (piecewise linear, bending at the evidence's quartiles; InterpretML's EBM
                     shape functions with a monotonicity rule). It ranks look-alike errors better
                     on the hardest benchmark pairs but flags more correct links at the default
                     weak_threshold (docs: explain, "Bendable shapes"). Needs >= 60 links.
    bridge           True (default): for unlinked clauses, also suggest targets with a word bridge
                     learned from the mapping's credible links (lblkit.gaps.suggest), in the
                     finding's evidence["suggested"] with the word pairs behind each; used only
                     where cross-validation on the mapping says the bridge helps.
    gap_fdr          how the uncovered check controls false gap calls across clauses.
                     "adaptive" (default): Benjamini-Hochberg relaxed by Storey's estimate of the
                     share of unlinked clauses that are not gaps (summary metric
                     gap_null_share); still FDR <= alpha for these conformal p-values (Bates et
                     al. 2023, Theorem 3). "bh": plain Benjamini-Hochberg.
    gap_statistic    what the uncovered check compares. "auto" (default): rehearse on the
                     mapping (hide each credible clause's links in turn, as a forgotten link
                     and as gaps) and use the look-alike clauses' votes (lblkit.gaps.gapstat)
                     where they tell gaps from forgotten links clearly better than similarity
                     does; summary metric gap_statistic says which. "similarity": best similarity.
    vocabulary       "shared" (default): direction and partial-coverage checks only count
                     key terms the other corpus uses somewhere, so drafting-style words
                     ('competent authority' vs 'Commission') do not read as missing scope.
                     Terms the target corpus never uses are still listed in partial-coverage
                     evidence. "all": count every key term.
    """
    if vocabulary not in ("shared", "all"):
        raise ValueError("vocabulary must be 'shared' or 'all'")
    if combine not in ("fixed", "learned", "auto"):
        raise ValueError("combine must be 'fixed', 'learned' or 'auto'")
    if gap_statistic not in ("auto", "similarity"):
        raise ValueError("gap_statistic must be 'auto' or 'similarity'")
    if gap_fdr not in ("adaptive", "bh"):
        raise ValueError("gap_fdr must be 'adaptive' or 'bh'")
    checks = set(checks)
    unknown = checks - set(ALL_CHECKS)
    if unknown:
        raise ValueError(f"unknown checks {sorted(unknown)}; choose from {ALL_CHECKS}")
    src = _as_corpus(source, "source")
    tgt = _as_corpus(target, "target")
    warnings: list[str] = []
    links, quote_table = _as_mapping_quoted(mapping, tgt, warnings)

    from ..io import reconcile_ids

    links = reconcile_ids(links, src["clause_id"].to_list(), tgt["clause_id"].to_list(), warnings)

    ctx = _Context(src, tgt, links, similarity, k_terms, seed, synonyms)
    if vocabulary == "all":
        ctx.svocab = ctx.tvocab = None
    lt = add_context(annotate_links(ctx), use=context, ctx=ctx)
    findings: list[Finding] = []
    metrics: dict = {}
    combiner = None
    combine_used, combine_why = "fixed", None
    if combine in ("learned", "auto") and context:
        if lt.height >= 20 and len(ctx.tid) >= 5:
            from .combine import AUTO_MARGIN, DecoyGAM, fixed_from_evidence

            fx = fixed_from_evidence(float(lt["context_lambda"][0]), float(lt["order_mu"][0])) if combine == "auto" else None
            if shapes not in ("linear", "monotone"):
                raise ValueError(f"shapes must be 'linear' or 'monotone', got {shapes!r}")
            shape = shapes if (shapes == "linear" or lt.height >= 60) else "linear"
            if shape != shapes:
                warnings.append("shapes='monotone' needs at least 60 links; used one weight per evidence")
            gam = DecoyGAM(seed=seed, shape=shape).fit(ctx, lt, fixed_score=fx)
            if combine == "learned" or gam.decoy_auc.get("learned", 0) >= gam.decoy_auc.get("fixed", 1) + AUTO_MARGIN:
                combiner = gam
                lt = lt.with_columns(pl.Series("comb_logit", gam.logit(lt), dtype=pl.Float64),
                                     pl.Series("weak_score", gam.prob(lt), dtype=pl.Float64))
                combine_used = "learned"
            if combine == "auto":
                combine_why = {"decoy_auc": {k: round(v, 4) for k, v in gam.decoy_auc.items()}, "chose": combine_used,
                               "weights": {k: round(v, 4) for k, v in gam.weights.items()}, "shapes": gam.shape}
        else:
            warnings.append(f"combine={combine!r} needs at least 20 links and 5 target clauses; used the fixed weights")

    # per-clue pushes for every link (lblkit.explain): typical score + pushes = the link's score
    pushes: list[dict] = [{} for _ in range(lt.height)]
    typical = None
    if "weak" in checks and lt.height:
        from ..explain import FEATURES, contributions

        ct = contributions(lt, context, combiner)
        typical = float(ct["score"].mean())
        cols = {f: ct[f"c_{f}"].to_numpy() - float(ct[f"c_{f}"].mean()) for f in FEATURES}
        pushes = [{f: round(float(cols[f][k]), 4) for f in FEATURES if abs(cols[f][k]) >= 0.005} for k in range(lt.height)]

    # ---------------------------------------------------------------- weak links (+ calibration)
    weak_prob = None
    if labelled is not None and lt.height:
        lab = _as_labelled(labelled)
        joined = lt.join(lab, on=["source_id", "target_id"], how="inner")
        if joined.height >= 10 and joined["correct"].n_unique() == 2:
            va = VennAbers().fit(joined["weak_score"].to_numpy(), (~joined["correct"]).cast(pl.Int8).to_numpy())
            p, p0, p1 = va.predict(lt["weak_score"].to_numpy())
            weak_prob = (p, p0, p1)
            metrics["weak_calibration"] = {"labelled_links": joined.height, "wrong": int((~joined["correct"]).sum())}
        else:
            warnings.append("labelled links need >= 10 rows with both verdicts; weak-link scores left uncalibrated")
    # conformal outlier test among links: are this link's raw scores unusual for the corpus' links?
    if lt.height:
        raw = lt["weak_score"].to_numpy()
        pvals = conformal_pvalues(raw, raw, higher_is_stranger=True)
        qvals = benjamini_hochberg(pvals)
    weak_keys: set[tuple[str, str]] = set()
    linked_targets: dict[str, set[str]] = {}
    for r in lt.iter_rows(named=True):
        linked_targets.setdefault(r["source_id"], set()).add(r["target_id"])
    if "weak" in checks and lt.height:
        for k, r in enumerate(lt.iter_rows(named=True)):
            i = ctx.s_index[r["source_id"]]
            if weak_prob is not None:
                score, calibrated, interval = float(weak_prob[0][k]), True, [float(weak_prob[1][k]), float(weak_prob[2][k])]
                flag = score >= 0.5
            else:
                score, calibrated, interval = float(r["weak_score"]), False, None
                flag = score >= weak_threshold or qvals[k] <= alpha
            if not flag:
                continue
            weak_keys.add((r["source_id"], r["target_id"]))
            better = None
            for j in np.argsort(-ctx.S_cand[i])[:5]:
                if ctx.t_stub[j]:  # only stubs left: no rival
                    break
                if ctx.tid[j] in linked_targets.get(r["source_id"], set()):
                    continue
                if ctx.S[i, j] > r["sim"] + 0.1:
                    better = {"target_id": ctx.tid[j], "sim": float(ctx.S[i, j])}
                break
            bits = []
            if r["chance"] > 0.2:
                bits.append(f"{r['chance']:.0%} of random clause pairs are at least this similar (similarity {r['sim']:.2f})")
            if r["rank_target"] >= 10:
                bits.append(f"the target ranks #{r['rank_target'] + 1} of {int((~ctx.t_stub).sum())} for this source")
            if r["missing_terms"]:
                bits.append(f"target never mentions {r['missing_terms']}")
            if better:
                bits.append(f"{better['target_id']} looks closer (similarity {better['sim']:.2f})")
            if context and r["context_lambda"] >= 0.3 and r["weak_ctx"] > r["weak_raw"]:
                sib = sorted(linked_targets.get(r["source_id"], set()) - {r["target_id"]})
                if not sib:
                    bits.append("it is this source's only link in a mapping where sources usually share several targets")
                elif (r["colink"] or 0) < 0.1:
                    bits.append(f"no other source that links to {', '.join(sib[:3])}{' and others' if len(sib) > 3 else ''} also links here")
                else:
                    bits.append(f"few sources that link to this source's other targets also link here (overlap {r['colink']:.2f})")
            og = r.get("order_gap")
            if context and (r.get("order_mu") or 0) >= 0.3 and og is not None and not math.isnan(og) and og >= 0.5:
                d = int(round(math.expm1(og * math.log1p(max(2, len(ctx.tid))))))
                bits.append(f"its target sits about {d} clauses away from the targets of the neighbouring source clauses, in a mapping that mostly follows reading order")
            reason = "Weak link: " + ("; ".join(bits) if bits else "low overall support") + "."
            findings.append(
                Finding(
                    kind="weak_link", score=score, calibrated=calibrated, interval=interval,
                    source=[r["source_id"]], target=[r["target_id"]], method="weak" + ("+venn_abers" if calibrated else ""),
                    reason=reason,
                    evidence={
                        "sim": r["sim"], "chance": r["chance"], "rank_target": r["rank_target"],
                        "missing_weight": r["missing_weight"], "raw": r["weak_raw"],
                        "colink": r["colink"], "ppr": r["ppr"], "context_lambda": r["context_lambda"],
                        "with_context": r["weak_ctx"], "order_gap": r.get("order_gap"), "order_mu": r.get("order_mu"),
                        "conformal_q": float(qvals[k]), "better_candidate": better,
                        "pushes": pushes[k], "typical": typical, "push_scale": "log-odds" if combiner is not None else "score",
                    },
                )
            )

    # ---------------------------------------------------------------- conflicts and direction
    for r in lt.iter_rows(named=True):
        if "conflict" in checks and r["conflicts"]:
            findings.append(
                Finding(
                    kind="conflict", score=0.75, source=[r["source_id"]], target=[r["target_id"]], method="natlog",
                    label="conflict", reason=f"Linked clauses disagree: {r['conflicts']}.",
                    evidence={"sim": r["sim"]},
                )
            )
        if "direction" in checks and direction != "none":
            lab = r["direction"]
            if direction == "all" or lab in ("narrower", "overlap"):
                sev = "info" if lab in ("equivalent", "broader", "undetermined") else ("low" if lab == "overlap" else "medium")
                if lab == "conflict":
                    continue
                findings.append(
                    Finding(
                        kind="direction", score=r["direction_score"], severity=sev, label=lab,
                        source=[r["source_id"]], target=[r["target_id"]], method="natlog",
                        reason=_DIRECTION_TEXT[lab] + (f": {r['direction_reasons']}." if r["direction_reasons"] else "."),
                        evidence={"olir": natlog.OLIR.get(lab), "missing_weight": r["missing_weight"], "extra_weight": r["extra_weight"]},
                    )
                )

    # ---------------------------------------------------------------- coverage status per source
    strong = lt.filter(~pl.struct("source_id", "target_id").map_elements(
        lambda s: (s["source_id"], s["target_id"]) in weak_keys, return_dtype=pl.Boolean)) if lt.height else lt
    linked_any = set(lt["source_id"]) if lt.height else set()
    linked_strong = set(strong["source_id"]) if strong.height else set()
    covered = np.array([c in linked_strong for c in ctx.sid])
    targets_of: dict[str, list[str]] = {}
    for r in strong.iter_rows(named=True):
        targets_of.setdefault(r["source_id"], []).append(r["target_id"])

    # ---------------------------------------------------------------- uncovered (conformal + BH)
    uncovered_idx = [i for i, c in enumerate(ctx.sid) if not covered[i]]
    # clauses with nothing to test: a reader's placeholder for a skipped table or figure, or a list
    # item too short to carry a topic ("(e) other."). They get an info finding, not a p-value, so
    # they neither rank as gaps nor shift the other clauses' error control.
    placeholder = {i for i, c in enumerate(ctx.stext) if is_placeholder(c)}
    short = {i for i in range(len(ctx.sid)) if i not in placeholder
             and len([t for t in ctx.skey[i] if not is_general(t)]) < MIN_TESTABLE_TERMS}
    parent_of = _parents(ctx.sid)
    if "uncovered" in checks:
        for i in [i for i in uncovered_idx if i in placeholder or i in short]:
            par = parent_of.get(ctx.sid[i])
            par_ok = par is not None and covered[ctx.s_index[par]]
            if i in placeholder:
                label, reason = "placeholder", ("A placeholder for content the reader skipped (a table or figure), so "
                                                "there is no text to compare. Check the original document.")
            elif par_ok:
                label, reason = "covered_by_parent", (f"Too little text to test on its own; its parent clause {par} "
                                                      f"has a credible link.")
            else:
                label, reason = "too_short", ("Too little text to test on its own"
                                              + (f", and its parent clause {par} has no credible link either."
                                                 if par is not None else "."))
            findings.append(Finding(kind="uncovered", score=0.0, severity="info", label=label, source=[ctx.sid[i]],
                                    target=[], method="conformal+bh", reason=reason,
                                    evidence={"best_sim": float(ctx.S[i].max()), "parent": par}))
    uncovered_idx = [i for i in uncovered_idx if i not in placeholder and i not in short]
    gap_q: dict[int, float] = {}
    suggested: dict[str, list[dict]] = {}
    cand_sets: dict[str, list[str]] = {}
    set_level = float("nan")
    if "uncovered" in checks and uncovered_idx and strong.height and bridge:
        # targets suggested by the word bridge learned from the credible links (lblkit.gaps.bridge)
        from .bridge import suggest as _suggest

        try:
            sg = _suggest(src, tgt, strong.select("source_id", "target_id"), sources=[ctx.sid[i] for i in uncovered_idx],
                          k=6, seed=seed)
        except ValueError:
            sg = None
        if sg is not None and sg.sets:
            stub = getattr(ctx, "t_stub", None)  # headings and lead-ins are never candidates
            drop = {ctx.tid[j] for j in np.flatnonzero(stub)} if stub is not None else set()
            cand_sets = {k: [t for t in v if t not in drop] for k, v in sg.sets.items()}
            set_level = 1.0 - sg.set_alpha
        if sg is not None and (sg.weight > 0 or sg.neighbour_weight > 0 or getattr(sg, "order_weight", 0) > 0):
            stub_ids = {ctx.tid[j] for j in np.flatnonzero(ctx.t_stub)}
            cand = sg.candidates.filter(~pl.col("target_id").is_in(list(stub_ids)))
            cand = (cand.sort(["source_id", "rank"]).with_columns((pl.int_range(pl.len()).over("source_id") + 1).alias("rank"))
                    .filter(pl.col("rank") <= 3))  # re-ranked among non-stub targets
            for r in cand.iter_rows(named=True):
                why = sg.why(r["source_id"], r["target_id"], top=3) if sg.weight > 0 else []
                nbs = sg.neighbours(r["source_id"], r["target_id"], top=3) if sg.neighbour_weight > 0 else []
                suggested.setdefault(r["source_id"], []).append(
                    {"target_id": r["target_id"], "rank": r["rank"],
                     "word_pairs": [f"{w['source_word']} -> {w['target_word']} ({w['links']} links)" for w in why],
                     "linked_lookalikes": [n["source_id"] for n in nbs]})
    if "uncovered" in checks and uncovered_idx:
        own = {ctx.s_index[s]: [ctx.t_index[t] for t in ts] for s, ts in targets_of.items()}
        if gap_statistic == "auto":
            from .gapstat import rehearse

            gs = rehearse(ctx.S, ctx.SS, own, uncovered_idx, seed=seed, S_cand=getattr(ctx, "S_cand", None))
        else:
            gs = {"statistic": "similarity", "rehearsal_auc": {},
                  "cal": np.array([max(ctx.S[i, j] for j in js) for i, js in own.items()], dtype=float),
                  "best": np.array([float(ctx.S_cand[i].max()) for i in uncovered_idx], dtype=float)}
        cal, stat_best = gs["cal"], gs["best"]
        best = np.array([float(ctx.S_cand[i].max()) for i in uncovered_idx])  # stub targets are no match
        best[~np.isfinite(best)] = 0.0
        metrics["gap_statistic"] = {"used": gs["statistic"], "rehearsal_auc": {k: round(v, 4) for k, v in gs["rehearsal_auc"].items()}}
        # H0: the clause has a real match: its statistic (best similarity, or the look-alikes' strongest
        # vote when the rehearsal chose votes) looks like real matches'.
        p = conformal_pvalues(stat_best, cal, higher_is_stranger=False) if len(cal) else np.ones(len(best))
        if gap_fdr == "adaptive":
            # Storey: if most unlinked clauses are real gaps, BH is needlessly strict; estimate the
            # share that are not and relax by it. Still FDR <= alpha for conformal p-values.
            q, pi0 = adaptive_bh(p, len(cal))
        else:
            q, pi0 = benjamini_hochberg(p), 1.0
        metrics["gap_null_share"] = round(float(pi0), 4)
        # the similarity at which a clause stops testing as a gap (before the multiple-testing step):
        # read off the sorted reference scores, as lblkit.explain's gap() does (NaN when they are votes)
        cal_sorted = np.sort(cal)
        need = int(math.ceil(alpha * (len(cal) + 1) - 1))
        flip = float(cal_sorted[need - 1]) if 0 < need <= len(cal) else float("nan")
        if gs["statistic"] != "similarity":
            flip = float("nan")  # the reference is votes, not similarities
        for k, i in enumerate(uncovered_idx):
            gap_q[i] = float(q[k])
            top = [j for j in np.argsort(-ctx.S_cand[i])[:3] if not ctx.t_stub[j]]
            key_i = [t for t in ctx.skey[i] if not is_general(t)]
            cands = [{"target_id": ctx.tid[j], "sim": float(ctx.S[i, j]),
                      "shared": [surface(t) for t in key_i if t in ctx.tterms[j]][:5],
                      "lacks": [surface(t) for t in key_i if t not in ctx.tterms[j]][:5]} for j in top]
            only_weak = ctx.sid[i] in linked_any
            likely_gap = q[k] <= alpha
            too_few = 1.0 / (len(cal) + 1.0) > alpha
            vt = int(gs["top"][k]) if gs["statistic"] == "neighbours" else -1
            voted = ctx.tid[vt] if vt >= 0 else None  # None: no look-alike votes anywhere
            lead = voted if voted is not None else cands[0]["target_id"]
            if too_few:
                reason = (
                    f"No credible link. Best candidate {lead} (similarity {float(ctx.S[i, ctx.t_index[lead]]):.2f}); with only "
                    f"{len(cal)} known matches the tool cannot yet tell a real gap from a missing link."
                )
            elif gs["statistic"] == "neighbours" and likely_gap:
                reason = (
                    f"No credible link, and the clauses that read most like it do not point anywhere a real match "
                    f"would: their strongest shared target gets a vote of {stat_best[k]:.2f}, lower than real matches "
                    f"get (p={p[k]:.3f}, q={q[k]:.3f}). Best similarity {best[k]:.2f}."
                )
            elif gs["statistic"] == "neighbours" and p[k] >= 0.2:
                reason = (
                    f"No credible link, but the clauses that read most like it are linked to "
                    f"{voted} (vote {stat_best[k]:.2f}, typical of real matches; p={p[k]:.2f}). "
                    f"Probably a missing link."
                )
            elif gs["statistic"] == "neighbours":
                reason = (
                    (f"No credible link. The clauses that read most like it point to {voted} less "
                     f"strongly than real matches usually are (vote {stat_best[k]:.2f}; p={p[k]:.2f}), but not unusually "
                     f"enough to call a gap.") if voted is not None else
                    (f"No credible link, and the clauses that read most like it are linked nowhere it could go "
                     f"(no votes; p={p[k]:.2f}), but with all unlinked clauses tested at once that is not enough to "
                     f"call a gap. Closest by wording: {lead}.")
                )
            elif likely_gap:
                sh = cands[0]["shared"]
                reason = (
                    f"No credible link, and nothing in the target resembles it as closely as real matches do "
                    f"(best similarity {best[k]:.2f}; p={p[k]:.3f}, q={q[k]:.3f}). The closest, {cands[0]['target_id']}, "
                    + (f"shares only {', '.join(sh)}" if sh else "shares none of its key words")
                    + (f"; a target as similar as {flip:.2f} would make it read as a missing link." if flip == flip else ".")
                )
            elif p[k] >= 0.2:
                reason = (
                    f"No credible link, but {cands[0]['target_id']} looks like a match "
                    f"(similarity {best[k]:.2f}, as close as many real matches are on this pair; p={p[k]:.2f}). Probably a missing link."
                )
            else:
                reason = (
                    f"No credible link. The closest target, {cands[0]['target_id']}, is less similar than most real "
                    f"matches (similarity {best[k]:.2f}; p={p[k]:.2f}), but not unusual enough to call a gap."
                )
            sug = suggested.get(ctx.sid[i], [])
            if sug and sug[0]["target_id"] != lead:
                if sug[0].get("linked_lookalikes"):
                    reason += (f" Look-alike clauses already link {sug[0]['target_id']} "
                               f"({', '.join(sug[0]['linked_lookalikes'][:2])}).")
                elif sug[0]["word_pairs"]:
                    reason += (f" The mapping's own word pairs point to {sug[0]['target_id']} "
                               f"({'; '.join(sug[0]['word_pairs'][:2])}).")
            cset = cand_sets.get(ctx.sid[i])
            if cset and not likely_gap and len(cset) <= 3:
                reason += (f" If a link was forgotten, the right target is among {', '.join(cset)} "
                           f"({set_level:.0%} candidate set).")
            if only_weak:
                reason = "Only weak links. " + reason
            findings.append(
                Finding(
                    kind="uncovered", score=1 - q[k] if likely_gap else max(0.2, 1 - p[k]) * 0.6,
                    severity="high" if likely_gap else "medium",
                    label="undetermined" if too_few else ("likely_gap" if likely_gap else "missing_link"),
                    source=[ctx.sid[i]], target=[lead] if not likely_gap else [],
                    method="conformal+bh", reason=reason,
                    evidence={"best_sim": float(best[k]), "p": float(p[k]), "q": float(q[k]), "null_share": float(pi0), "statistic": gs["statistic"],
                              "statistic_value": float(stat_best[k]),
                              **({"voted_target": voted} if voted is not None else {}),
                              "candidates": cands,
                              "suggested": suggested.get(ctx.sid[i], []),
                              **({"candidate_set": cset[:10], "candidate_set_size": len(cset),
                                  "candidate_set_level": set_level} if cset else {}),
                              "only_weak_links": only_weak, "calibration_matches": int(len(cal)),
                              "sim_to_read_as_missing_link": flip},
                )
            )

    # ---------------------------------------------------------------- partial coverage
    partial_idx: list[int] = []
    if "partial" in checks:
        for s, ts in targets_of.items():
            i = ctx.s_index[s]
            if i in placeholder or i in short:
                continue
            union = frozenset().union(*(ctx.tterms[ctx.t_index[t]] for t in ts))
            absent = [t for t in ctx.skey[i] if not is_general(t) and ctx.tvocab is not None and t not in ctx.tvocab]
            key = [t for t in ctx.skey[i] if t not in absent and not is_general(t)]
            miss = [t for t in key if t not in union]
            shown = [surface(t) for t in miss]
            if not key:
                continue
            w = sum(ctx.idf.get(t, 1) for t in miss) / sum(ctx.idf.get(t, 1) for t in key)
            if w >= partial_threshold:
                partial_idx.append(i)
                findings.append(
                    Finding(
                        kind="partial_coverage", score=float(w), source=[s], target=ts, method="element_check",
                        reason=f"Linked target clause(s) never mention {', '.join(shown)}.",
                        evidence={"missing": shown, "missing_weight": float(w),
                                  "not_in_target_vocabulary": [surface(t) for t in absent]},
                    )
                )

    # ---------------------------------------------------------------- FCA combination gaps
    if "combination" in checks:
        contexts = ctx.tterms
        vocab_t = frozenset().union(*contexts) if contexts else frozenset()
        for i in sorted(set(uncovered_idx) | set(partial_idx)):
            X = [t for t in ctx.skey[i] if t in vocab_t]
            cg = combination_gap(X, contexts, min_fraction=0.5, min_size=3)
            if cg is None:
                continue
            wit = [ctx.tid[w] for w in cg["witnesses"]]
            cg["attributes"] = [surface(a) for a in cg["attributes"]]
            cg["largest_covered"] = [[surface(a) for a in m] for m in cg["largest_covered"]]
            best_parts = cg["largest_covered"][0] if cg["largest_covered"] else []
            findings.append(
                Finding(
                    kind="combination_gap", score=0.4 + 0.5 * cg["covered_fraction"], source=[ctx.sid[i]], target=wit[:1],
                    method="fca_closure",
                    reason=(
                        f"The target puts {', '.join(best_parts)} together ({wit[0]}) but never with "
                        f"{', '.join(a for a in cg['attributes'] if a not in best_parts)}, though each appears "
                        f"somewhere on its own."
                    ),
                    evidence={**cg, "witnesses": wit},
                )
            )

    # ---------------------------------------------------------------- rough sets
    if "rough" in checks and len(ctx.sid) > 2:
        SS = ctx.SS.copy()
        np.fill_diagonal(SS, 0)
        for item in rough_neighbourhoods(SS, covered, delta=rough_delta):
            i = item["index"]
            nb = item["neighbours"]
            cand: dict[str, float] = {}
            for j in nb:
                for t in targets_of.get(ctx.sid[j], []):
                    if ctx.t_stub[ctx.t_index[t]]:  # a neighbour's link to a heading is no candidate
                        continue
                    cand[t] = max(cand.get(t, 0.0), float(ctx.S[i, ctx.t_index[t]]))
            cands = sorted(cand.items(), key=lambda kv: -kv[1])[:3]
            names = ", ".join(ctx.sid[j] for j in nb[:3])
            findings.append(
                Finding(
                    kind="inconsistent_coverage", score=0.5 + 0.4 * item["neighbour_covered_fraction"] * float(SS[i, nb].max()),
                    source=[ctx.sid[i]], target=[c for c, _ in cands[:1]], method="rough_sets",
                    reason=(
                        f"Look-alike source clauses ({names}) are mapped, this one "
                        + ("has only weak links" if ctx.sid[i] in linked_any else "has no link")
                        + (f"; their target {cands[0][0]} is a candidate." if cands else ".")
                    ),
                    evidence={"neighbours": [ctx.sid[j] for j in nb], "neighbour_covered_fraction": item["neighbour_covered_fraction"],
                              "candidates": [{"target_id": c, "sim": s} for c, s in cands]},
                )
            )

    # ---------------------------------------------------------------- JSM gap patterns
    if "jsm" in checks:
        pos_idx = sorted(set(uncovered_idx))
        positives = [frozenset(t for t in ctx.skey[i] if not is_general(t)) for i in pos_idx]
        negatives = [ctx.sterms[i] for i in range(len(ctx.sid)) if covered[i]]
        for h in jsm_hypotheses(positives, negatives):
            h["attributes"] = [surface(a) for a in h["attributes"]]
            h["tests"] = [[surface(a) for a in t] for t in h["tests"]]
            members = [ctx.sid[pos_idx[k]] for k in h["support"]]
            sup = len(members)
            tests = h["tests"]
            show = " + ".join(tests[0]) if tests else " + ".join(h["attributes"])
            findings.append(
                Finding(
                    kind="gap_pattern", score=sup / (sup + 1.0), severity=severity_for(sup / (sup + 1.0) - 0.1),
                    source=members, target=[], method="jsm",
                    reason=(
                        f"All {sup} unmapped clauses share {', '.join(h['attributes'])}, and no mapped clause mentions "
                        f"{show}: this topic looks uncovered as a whole."
                    ),
                    evidence={"attributes": h["attributes"], "dead_end_tests": tests},
                )
            )

    # ---------------------------------------------------------------- cycles
    if "cycles" in checks:
        ab = [(r["source_id"], r["target_id"]) for r in links.iter_rows(named=True)]
        if reverse is not None:
            ba_df = _as_mapping(reverse)
            ba = [(r["source_id"], r["target_id"]) for r in ba_df.iter_rows(named=True)]
            for item in round_trip(ab, ba):
                findings.append(
                    Finding(
                        kind="cycle_inconsistency", score=0.6, source=[item["source"]], target=[item["target"]],
                        method="round_trip", label="not_reciprocated",
                        reason=f"The reverse mapping sends {item['target']} to {', '.join(item['reverse_targets'][:3])}, not back to {item['source']}.",
                        evidence=item,
                    )
                )
        if via is not None:
            am, mb = (_as_mapping(v) for v in via)
            a_m = [(r["source_id"], r["target_id"]) for r in am.iter_rows(named=True)]
            m_b = [(r["source_id"], r["target_id"]) for r in mb.iter_rows(named=True)]
            tri = triangle(a_m, m_b, ab)
            for item in tri["unsupported"]:
                findings.append(
                    Finding(
                        kind="cycle_inconsistency", score=0.65, source=[item["source"]], target=[item["target"]],
                        method="triangle", label="unsupported_direct_link",
                        reason=f"No path through the middle mapping supports this link; {item['source']} goes via {', '.join(item['via_candidates'][:3])}.",
                        evidence=item,
                    )
                )
            for item in tri["missing"]:
                findings.append(
                    Finding(
                        kind="cycle_inconsistency", score=min(0.9, 0.45 + 0.1 * item["paths"]), source=[item["source"]], target=[item["target"]],
                        method="triangle", label="missing_direct_link",
                        reason=f"{item['paths']} path(s) through {', '.join(item['via'][:3])} connect these, but the direct mapping has no link"
                        + ("." if item["source_has_direct_links"] else " (and no direct link at all for this source)."),
                        evidence=item,
                    )
                )

    # ---------------------------------------------------------------- orphans
    if orphans:
        mapped_t = set(lt["target_id"]) if lt.height else set()
        for j, t in enumerate(ctx.tid):
            if t not in mapped_t:
                findings.append(
                    Finding(kind="unmapped_target", score=0.2, severity="info", source=[], target=[t], method="orphan",
                            reason="No source clause maps to this target clause (it may be an extra requirement).")
                )

    res = Result(
        tool="gaps",
        findings=findings,
        inputs={"source": _describe(source, src), "target": _describe(target, tgt), "mapping": {"links": links.height,
                **({"quotes": quote_table.height, "quotes_found": int(quote_table["target_id"].is_not_null().sum()),
                    "quote_methods": dict(sorted(quote_table["method"].value_counts().iter_rows()))}
                   if quote_table is not None else {})}},
        params={
            "checks": sorted(checks), "similarity": ctx.similarity_name, "alpha": alpha, "weak_threshold": weak_threshold,
            "partial_threshold": partial_threshold, "rough_delta": rough_delta, "k_terms": k_terms, "direction": direction,
            "weak_weights": WEAK_WEIGHTS, "combine": combine, "shapes": shapes, "gap_fdr": gap_fdr, "gap_statistic": gap_statistic, "combine_used": combine_used, "seed": seed,
        },
        summary={
            "source_clauses": len(ctx.sid),
            "target_clauses": len(ctx.tid),
            "links": lt.height,
            "sources_covered": int(covered.sum()),
            "coverage": round(float(covered.mean()) if len(covered) else 0.0, 4),
            "direction_labels": dict(lt.group_by("direction").len().iter_rows()) if lt.height else {},
            **({"combiner": {"weights": {k: round(v, 4) for k, v in combiner.weights.items()},
                             "weights_90ci": {k: [round(a, 4), round(c, 4)] for k, (a, c) in combiner.weights_ci.items()},
                             "intercept": round(combiner.intercept, 4), "decoys": combiner.n_decoys,
                             "shapes": combiner.shape,
                             **({"curves": combiner.curves()} if combiner.shape == "monotone" else {})}}
               if combiner is not None else {}),
            **({"combine_auto": combine_why} if combine_why is not None else {}),
        },
        metrics=metrics,
        warnings=warnings,
    )
    res.link_table = lt  # type: ignore[attr-defined]
    res.quote_table = quote_table  # type: ignore[attr-defined]
    res._gaps_ctx = ctx  # type: ignore[attr-defined]  # texts and vectors, read by lblkit.explain
    res._gaps_flag = {"weak_threshold": weak_threshold, "alpha": alpha, "context": context,  # type: ignore[attr-defined]
                      "calibrated": weak_prob is not None, "weak_keys": weak_keys, "combiner": combiner}
    return res.finalize()


def _as_labelled(x) -> pl.DataFrame:
    df = x if isinstance(x, pl.DataFrame) else pl.read_csv(x, infer_schema_length=0)
    cols = {c.lower(): c for c in df.columns}
    s = cols.get("source_id") or cols.get("source")
    t = cols.get("target_id") or cols.get("target")
    c = cols.get("correct") or cols.get("is_correct") or cols.get("verdict")
    if not (s and t and c):
        raise ValueError("labelled links need source_id, target_id and correct columns")
    corr = df[c]
    if corr.dtype != pl.Boolean:
        corr = corr.cast(pl.String).str.to_lowercase().is_in(["1", "true", "yes", "correct", "y"])
    return pl.DataFrame({"source_id": df[s].cast(pl.String), "target_id": df[t].cast(pl.String), "correct": corr})
