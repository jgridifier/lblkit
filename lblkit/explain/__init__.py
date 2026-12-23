"""Glass-box explanations for the wrong-link verdicts of `lblkit.gaps.audit`.

The weak-link score is already a generalised additive model (a GAM): a sum of one curve per
piece of evidence, with no hidden interactions. That is the shape InterpretML's Explainable
Boosting Machine learns; lblkit's curves are fixed and documented instead of learned. So every
verdict can be explained *exactly*, the way an EBM explains its predictions:

    from lblkit.gaps import audit
    from lblkit.explain import explain

    res = audit("eu.md", "us.md", "mapping.csv")
    ex = explain(res)
    ex.global_importance()             # which evidence moves scores most in this mapping
    ex.local("eu:Art. 5", "us:23.152") # one link: typical score + each push = its score
    ex.terms("eu:Art. 5", "us:23.152") # which shared words the similarity rests on
    ex.counterfactual("eu:Art. 5", "us:23.152")   # what would have to change to pass
    ex.shapes()                        # each evidence curve, for a chart
    ex.gap("eu:Art. 9")                # an unlinked clause: real gap or missing link?
    ex.report("explained.html")        # all of it on one page

What is exact and what is not:

  local / global     exact. The contributions add up to the score to floating-point
                     precision (checked in tests). Measured from the mapping's average
                     link, they are the link's Shapley values: for an additive model with
                     the average as baseline the two coincide, so there is no sampling and
                     no approximation.
  terms              exact for the default tf-idf similarity (cosine = a sum over shared
                     features). For a plugged-in similarity function, each shared key term
                     is masked and the drop measured (occlusion): marked approximate.
  counterfactual     exact for one evidence at a time, holding the rest fixed, against the
                     score threshold. A link flagged by the conformal outlier test is said
                     to be so, since that test ranks it against the other links.
  fragility          what share of the similarity the top 1 and 3 shared terms carry, and
                     the effective number of shared terms (inverse Simpson). Diagnostic,
                     not part of the score; see docs/content/techniques/explain.md for how
                     far it helps.

With `audit(..., combine="learned")` the score is the decoy-trained additive model
(lblkit.gaps.combine): contributions are then in log-odds, the weights are the model's own, and
the same identities hold.

Nothing here refits anything: it reads the audit's own link table, vectors and combiner.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

from ..gaps import natlog
from ..gaps.context import W_ORDER, W_TEXT
from ..gaps.core import WEAK_WEIGHTS
from ..gaps.text import surface

FEATURES = ("chance", "rank", "missing", "given", "context", "ppr", "order", "cohort")
LABEL = {
    "chance": "similarity vs random pairs",
    "rank": "rank of the target for this source",
    "missing": "source key terms the target never mentions",
    "given": "the mapping's own confidence score",
    "context": "no co-links with the source's other targets",
    "ppr": "no two-step paths through the mapping",
    "order": "out of reading order with neighbouring links",
    "cohort": "reads unlike the target's other sources",
}
_RANK_SCALE = math.log1p(50)

__all__ = ["Explanation", "explain", "contributions", "FEATURES", "LABEL", "fragility"]


# ----------------------------------------------------------------------------- the model, written out


def _rank_term(rank: np.ndarray) -> np.ndarray:
    return np.minimum(1.0, np.log1p(rank) / _RANK_SCALE)


def _evidence(lt: pl.DataFrame) -> dict[str, np.ndarray]:
    """Each evidence as a number in [0, 1], higher = more like a wrong link."""
    n = lt.height
    f = lambda c, d: lt[c].cast(pl.Float64).to_numpy() if c in lt.columns else np.full(n, d)  # noqa: E731
    given = f("given_score", np.nan)
    return {
        "chance": f("chance", 0.0),
        "rank": _rank_term(f("rank_target", 0.0)),
        "missing": f("missing_weight", 0.0),
        "given": np.where(np.isnan(given), 0.0, 1.0 - np.clip(np.nan_to_num(given, nan=0.5), 0, 1)),
        "context": 1.0 - np.nan_to_num(f("colink", np.nan), nan=0.0),
        "ppr": 1.0 - f("ppr", 0.5),
        "order": np.nan_to_num(f("order_gap", np.nan), nan=0.0),
        "cohort": f("cohort", 0.5),
    }


def _fixed_coefficients(lt: pl.DataFrame, context: bool) -> dict[str, np.ndarray]:
    """Per link, the multiplier in front of each evidence in the fixed score
    (lblkit.gaps.core.annotate_links, context.context_weak, context.with_order)."""
    n = lt.height
    given = lt["given_score"].cast(pl.Float64).to_numpy()
    has_given = ~np.isnan(given)
    m = np.where(has_given, 0.8, 1.0)
    lam = lt["context_lambda"].fill_null(0.0).to_numpy().astype(float) if context else np.zeros(n)
    mu = lt["order_mu"].fill_null(0.0).to_numpy().astype(float) if (context and "order_mu" in lt.columns) else np.zeros(n)
    o = 1.0 - W_ORDER * mu
    a = o * (1.0 - lam * (1.0 - W_TEXT))
    return {
        "chance": a * m * WEAK_WEIGHTS["chance"], "rank": a * m * WEAK_WEIGHTS["rank"], "missing": a * m * WEAK_WEIGHTS["missing"],
        "given": np.where(has_given, a * 0.2, 0.0), "context": o * lam * (1.0 - W_TEXT), "ppr": np.zeros(n),
        "order": W_ORDER * mu, "cohort": np.zeros(n),
    }


def contributions(link_table: pl.DataFrame, context: bool = True, combiner=None) -> pl.DataFrame:
    """One row per link: each evidence (x_<f>), its weight (k_<f>) and its contribution
    (c_<f> = k_<f> * x_<f>). intercept + the c_ columns = score exactly: weak_score for the
    fixed score (weak_raw when context=False), the log-odds for a learned combiner."""
    lt = link_table
    if lt.height == 0:
        return pl.DataFrame(schema={"source_id": pl.String, "target_id": pl.String, "score": pl.Float64,
                                    **{f"c_{f}": pl.Float64 for f in FEATURES}})
    x = _evidence(lt)
    if combiner is not None and hasattr(combiner, "contributions"):
        # a learned shape per evidence (monotone, piecewise linear): c_<f> is the shape's value
        # at this link's evidence, k_<f> the average slope that gets there (c / x)
        from ..gaps.combine import EVIDENCE, evidence_matrix

        X = evidence_matrix(lt)
        C = combiner.contributions(X)
        x.update({e: X[:, i] for i, e in enumerate(EVIDENCE)})
        c = {f: np.zeros(lt.height) for f in FEATURES}
        c.update({e: C[:, i] for i, e in enumerate(EVIDENCE)})
        k = {f: np.divide(c[f], x[f], out=np.zeros(lt.height), where=np.abs(x[f]) > 1e-12) for f in FEATURES}
        icpt = float(combiner.intercept)
    elif combiner is not None:
        k = {f: np.full(lt.height, float(combiner.weights.get(f, 0.0))) for f in FEATURES}
        icpt = float(combiner.intercept)
        c = {f: k[f] * x[f] for f in FEATURES}
    else:
        k = _fixed_coefficients(lt, context)
        icpt = 0.0
        c = {f: k[f] * x[f] for f in FEATURES}
    score = icpt + sum(c.values())
    nul = pl.Series([None] * lt.height, dtype=pl.Float64)
    return pl.DataFrame({
        "source_id": lt["source_id"], "target_id": lt["target_id"],
        "sim": lt["sim"], "rank_target": lt["rank_target"],
        "colink": lt["colink"] if "colink" in lt.columns else nul,
        "order_gap": lt["order_gap"] if "order_gap" in lt.columns else nul,
        "score": score, "intercept": np.full(lt.height, icpt),
        **{f"c_{f}": v for f, v in c.items()},
        **{f"x_{f}": v for f, v in x.items()},
        **{f"k_{f}": v for f, v in k.items()},
    })


# ----------------------------------------------------------------------------- term-level evidence


def _feature_name(vocab_inv: list[str], j: int) -> str:
    f = vocab_inv[j]
    return " ".join(surface(x) for x in f.split("_")) if "_" in f else surface(f)


def fragility(shares: np.ndarray) -> dict[str, float]:
    """How much the similarity leans on a few words. `shares` are non-negative term
    contributions to the similarity (any scale). Returns top1 / top3 shares of the total and
    the effective number of terms (inverse Simpson index, 1 / sum p^2)."""
    s = np.sort(np.clip(np.asarray(shares, dtype=float), 0, None))[::-1]
    tot = s.sum()
    if tot <= 0:
        return {"top1": float("nan"), "top3": float("nan"), "effective_terms": 0.0}
    p = s / tot
    return {"top1": float(p[0]), "top3": float(p[:3].sum()), "effective_terms": float(1.0 / (p ** 2).sum())}


# ----------------------------------------------------------------------------- the explanation object


@dataclass
class Explanation:
    """Explanations for one audit result. Build with `explain(result)`."""

    table: pl.DataFrame          # contributions(), one row per link
    ctx: Any                      # the audit's _Context (texts, vectors, idf)
    threshold: float
    alpha: float
    context: bool
    calibrated: bool
    flagged: set
    combiner: Any = None          # lblkit.gaps.combine.DecoyGAM when combine="learned"
    uncovered: dict = field(default_factory=dict)  # source_id -> the audit's uncovered verdict (label, q, null_share)

    @property
    def scale(self) -> str:
        return "log-odds" if self.combiner is not None else "score"

    @property
    def score_threshold(self) -> float:
        """The threshold on the table's score scale."""
        T = min(max(self.threshold, 1e-9), 1 - 1e-9)
        return math.log(T / (1 - T)) if self.combiner is not None else self.threshold

    # ---------------------------------------------------------------- global

    @property
    def typical(self) -> float:
        """The average link's score: the starting point every local explanation is measured from."""
        return float(self.table["score"].mean()) if self.table.height else float("nan")

    def weights(self) -> pl.DataFrame:
        """The weight in front of each evidence (the mapping's average, for the fixed score). For a
        learned combiner, lo / hi give a 90% bootstrap interval (links and decoys resampled and the
        model refitted): a clue whose interval starts at 0 may not matter on this pair."""
        ci = getattr(self.combiner, "weights_ci", {}) if self.combiner is not None else {}
        return pl.DataFrame([{"feature": f, "label": LABEL[f], "weight": float(self.table[f"k_{f}"].mean()),
                              "lo": ci.get(f, (None, None))[0], "hi": ci.get(f, (None, None))[1]}
                             for f in FEATURES], schema={"feature": pl.String, "label": pl.String, "weight": pl.Float64,
                                                         "lo": pl.Float64, "hi": pl.Float64}).sort("weight", descending=True)

    def global_importance(self) -> pl.DataFrame:
        """Mean absolute push of each evidence away from the typical link (EBM's global term
        importance), largest first. An evidence that never varies in this mapping scores 0."""
        t = self.table
        rows = []
        for f in FEATURES:
            v = t[f"c_{f}"].to_numpy()
            rows.append({"feature": f, "label": LABEL[f], "importance": float(np.mean(np.abs(v - v.mean()))) if len(v) else 0.0,
                         "mean_contribution": float(v.mean()) if len(v) else 0.0})
        return pl.DataFrame(rows).sort("importance", descending=True)

    def shapes(self, points: int = 40) -> pl.DataFrame:
        """Each evidence curve: contribution as the raw evidence varies (x in the evidence's own
        units: similarity, rank, share of key terms, co-link overlap, path support, order gap),
        at the mapping's average weight, plus where the links sit (kind="link")."""
        t = self.table
        k = {f: float(t[f"k_{f}"].mean()) if t.height else 0.0 for f in FEATURES}
        g = self._shape_fn(k)
        null = self.ctx.null
        out = []
        top = float(max(null[-1], t["sim"].max() if t.height else 1.0))
        for x in np.linspace(float(null[0]), top, points):
            out.append(("chance", float(x), g("chance", float(self.ctx.chance(np.array([x]))[0])), "curve"))
        for r in np.unique(np.round(np.geomspace(1, max(2, len(self.ctx.tid)), points)).astype(int)):
            out.append(("rank", float(r), g("rank", float(_rank_term(np.array([r - 1.0]))[0])), "curve"))
        for x in np.linspace(0, 1, 21):
            out.append(("missing", float(x), g("missing", x), "curve"))
            out.append(("context", float(x), g("context", 1 - x), "curve"))
            out.append(("ppr", float(x), g("ppr", 1 - x), "curve"))
            out.append(("order", float(x), g("order", x), "curve"))
        for r in t.iter_rows(named=True):
            out.append(("chance", r["sim"], r["c_chance"], "link"))
            out.append(("rank", r["rank_target"] + 1.0, r["c_rank"], "link"))
            out.append(("missing", r["x_missing"], r["c_missing"], "link"))
            out.append(("context", 1 - r["x_context"], r["c_context"], "link"))
            out.append(("ppr", 1 - r["x_ppr"], r["c_ppr"], "link"))
            out.append(("order", r["x_order"], r["c_order"], "link"))
        df = pl.DataFrame(out, schema=["feature", "x", "contribution", "kind"], orient="row")
        used = [f for f in FEATURES if k[f] > 0 and f != "given"]
        return df.filter(pl.col("feature").is_in(used))

    def _shape_fn(self, k: dict[str, float]):
        """evidence name, evidence value -> contribution: the learned combiner's own shape when it
        has one (monotone, piecewise linear), otherwise the mapping's average weight times the value."""
        comb = self.combiner
        if comb is not None and hasattr(comb, "contributions") and getattr(comb, "shape", "linear") == "monotone":
            from ..gaps.combine import EVIDENCE

            def g(f: str, e: float) -> float:
                X = np.zeros((1, len(EVIDENCE)))
                X[0, EVIDENCE.index(f)] = e
                return float(comb.contributions(X)[0, EVIDENCE.index(f)])
            return g
        return lambda f, e: k[f] * e

    # ---------------------------------------------------------------- one link

    def _row(self, source_id: str, target_id: str) -> dict:
        r = self.table.filter((pl.col("source_id") == source_id) & (pl.col("target_id") == target_id))
        if r.height == 0:
            raise KeyError(f"no link {source_id} -> {target_id} in this audit")
        return r.row(0, named=True)

    def local(self, source_id: str, target_id: str) -> dict:
        """The link's score as typical + one push per evidence (exact; the pushes are the link's
        Shapley values against the average link). `steps` is ordered largest push first."""
        r = self._row(source_id, target_id)
        means = {f: float(self.table[f"c_{f}"].mean()) for f in FEATURES}
        steps = [{"feature": f, "label": LABEL[f], "push": r[f"c_{f}"] - means[f], "contribution": r[f"c_{f}"]}
                 for f in FEATURES]
        steps = [s for s in steps if abs(s["push"]) > 1e-12]
        steps.sort(key=lambda s: -abs(s["push"]))
        out = {
            "source_id": source_id, "target_id": target_id, "scale": self.scale,
            "typical": self.typical, "score": r["score"], "threshold": self.score_threshold,
            "flagged": (source_id, target_id) in self.flagged,
            "steps": steps,
            "sentence": _sentence(r["score"], self.typical, steps, self.scale),
        }
        if self.combiner is not None:
            out["probability"] = 1.0 / (1.0 + math.exp(-r["score"]))
        return out

    def terms(self, source_id: str, target_id: str, top: int = 10) -> dict:
        """Which shared words carry the similarity, and which source key terms the target lacks.

        shared   [{term, contribution, share}] largest first; contributions add up to sim
                 (exact for tf-idf; occlusion estimates otherwise, `exact` says which)
        missing  [{term, idf, push}] each missing key term's push on the score
        fragility top1/top3 share of the similarity and effective number of shared terms
        """
        ctx = self.ctx
        i, j = ctx.s_index[source_id], ctx.t_index[target_id]
        r = self._row(source_id, target_id)
        sim = float(ctx.S[i, j])
        shared, exact = _shared_terms(ctx, i, j)
        shared.sort(key=lambda d: -d["contribution"])
        frag = fragility(np.array([d["contribution"] for d in shared])) if shared else fragility(np.array([]))
        for d in shared:
            d["share"] = d["contribution"] / sim if sim > 0 else float("nan")
        miss = _missing_terms(ctx, i, j)
        for d in miss:
            d["push"] = r["k_missing"] * d["weight_share"]
        return {"source_id": source_id, "target_id": target_id, "sim": sim, "exact": exact,
                "shared": shared[:top], "missing": miss, "fragility": frag}

    def counterfactual(self, source_id: str, target_id: str) -> dict:
        """What would have to change, one evidence at a time with the rest held fixed, for the
        link's score to fall under the threshold. Exact for the score; each option is stated in
        the evidence's own units (a similarity, a rank, words to add, an overlap, a distance)."""
        ctx = self.ctx
        r = self._row(source_id, target_id)
        s, T = r["score"], self.score_threshold
        flagged = (source_id, target_id) in self.flagged
        need = s - T + 1e-9
        opts: list[dict] = []
        if need > 0:
            for f in FEATURES:
                k, x = r[f"k_{f}"], r[f"x_{f}"]
                if k <= 0:
                    continue
                if f == "missing":
                    miss = sorted(_missing_terms(ctx, ctx.s_index[source_id], ctx.t_index[target_id]), key=lambda d: -d["weight_share"])
                    drop, words = 0.0, []
                    for d in miss:
                        drop += k * d["weight_share"]
                        words.append(d["term"])
                        if drop >= need:
                            opts.append({"feature": f, "change": "the target would need to mention " + ", ".join(words),
                                         "value_now": len(miss), "value_needed": words})
                            break
                    continue
                x2 = x - need / k
                if f == "chance":
                    floor = 1.0 / (len(ctx.null) + 1.0)
                    if x2 >= floor:
                        v = _sim_for_chance(ctx, x2)
                        if v > -math.inf:
                            what = ("the two clauses would need to share at least one word" + (" (they share none)" if r["sim"] <= 0 else "")
                                    if v <= 0 else f"similarity would need to be above {_fmt(v)} (it is {_fmt(r['sim'])})")
                            opts.append({"feature": f, "change": what, "value_now": r["sim"], "value_needed": v})
                elif x2 < 0:
                    continue
                elif f == "rank":
                    rk = int(math.floor(math.expm1(x2 * _RANK_SCALE))) + 1
                    opts.append({"feature": f, "change": f"the target would need to rank #{rk} or better for this source (it ranks #{r['rank_target'] + 1})",
                                 "value_now": r["rank_target"] + 1, "value_needed": rk})
                elif f == "context":
                    opts.append({"feature": f, "change": f"co-link overlap with the source's other targets would need to reach {1 - x2:.2f} (it is {1 - x:.2f})",
                                 "value_now": 1 - x, "value_needed": 1 - x2})
                elif f == "ppr":
                    opts.append({"feature": f, "change": f"two-step path support would need to reach {1 - x2:.2f} (it is {1 - x:.2f})",
                                 "value_now": 1 - x, "value_needed": 1 - x2})
                elif f == "order":
                    d = int(math.floor(math.expm1(x2 * math.log1p(max(2, len(ctx.tid))))))
                    where = ("would need to be a clause that a neighbouring source clause also links" if d <= 0 else
                             f"would need to sit within {d} clauses of a target that a neighbouring source clause links")
                    opts.append({"feature": f, "change": f"the target {where}",
                                 "value_now": r["order_gap"], "value_needed": x2})
                elif f == "given":
                    opts.append({"feature": f, "change": f"the mapping's own confidence would need to be {1 - x2:.2f} (it is {1 - x:.2f})",
                                 "value_now": 1 - x, "value_needed": 1 - x2})
        note = ""
        if flagged and s < T:
            note = "Flagged by the outlier test, not the threshold: its score is unusually high among this mapping's links."
        elif flagged and not opts:
            note = "No single evidence can bring it under the threshold; several would have to change together."
        elif not flagged:
            note = f"Passes: the score is {T - s:.2f} under the threshold ({self.scale})."
        if self.calibrated:
            note = (note + " " if note else "") + "With labelled links the verdict is the calibrated probability; it moves the same direction as this score."
        return {"source_id": source_id, "target_id": target_id, "score": s, "threshold": T, "scale": self.scale,
                "flagged": flagged, "options": opts, "note": note}

    # ---------------------------------------------------------------- one source clause: gap or missing link

    def _calibration(self) -> np.ndarray:
        """Best similarity of each source clause to its credible (unflagged) targets: what real
        matches look like in this pair. The uncovered check compares an unlinked clause with it."""
        ctx = self.ctx
        best: dict[str, float] = {}
        for r in self.table.iter_rows(named=True):
            if (r["source_id"], r["target_id"]) in self.flagged:
                continue
            v = float(ctx.S[ctx.s_index[r["source_id"]], ctx.t_index[r["target_id"]]])
            best[r["source_id"]] = max(best.get(r["source_id"], -1.0), v)
        return np.sort(np.array(list(best.values()), dtype=float))

    def gap(self, source_id: str, top: int = 3) -> dict:
        """Why a source clause reads as a real gap or as a missing link.

        The uncovered check asks: is the clause's best candidate as similar as real matches
        usually are? `rank` says where its best similarity falls among the best similarities of
        the clauses that do have credible links (p is that share, as in the check's conformal
        test, before the Benjamini-Hochberg step). `to_flip` is the similarity at which the
        clause would stop being significant at alpha, read straight off the same sorted list.
        `candidates` gives the closest targets with the words each shares and lacks."""
        ctx = self.ctx
        i = ctx.s_index[source_id]
        cal = self._calibration()
        n = len(cal)
        Sc = getattr(ctx, "S_cand", ctx.S)
        order = [j for j in np.argsort(-Sc[i])[:top] if np.isfinite(Sc[i, j])]  # stub targets are never candidates
        best = float(ctx.S[i, order[0]]) if len(order) else 0.0
        below = int(np.searchsorted(cal, best, side="right"))  # real matches no more similar than this
        p = (1.0 + below) / (n + 1.0)
        need = int(math.ceil(self.alpha * (n + 1) - 1))
        flip = float(cal[need - 1]) if 0 < need <= n else float("nan")
        cands = []
        for j in order:
            t = ctx.tid[int(j)]
            sh, exact = _shared_terms(ctx, i, int(j))
            sh.sort(key=lambda d: -d["contribution"])
            cands.append({"target_id": t, "sim": float(ctx.S[i, j]), "shared": [d["term"] for d in sh[:5]],
                          "lacks": [d["term"] for d in _missing_terms(ctx, i, int(j))][:5]})
        if n == 0 or 1.0 / (n + 1.0) > self.alpha:
            verdict = f"Undetermined: with {n} credible matches to compare with, no clause can be called a gap at alpha={self.alpha}."
        elif p <= self.alpha:
            verdict = (f"Reads as a real gap: its closest target is less similar than {1 - below / n:.0%} of the clauses that do have "
                       f"credible links (p={p:.3f}). A target as similar as {flip:.2f} would make it read as a missing link.")
        else:
            verdict = (f"Reads as a missing link: its closest target, {cands[0]['target_id']}, is about as similar as real "
                       f"matches are (its similarity beats {below / n:.0%} of theirs, p={p:.2f}).")
        mine = [r for r in self.table.iter_rows(named=True) if r["source_id"] == source_id]
        if mine:
            ok = [r["target_id"] for r in mine if (r["source_id"], r["target_id"]) not in self.flagged]
            bad = [r["target_id"] for r in mine if (r["source_id"], r["target_id"]) in self.flagged]
            if ok:
                verdict = (f"Not a gap: it already has a credible link to {', '.join(ok[:3])}. "
                           f"For reference, as an unlinked clause it would read: {verdict[0].lower()}{verdict[1:]}")
            else:
                verdict = (f"Its only links ({', '.join(bad[:3])}) are flagged as weak, so it counts as unlinked. "
                           + verdict)
        out = {"source_id": source_id, "best_sim": best, "p": p, "calibration": n, "rank_share": below / n if n else float("nan"),
               "to_flip": flip, "candidates": cands, "verdict": verdict}
        u = self.uncovered.get(source_id)
        if u is not None and u.get("q") is not None and n and 1.0 / (n + 1.0) <= self.alpha:
            # the audit's own call, after the step that keeps false gap calls under alpha across
            # all unlinked clauses at once (adaptive Benjamini-Hochberg by default)
            out.update({"label": u["label"], "q": u["q"], "null_share": u["null_share"],
                        "statistic": u.get("statistic", "similarity")})
            if u.get("statistic") == "neighbours" and u.get("p") is not None:
                # on this pair the audit tested what the look-alike clauses link to, not similarity: the
                # verdict and p follow that test; the similarity view is kept under `similarity_p`
                out["similarity_p"], out["p"], out["to_flip"] = p, float(u["p"]), float("nan")
                p = float(u["p"])
                pointer = f" They point to {u['voted_target']}." if u.get("voted_target") else ""
                prefix = (out["verdict"].split(" Reads as")[0] + " ") if out["verdict"].startswith("Its only links") else ""
                if p <= self.alpha or u["label"] == "likely_gap":
                    out["verdict"] = prefix + (f"Reads as a real gap: on this pair the audit tests what the clauses that read most "
                                      f"like it link to (that told gaps from forgotten links better than similarity here), "
                                      f"and their votes are weaker than real matches get (p={p:.3f}).{pointer}")
                else:
                    out["verdict"] = prefix + (f"Reads as a missing link: on this pair the audit tests what the clauses that read "
                                      f"most like it link to (that told gaps from forgotten links better than similarity "
                                      f"here), and their votes look like a real match's (p={p:.2f}).{pointer}")
            share = (f"; it estimates {u['null_share']:.0%} of them are forgotten links, not gaps"
                     if u["null_share"] < 1 else "")
            n_u = self._n_unlinked()
            if u["label"] == "likely_gap" and p > self.alpha:
                # adaptive BH can call it with q < p: say why, so the verdict doesn't read both ways
                out["verdict"] += (f" Tested with all {n_u} unlinked clauses at once, it is called a likely gap: so many "
                                   f"unlinked clauses look like real gaps that the test can be less strict "
                                   f"(q={u['q']:.3f}, at most {self.alpha:.0%} false calls expected{share}).")
            elif u["label"] == "likely_gap":
                out["verdict"] += (f" Tested with all {n_u} unlinked clauses at once, it is still called a likely gap "
                                   f"(q={u['q']:.3f}, at most {self.alpha:.0%} false calls expected{share}).")
            elif p <= self.alpha:
                out["verdict"] += (f" Tested with all {n_u} unlinked clauses at once, the evidence is not strong enough to call "
                                   f"it a gap and keep false calls under {self.alpha:.0%} (q={u['q']:.3f}{share}), so the audit "
                                   f"lists it as a possible missing link.")
        cs = (u or {}).get("candidate_set")
        if cs and u.get("label") != "likely_gap":
            # the conformal candidate set from suggest(): where the right target is, if a link was forgotten
            size, level = u.get("candidate_set_size", len(cs)), u.get("candidate_set_level", float("nan"))
            out.update({"candidate_set": cs, "candidate_set_size": size, "candidate_set_level": level})
            shown = ", ".join(cs[:5]) + (f" and {size - 5} more" if size > 5 else "")
            out["verdict"] += (f" If a link was forgotten, the right target is among {shown} "
                               f"(a set calibrated on this mapping to hold it {level:.0%} of the time).")
        return out

    def _n_unlinked(self) -> int:
        return len(self.uncovered)

    def to_frame(self) -> pl.DataFrame:
        """The contribution table with the typical score and each link's push per evidence."""
        t = self.table
        return t.with_columns(pl.lit(self.typical).alias("typical"),
                              *((pl.col(f"c_{f}") - pl.col(f"c_{f}").mean()).alias(f"push_{f}") for f in FEATURES))

    def report(self, path, top: int = 10):
        """Write one HTML page explaining the audit: clue importance, shape curves, and for the
        `top` highest flagged links a waterfall, shared and missing words, and what would make
        each pass. Needs the `charts` extra; the page loads vega-embed from a CDN."""
        from .report import write
        return write(self, path, top)

    def chart(self, source_id: str | None = None, target_id: str | None = None):
        """Altair chart: a waterfall for one link, or global importance with no link given."""
        from .charts import importance_chart, waterfall_chart
        if source_id is None:
            return importance_chart(self.global_importance())
        return waterfall_chart(self.local(source_id, target_id))


def explain(result, context: bool | None = None) -> Explanation:
    """Explain a `lblkit.gaps.audit` result (needs the result object, not its JSON)."""
    ctx = getattr(result, "_gaps_ctx", None)
    flag = getattr(result, "_gaps_flag", None)
    if ctx is None or flag is None:
        raise TypeError("explain() needs the Result returned by lblkit.gaps.audit in this session")
    use = flag["context"] if context is None else context
    comb = flag.get("combiner")
    unc = {f.source[0]: {"label": f.label, "q": f.evidence.get("q"), "null_share": f.evidence.get("null_share", 1.0),
                         "statistic": f.evidence.get("statistic", "similarity"), "p": f.evidence.get("p"),
                         "voted_target": f.evidence.get("voted_target"),
                         **{k: f.evidence[k] for k in ("candidate_set", "candidate_set_size", "candidate_set_level")
                            if k in f.evidence}}
           for f in result.findings if f.kind == "uncovered" and f.source}
    return Explanation(contributions(result.link_table, use, comb), ctx, flag["weak_threshold"], flag["alpha"], use,
                       flag["calibrated"], set(flag["weak_keys"]), comb, unc)


# ----------------------------------------------------------------------------- helpers


def _fmt(v: float) -> str:
    return f"{v:.3f}" if abs(v) < 0.1 else f"{v:.2f}"


def _sentence(score: float, typical: float, steps: list[dict], scale: str = "score") -> str:
    up = [s for s in steps if s["push"] > 0.005]
    down = [s for s in steps if s["push"] < -0.005]
    bits = []
    if up:
        bits.append("raised by " + ", ".join(f"{s['label']} (+{s['push']:.2f})" for s in up[:3]))
    if down:
        bits.append("lowered by " + ", ".join(f"{s['label']} ({s['push']:.2f})" for s in down[:3]))
    unit = " (log-odds)" if scale == "log-odds" else ""
    return f"Scores {score:.2f}{unit} against {typical:.2f} for a typical link in this mapping" + (": " + "; ".join(bits) if bits else "") + "."


def _sim_for_chance(ctx, target_chance: float) -> float:
    """The similarity a link must exceed for its chance clue to fall to target_chance:
    chance(x) = (1 + #null >= x) / (n + 1) <= c  iff  x > the (K+1)-th largest null value,
    K = floor(c (n + 1) - 1)."""
    null = ctx.null
    n = len(null)
    k = int(math.floor(target_chance * (n + 1) - 1))
    if k >= n:
        return float("-inf")
    return float(null[n - max(0, k) - 1])


def _shared_terms(ctx, i: int, j: int) -> tuple[list[dict], bool]:
    if ctx.vec is not None and ctx.A is not None:
        a, b = ctx.A[i].astype(np.float64), ctx.B[j].astype(np.float64)
        prod = a * b
        nz = np.flatnonzero(prod > 0)
        inv = getattr(ctx, "_vocab_inv", None)
        if inv is None:
            inv = [""] * len(ctx.vec.vocab)
            for f, k in ctx.vec.vocab.items():
                inv[k] = f
            ctx._vocab_inv = inv
        return [{"term": _feature_name(inv, int(k)), "contribution": float(prod[k]),
                 "bigram": "_" in inv[int(k)]} for k in nz], True
    # occlusion: mask each shared key term in both texts and measure the similarity drop
    if ctx.simfn is None:
        return [], False
    import re
    shared = sorted(set(ctx.skey[i]) & ctx.tterms[j]) or sorted(ctx.sterms[i] & ctx.tterms[j])[:12]
    base = float(ctx.S[i, j])
    out = []
    for t in shared[:12]:
        pat = re.compile(r"\b" + re.escape(surface(t)) + r"\w*", re.I)
        s2 = float(np.asarray(ctx.simfn([pat.sub(" ", ctx.stext[i])], [pat.sub(" ", ctx.ttext[j])]))[0, 0])
        out.append({"term": surface(t), "contribution": max(0.0, base - s2), "bigram": False})
    return out, False


def _missing_terms(ctx, i: int, j: int) -> list[dict]:
    cmp = natlog.compare(ctx.views_s[i], ctx.views_t[j], ctx.idf, ctx.svocab, ctx.tvocab)
    skey = [t for t in ctx.views_s[i].key if ctx.tvocab is None or t in ctx.tvocab]
    tot = sum(ctx.idf.get(t, 1.0) for t in skey) or 1.0
    return [{"term": surface(t), "idf": float(ctx.idf.get(t, 1.0)), "weight_share": float(ctx.idf.get(t, 1.0) / tot)}
            for t in cmp["missing"]]
