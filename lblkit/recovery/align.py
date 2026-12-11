"""Section-by-section alignment of two plans (or two versions of one plan)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import polars as pl

from .. import io as lio
from . import kernels as K


@dataclass
class Alignment:
    """Alignment between sections of plan A (rows) and plan B (columns)."""

    pairs: list[tuple[int, int, float, float]]  # (i, j, score, confidence)
    only_a: list[tuple[int, float]]  # (i, best score) sections of A with no partner
    only_b: list[tuple[int, float]]
    splits: list[tuple[int, list[int]]] = field(default_factory=list)  # A section -> several B sections
    merges: list[tuple[list[int], int]] = field(default_factory=list)  # several A sections -> one B section
    score: np.ndarray | None = None
    content: np.ndarray | None = None
    title: np.ndarray | None = None

    def to_frame(self, a: pl.DataFrame, b: pl.DataFrame) -> pl.DataFrame:
        rows = []
        for i, j, s, c in self.pairs:
            rows.append({"a_section": a["section_id"][i], "a_title": a["title"][i], "b_section": b["section_id"][j],
                         "b_title": b["title"][j], "status": "matched", "score": s, "confidence": c})
        for i, s in self.only_a:
            rows.append({"a_section": a["section_id"][i], "a_title": a["title"][i], "b_section": None, "b_title": None,
                         "status": "only_in_a", "score": s, "confidence": 1.0 - s})
        for j, s in self.only_b:
            rows.append({"a_section": None, "a_title": None, "b_section": b["section_id"][j], "b_title": b["title"][j],
                         "status": "only_in_b", "score": s, "confidence": 1.0 - s})
        schema = {"a_section": pl.String, "a_title": pl.String, "b_section": pl.String, "b_title": pl.String,
                  "status": pl.String, "score": pl.Float64, "confidence": pl.Float64}
        return pl.DataFrame(rows, schema=schema)


def similarity(a: pl.DataFrame, b: pl.DataFrame, w_content: float = 0.6, w_title: float = 0.3, w_order: float = 0.1):
    """Combined similarity matrix: TF-IDF content cosine, title similarity, position prior."""
    ta = [lio.tokens(t) for t in a["text"].to_list()]
    tb = [lio.tokens(t) for t in b["text"].to_list()]
    x, _ = K._kernel_tfidf(ta + tb)
    content = K._kernel_cosine(x[: len(ta)], x[len(ta):])
    # title similarity: word tf-idf cosine blended with char trigram jaccard (robust to rewording)
    hta = [lio.tokens(t or "") for t in a["title"].to_list()]
    htb = [lio.tokens(t or "") for t in b["title"].to_list()]
    hx, _ = K._kernel_tfidf(hta + htb)
    tcos = K._kernel_cosine(hx[: len(hta)], hx[len(hta):])
    tgram = K._kernel_jaccard([K._kernel_char_ngrams(t or "") for t in a["title"].to_list()],
                              [K._kernel_char_ngrams(t or "") for t in b["title"].to_list()])
    title = 0.5 * tcos + 0.5 * tgram
    order = K._kernel_order_bonus(a.height, b.height)
    score = w_content * content + w_title * title + w_order * order * np.maximum(content, title)
    return score, content, title


def align_sections(a: pl.DataFrame, b: pl.DataFrame, threshold: float = 0.22, split_ratio: float = 0.6) -> Alignment:
    """One-to-one assignment (Hungarian) on the combined similarity, then split/merge detection.

    threshold    minimum combined score for a pair to count as matched
    split_ratio  an unmatched section whose best partner is already matched is reported as a
                 split/merge when its score is at least split_ratio x that partner's pair score
    """
    if a.height == 0 or b.height == 0:
        return Alignment([], [(i, 0.0) for i in range(a.height)], [(j, 0.0) for j in range(b.height)])
    score, content, title = similarity(a, b)
    raw = K._kernel_assign(score)
    pairs = []
    used_a, used_b = set(), set()
    for i, j in raw:
        s = float(score[i, j])
        if s < threshold:
            continue
        # confidence: margin over the runner-up in both the row and the column
        row = np.delete(score[i], j)
        col = np.delete(score[:, j], i)
        runner = max(row.max() if row.size else 0.0, col.max() if col.size else 0.0)
        margin = s - runner
        conf = 0.5 * K._kernel_logistic(s, 0.35, 0.08) + 0.5 * K._kernel_logistic(margin, 0.05, 0.05)
        pairs.append((i, j, s, conf))
        used_a.add(i)
        used_b.add(j)
    pair_score = {i: s for i, _, s, _ in pairs}
    pair_score_b = {j: s for _, j, s, _ in pairs}
    partner_of_a = {i: j for i, j, _, _ in pairs}
    partner_of_b = {j: i for i, j, _, _ in pairs}
    only_a, only_b, splits, merges = [], [], {}, {}
    for i in range(a.height):
        if i in used_a:
            continue
        j = int(np.argmax(score[i]))
        s = float(score[i, j])
        if j in used_b and s >= threshold and s >= split_ratio * pair_score_b[j]:
            merges.setdefault(j, [partner_of_b[j]]).append(i)
        else:
            only_a.append((i, s))
    for j in range(b.height):
        if j in used_b:
            continue
        i = int(np.argmax(score[:, j]))
        s = float(score[i, j])
        if i in used_a and s >= threshold and s >= split_ratio * pair_score[i]:
            splits.setdefault(i, [partner_of_a[i]]).append(j)
        else:
            only_b.append((j, s))
    return Alignment(
        pairs=pairs,
        only_a=only_a,
        only_b=only_b,
        splits=[(i, sorted(js)) for i, js in splits.items()],
        merges=[(sorted(is_), j) for j, is_ in merges.items()],
        score=score,
        content=content,
        title=title,
    )
