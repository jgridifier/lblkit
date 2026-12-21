"""Votes: who approved which link.

A vote table has one row per (item, judge):

    item_id   the link being judged (any string; e.g. "EU Art 11(3) -> 17 CFR 23.152(a)")
    judge_id  who judged it: an agent, a model, an analyst
    vote      1 = approved (the judge says the link is right), 0 = rejected

Optional columns, on any row of the item:

    is_decoy  True for a planted known-wrong link (see `plant_decoys`); judges must not be told
    truth     1 / 0 for an item someone has checked (a gold anchor); null otherwise

`Panel` is the matrix form every method here works on: items x judges, -1 where a judge did not
vote, plus the known truth (-1 unknown, 0 wrong, 1 right) that decoys and checked items give.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

MISSING = -1


@dataclass
class Panel:
    items: list[str]
    judges: list[str]
    V: np.ndarray       # (n_items, n_judges) int8, 0/1, -1 missing
    known: np.ndarray   # (n_items,) int8: -1 unknown, 0 known wrong (decoy or checked), 1 known right
    decoy: np.ndarray   # (n_items,) bool

    @property
    def n_items(self) -> int:
        return len(self.items)

    @property
    def n_judges(self) -> int:
        return len(self.judges)

    def j(self, judge: str) -> int:
        return self.judges.index(judge)

    def without_known(self) -> "Panel":
        """The same votes with every decoy and checked label forgotten (what plain methods see)."""
        return Panel(self.items, self.judges, self.V, np.full(self.n_items, MISSING, np.int8), self.decoy)

    def only_decoys(self) -> "Panel":
        """Keep decoy truth, forget checked labels."""
        known = np.where(self.decoy, 0, MISSING).astype(np.int8)
        return Panel(self.items, self.judges, self.V, known, self.decoy)


def as_panel(votes, gold=None) -> Panel:
    """Votes (Polars table or anything pl.DataFrame accepts) -> Panel.

    gold: optional table item_id, truth (1 right, 0 wrong) for checked items; it may also come as
    a `truth` column in `votes`. Decoys (`is_decoy`) are known wrong."""
    if isinstance(votes, Panel):
        return votes
    df = votes if isinstance(votes, pl.DataFrame) else pl.DataFrame(votes)
    for c in ("item_id", "judge_id", "vote"):
        if c not in df.columns:
            raise ValueError(f"votes need columns item_id, judge_id, vote (missing {c!r})")
    df = df.with_columns(pl.col("item_id").cast(pl.Utf8), pl.col("judge_id").cast(pl.Utf8))
    bad = df.filter(~pl.col("vote").is_in([0, 1]))
    if bad.height:
        raise ValueError(f"vote must be 0 or 1; found {bad['vote'].unique().to_list()[:5]}")
    dup = df.group_by("item_id", "judge_id").len().filter(pl.col("len") > 1)
    if dup.height:
        raise ValueError(f"{dup.height} (item, judge) pairs have more than one vote")
    items = df["item_id"].unique(maintain_order=True).to_list()
    judges = sorted(df["judge_id"].unique().to_list())
    ii = {x: k for k, x in enumerate(items)}
    jj = {x: k for k, x in enumerate(judges)}
    V = np.full((len(items), len(judges)), MISSING, np.int8)
    V[[ii[x] for x in df["item_id"]], [jj[x] for x in df["judge_id"]]] = df["vote"].to_numpy().astype(np.int8)
    decoy = np.zeros(len(items), bool)
    if "is_decoy" in df.columns:
        d = df.filter(pl.col("is_decoy").fill_null(False))["item_id"].unique().to_list()
        decoy[[ii[x] for x in d]] = True
    known = np.full(len(items), MISSING, np.int8)
    truth = []
    if "truth" in df.columns:
        truth.append(df.select("item_id", "truth").drop_nulls())
    if gold is not None:
        g = gold if isinstance(gold, pl.DataFrame) else pl.DataFrame(gold)
        truth.append(g.select(pl.col("item_id").cast(pl.Utf8), "truth").drop_nulls())
    for t in truth:
        for it, y in t.unique(["item_id"]).iter_rows():
            if it in ii:
                known[ii[it]] = int(y)
    if (known[decoy] == 1).any():
        raise ValueError("an item is marked both decoy and checked right")
    known[decoy] = 0
    return Panel(items, judges, V, known, decoy)


def to_votes(panel: Panel) -> pl.DataFrame:
    r, c = np.nonzero(panel.V != MISSING)
    return pl.DataFrame({
        "item_id": [panel.items[i] for i in r],
        "judge_id": [panel.judges[j] for j in c],
        "vote": panel.V[r, c].astype(np.int64),
        "is_decoy": panel.decoy[r],
    })


def plant_decoys(source, target, mapping, n: int = 50, kind: str = "near", seed: int = 0,
                 similarity="tfidf") -> pl.DataFrame:
    """Known-wrong links to mix, unmarked, into the review queue.

    Uses the same decoy maker as `lblkit.calib` (a source linked to a target it does not link).
    `kind="near"` draws from each source's most similar unlinked targets, so decoys look like
    the near-misses real judges get wrong; random decoys are too easy to catch and then say
    little about who copies whom. Returns source_id, target_id, item_id, is_decoy."""
    from ..calib.core import make_decoys
    from ..gaps import core as G

    src = G._as_corpus(source, "source")
    tgt = G._as_corpus(target, "target")
    links = G._as_mapping(mapping).unique(["source_id", "target_id"], keep="first", maintain_order=True)
    ctx = G._Context(src, tgt, links, similarity, 6, seed)
    pairs = list(zip(links["source_id"].to_list(), links["target_id"].to_list()))
    dec = make_decoys(pairs, ctx.tid, np.random.default_rng(seed), n, kind, getattr(ctx, "S_cand", ctx.S), ctx.s_index)
    dec = list(dict.fromkeys(dec))
    return pl.DataFrame({"source_id": [s for s, _ in dec], "target_id": [t for _, t in dec]}).with_columns(
        (pl.col("source_id") + " -> " + pl.col("target_id")).alias("item_id"), pl.lit(True).alias("is_decoy"))
