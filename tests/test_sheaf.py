"""lblkit.sheaf: the section-tree kernel, link discord, the mapping-level index and placement."""

import numpy as np
import polars as pl

from lblkit.methods import get
from lblkit.sheaf import SheafConfig, consistency, id_tree_kernel, score_links, suggest_targets


def test_tree_kernel_reads_branches_from_ids():
    ids = ["53:ac-2", "53:ac-2.1", "53:ac-2.3", "53:au-6", "53:au-6.1"]
    K = id_tree_kernel(ids)
    assert K[1, 2] > K[1, 3]  # ac-2.1 sits with ac-2.3, not au-6
    assert K[3, 4] > K[0, 3]
    assert np.allclose(K, K.T)


def test_tree_kernel_flat_ids_say_nothing():
    K = id_tree_kernel([f"Article {i}" for i in range(1, 9)])
    assert np.allclose(K, 0.0)


def _toy(seed=0):
    """Three source families; each family's sources share two targets in their own target branch.
    One link is swapped for a look-alike: a target in another branch that reads *more* like the source."""
    rng = np.random.default_rng(seed)
    fams = ["a", "b", "c"]
    sids = [f"S:{k + 1}.{i + 1}" for k in range(3) for i in range(4)]
    tids = [f"T:{f}-{j}.{i}" for f in fams for j in (1, 2) for i in (1, 2)]
    tids += [f"T:z-{j}" for j in range(8)]  # unrelated targets
    S = rng.uniform(0.0, 0.5, (len(sids), len(tids)))  # wording is a weak signal, as across drafters
    links = []
    for si, s in enumerate(sids):
        f = fams[si // 4]
        for j, t in enumerate(tids):
            if t.startswith(f"T:{f}-1"):
                links.append((s, t))
                S[si, j] = rng.uniform(0.3, 0.7)
    wrong_src = sids[0]
    lookalike = "T:b-2.1"
    links = [(s, t) for s, t in links if not (s == wrong_src and t == "T:a-1.1")] + [(wrong_src, lookalike)]
    S[0, tids.index(lookalike)] = 0.95  # reads more like the source than any right target
    src = pl.DataFrame({"clause_id": sids, "text": ["x"] * len(sids)})
    tgt = pl.DataFrame({"clause_id": tids, "text": ["y"] * len(tids)})
    mp = pl.DataFrame(links, schema=["source_id", "target_id"], orient="row")
    return src, tgt, mp, S, (wrong_src, lookalike)


def test_lookalike_link_gets_the_top_score():
    src, tgt, mp, S, wrong = _toy()
    out = score_links(src, tgt, mp, similarity=S)
    top = out.sort("score", descending=True).row(0, named=True)
    assert (top["source_id"], top["target_id"]) == wrong
    assert set(out.columns) >= {"score", "p", "best_alternative", "disagree_text", "disagree_cocite"}
    # wording prefers the look-alike; the structural channels are what disagree
    r = out.filter((pl.col("source_id") == wrong[0]) & (pl.col("target_id") == wrong[1])).row(0, named=True)
    assert r["disagree_text"] <= 0 < r["disagree_cocite"] + r["disagree_tree"] + r["disagree_section"]


def test_text_alone_misses_it():
    src, tgt, mp, S, wrong = _toy()
    out = score_links(src, tgt, mp, SheafConfig(channels=("text",)), similarity=S)
    r = out.with_columns(pl.col("score").rank(descending=True).alias("rk")).filter(
        (pl.col("source_id") == wrong[0]) & (pl.col("target_id") == wrong[1]))
    assert r["rk"][0] > 1


def test_falls_back_to_text_when_structure_is_empty():
    rng = np.random.default_rng(1)
    n = 12
    S = rng.uniform(0, 0.3, (n, n)) + np.eye(n) * 0.6
    src = pl.DataFrame({"clause_id": [f"Article {i}" for i in range(n)], "text": ["x"] * n})
    tgt = pl.DataFrame({"clause_id": [f"Rule {i}" for i in range(n)], "text": ["y"] * n})
    pairs = [(f"Article {i}", f"Rule {i}") for i in range(n - 1)] + [(f"Article {n - 1}", "Rule 0")]
    mp = pl.DataFrame(pairs, schema=["source_id", "target_id"], orient="row")
    full = score_links(src, tgt, mp, similarity=S)
    text = score_links(src, tgt, mp, SheafConfig(channels=("text",)), similarity=S)
    assert full.sort("score", descending=True)["target_id"][0] == "Rule 0"
    assert np.corrcoef(full["score"], text["score"])[0, 1] > 0.95


def test_consistency_rises_with_wrong_links():
    src, tgt, mp, S, _ = _toy()
    clean = consistency(src, tgt, mp, similarity=S)
    rng = np.random.default_rng(3)
    tids = tgt["clause_id"].to_list()
    bad = mp.with_columns(pl.Series("target_id", [t if rng.random() > 0.4 else tids[rng.integers(len(tids))]
                                                  for t in mp["target_id"]])).unique()
    worse = consistency(src, tgt, bad, similarity=S)
    assert worse["index"] > clean["index"]
    assert set(clean["weights"]) == {"text", "tree", "cocite", "section"}
    assert clean["sources"].columns == ["source_id", "discord", "links"]


def test_suggest_targets_places_an_unmapped_clause_by_its_neighbours():
    src, tgt, mp, S, _ = _toy()
    hidden = "S:2.1"
    mp2 = mp.filter(pl.col("source_id") != hidden)
    S2 = S.copy()
    S2[src["clause_id"].to_list().index(hidden)] = 0.1  # wording says nothing
    sug = suggest_targets(src, tgt, mp2, k=2, sources=[hidden], similarity=S2)
    assert sug.height == 2 and sug["source_id"].unique().to_list() == [hidden]
    assert all(t.startswith("T:b-1") for t in sug["target_id"])


def test_registered_plugin():
    m = get("sheaf_consistency")
    assert m.kind == "link_scorer" and m.status == "experimental"
    src, tgt, mp, S, wrong = _toy()
    src = src.with_columns(pl.Series("text", [f"clause {i} margin" for i in range(src.height)]))
    tgt = tgt.with_columns(pl.Series("text", [f"rule {i} collateral" for i in range(tgt.height)]))
    out = m.fn(src, tgt, mp)
    assert out.columns == ["source_id", "target_id", "score"] and out.height == mp.height


def test_landing_spots_match_the_full_harmonic_solve():
    """The section channel solves (D + lam L) u = w once per link instead of forming the harmonic
    extension Z for every target; check against Z formed the long way on a random mapping."""
    import numpy as np

    from lblkit.sheaf.core import SheafConfig, _kernel_cosine_rows, _kernel_harmonic, id_tree_kernel, link_features

    rng = np.random.default_rng(3)
    ns, nt = 30, 25
    sids = [f"s{i // 5}.{i % 5}" for i in range(ns)]
    tids = [f"t{j // 5}.{j % 5}" for j in range(nt)]
    a = rng.integers(0, ns, 70)
    b = rng.integers(0, nt, 70)
    keep = np.unique(np.stack([a, b], 1), axis=0)
    a, b = keep[:, 0], keep[:, 1]
    S = rng.random((ns, nt))
    cfg = SheafConfig()
    F, _, _ = link_features(S, sids, tids, a, b, cfg)
    sec = list(cfg.channels).index("section")
    # long way for one link
    e = 0
    s = int(a[e])
    M = np.zeros((ns, nt))
    M[a, b] = 1.0
    C = M.T @ M
    d = np.diag(C).copy()
    Kt = id_tree_kernel(tids)
    Ks = id_tree_kernel(sids)
    if cfg.order > 0:
        i = np.arange(ns - 1)
        Ks[i, i + 1] += cfg.order
        Ks[i + 1, i] += cfg.order
    np.fill_diagonal(Ks, 0.0)
    Ms = M.copy()
    Ms[s] = 0.0
    ds = d - M[s]
    rs = np.where(ds > 0, 1.0 / np.sqrt(np.maximum(ds, 1e-12)), 0.0)
    others = np.array([i for i in range(ns) if i != s])
    Mo = Ms[others]
    Xo = Mo * rs
    XoC = (Xo @ M.T) @ M - np.outer(Xo @ M[s], M[s])
    Y = 0.5 * ((M @ Kt)[others] + XoC * rs)
    Wco = _kernel_cosine_rows(Mo)
    np.fill_diagonal(Wco, 0.0)
    Z = _kernel_harmonic(Ks[np.ix_(others, others)] + Wco, Y, Mo.sum(1) > 0, cfg.lam)
    own = M[s].copy()
    own[b[e]] = 0.0
    ws = Ks[s, others] + (Mo @ own) / max(own.sum(), 1.0)
    nb = ws @ Z / ws.sum()
    m = nb.max()
    expect = np.log(cfg.eps + (nb / m if m > 0 else nb))
    assert np.max(np.abs(F[e, sec] - expect)) < 1e-9
