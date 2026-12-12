"""Conformance tests: every registered method keeps the contract of its kind (MODULES.md)."""

import numpy as np
import polars as pl
import pytest

from lblkit.methods import KINDS, Method, get, load_errors, methods, register

A = ["The counterparty shall post initial margin daily.", "Variation margin is exchanged in cash."]
B = ["Initial margin must be posted by the counterparty each day.", "Records are kept for five years.",
     "Cash is the only eligible variation margin."]


def test_registry_loads_cleanly():
    assert not load_errors()
    names = {m.name for m in methods()}
    assert {"tfidf_word", "tfidf_char", "bm25", "ncd", "venn_abers"} <= names
    assert all(m.kind in KINDS for m in methods())


@pytest.mark.parametrize("m", methods(kind="similarity"), ids=lambda m: m.name)
def test_similarity_contract(m):
    S = np.asarray(m.fn(A, B))
    assert S.shape == (len(A), len(B))
    assert np.isfinite(S).all()
    # the paraphrase pair must beat the unrelated record-keeping clause
    assert S[0, 0] > S[0, 1]


@pytest.mark.parametrize("m", methods(kind="calibrator"), ids=lambda m: m.name)
def test_calibrator_contract(m):
    rng = np.random.default_rng(0)
    x = rng.random(200)
    y = (rng.random(200) < x).astype(int)
    obj = m.fn().fit(x, y)
    if hasattr(obj, "adapt"):  # optional hook: decoy links (known wrong) scored like the real links
        obj.adapt(x, rng.uniform(0.4, 1.0, 300))
    p, lo, hi = (np.asarray(v, float) for v in obj.predict(np.array([0.05, 0.5, 0.95])))
    assert p.shape == lo.shape == hi.shape == (3,)
    assert ((0 <= lo) & (lo <= p + 1e-9) & (p <= hi + 1e-9) & (hi <= 1)).all()
    assert p[0] < p[2]


@pytest.mark.parametrize("m", methods(kind="link_scorer"), ids=lambda m: m.name)
def test_link_scorer_contract(m):
    src = pl.DataFrame({"clause_id": ["a1", "a2"], "text": A})
    tgt = pl.DataFrame({"clause_id": ["b1", "b2", "b3"], "text": B})
    mp = pl.DataFrame({"source_id": ["a1", "a2"], "target_id": ["b1", "b2"]})
    out = m.fn(src, tgt, mp)
    assert {"source_id", "target_id", "score"} <= set(out.columns)
    assert out.height == mp.height


def test_register_rejects_bad_methods():
    with pytest.raises(ValueError):
        Method(name="Bad-Name", kind="similarity", fn=lambda a, b: None, summary="x")
    with pytest.raises(ValueError):
        Method(name="ok", kind="nonsense", fn=lambda a, b: None, summary="x")
    with pytest.raises(ValueError):
        register(Method(name="bm25", kind="similarity", fn=lambda a, b: None, summary="dup"))
    assert get("bm25").status == "baseline"


def test_similarity_plugs_into_audit():
    from lblkit.gaps import audit

    src = pl.DataFrame({"clause_id": ["a1", "a2"], "text": A})
    tgt = pl.DataFrame({"clause_id": ["b1", "b2", "b3"], "text": B})
    mp = pl.DataFrame({"source_id": ["a1", "a2"], "target_id": ["b1", "b3"]})
    res = audit(src, tgt, mp, checks=("weak",), similarity=get("bm25").fn)
    assert res.link_table.height == 2
