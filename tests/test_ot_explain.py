import numpy as np
import polars as pl
import pytest

from lblkit.ot.explain import PARTS, explain_links
from lblkit.ot.mapstruct import MapStructConfig, OTConfig


def _corpora(seed=0, groups=6, per=4):
    rng = np.random.default_rng(seed)
    words = [[f"w{g}_{k}" for k in range(12)] for g in range(groups)]
    src, tgt, mp = [], [], []
    for g in range(groups):
        for i in range(per):
            src.append((f"s{g}_{i}", " ".join(rng.choice(words[g], 8))))
            tgt.append((f"t{g}_{i}", " ".join(rng.choice(words[g], 8))))
    for g in range(groups):
        for i in range(per):
            for j in range(per):
                if rng.random() < 0.6:
                    mp.append((f"s{g}_{i}", f"t{g}_{j}"))
    mp.append(("s0_0", "t3_1"))  # one wrong link across groups
    S = pl.DataFrame(src, schema=["clause_id", "text"], orient="row")
    T = pl.DataFrame(tgt, schema=["clause_id", "text"], orient="row")
    M = pl.DataFrame(mp, schema=["source_id", "target_id"], orient="row").unique(maintain_order=True)
    return S, T, M


def test_split_is_exact_and_matches_the_plug_in_score():
    from lblkit.methods.ot_mapping_structure import ot_mapping_structure

    S, T, M = _corpora()
    e = explain_links(S, T, M)
    ref = ot_mapping_structure(S, T, M)
    np.testing.assert_allclose(e["score"].to_numpy(), ref["score"].to_numpy(), atol=1e-12)
    rec = 1 - np.clip(e["share"].to_numpy() / e["fair"].to_numpy() * e["sent"].to_numpy(), 0, 1)
    np.testing.assert_allclose(rec, e["score"].to_numpy(), atol=1e-9)
    total = sum(e[f"d_{p}"].to_numpy() for p in PARTS)
    np.testing.assert_allclose(total, np.log(e["share"].to_numpy() / e["rival_share"].to_numpy()), atol=1e-9)
    assert e["reason"].str.len_chars().min() > 20


def test_planted_wrong_link_is_flagged_with_a_reason():
    S, T, M = _corpora()
    e = explain_links(S, T, M)
    r = e.filter((pl.col("source_id") == "s0_0") & (pl.col("target_id") == "t3_1")).row(0, named=True)
    assert r["score"] > 0.9
    assert r["rival_id"].startswith("t0_") or r["rival_share"] <= r["share"]
    assert "fair share" in r["reason"]


def test_without_structure_weight_the_structure_part_is_zero():
    S, T, M = _corpora()
    e = explain_links(S, T, M, MapStructConfig(alpha=0.0, score="plan"))
    assert np.abs(e["d_structure"].to_numpy()).max() < 1e-12
    np.testing.assert_allclose(e["score_without_structure"].to_numpy(), e["score"].to_numpy(), atol=1e-12)


def test_sparse_plans_and_cost_scores_are_refused():
    S, T, M = _corpora()
    with pytest.raises(ValueError):
        explain_links(S, T, M, MapStructConfig(score="cost"))
    with pytest.raises(ValueError):
        explain_links(S, T, M, MapStructConfig(ot=OTConfig(marginals="breadth", topk=3)))
