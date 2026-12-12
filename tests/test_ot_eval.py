"""Checks for the OT eval harness (eval/suite/ot.py)."""
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.suite import board as B  # noqa: E402
from eval.suite import ot as E  # noqa: E402
from eval.suite import stats  # noqa: E402
from eval.suite.data import LinkData  # noqa: E402


def test_configs_are_base_plus_one_switch():
    cs = E.configs()
    assert "ot:unbalanced" in cs and E.PLUGIN in cs
    assert len(cs) == 7 and len(set(cs)) == 7
    base = cs["ot:unbalanced"]
    for name, c in cs.items():  # every config differs from the default in one field at most
        diff = [k for k in base.__dataclass_fields__ if getattr(c, k) != getattr(base, k)]
        assert len(diff) <= 1, (name, diff)


def test_auc_matches_stats_and_paired_diff():
    rng = np.random.default_rng(0)
    y = rng.random(200) < 0.3
    s = y + rng.normal(0, 1, 200)
    s[:20] = 0.0  # ties
    assert abs(E._auc(s, y) - stats.auc_ci(s, y, n_boot=1)[0]) < 1e-12
    v, lo, hi = E.auc_diff_ci(s, -s, y, n_boot=200)
    assert v > 0 and lo <= v <= hi
    assert E.auc_diff_ci(s, s, y, n_boot=50)[0] == 0.0


def test_priors():
    S = np.array([[0.9, 0.1], [0.2, 0.8], [0.3, 0.6]])
    si, ti = np.array([0, 1, 2]), np.array([0, 1, 1])
    pop, jxp = E.priors(S, si, ti)
    assert pop.tolist() == [-1.0, -2.0, -2.0]
    assert np.allclose(jxp, [-0.9, -1.6, -1.2])


def _toy() -> LinkData:
    words = ["margin", "collateral", "netting", "custody", "valuation", "dispute", "threshold", "transfer"]
    src = pl.DataFrame({"clause_id": [f"s{i}" for i in range(8)],
                        "text": [f"{w} rules for {w} amounts and {w} timing" for w in words]})
    tgt = pl.DataFrame({"clause_id": [f"t{i}" for i in range(6)] + ["u0", "u1"],
                        "text": [f"the {w} requirement covers {w} amounts" for w in words[:6]]
                        + ["records of board meetings", "fees for annual registration"]})
    gold = pl.DataFrame({"source_id": [f"s{i}" for i in range(6)], "target_id": [f"t{i}" for i in range(6)]})
    return LinkData("toy", "finance", src, tgt, gold, family=lambda t: t[0])


def test_natural_gaps_rank_uncited_first():
    b = B.Board()
    E.natural(b, [_toy()], E.Clock(), E.Sims(), log=lambda *_: None)
    df = b.frame()
    assert set(df["check"]) == {"uncited vs cited (source)", "uncited vs cited (target)"}
    base = df.filter((pl.col("method") == "ot:unbalanced") & pl.col("variant").str.contains("no mapping"))
    assert (base["value"] > 0.9).all()  # s6, s7 and u0, u1 have no counterpart


def test_runtime_rows():
    c = E.Clock()
    c.add(("toy", "ot:unbalanced"), 0.5, "numpy", True)
    c.add(("toy", "ot:unbalanced"), 1.5, "numpy", False)
    b = B.Board()
    E.runtime(b, c)
    r = b.frame().row(0, named=True)
    assert r["value"] == 1.0 and r["n"] == 2 and "numpy" in r["note"] and "1/2" in r["note"]
