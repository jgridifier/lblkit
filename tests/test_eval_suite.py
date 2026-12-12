"""Smoke tests for eval/suite: perturbations keep or flip meaning as labelled, and the
recovery component and the scoreboard run end to end on the bundled data."""
import random

import polars as pl
import pytest

from eval.suite import board, perturb as P, recovery, stats


def test_flips_change_text_and_traps_keep_numbers():
    t = "The covered swap entity shall collect initial margin within 10 days."
    for kind in ("explicit", "hidden"):
        assert P.negate(t, kind) not in (None, t)
        assert P.modal_flip(t, kind) not in (None, t)
    assert "ten days" in P.numbers_to_words(t)


def test_surface_noise_is_seeded():
    t = "A financial institution shall disclose the terms of the account."
    assert P.ocr_noise(t, random.Random(1)) == P.ocr_noise(t, random.Random(1))


def test_gates_direction():
    assert stats.gate("verify", "auc", 0.95, 0.99)[1] is True
    assert stats.gate("verify", "auc", 0.85, 0.99)[1] is False
    assert stats.gate("redline", "spurious_per_100", 0.0, 0.5)[1] is True
    assert stats.gate("redline", "spurious_per_100", 0.0, 3.0)[1] is False


def test_recovery_board_runs(tmp_path):
    b = board.Board()
    recovery.run(b, 1)
    df = b.frame().filter(~pl.col("dataset").str.contains("local only"))
    base = df.filter((pl.col("tier") == "T0") & (pl.col("metric") == "recall"))
    assert base["value"][0] == pytest.approx(1.0)
    from eval.suite.run import scoreboard

    scoreboard(df, tmp_path / "s.html")
    assert (tmp_path / "s.html").stat().st_size > 1000
