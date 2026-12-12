"""Shared-file changes from module proposals (heading level, kinds, text_blocks)."""
import polars as pl

import lblkit.recovery as recovery
import lblkit.redline as redline
from lblkit.io import CLAUSE_SCHEMA, split_blocks, split_text, text_blocks
from lblkit.schema import KINDS


def test_kinds_match_modules():
    assert KINDS["redline"] == set(redline.KINDS)
    assert KINDS["recovery"] == set(recovery.KINDS)


def test_heading_level_from_markdown():
    df = split_text("# IV. Financial\n\nIntro text here.\n\n## IV.A. Capital\n\nRatios are fine.", "p")
    assert df.schema == pl.Schema(CLAUSE_SCHEMA)
    assert df["heading_level"].to_list() == [1, 2]


def test_heading_level_from_int_flag():
    df = split_blocks([("Capital", None, 2), ("Ratios are fine.", None, False)], "p")
    assert df["heading_level"].to_list() == [2]
    df = split_blocks([("Capital", None, True), ("Ratios are fine.", None, False)], "p")
    assert df["heading_level"].to_list() == [None]


def test_text_blocks_public():
    assert text_blocks("a para here\n\nanother para") == ["a para here", "another para"]


def test_schema_kinds_cover_every_tool():
    from lblkit import calib, twosample

    assert set(twosample.KINDS) <= KINDS["twosample"]
    assert calib.KINDS == KINDS["calib"]
    assert {"uncovered", "unmapped_target", "weak_link"} == KINDS["ot"]
