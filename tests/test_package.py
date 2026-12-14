"""Package-level contract: one version, every tool on the CLI and in the schema, clear extras."""

from __future__ import annotations

import json
import re
try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib
from pathlib import Path

import pytest

import lblkit
from lblkit import cli
from lblkit._optional import EXTRAS, MissingExtra, require, status
from lblkit.schema import KINDS, validate

ROOT = Path(__file__).resolve().parents[1]
TOY = ROOT / "examples" / "toy"


@pytest.mark.skipif(not (ROOT / "rust").exists(), reason="needs a full checkout (not the sdist)")
def test_one_version_everywhere():
    py = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert "version" in py["project"]["dynamic"]  # read from lblkit.__version__
    changelog = (ROOT / "CHANGELOG.md").read_text()
    assert re.search(rf"^## \[{re.escape(lblkit.__version__)}\]", changelog, re.M), "CHANGELOG has no section for this version"
    rs_py = tomllib.loads((ROOT / "rust/lblkit-ot-rs/pyproject.toml").read_text())["project"]["version"]
    rs_cargo = tomllib.loads((ROOT / "rust/lblkit-ot-rs/Cargo.toml").read_text())["package"]["version"]
    assert rs_py == rs_cargo
    rust_req = [r for r in py["project"]["optional-dependencies"]["rust"] if r.startswith("lblkit-ot-rs")][0]
    major_minor = ".".join(rs_py.split(".")[:2])
    assert f">={major_minor}" in rust_req, "the rust extra must accept the crate's own version"


def test_every_tool_is_on_the_cli_and_in_the_schema():
    parser = cli.build_parser()
    assert not parser.epilog, parser.epilog  # no tool failed to load
    sub = next(a for a in parser._actions if a.dest == "command")
    for tool in lblkit.TOOLS:
        assert tool in sub.choices, f"lblkit {tool} is not wired into the CLI"
        if tool != "judges":  # judges returns tables, not a Result
            assert tool in KINDS, f"schema.KINDS has no kinds for {tool}"


@pytest.mark.skipif(not TOY.exists(), reason="needs examples/ from a full checkout")
def test_tools_load_lazily_and_share_the_result_api():
    s, t, m = (str(TOY / f) for f in ("eu.md", "us.md", "mapping.csv"))
    runs = {
        "gaps": lambda: lblkit.gaps.audit(s, t, m),
        "calib": lambda: lblkit.calib.calibrate(s, t, m, rounds=5),
        "ot": lambda: lblkit.ot.align(s, t, m),
        "twosample": lambda: lblkit.twosample.compare(s, t),
        "redline": lambda: lblkit.redline.compare(s, t),
        "recovery": lambda: lblkit.recovery.compare(s, t),
    }
    for tool, run in runs.items():
        res = run()
        for attr in ("to_json", "to_frame", "write"):
            assert hasattr(res, attr), f"{tool} result has no {attr}()"
        doc = json.loads(res.to_json())
        assert doc["tool"] == tool
        assert validate(doc) == [], (tool, validate(doc)[:3])


def test_missing_extra_names_the_install_command():
    with pytest.raises(MissingExtra, match=r"pip install 'lblkit\[embeddings\]'"):
        require("lblkit_module_that_does_not_exist", "embeddings")
    assert issubclass(MissingExtra, ImportError)  # old `except ImportError` code keeps working
    assert {s.extra for s in status()} == set(EXTRAS)


def test_every_extra_is_declared_in_pyproject():
    extras = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"]
    assert set(EXTRAS) <= set(extras)


def test_doctor_runs(capsys):
    code = cli.main(["doctor"])
    out = capsys.readouterr().out
    assert f"lblkit {lblkit.__version__}" in out and "ot backend:" in out
    assert code == 0


def test_judges_cli_round_trip(tmp_path, capsys):
    from lblkit.judges import SCENARIOS, simulate

    votes = simulate(SCENARIOS["rubber_stamps"], n_items=120, n_decoys=20).votes
    path = tmp_path / "votes.csv"
    votes.write_csv(path)
    out = tmp_path / "items.csv"
    assert cli.main(["judges", "fuse", str(path), "-o", str(out)]) == 0
    assert out.exists() and out.read_text().startswith("item_id")
    assert cli.main(["judges", "detect", str(path)]) == 0
