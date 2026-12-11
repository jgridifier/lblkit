import json

from lblkit import Finding, Result, validate
from lblkit.cli import main
from lblkit.schema import json_schema


def test_result_roundtrip():
    r = Result(tool="gaps", findings=[Finding(kind="uncovered", score=0.9, reason="r", method="m", source=["a"])]).finalize()
    d = json.loads(r.to_json())
    assert validate(d) == []
    assert d["findings"][0]["id"] == "gaps-000000" and d["findings"][0]["severity"] == "high"
    assert d["summary"]["by_kind"] == {"uncovered": 1}
    assert r.to_frame().height == 1


def test_validate_catches_problems():
    assert validate({"schema": "x", "findings": [{"score": 2}]})


def test_json_schema_shape():
    s = json_schema()
    assert "findings" in s["required"]


def test_cli_split_and_schema(tmp_path, capsys):
    p = tmp_path / "a.txt"
    p.write_text("1. Shall do.\n\n2. May not do.")
    assert main(["split", str(p)]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 2 and json.loads(lines[0])["clause_id"] == "a:1."
    assert main(["schema"]) == 0
