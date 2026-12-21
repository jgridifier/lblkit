"""examples/agent_with_claude.py runs its tool loop against a stand-in for the Anthropic client."""

import importlib.util
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARGS = ["examples/toy/eu.md", "examples/toy/us.md", "examples/toy/mapping.csv", "--root", str(ROOT)]


def _load():
    spec = importlib.util.spec_from_file_location("agent_with_claude", ROOT / "examples/agent_with_claude.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Block(types.SimpleNamespace):
    pass


class _Messages:
    def __init__(self, log):
        self.log = log

    def create(self, **kw):
        self.log.append(kw)
        if len(self.log) == 1:  # first turn: ask for the audit
            use = _Block(type="tool_use", id="t1", name="audit_mapping",
                         input={"source": ARGS[0], "target": ARGS[1], "mapping": ARGS[2], "limit": 3})
            return types.SimpleNamespace(stop_reason="tool_use", content=[use], stop_details=None)
        return types.SimpleNamespace(stop_reason="end_turn", stop_details=None,
                                     content=[_Block(type="text", text="One link to fix.")])


def test_the_example_loop_runs_a_tool_and_returns_the_answer(monkeypatch, capsys):
    log = []
    fake = types.ModuleType("anthropic")
    fake.Anthropic = lambda: types.SimpleNamespace(beta=types.SimpleNamespace(messages=_Messages(log)))
    monkeypatch.setitem(sys.modules, "anthropic", fake)
    monkeypatch.chdir(ROOT)
    assert _load().main(ARGS) == 0
    assert "One link to fix." in capsys.readouterr().out
    msgs = log[1]["messages"]  # the conversation as sent: user, assistant (tool_use), user (results), ...
    result = msgs[2]["content"][0]
    assert result["type"] == "tool_result" and result["tool_use_id"] == "t1" and not result["is_error"]
    assert '"lblkit.result/v1"' in result["content"]
    assert log[0]["model"] == "claude-opus-5-5" and log[0]["fallbacks"] == "default"


def test_the_example_dry_run_calls_no_api(capsys, monkeypatch):
    monkeypatch.chdir(ROOT)
    assert _load().main([*ARGS, "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "tools: audit_mapping" in out and "First call" in out
