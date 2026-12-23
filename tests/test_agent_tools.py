"""lblkit.agent: tool registry, schemas, next-step calls and the stdio MCP server."""

import io
import json
from pathlib import Path

import pytest

from lblkit.agent import TOOLS, Workspace, call, tool_schemas
from lblkit.agent.mcp import serve
from lblkit.cli import main

ROOT = Path(__file__).resolve().parents[1]
TOY = {"source": "examples/toy/eu.md", "target": "examples/toy/us.md", "mapping": "examples/toy/mapping.csv"}


@pytest.fixture
def ws():
    return Workspace(ROOT)


def _is_error(d):
    return d.get("schema") == "lblkit.error/v1"


def test_every_tool_has_a_valid_schema_in_each_format():
    for fmt in ("mcp", "anthropic", "openai"):
        defs = tool_schemas(fmt)
        assert len(defs) == len(TOOLS)
    for t in tool_schemas("anthropic"):
        s = t["input_schema"]
        assert s["type"] == "object" and set(s["required"]) <= set(s["properties"])
        assert len(t["description"]) > 40
        json.dumps(t)  # serialisable


def test_audit_is_compact_and_every_next_call_runs(ws):
    d = call("audit_mapping", {**TOY, "limit": 10, "with_text": True}, workspace=ws)
    assert not _is_error(d) and d["output"] == "compact"
    assert all("evidence" not in f for f in d["findings"])
    ids = {c["clause_id"] for c in d["clauses"]}
    assert all(i in ids for f in d["findings"] for i in f["source"] + f["target"])
    steps = [s for f in d["findings"] for s in f.get("next", [])]
    assert {s["tool"] for s in steps} >= {"explain_link", "explain_gap"}
    for s in steps:  # the follow-ups are executable as given
        out = call(s["tool"], s["args"], workspace=ws)
        assert not _is_error(out), (s, out)


def test_explain_link_gives_texts_verdict_and_what_would_pass(ws):
    d = call("audit_mapping", {**TOY, "kinds": ["weak_link"]}, workspace=ws)
    f = d["findings"][0]
    ex = call("explain_link", {**TOY, "source_id": f["source"][0], "target_id": f["target"][0]}, workspace=ws)
    assert ex["in_mapping"] and ex["source"]["text"] and ex["target"]["text"]
    assert ex["pair_verdict"]["verdict"] and ex["to_pass"] and ex["score"]["flagged"]
    quiet = call("explain_link", {**TOY, "source_id": f["source"][0], "target_id": f["target"][0],
                                  "output": "reasons"}, workspace=ws)
    assert "score" not in quiet and "pushes" not in quiet


def test_inline_corpora_and_mapping(ws):
    d = call("audit_mapping", {"source": {"a1": "Firms must post margin daily.", "a2": "Firms must report trades."},
                               "target": {"b1": "Firms may post margin weekly."},
                               "mapping": [["a1", "b1"]]}, workspace=ws)
    assert not _is_error(d)
    assert {"uncovered", "conflict"} & set(d["summary"]["by_kind"])


def test_errors_are_actionable(ws):
    d = call("audit_mapping", {"source": "missing.md", "target": "x", "mapping": "y"}, workspace=ws)
    assert d["error"]["code"] == "input_not_found" and "list_files" in d["error"]["hint"]
    d = call("audit_mapping", {**TOY, "colour": "red"}, workspace=ws)
    assert d["error"]["code"] == "bad_input" and "colour" in d["error"]["message"]
    d = call("explain_link", {**TOY, "source_id": "eu:Article 11(88)", "target_id": "us:§ 23.152(a)"}, workspace=ws)
    assert "Closest ids" in d["error"].get("hint", "")
    assert call("no_such_tool", {})["error"]["code"] == "unknown_tool"


def test_workspace_confines_paths(tmp_path):
    w = Workspace(tmp_path, confine=True)
    d = call("get_clauses", {"corpus": str(ROOT / "examples/toy/eu.md")}, workspace=w)
    assert d["error"]["code"] == "bad_input" and "outside" in d["error"]["message"]


def test_get_clauses_by_words_and_ids(ws):
    d = call("get_clauses", {"corpus": TOY["target"], "query": "MARGIN initial"}, workspace=ws)
    assert d["matched"] >= 1 and all("margin" in c["text"].lower() for c in d["clauses"])
    d = call("get_clauses", {"corpus": TOY["source"], "ids": ["eu:Article 11(1)", "eu:nope"]}, workspace=ws)
    assert [c["clause_id"] for c in d["clauses"]] == ["eu:Article 11(1)"] and d["not_found"] == ["eu:nope"]


def test_the_rest_of_the_tools_answer(ws):
    assert call("compare_pair", {"source_text": "Margin must be posted within 2 days.",
                                 "target_text": "Margin may be posted within 10 days."})["verdict"] == "conflict"
    q = call("locate_quote", {"corpus": TOY["target"], "quote": "portfolio reconciliation"}, workspace=ws)
    assert "found" in q
    assert not _is_error(call("suggest_targets", TOY, workspace=ws))
    assert not _is_error(call("redline", {"old": ["Due daily."], "new": ["Due weekly."]}, workspace=ws))
    assert call("describe", {"topic": "kinds", "tool": "gaps"})["kinds"]
    files = call("list_files", {"folder": "examples"}, workspace=ws)["files"]
    assert {"path": "examples/toy/mapping.csv", "looks_like": "mapping"}.items() <= next(f for f in files if f["path"].endswith("mapping.csv")).items()


def _rpc(lines):
    out = io.StringIO()
    serve(Workspace(ROOT, confine=True), io.StringIO("\n".join(json.dumps(x) for x in lines) + "\n"), out)
    return [json.loads(x) for x in out.getvalue().splitlines()]


def test_mcp_handshake_list_and_call():
    r = _rpc([
        {"jsonrpc": "2.0", "id": 1, "method": "initialize",
         "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "audit_mapping", "arguments": {**TOY, "limit": 3}}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "get_clauses", "arguments": {"corpus": "nope.md"}}},
        {"jsonrpc": "2.0", "id": 5, "method": "bogus"},
        {"jsonrpc": "2.0", "id": 6, "method": "resources/read", "params": {"uri": "lblkit://guide"}},
    ])
    assert [x["id"] for x in r] == [1, 2, 3, 4, 5, 6]  # the notification gets no answer
    assert r[0]["result"]["protocolVersion"] == "2025-06-18" and r[0]["result"]["serverInfo"]["name"] == "lblkit"
    assert {t["name"] for t in r[1]["result"]["tools"]} == set(TOOLS)
    res = r[2]["result"]
    assert res["isError"] is False and len(res["structuredContent"]["findings"]) == 3
    assert json.loads(res["content"][0]["text"]) == res["structuredContent"]
    assert r[3]["result"]["isError"] is True
    assert r[4]["error"]["code"] == -32601
    assert "audit_mapping" in r[5]["result"]["contents"][0]["text"]


def test_cli_tools_and_call(capsys):
    assert main(["tools", "--format", "openai"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["type"] == "function"
    assert main(["call", "compare_pair", '{"source_text": "a must b", "target_text": "a may b"}']) == 0
    assert "verdict" in json.loads(capsys.readouterr().out)
    assert main(["call", "compare_pair", "{not json"]) == 2


def test_cli_compact_findings_carry_next(capsys):
    ex = "examples/toy/"
    assert main(["gaps", str(ROOT / ex / "eu.md"), str(ROOT / ex / "us.md"), str(ROOT / ex / "mapping.csv"), "--compact"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert any(f.get("next") for f in d["findings"])


def test_explain_link_scores_a_proposed_link_on_the_same_scale(ws):
    ex = call("explain_link", {**TOY, "source_id": "eu:Article 11(8)", "target_id": "us:§ 23.502(a)"}, workspace=ws)
    assert ex["in_mapping"] is False and "if it were added" in ex["link_check"] and "value" in ex["score"]


def test_get_links_and_review_focus(ws):
    d = call("get_links", {**TOY, "target_id": "us:§ 23.152(a)"}, workspace=ws)
    assert d["links"] and all(x["target_id"] == "us:§ 23.152(a)" for x in d["links"])
    d = call("audit_mapping", {**TOY, "focus": "review"}, workspace=ws)
    assert set(f["kind"] for f in d["findings"]) <= {"conflict", "weak_link", "uncovered", "inconsistent_coverage"}
    assert [f["rank"] for f in d["findings"]] == list(range(1, len(d["findings"]) + 1))


def test_compare_plans_versions_and_requirements(ws):
    d = call("compare_plans", {"plan_a": "tests/data/recovery/plan_v1.md", "plan_b": "tests/data/recovery/plan_v2.md",
                               "requirements": "eu-brrd-annex-a", "limit": 5}, workspace=ws)
    assert d["tool"] == "recovery" and len(d["findings"]) <= 5 and d["summary"]["requirements"]
    one = call("compare_plans", {"plan_a": "tests/data/recovery/plan_v1.md", "requirements": "eu-brrd-annex-a"},
               workspace=ws)
    assert all(f["kind"].startswith("requirement_") for f in one["findings"])
    text = call("compare_plans", {"plan_a": "Recovery indicators\nCET1 ratio below 9%.",
                                  "plan_b": "Recovery indicators\nCET1 ratio below 8%."}, workspace=ws)
    assert text["findings"]
    assert _is_error(call("compare_plans", {"plan_a": "tests/data/recovery/plan_v1.md"}, workspace=ws))
    cats = call("describe", {"topic": "catalogs"}, workspace=ws)
    assert "eu-brrd-annex-a" in {c["id"] for c in cats["catalogs"]}


def test_describe_kinds_takes_agent_tool_names(ws):
    d = call("describe", {"topic": "kinds", "tool": "compare_plans"}, workspace=ws)
    kinds = {k["kind"]: k for k in d["kinds"]}
    assert "requirement_missing" in kinds and "text_restated" in kinds
    assert len({k["meaning"] for k in d["kinds"]}) > 10  # one meaning per kind, not one for all
    assert _is_error(call("describe", {"topic": "kinds", "tool": "no_such_tool"}, workspace=ws))


def test_compact_findings_cap_long_id_lists(ws):
    from lblkit.agent.tools import _MAX_IDS
    texts = {f"a{i}": f"Margin shall be posted daily under schedule {i}." for i in range(40)}
    texts |= {f"b{i}": f"Custodians shall segregate collateral in account {i}." for i in range(40)}
    other = {f"c{i}": f"Margin shall be posted daily under schedule {i}." for i in range(40)}
    d = call("compare_corpora", {"source": texts, "target": other}, workspace=ws)
    for f in d["findings"]:
        for side in ("source", "target"):
            assert len(f.get(side, [])) <= _MAX_IDS
            if f.get(f"{side}_count"):
                assert f[f"{side}_count"] > _MAX_IDS


def test_a_workspace_says_each_warning_once(ws):
    args = {"source": "examples/toy/eu.md", "target": "examples/toy/us.md",
            "mapping": [["Article 11(1)", "§ 23.152(a)"], ["eu:Article 99(9)", "us:§ 23.152(a)"]]}
    first = call("audit_mapping", args, workspace=ws)
    again = call("audit_mapping", args, workspace=ws)
    assert first["warnings"] and not again["warnings"] and len(again["warnings_repeated"]) == len(first["warnings"]) and all(w.endswith("(as before)") for w in again["warnings_repeated"])
def test_explain_link_shows_how_the_transport_plan_treats_a_mapped_link(ws):
    ex = call("explain_link", {**TOY, "source_id": "eu:Article 11(1)", "target_id": "us:§ 23.152(a)"}, workspace=ws)
    tp = ex["transport"]
    assert "fair share" in tp["reason"] and set(tp["clues"]) == {"text", "structure", "demand"}
    assert 0.0 <= tp["links_receiving_less"] <= 1.0 and tp["rival"]["target_id"].startswith("us:")
    # wording is what holds this link: dropping it raises the score
    assert tp["clues"]["text"] > 0 and tp["score_without"]["text"] > tp["score"]
    quiet = call("explain_link", {**TOY, "source_id": "eu:Article 11(1)", "target_id": "us:§ 23.152(a)",
                                  "output": "reasons"}, workspace=ws)
    assert set(quiet["transport"]) <= {"reason", "doubts_link", "note"}
    # a proposed link has no plan share yet
    new = call("explain_link", {**TOY, "source_id": "eu:Article 11(8)", "target_id": "us:§ 23.502(a)"}, workspace=ws)
    assert "transport" not in new


def test_a_filter_says_how_many_findings_it_left_out(ws):
    d = call("audit_mapping", {**TOY, "focus": "review"}, workspace=ws)
    allf = call("audit_mapping", TOY, workspace=ws)
    assert d["filtered"]["left_out"] == len(allf["findings"]) - len(d["findings"]) > 0


def test_info_findings_only_fill_slots_the_others_leave():
    from lblkit.schema import Finding, select_findings

    fs = ([Finding(kind="pointer", score=0.9, reason="p", method="m", severity="info") for _ in range(5)]
          + [Finding(kind="thin", score=0.5, reason="t", method="m", severity="medium") for _ in range(5)])
    fs.sort(key=lambda f: f.severity != "medium")  # medium first, as results are ordered
    got = select_findings(fs, 5)
    assert [f.kind for f in got] == ["thin"] * 5


def test_query_snippets_show_the_matched_words(ws):
    long = "Opening words. " * 60 + "The custodian must segregate collateral."
    d = call("get_clauses", {"corpus": {"x": long, "y": "Nothing here."}, "query": "segregate", "max_chars": 120},
             workspace=ws)
    assert d["matched"] == 1 and "segregate" in d["clauses"][0]["text"]


def test_describe_lists_one_catalogs_requirements(ws):
    d = call("describe", {"topic": "catalogs", "catalog": "us-165d-public"}, workspace=ws)
    assert d["requirements"] and all(r["text"] for r in d["requirements"])


def test_kinds_table_names_every_tool_that_makes_a_kind():
    from lblkit.agent.guide import kinds_table

    unc = [r for r in kinds_table("compare_corpora") if r["kind"] == "uncovered"]
    assert len(unc) == 1 and unc[0]["tool"] == "twosample, ot"


def test_python_dash_m_runs_the_cli():
    import subprocess
    import sys

    p = subprocess.run([sys.executable, "-m", "lblkit", "--version"], capture_output=True, text=True)
    assert p.returncode == 0 and p.stdout.strip()


def test_compare_corpora_ot_without_mapping_says_its_findings_are_untested(ws):
    d = call("compare_corpora", {"source": TOY["source"], "target": TOY["target"], "method": "ot"}, workspace=ws)
    assert not _is_error(d)
    assert any("without a mapping" in x for x in d["warnings"])


def test_compare_plans_names_unknown_catalogs_and_takes_combined_ids(ws):
    plan = {"s1": "Recovery plan. The recovery plan sets out indicators.", "s2": "This recovery plan has options."}
    bad = call("compare_plans", {"plan_a": plan, "requirements": "us-recovery"}, workspace=ws)
    assert _is_error(bad) and "Unknown catalog" in bad["error"]["message"] and "us-165d-full" in bad["error"]["hint"]
    ok = call("compare_plans", {"plan_a": plan, "requirements": "eu-brrd-annex-a+eu-eba-gl-2021-11"}, workspace=ws)
    assert not _is_error(ok)
    wrong = call("compare_plans", {"plan_a": plan, "requirements": "us-165d-full"}, workspace=ws)
    assert any("calls itself a recovery plan" in w for w in wrong["warnings"])


def test_describe_is_also_a_cli_command(capsys):
    from lblkit.cli import main

    assert main(["describe", "catalogs"]) == 0
    assert "us-165d-full" in capsys.readouterr().out
    assert main(["describe", "kinds", "--tool", "redline"]) == 0
    assert "deontic_shift" in capsys.readouterr().out
def test_thin_regions_read_plainly_and_point_at_both_sides(ws):
    texts = {f"a{i}": f"Margin shall be posted daily under schedule {i}." for i in range(30)}
    texts |= {f"b{i}": f"Custodians shall segregate collateral in account {i}." for i in range(30)}
    other = {f"c{i}": f"Margin shall be posted daily under schedule {i}." for i in range(30)}
    d = call("compare_corpora", {"source": texts, "target": other, "output": "reasons"}, workspace=ws)
    reg = [f for f in d["findings"] if f["kind"] == "thin_region"]
    assert reg and "close counterparts" in reg[0]["reason"] and "witness 0." not in reg[0]["reason"]
def test_a_disk_cache_lets_separate_calls_reuse_an_audit(tmp_path, monkeypatch):
    import lblkit.gaps as G

    real, runs = G.audit, []
    monkeypatch.setattr(G, "audit", lambda *a, **k: runs.append(1) or real(*a, **k))
    first = call("audit_mapping", {**TOY, "limit": 3}, workspace=Workspace(ROOT, cache_dir=tmp_path))
    again = call("audit_mapping", {**TOY, "limit": 3}, workspace=Workspace(ROOT, cache_dir=tmp_path))
    assert len(runs) == 1 and [f["id"] for f in first["findings"]] == [f["id"] for f in again["findings"]]
    # an edited file is a new key, not a stale hit
    src = tmp_path / "eu.md"
    src.write_text((ROOT / TOY["source"]).read_text())
    call("audit_mapping", {**TOY, "source": str(src), "limit": 3}, workspace=Workspace(ROOT, cache_dir=tmp_path))
    src.write_text(src.read_text() + "\n\nArticle 99\n\nA new clause about reporting.\n")
    call("audit_mapping", {**TOY, "source": str(src), "limit": 3}, workspace=Workspace(ROOT, cache_dir=tmp_path))
    assert len(runs) == 3
def test_explain_link_gives_the_transport_plan_as_a_second_opinion(ws):
    ex = call("explain_link", {**TOY, "source_id": "eu:Article 11(1)", "target_id": "us:§ 23.152(a)"}, workspace=ws)
    assert isinstance(ex["transport"]["doubts_link"], bool) and "transport plan" in ex["second_opinion"]
def test_redline_findings_carry_the_shared_clause_ids_and_text(ws, tmp_path):
    old = ROOT / "examples/toy/us.md"
    text = old.read_text()
    assert "at least" in text or "shall" in text
    new_text = text.replace("at least", "at most", 1) if "at least" in text else text.replace("shall", "may", 1)
    new = tmp_path / "us_new.md"
    new.write_text(new_text)
    d = call("redline", {"old": str(old), "new": str(new), "with_text": True}, workspace=Workspace(ROOT))
    f = d["findings"][0]
    assert d["agent_tool"] == "redline"
    assert f["old_clause_id"].startswith("us:") and f["new_text"] and f["reason"].startswith(f["old_clause_id"].split(":", 1)[1])
    got = call("get_clauses", {"corpus": str(old), "ids": [f["old_clause_id"]]}, workspace=Workspace(ROOT))
    assert got["clauses"] and not _is_error(got)


def test_results_name_the_files_they_were_given(ws):
    d = call("audit_mapping", {**TOY, "limit": 1}, workspace=ws)
    assert d["inputs"]["source"] == TOY["source"] and d["agent_tool"] == "audit_mapping"
def test_suggest_targets_names_the_linked_lookalikes_behind_a_candidate(ws, monkeypatch):
    import lblkit.gaps as G

    real = G.suggest
    monkeypatch.setattr(G, "suggest", lambda *a, **k: real(*a, **{**k, "neighbour_weight": 0.5, "weight": 0.0}))
    kinds = ["fraud", "outage", "breach", "loss", "error", "delay", "failure", "dispute", "complaint", "theft"]
    src = {f"s{i}": f"The firm shall report each {k} incident to the regulator within three days."
           for i, k in enumerate(kinds)}
    src["new"] = "The firm shall report each cyber incident to the regulator within three days."
    tgt = {"T1": "Notification of supervisory authority: occurrences are notified promptly.",
           "T2": "Client money must be segregated in designated accounts."}
    m = [[f"s{i}", "T1"] for i in range(len(kinds))]
    d = call("suggest_targets", {"source": src, "target": tgt, "mapping": m, "source_ids": ["source:new"], "k": 2},
             workspace=ws)
    assert d["blend"]["linked_lookalikes"] == 0.5
    top = d["suggestions"][0]["candidates"][0]
    assert top["clause_id"] == "target:T1" and top["linked_lookalikes"][0].startswith("source:s")
    second = d["suggestions"][0]["candidates"][1]
    assert top["lead_over_next"] == round(top["score"] - second["score"], 3) and "lead_over_next" not in second
    assert "does not mean a match" in d["note"]


def test_mcp_prompts_list_and_get():
    from lblkit.agent.mcp import PROMPTS, Server

    srv = Server(Workspace(ROOT))
    init = srv.handle({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {}})
    assert "prompts" in init["result"]["capabilities"]
    lst = srv.handle({"jsonrpc": "2.0", "id": 1, "method": "prompts/list"})["result"]["prompts"]
    assert {p["name"] for p in lst} == set(PROMPTS)
    got = srv.handle({"jsonrpc": "2.0", "id": 2, "method": "prompts/get",
                      "params": {"name": "check_plan", "arguments": {"plan": "b.md", "catalog": "us-165d-public",
                                                                     "previous": "a.md"}}})["result"]
    text = got["messages"][0]["content"]["text"]
    assert "plan_a=a.md" in text and "plan_b=b.md" in text and "us-165d-public" in text
    bad = srv.handle({"jsonrpc": "2.0", "id": 3, "method": "prompts/get", "params": {"name": "review_mapping"}})
    assert bad["error"]["code"] == -32602
    # every tool a prompt names exists
    for p in PROMPTS.values():
        for word in ("audit_mapping", "explain_link", "explain_gap", "suggest_targets", "compare_pair",
                     "compare_corpora", "get_clauses", "redline", "compare_plans"):
            if word in p["text"]:
                assert word in TOOLS


def test_other_tools_arguments_are_dropped_and_named_but_typos_still_fail(ws):
    d = call("get_clauses", {**TOY, "corpus": "examples/toy/eu.md", "limit": 2}, workspace=ws)
    assert not _is_error(d) and set(d["ignored_arguments"]) == {"source", "target", "mapping"}
    assert _is_error(call("get_clauses", {"corpus": "examples/toy/eu.md", "limt": 2}, workspace=ws))


def test_describe_workflows_for_clients_without_mcp_prompts(ws):
    d = call("describe", {"topic": "workflows"}, workspace=ws)
    names = {w["name"] for w in d["workflows"]}
    assert {"review_mapping", "check_plan"} <= names
    assert all("{" not in w["steps"] for w in d["workflows"])  # no unfilled template fields
