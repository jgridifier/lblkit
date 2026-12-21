"""A Model Context Protocol server for lblkit, on stdio, with no dependencies.

    lblkit mcp [--root DIR] [--allow-any-path]

Speaks JSON-RPC 2.0, one message per line (the MCP stdio transport): `initialize`,
`tools/list`, `tools/call`, `ping`, `resources/list`, `resources/read` (the agent guide),
`prompts/list`, `prompts/get` (workflow templates: review_mapping, find_gaps, compare_versions,
check_plan). Every
tool is read-only. Paths are read relative to --root (default: the current directory) and, unless
--allow-any-path is given, must stay inside it.

Client config (Claude Code, Claude Desktop, Cursor and others use the same shape):

    {"mcpServers": {"lblkit": {"command": "lblkit", "args": ["mcp", "--root", "/path/to/docs"]}}}
"""

from __future__ import annotations

import json
import sys
from typing import IO, Any

from .. import __version__
from .tools import TOOLS, Workspace, call, tool_schemas

PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")

INSTRUCTIONS = (
    "lblkit compares documents clause by clause (regulation vs regulation, policy vs controls, "
    "two versions of a rule). Typical flow: list_files -> get_clauses (see the clause ids) -> "
    "audit_mapping (if a mapping exists) or compare_corpora (if not) -> follow each finding's `next` "
    "calls (explain_link, explain_gap, suggest_targets) before telling a person anything. For two "
    "versions of one document use redline; for recovery or resolution plans use compare_plans. Results are "
    "compact by default; findings are sorted by severity and `truncated` says what was left out. "
    "Errors come back as {error: {code, message, hint}}: follow the hint. Quote clause text, not scores, "
    "to people; use output='reasons' for wording safe to pass on."
)


# Workflow templates a client can offer its user (MCP prompts). Each fills in the files and walks
# the model through the calls in the order that checks findings before reporting them.
PROMPTS: dict[str, dict[str, Any]] = {
    "review_mapping": {
        "title": "Review a mapping between two documents",
        "description": "Audit an existing clause mapping, check its findings, and report what a reviewer should fix.",
        "arguments": [{"name": "source", "description": "Source document (path)", "required": True},
                      {"name": "target", "description": "Target document (path)", "required": True},
                      {"name": "mapping", "description": "Links table (path)", "required": True}],
        "text": ("Review the mapping {mapping} from {source} to {target} with the lblkit tools.\n"
                 "1. audit_mapping with focus='review' and limit=15.\n"
                 "2. For each conflict and weak_link, run the finding's `next` calls (explain_link, then "
                 "compare_pair if it names a better target).\n"
                 "3. For each uncovered clause, run explain_gap, then suggest_targets for that clause.\n"
                 "4. Report: links to fix (with the better target if one passes explain_link), real gaps, and "
                 "clauses to read by hand. Quote clause text, not scores, and say what you did not check."),
    },
    "find_gaps": {
        "title": "Find what one document covers that another does not",
        "description": "Compare two documents with no mapping and list topics one covers thinly or not at all.",
        "arguments": [{"name": "source", "description": "First document (path)", "required": True},
                      {"name": "target", "description": "Second document (path)", "required": True}],
        "text": ("Compare {source} and {target} with the lblkit tools.\n"
                 "1. compare_corpora (method twosample), limit=15.\n"
                 "2. For each thin_concept and thin_region, read a few of its clauses on both sides with "
                 "get_clauses. If the reason says it may be drafting style, check whether the other side says "
                 "the same in other words.\n"
                 "3. Report the topics that are really missing on one side, with clause ids and a quote each, "
                 "and the ones that are only worded differently."),
    },
    "compare_versions": {
        "title": "What changed between two versions",
        "description": "Redline two versions of a document and report the changes that alter meaning.",
        "arguments": [{"name": "old", "description": "Older version (path)", "required": True},
                      {"name": "new", "description": "Newer version (path)", "required": True}],
        "text": ("Redline {old} against {new} with the lblkit tools: redline with min_severity='low', "
                 "limit=50 (info findings are moves and re-splits; severity is a rule-based guess, so a low "
                 "finding can still matter). Report each change that alters meaning (duty words, negation, "
                 "deletions, thresholds, conditions, parties, dates and deadlines) with the old and new wording "
                 "quoted, most important first. Read the old and new text of each low finding before calling it "
                 "rewording, then say how many edits were rewording only."),
    },
    "check_plan": {
        "title": "Check a recovery or resolution plan",
        "description": "Check a plan against a requirement catalog, and against its previous version if given.",
        "arguments": [{"name": "plan", "description": "The plan (path)", "required": True},
                      {"name": "catalog", "description": "Catalog id; describe topic=catalogs lists them",
                       "required": True},
                      {"name": "previous", "description": "The previous version of the plan (path)",
                       "required": False}],
        "text": ("Check {plan} against the {catalog} requirements with the lblkit tools: compare_plans with "
                 "plan_a={previous_or_plan} {plan_b_clause}requirements={catalog}, limit=25. Confirm each "
                 "requirement_missing by reading the plan (get_clauses) before reporting it. Report missing and "
                 "partly covered requirements with the requirement text quoted{changes_clause}."),
    },
}


def _prompt(name: str, args: dict[str, Any]) -> dict[str, Any]:
    p = PROMPTS.get(name)
    if p is None:
        raise _RpcError(-32602, f"Unknown prompt {name!r}. Prompts: {', '.join(PROMPTS)}")
    missing = [a["name"] for a in p["arguments"] if a.get("required") and not args.get(a["name"])]
    if missing:
        raise _RpcError(-32602, f"Prompt {name} needs {', '.join(missing)}")
    vals = {a["name"]: str(args.get(a["name"], "")) for a in p["arguments"]}
    if name == "check_plan":
        prev = vals.get("previous")
        vals["previous_or_plan"] = prev or vals["plan"]
        vals["plan_b_clause"] = f"plan_b={vals['plan']}, " if prev else ""
        vals["changes_clause"] = (", then the changes from the previous version that a supervisor would care "
                                  "about most") if prev else ""
    return {"description": p["description"],
            "messages": [{"role": "user", "content": {"type": "text", "text": p["text"].format(**vals)}}]}


class Server:
    def __init__(self, workspace: Workspace) -> None:
        self.ws = workspace

    def handle(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        mid = msg.get("id")
        method = msg.get("method", "")
        params = msg.get("params") or {}
        if mid is None:  # a notification: nothing to answer
            return None
        try:
            result = self._dispatch(method, params)
        except _RpcError as e:
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": e.code, "message": e.message}}
        return {"jsonrpc": "2.0", "id": mid, "result": result}

    def _dispatch(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        if method == "initialize":
            want = params.get("protocolVersion")
            return {"protocolVersion": want if want in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0],
                    "capabilities": {"tools": {"listChanged": False}, "resources": {"listChanged": False},
                                     "prompts": {"listChanged": False}},
                    "serverInfo": {"name": "lblkit", "title": "lblkit line-by-line comparison", "version": __version__},
                    "instructions": INSTRUCTIONS}
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": tool_schemas("mcp")}
        if method == "tools/call":
            name = params.get("name", "")
            if name not in TOOLS:
                raise _RpcError(-32602, f"Unknown tool {name!r}. Tools: {', '.join(TOOLS)}")
            out = call(name, params.get("arguments") or {}, workspace=self.ws)
            is_error = isinstance(out, dict) and out.get("schema") == "lblkit.error/v1"
            return {"content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False)}],
                    "structuredContent": out, "isError": is_error}
        if method == "resources/list":
            return {"resources": [{"uri": "lblkit://guide", "name": "lblkit agent guide", "mimeType": "text/markdown",
                                   "description": "How to use lblkit's tools, finding kinds and what to do about each"}]}
        if method == "resources/read":
            if params.get("uri") != "lblkit://guide":
                raise _RpcError(-32602, "Unknown resource")
            return {"contents": [{"uri": "lblkit://guide", "mimeType": "text/markdown", "text": guide_text()}]}
        if method == "prompts/list":
            return {"prompts": [{"name": n, "title": p["title"], "description": p["description"],
                                 "arguments": p["arguments"]} for n, p in PROMPTS.items()]}
        if method == "prompts/get":
            return _prompt(params.get("name", ""), params.get("arguments") or {})
        raise _RpcError(-32601, f"Method not found: {method}")


class _RpcError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code, self.message = code, message


def guide_text() -> str:
    from .guide import kinds_table

    lines = ["# lblkit for agents", "", INSTRUCTIONS, "", "## Tools", ""]
    lines += [f"- **{t.name}**: {t.description}" for t in TOOLS.values()]
    lines += ["", "## Finding kinds", ""]
    lines += [f"- **{k['kind']}** ({k['tool']}): {k['meaning']} {k['what_to_do']}" for k in kinds_table()]
    return "\n".join(lines) + "\n"


def serve(workspace: Workspace | None = None, stdin: IO[str] | None = None, stdout: IO[str] | None = None) -> int:
    """Read JSON-RPC messages from stdin, one per line, and answer on stdout until stdin closes."""
    inp, out = stdin or sys.stdin, stdout or sys.stdout
    srv = Server(workspace or Workspace(confine=True))
    for line in inp:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            reply: Any = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
        else:
            if isinstance(msg, list):  # a batch
                reply = [r for r in (srv.handle(m) for m in msg) if r is not None] or None
            else:
                reply = srv.handle(msg)
        if reply is not None:
            out.write(json.dumps(reply, ensure_ascii=False) + "\n")
            out.flush()
    return 0


__all__ = ["Server", "serve", "guide_text", "INSTRUCTIONS", "PROMPTS", "PROTOCOL_VERSIONS"]
