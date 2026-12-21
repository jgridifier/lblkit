---
title: For agents
kicker: MCP server and tool calls
dek: Hand lblkit to Claude or any other agent as a set of read-only tools. The agent audits, follows each finding's own follow-up calls, and reports clause text and reasons a person can check.
---

[[fig agent-loop]]

## What's ours

- **Findings that say what to call next.** Every compact finding carries `next`: the follow-up tool calls, with their arguments filled in, that confirm or fix it (`explain_link` for a weak link, `explain_gap` for an uncovered clause, `get_clauses` for a thin region). An agent never has to work out which tool comes next, and a weaker model follows the same path as a stronger one.
- **A limit that keeps every kind.** A plain top-k on a real audit returns twenty `uncovered` rows and nothing else. `limit` gives each kind of finding an even share first, then fills by severity, and `truncated` counts what it left out by kind, so the agent sees the whole shape of the result and can ask for more of one kind.
- **Proposed links scored on the same scale.** `explain_link` on a pair that is not in the mapping scores it as if it were added, so an agent can justify "re-point this link" with two numbers on one scale instead of one score and a guess.
- **A second opinion from the transport plan.** For a mapped link, `explain_link` adds `transport`: the share of the source's mass the optimal transport plan gives the link, against the mapping's typical share, the unlinked target that competes hardest for it, and whether the wording, the mapping's structure or competition for targets tips the mass. Two methods that agree are worth more than one score.
- **Ids that survive how people type them.** A clause id typed without its quote marks, spaces or document prefix (`us:§23.151 Margin affiliate`) is matched to the one clause it can mean, and never to one of two. A mapping whose ids carry another file name than the corpora is matched the same way, with a warning, instead of being silently dropped.

## Connect it

The server speaks the Model Context Protocol over stdio and needs nothing beyond the base install.

```json
{"mcpServers": {"lblkit": {"command": "lblkit", "args": ["mcp", "--root", "/path/to/your/documents"]}}}
```

The same block works in Claude Code (`.mcp.json` or `claude mcp add lblkit -- lblkit mcp --root .`), Claude Desktop, Cursor and other MCP clients. Paths in tool calls are read from `--root`, and the server refuses paths outside it unless you pass `--allow-any-path`. Every tool is read-only.

The server also offers four workflow prompts, which clients show as ready-made tasks: `review_mapping` (audit a mapping and check its findings), `find_gaps` (compare two documents with no mapping), `compare_versions` (redline two versions) and `check_plan` (a recovery or resolution plan against its requirements, and against its previous version). Each fills in the files and lists the calls in an order that checks a finding before reporting it.

Without MCP, hand the same tools to any model that does function calling:

```python
from lblkit.agent import call, tool_schemas

tools = tool_schemas("anthropic")      # or "openai" (function tools), "mcp"
# ... the model asks for a tool ...
result = call(name, arguments)         # always JSON, never raises
```

or from a shell: `lblkit call audit_mapping '{"source": "eu.md", "target": "us.md", "mapping": "map.csv"}'`. Each `lblkit call` is its own process, so it keeps audits on disk (`~/.cache/lblkit`, or `LBLKIT_CACHE_DIR`; `--no-cache` to turn it off): on the EU–US pair a follow-up `explain_link` takes 0.3 s instead of 3 s. A changed file is a new cache entry, never a stale one.

`examples/agent_with_claude.py` is a complete loop with the Anthropic Python SDK. Claude reviews a mapping with these tools, which run on your machine, so Claude sees only what each call returns. Run it with `--dry-run` first to see the tools and the first call without using the API:

```bash
pip install anthropic
ant auth login            # or set ANTHROPIC_API_KEY
python examples/agent_with_claude.py eu.md us.md map.csv
```

## The tools

| Tool | Use it to |
|---|---|
| `list_files` | see the documents and tables under the root, with sizes and which look like a mapping |
| `get_clauses` | read clauses by id, by words (ranked by mentions), or page through a corpus; shows each clause's heading |
| `audit_mapping` | audit an existing mapping: uncovered clauses, weak links, conflicts, partial coverage. `focus="review"` keeps the kinds a reviewer checks first |
| `explain_link` | one link: both texts, the pair verdict, the score split clue by clue, what would make it pass, and for a mapped link how the transport plan spends the source's mass on it; scores a proposed link as if added |
| `explain_gap` | one uncovered clause: real gap or missing link, with the closest targets |
| `suggest_targets` | rank candidate targets for unlinked clauses, with a word bridge learned from the mapping |
| `get_links` | the links of one source or target clause, and the targets many sources point at |
| `compare_pair` | two passages of plain text: equivalent, narrower, broader, overlap or conflict, with reasons |
| `locate_quote` | which clause a quoted passage came from |
| `compare_corpora` | two corpora with no mapping: thin topics (`twosample`) or gaps on both sides (`ot`) |
| `calibrate_links` | label-free probability that each link is wrong |
| `redline` | material changes between two versions |
| `compare_plans` | two versions of a recovery or resolution plan section by section, and/or one plan against a requirement catalog |
| `describe` | what each finding kind means and what to do about it; output modes; methods; requirement catalogs |

Corpora can be a path, an object `{clause_id: text}` or a list of strings, so an agent that holds a few passages can audit them without writing a file.

## What comes back

Results are compact by default: findings without the bulky `evidence`, at most `limit` of them (20 by default), sorted by severity with an explicit `rank`. The summary counts all findings. Pass `output="reasons"` for wording with no scores or statistics, safe to quote to a person, or `output="full"` for everything.

[[chart agent-size]]

A finding looks like this:

```json
{"id": "gaps-000002", "kind": "weak_link", "severity": "high", "score": 0.91, "rank": 3,
 "source": ["eu:Article 32(1)(b)"], "target": ["us:§ 23.151 \"Margin affiliate\""],
 "reason": "Weak link: the target ranks #97 of 404 for this source ...",
 "next": [{"tool": "explain_link", "args": {"source": "eu.md", "target": "us.md", "mapping": "map.csv",
            "source_id": "eu:Article 32(1)(b)", "target_id": "us:§ 23.151 \"Margin affiliate\""},
           "why": "why it scores low; what would pass"}]}
```

## When something is wrong

A tool never raises at the agent. Bad input comes back as one document with a stable code and a hint that says what to change:

```json
{"schema": "lblkit.error/v1",
 "error": {"code": "ids_not_found", "message": "None of the 296 links name clause ids found in the corpora ...",
           "hint": "Run `lblkit split FILE` to see the ids each file gets ..."}}
```

Codes: `input_not_found`, `bad_input`, `bad_mapping`, `ids_not_found`, `missing_extra`, `unknown_tool`, `internal_error`. The command line prints the same document on stdout when a program reads it, with exit code 2 for bad input, 3 for a missing extra and 1 for a bug.

## Does following the `next` calls work?

`python -m eval.suite.agent_flow` plants errors in two real mappings and runs the review workflow with a scripted agent and no model in the loop. Each run re-points 10 links to a wrong target and deletes 10 sources' only link. The agent reads the top 20 findings, checks each flagged link with `explain_link`, and asks `suggest_targets` for a fix. Seeds 5 to 9 are the report; seeds 0 to 4 were looked at while building it.

| | EU–US margin | NIST 800-171 → 800-53 |
|---|---|---|
| planted wrong links among the top 20 findings | 27 of 50 | 35 of 50 |
| flagged links that are planted, audit check alone | 64% | 90% |
| flagged links that are planted, when the transport plan agrees | 100% (19 of 19) | 90% |
| planted links the transport plan agrees with | 70% | 100% |
| deleted links among the top 20 findings | 1 of 50 | 50 of 50 |
| true target in suggest_targets' top 3 | 61% | 94% |

An earlier version of the script planted its errors in an order that varied from run to run. Across four such draws, the EU–US row "when the transport plan agrees" ranged from 88% to 100%, so read it as "nearly always", not "always".

Three things follow. `explain_link`'s own check agrees with every link the audit flagged, because it reads the same score, so on its own it confirms rather than filters. The transport plan is a second opinion that does not reuse that score: `explain_link` reports it as `second_opinion` and `transport.doubts_link` (the link is in the bottom quarter of the mapping by mass received, a rule fixed before this ran). On NIST, nearly every flagged link was planted anyway, so there was nothing left to filter. The EU–US mapping leaves many EU clauses unmapped on purpose, so a deleted link has to compete with real gaps for a place in the top 20. An agent working on such a pair should page past the first 20 findings or filter by kind.

## Limits

- The text checks are lexical: they read words, not meaning. An agent should read the clause text before it reports a gap, which is why `explain_gap` and `with_text` return it.
- `compare_corpora` cannot always tell content from drafting style ("uncleared swap" vs "non-centrally cleared OTC derivative"); its own warning says so. Name topics from the clauses, not from cluster numbers.
- Scores from `audit_mapping` are not probabilities unless `calibrated` is true. Use `calibrate_links` for a probability.
- We tested the loop with a fresh agent that had only the tool definitions, on the EU–US margin pair. It finished both tasks it was given; the friction it found in the tool layer is fixed, and the friction in the methods is listed for the methods' owners.
