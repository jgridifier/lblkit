# lblkit for AI agents

Two audiences: agents that **use** lblkit, and agents that **work on** this repository.

## Using lblkit

- Run `lblkit mcp --root DOCS_FOLDER` and connect it as an MCP server, or call tools directly:
  `lblkit tools --format anthropic|openai|mcp` prints the definitions, `lblkit call TOOL '{json}'` runs one.
  `lblkit call` keeps audits in `~/.cache/lblkit` (or `LBLKIT_CACHE_DIR`), so follow-up calls on the same
  files take a fraction of a second; `--no-cache` turns that off.
- Which tool: a mapping between two documents exists, `audit_mapping`; none, `compare_corpora`; two
  versions of one document, `redline`; recovery or resolution plans, `compare_plans`. If you don't know
  the files or clause ids yet, `list_files` and `get_clauses` first. Follow each finding's `next` calls
  before reporting it.
- `describe` is a tool, not a command: `lblkit call describe '{"topic": "workflows"}'` gives step-by-step
  call orders for the common jobs (the same ones the MCP server offers as prompts); `topic=catalogs` lists
  the requirement catalogs for `compare_plans` (plan type and jurisdiction); `topic=kinds` says what each
  finding kind means.
- Severity is a rule-based guess. For redlines, filter at `min_severity='low'` at most and read low
  findings before calling them rewording.
- Results are compact (no evidence, at most `limit` findings, `truncated` says what was left out).
  Errors are `{"schema": "lblkit.error/v1", "error": {"code", "message", "hint"}}`: follow the hint.
- Guide: docs/content/agents.md, or https://jgridifier.github.io/lblkit/llms.txt.

## Working on lblkit

- Python with Polars and Altair; no pandas or matplotlib. Base install is Polars + NumPy; anything
  else is an extra (`lblkit/_optional.py`).
- `pip install -e ".[dev]"`, then `pytest` and `mypy` (CI runs both, plus `python docs/build.py`).
- Every tool returns `lblkit.schema.Result`; new finding kinds go in `schema.KINDS` and, for agents, in
  `lblkit/agent/guide.py` (`KIND_GUIDE`: what it means, what to do).
- A new agent tool is one `Tool(...)` entry in `lblkit/agent/tools.py`; `tests/test_agent_tools.py`
  checks that every tool has a valid schema and that every `next` call runs.
- Methods are plug-ins (MODULES.md). Keep methods general; do not tune them to one benchmark.
- `benchmarks/` results files are produced by their scripts; do not edit them by hand.
