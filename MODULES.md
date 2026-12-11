# How a tool plugs into lblkit

Owners: scaffold + `lblkit/gaps/` (gaps thread), `lblkit/redline/` (redline thread),
`lblkit/recovery/` (recovery thread). Edit only your own folder and your own tests
(`tests/test_<tool>*.py`). For a change to shared files (`io.py`, `schema.py`, `cli.py`,
`pyproject.toml`, CI, README), write a note to `proposals/<tool>-<topic>.md` instead.

## Contract

1. **Input.** Use `lblkit.io.load_corpus(path_or_df, doc_id=None)`. It returns one Polars
   table with columns `clause_id, doc_id, ordinal, label, heading, page, text`
   (`lblkit.io.CLAUSE_SCHEMA`). It reads PDF, DOCX, HTML, Markdown/text, a folder,
   or a clause table (CSV/TSV/JSONL/JSON/Parquet with an id and a text column).
   Mappings: `lblkit.io.load_mapping(path_or_df)` → `source_id, target_id, score, label`.
2. **Output.** Return `lblkit.schema.Result(tool="<tool>", findings=[Finding(...)], ...)`
   and call `.finalize()`. Every finding has `kind`, `score` in [0, 1], `reason` (one plain
   sentence a reviewer can check), `method`, `source`/`target` clause ids. Set
   `calibrated=True` only when the score is a calibrated probability. Add your kinds to
   `KINDS` via a proposal (validate only warns on unknown kinds).
3. **Function API.** One top-level function per tool, e.g.
   `lblkit.redline.compare(old, new, **params) -> Result`. Plain types in, `Result` out,
   no printing, no global state.
4. **CLI.** `lblkit/<tool>/cli.py` exposes `register(subparsers)`; add one subparser named
   after the tool, set `func=run` where `run(args) -> int`, write `Result.to_json()` to
   `-o/--output` or stdout. `lblkit.cli` imports `lblkit.<tool>.cli` automatically; a missing
   module is skipped, a broken one is listed in `--help` and does not break the others.
5. **Conventions.** Polars for tables, Altair for charts (optional extra `charts`), NumPy
   for numerics. No pandas, no matplotlib. Keep hot loops in small pure functions over
   NumPy arrays (named `_kernel_*`) so they can move to Rust later. Public documents only.
6. **Tests.** `pytest`, fast (< 10 s per file), no network. Put fixtures in
   `tests/data/<tool>/`.
