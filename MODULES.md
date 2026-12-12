# How methods and tools plug into lblkit

Two levels: a **method** (a swappable part inside a tool, the usual contribution) and a
**tool** (a whole subcommand such as `gaps` or `redline`).

Shared files (`io.py`, `schema.py`, `cli.py`, `methods/__init__.py`, `pyproject.toml`, CI,
README): change them in their own pull request, or write a note to `proposals/<topic>.md`.

## Adding a method (the usual case)

A **method** is a swappable piece inside a tool: a text similarity, a calibrator, a link
scorer. It is one module plus its eval score card. The tool code does not change.

1. **One module.** Put `lblkit/methods/<name>.py` in this repo, or ship it in your own package
   and declare it under the `lblkit.methods` entry-point group:

   ```toml
   [project.entry-points."lblkit.methods"]
   my_method = "my_package.my_method"
   ```

   The module defines `METHOD = Method(...)`:

   ```python
   from lblkit.methods import Method

   def my_sim(a: list[str], b: list[str]):     # signature fixed by the kind
       ...

   METHOD = Method(
       name="my_sim",                 # lower-case identifier, unique
       kind="similarity",             # similarity | calibrator | link_scorer | other
       fn=my_sim,
       summary="One plain sentence a reviewer can check.",
       reference="Author Year, Title",
       status="experimental",         # default | experimental | baseline
       intuition="Two or three sentences for the docs page, picture first, no formulas.",
       tags=("lexical",),
   )
   ```

2. **Signatures by kind** (`lblkit.methods.KINDS`):

   | kind | `fn` | scored on |
   |---|---|---|
   | `similarity` | `fn(a: list[str], b: list[str]) -> ndarray (len(a), len(b))`, higher = more alike | retrieve hit@1/hit@3/recall@10, verify AUC; tiers T0–T4 |
   | `calibrator` | `fn() -> obj` with `fit(scores, labels) -> self`, `predict(scores) -> (p, lo, hi)`; label 1 = wrong link. Optional `adapt(link_scores, decoy_scores) -> self`, called on the pair being scored with its decoy links (`lblkit.calib.scores_and_decoys`) | verify T5: fit on each corpus pair, ECE on every other pair (cross-corpus), plus in-domain |
   | `link_scorer` | `fn(src, tgt, mapping) -> pl.DataFrame[source_id, target_id, score]`, higher = more likely wrong | verify AUC on every tier, next to `lblkit_weak` |
   | `other` | any callable | listed and documented; no generic eval hook yet |

   A similarity method also works straight away as `lblkit.gaps.audit(similarity=fn)`.

3. **Score card.** `python -m eval.suite.score <name> --seeds 3` writes
   `eval/scores/<name>.json` (`lblkit.method-score/v1`): one row per component, dataset,
   tier and metric, with a 95% bootstrap interval, the gate, and the default method's and
   chance rows for the same cells. Commit the card with the method. The docs site builds the
   method page and the scoreboard from it.

4. **Tests.** `tests/test_methods.py` runs every registered method through its kind's
   contract automatically. Add `tests/test_<name>.py` for anything specific.

5. **Docs.** Optional `docs/methods/<name>.md` (front matter `title`, then Markdown) adds a
   longer walkthrough to the generated page. `python docs/build.py` renders the site.

`lblkit methods` lists what is registered; a module that fails to import is reported, not fatal.

## Adding a tool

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
   `-o/--output` or stdout. Add the module to `TOOL_MODULES` in `lblkit/cli.py` and the tool
   name to `lblkit.TOOLS` (a test checks both); a broken module is listed in `--help` and
   does not break the others. Tools today: gaps, calib, ot, twosample, redline, recovery,
   judges.
5. **Optional dependencies.** Import them inside the function that needs them through
   `lblkit._optional.require(module, extra)`, which raises `MissingExtra` with the install
   command; add the extra to `EXTRAS` there and to `pyproject.toml` (a test checks both).
   The base install stays Polars + NumPy.
6. **Conventions.** Polars for tables, Altair for charts (optional extra `charts`), NumPy
   for numerics. No pandas, no matplotlib. Keep hot loops in small pure functions over
   NumPy arrays (named `_kernel_*`) so they can move to Rust later. Public documents only.
7. **Tests.** `pytest`, fast (< 10 s per file), no network. Put fixtures in
   `tests/data/<tool>/`.
