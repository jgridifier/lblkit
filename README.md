<img src="docs/assets/icons/favicon.svg" alt="" width="72" align="right">

# lblkit

Line-by-line comparison tools for regulation, policy and code. One package, one clause
format, one JSON result format, one CLI.

| Tool | What it does | Status |
|---|---|---|
| `lblkit gaps` | Audits an existing mapping between two corpora: uncovered clauses, weak or wrong links, conflicts, direction labels, combination gaps, cycle checks | working, tested on NIST and EU–CFTC margin benchmarks |
| `lblkit calib` | Label-free probability that each link is wrong, calibrated on decoy links made in the same corpus pair | experimental, scored cross-corpus (`eval/scores/decoy_two_groups.json`) |
| `lblkit ot` | Partial and unbalanced optimal transport between two corpora: gaps on both sides, weak links; optional Rust core | experimental (`eval/scores/unbalanced_ot.json`) |
| `lblkit twosample` | Kernel two-sample tests (MMD witness, ME test): does one corpus cover ground the other lacks, and where | experimental (`eval/scores/kernel_two_sample.json`) |
| `lblkit redline` | Redlines and change extraction between document versions (meaning changes, not just text) | working, tested on CFPB rule versions and synthetic edits (`lblkit/redline/README.md`) |
| `lblkit recovery` | Compares two versions of a bank recovery or resolution plan and checks it against a requirements list | working, tested on a synthetic pair and a public plan pair (`lblkit/recovery/README.md`) |
| `lblkit judges` | Finds AI agents and reviewers whose votes on links are not independent (echo families, rubber stamps) and fuses verdicts counting each group once | experimental, tested on simulated judge panels (`python -m eval.suite.judges`) |
| `lblkit split` | Splits PDF, DOCX, HTML or text into clauses with stable ids | working |

Every tool is also one Python function that returns the same `Result` (findings with a kind,
a score, a severity and a one-sentence reason), so agents and the CLI read the same output.

**Status: early (0.1.0, alpha).** The API may change before 1.0 (see [CHANGELOG.md](CHANGELOG.md)).
Docs: https://jgridifier.github.io/lblkit/ (method pages and the eval scoreboard).

## Install

```bash
pip install "lblkit @ git+https://github.com/jgridifier/lblkit"            # until the PyPI release
pip install "lblkit[all] @ git+https://github.com/jgridifier/lblkit"       # every optional extra
```

The base install is Polars and NumPy only. Turn on what you need:

| Extra | Adds | For |
|---|---|---|
| `pdf` | pypdf, pdfplumber | PDF input, with layout-aware paragraphs |
| `docx` | python-docx | Word input; redlines as Word tracked changes |
| `charts` | Altair | charts in HTML reports |
| `judges` | crowd-kit | crowd-kit baselines next to `lblkit.judges` |
| `embeddings` | sentence-transformers (PyTorch) | learned encoders, e.g. `twosample.compare(embed="sentence-transformers")` |
| `rust` | lblkit-ot-rs (prebuilt wheels) | faster `lblkit.ot` kernels; NumPy is used without it |
| `all` | all of the above except `rust` | |

`lblkit doctor` shows what is installed. Using a feature whose extra is missing raises
`lblkit.MissingExtra` with the exact `pip install` command. From a clone:
`pip install -e ".[dev]"` then `pytest`.

## Limits (read before quoting a number)

- **Paraphrased benchmark texts.** The EU and US margin texts in
  `benchmarks/cftc_eu_margin/data/` are close paraphrases, not the official wording. Rerun
  on the official text before quoting those numbers.
- **Recovery is in-sample.** `lblkit recovery` was tuned on the same plan pair it is scored
  on, so its recall is not an out-of-sample estimate.
- **Calibration does not transfer between corpora.** Venn-Abers fitted on one corpus pair
  and applied to another loses its calibration. On the EU–US units, expected calibration
  error is 0.03 when fitted on EU–US labels and 0.37 when fitted on NIST labels (worse than
  0.10, the gate; `eval/scores/venn_abers.json`). Fit on labelled links from the pair you
  are auditing, or use `lblkit calib`, which needs no labels; its cross-corpus rows are in
  `eval/scores/decoy_two_groups.json`.
- **The look-alike fix only helps where sources share several targets.** A wrong link that
  points to something more similar than the right answer defeats text similarity (AUC 0.24
  on EU–US text). The mapping-context check helps only where the mapping has structure:
  sources with several targets and targets with several sources.
- **Lexical by default.** Built-in similarities read words, not meaning. Plug an embedding
  in as a `similarity` method for text that says the same thing in other words.

## Methods are plug-ins

A method (a similarity, a calibrator, a link scorer) is one module in `lblkit/methods/` or in
any package that declares a `lblkit.methods` entry point, plus its score card in
`eval/scores/<name>.json`. `lblkit methods` lists them; `python -m eval.suite.score <name>`
scores one by its kind; the docs site builds a page for each. Contract: [MODULES.md](MODULES.md).

## Five-minute quickstart

```bash
python examples/quickstart.py
```

or from the shell:

```bash
lblkit gaps examples/toy/eu.md examples/toy/us.md examples/toy/mapping.csv --table
lblkit gaps eu.pdf us.html mapping.csv -o result.json --links-out links.csv
```

In Python (what an agent calls):

```python
from lblkit.gaps import audit

result = audit("eu.pdf", "us.html", "mapping.csv",
               synonyms={"swap": "derivative"},   # optional phrase rewrites
               labelled="verified_links.csv")      # optional: calibrates weak-link scores
result.to_json()        # shared schema, see `lblkit schema`
result.to_frame()       # findings as a Polars table
result.link_table       # one row per link: similarity, rank, direction, missing terms
```

The other tools follow the same pattern:

```python
import lblkit

lblkit.calib.calibrate("eu.pdf", "us.html", "mapping.csv")   # P(link is wrong), no labels
lblkit.ot.align("eu.pdf", "us.html", "mapping.csv")          # gaps on both sides, weak links
lblkit.twosample.compare("eu.pdf", "us.html")                # where one side is thinner
lblkit.redline.compare("rule_2019.pdf", "rule_2024.pdf")     # material changes between versions
lblkit.judges.fuse(votes)                                    # verdicts, dependent judges counted once
```

One pair at a time, on plain text, with reasons and no scores (for agents that hold a pair of
passages or a quote rather than whole documents; see the "Using lblkit inside an agent" docs page):

```python
lblkit.natlog.compare("Margin must be posted within 2 days.",
                      "Margin must be posted within 10 days.", output="reasons")  # verdict: conflict
lblkit.redline.compare(["old clause 1", "old clause 2"], ["new clause 1", "new clause 2"])
lblkit.quotes.locate("posted within two days", "us.md")   # clause id, span, confidence
result.to_dict(output="reasons")                          # any result; CLI: --reasons-only
```

The toy example finds the planted problems: a link from portfolio reconciliation to trade
reporting (weak link, with the right US clause suggested), "shall not reuse" linked to "may
reuse" (conflict), and two EU clauses with no US counterpart.

## For AI agents

lblkit ships its tools for agents: an MCP server with no extra dependencies, function-calling
schemas, compact results whose findings say which call to make next, and coded errors with hints.

```bash
lblkit mcp --root ./docs                                   # MCP server on stdio
lblkit tools --format anthropic                            # or openai, mcp
lblkit call audit_mapping '{"source": "eu.md", "target": "us.md", "mapping": "map.csv"}'
```

```json
{"mcpServers": {"lblkit": {"command": "lblkit", "args": ["mcp", "--root", "/path/to/documents"]}}}
```

Every CLI command also takes `--compact` and `--limit N`. Guide: the "For agents" docs page,
[AGENTS.md](AGENTS.md) and `llms.txt` on the docs site.

## Inputs

- **Corpora**: PDF, DOCX, HTML, Markdown/text, structured XML (USLM, Akoma Ntoso, S1000D,
  DITA), a folder of those, or a clause table (CSV/TSV/JSONL/JSON/Parquet with an id column
  and a text column). `lblkit split` shows the clause ids it assigns, such as
  `eu:Article 11(3)` or `us:§ 23.152(b)`.
- **Corpus graph**: `lblkit.readers.read(path)` (or `lblkit graph PATH`) gives the section tree,
  cross-references, defined terms and a role per unit, each marked as stated by the markup or
  guessed from the words. `graph.clauses()` feeds every tool; GW takes the graphs directly.
  See the "Any corpus" docs page.
- **Mapping**: CSV/JSON/Parquet with source and target columns (names matched loosely:
  `source_id/source/from`, `target_id/target/to`), optional `score` and `label`.
- **Optional**: `labelled` links with a known verdict (`source_id, target_id, correct`),
  a `reverse` mapping (target to source), or `via=(source->middle, middle->target)` for
  the triangle check. `similarity` can be a function or a precomputed matrix, so embeddings
  drop in without changing anything else.

## What `gaps` checks

Every finding has a `kind`, a `score` in [0, 1], a `severity`, a one-sentence `reason`, the
clause ids on each side and the `method` that produced it. `calibrated` is true only when the
score is a calibrated probability.

| Kind | Method | What it means |
|---|---|---|
| `uncovered` | split conformal p-value + Benjamini-Hochberg | No credible link. `label` says `likely_gap` (nothing in the target looks like a real match; q-value under `alpha`) or `missing_link` (a match probably exists; top candidates in `evidence`) |
| `weak_link` | similarity vs a random-pair null, rank, missing elements; Venn-Abers when labels exist | The link is no better than chance, ranks low, or misses key elements; suggests a closer target |
| `partial_coverage` | element check | Linked targets never mention some of the source's key terms |
| `combination_gap` | FCA closure | The target holds most of the source's elements together in one clause but never with the rest |
| `inconsistent_coverage` | neighbourhood rough sets | Look-alike source clauses are mapped, this one is not; their targets are offered as candidates |
| `gap_pattern` | JSM method + dead-end tests | A combination of terms shared by unmapped clauses that no mapped clause has: a whole topic missing |
| `conflict` | natural-logic rules | Opposite modality on the same action (must vs must not), or the same measured quantity with different values |
| `direction` | natural-logic rules | `equivalent`, `narrower`, `broader`, `overlap` or `undetermined` per link (`evidence.olir` gives the NIST OLIR name) |
| `cycle_inconsistency` | round trip, triangle | Reverse mapping disagrees, a direct link has no path through a middle mapping, or a path has no direct link |
| `unmapped_target` | orphans (`--orphans`) | Target clauses nothing maps to |

Default weak-link score (no labels): 0.45 × chance-level similarity + 0.35 × rank penalty +
0.20 × missing-element weight. With labels, Venn-Abers maps it to a calibrated probability
with an interval.

Mapping context (`lblkit.gaps.context`, on by default, `context=False` to switch off): a link
whose target no other source links together with the source's other targets is out of place,
however similar it reads. The weak score becomes (1 − λ) × text + λ × (0.3 × text + 0.7 ×
(1 − co-link support)), where λ is the share of links in a many-to-many position (about 0.05
on NIST, so nothing changes there; about 0.93 on the EU–CFTC article mapping). This is what
catches look-alike wrong links (a target swapped for one that reads like the source): on
held-out EU articles the AUC goes from 0.19 to 0.92. It needs a many-to-many mapping; on a
one-target-per-clause mapping or a thinned one it does not help (see `eval/suite/README.md`).

Reading order (also part of context): a link whose target sits far from the targets of the
neighbouring source clauses is out of place, weighted by how much more ordered the mapping is
than chance (μ), so it switches itself off on shuffled mappings: weak = (1 − 0.4 μ) × weak +
0.4 μ × order gap.

Learned combiner (`combine="auto"`, the default): lblkit swaps decoy targets into the mapping
(random, look-alike and next-door clauses), fits a non-negative additive model that tells them
from the real links, and uses it instead of the fixed weights only when it separates held-out
decoys clearly better. `summary["combine_auto"]` says which was used and why;
`combine="fixed"` or `"learned"` forces one. `lblkit.explain` splits any score exactly into one
push per clue, finds the shared words a similarity rests on, and says what would make a flagged
link pass (docs: "Why was this link flagged?").

Calibration on a pair nobody labelled (`lblkit.calib.calibrate`, experimental): Venn-Abers
fitted on one corpus pair does not carry over (ECE 0.35 on EU–CFTC when fitted on NIST),
because right links look different in every pair while wrong links look alike. `calibrate`
makes decoy links (known wrong) inside the pair, scores them with the same pipeline and reads
P(wrong) from how decoy-like each link looks (target-decoy, Storey's share of nulls, local
false discovery rate). No labels needed; a few checked links tighten it and give the mapping's
error rate with a valid interval. Across 10 corpus pairs it keeps ECE under 0.03 on 9 of them
(the exception: an inferred clause-level mapping, 0.11). It assumes decoys look like your
wrong links: random decoys model careless errors, not near-misses; when decoys and links do
not separate it says so. Details: `eval/suite/calib_transfer.py`, `eval/suite/results/calib_transfer.*`.

## Benchmark: NIST SP 800-171 Rev 3 → SP 800-53 Rev 5

Ground truth: NIST's own source-control links (157 links, 97 requirements, 1,014 controls),
from the public OSCAL catalogs. We break the mapping in known ways and measure what comes
back. 20 seeds; mean ± sd. Reproduce with `python benchmarks/nist_171_53/prepare.py && python
benchmarks/nist_171_53/run.py`.

| Test | Result |
|---|---|
| Clean official mapping: weak-link false alarms | 1 of 157 links (0.6%) |
| Gaps: tell 15 real gaps from 15 hidden links (AUC) | 0.97 ± 0.03 |
| Gaps: false discovery proportion at alpha 0.1 | 0.04 ± 0.06 (target ≤ 0.10) |
| Gaps: share of real gaps flagged `likely_gap` | 0.83 ± 0.15 |
| Gaps: hidden link is the top suggested candidate | 1.00 |
| Weak links, random rewire: AUC / flag precision / flag recall | 0.996 / 0.93 / 0.83 |
| Weak links, same-family rewire (hard): AUC / flag precision / flag recall | 0.985 / 0.89 / 0.54 |
| Weak links, hard: similarity alone (AUC) | 0.989 |
| Venn-Abers from half the links labelled: ECE raw → calibrated | 0.11 → 0.07 |
| Triangle: rewired direct links found (recall / precision) | 1.00 / 0.75 |
| Triangle: absent true links found (recall / precision) | 0.96 / 0.74 |

What these numbers do and do not show:

- 800-171 is derived from 800-53, so the wording is close and lexical similarity is strong.
  Cross-jurisdiction pairs (EU vs US) use different words for the same thing, so expect
  lower numbers there until embeddings or a synonym list are plugged in.
- The combined weak-link score does not beat plain similarity on this benchmark (0.985 vs
  0.989 AUC on hard rewires). Its value is the reason it gives (rank, missing terms, closer
  target), not extra ranking power here.
- Direction labels, conflicts, FCA, rough-set and JSM findings are tested on hand-built
  cases only; no public dataset with verdicts for them was used yet. On the clean NIST
  mapping the labeller says 94 equivalent, 28 narrower, 21 broader, 14 overlap, unchecked.
  The EU–CFTC benchmark below is the first real-text check of them.
- Triangle precision is lowered by the 5% background noise added to the middle mapping,
  which is the point of the test.

## Benchmark: EU margin rules vs CFTC margin rules (cross-jurisdiction)

Texts: EU Commission Delegated Regulation 2016/2251 (Articles 1-40, Annexes I-IV) and
17 CFR 23.150-23.161, 375 and 404 clauses. Ground truth: the element-by-element crosswalk in
the CFTC's 2017 comparability determination for the EU margin rules
(`benchmarks/cftc_eu_margin/crosswalk.json`; 9 elements with both sides cited, 3 more
named by the determination where I assigned the EU articles by title). Every element was
found comparable or comparable in outcome, so there is no "not comparable" verdict to
predict. Reproduce with `python benchmarks/cftc_eu_margin/run.py` (about 40 seconds).

**Text caveat:** `data/eu_paraphrase.md` and `data/us_paraphrase.md` are close paraphrases fetched through a
summarising web reader, not the official wording; structure, paragraph numbers, figures and
cross-references are kept (see `data/*_provenance.md`). Rerun on the official text before
quoting these numbers: `python benchmarks/cftc_eu_margin/fetch_official.py` downloads 17 CFR
23.150-23.161 from the eCFR and Regulation 2016/2251 from EUR-Lex (URLs, retrieval times and
hashes go in `data/official_provenance.json`), then `run.py --text official` repeats every test
and `run.py --checks` puts the conflict and direction checks for both wordings side by side
(`checks.json`).

| Test (20 seeds where random) | Result | Chance |
|---|---|---|
| Article level: right CFR paragraph ranked first / in top 3 / in top 10 | 0.47 / 0.65 / 0.88 | 0.06 / 0.16 / – |
| Same, with a 14-entry EU/US glossary (`synonyms=`) | 0.50 / 0.68 / 0.88 | |
| Clause level: a clause from the right element ranked first / top 10 | 0.24 / 0.64 | 0.06 / 0.44 |
| Clause level: right CFR section in top 3 of 12 | 0.74 | |
| Weak links, random rewire (clause level): AUC / flag precision / recall | 0.92 / 0.43 / 0.88 | |
| Weak links, rewire to the most similar wrong clause: AUC | 0.24 (fails) | |
| Same, article level, with mapping context (held-out articles, 20 seeds) | 0.92 [0.91, 0.94] (text only 0.19) | 0.50 |
| Unlinked EU articles with a CFTC counterpart: top suggestion points to it | 5 of 10, my reading (Art. 1, 18, 31, 38, 40) | |

What these numbers show:

- Plain TF-IDF finds the right CFR paragraph for about half of EU articles first time and
  for two thirds in the top 3. Useful for drafting a first mapping, not for trusting one.
- When a wrong link points to something more similar than the right answer, lexical
  similarity cannot catch it (AUC 0.24). That needs an embedding plug-in (`similarity=`) or
  structure (cycles through a third rulebook). This is the main limit on cross-drafted text.
- On this text every unlinked EU article is labelled `missing_link`, none `likely_gap`:
  real cross-jurisdiction links are weak, so the conformal test has little contrast. EU
  Annex III (own estimates of haircuts), which has no CFTC counterpart, is not caught.
- Direction labels do not track the differences the Commission noted (flagged on 72% of
  links in elements with noted differences, 84% in elements without). Treat them as hints.
- Hardening from this run (all in the code now, with tests in `tests/test_realtext.py`):
  nested CFR ids down to the italic level, EU point ids, definition ids; "shall not exceed"
  read as a limit and "is not required to" as relief, not prohibitions; conflicts need the
  same action and the same measured quantity; EU number formats (500 000, 0,10 %); a
  currency note instead of a conflict for EUR vs USD; a new `undetermined` direction label
  when two clauses share almost no key terms; `vocabulary="shared"` so drafting-style words
  do not count as missing scope; FCA combination gaps only when most elements already sit
  together. On the clause-level audit this cut findings from 1,052 to 864, false conflicts
  from 8 to 0 and FCA findings from 321 to 164. That is still too many to hand to an analyst
  unsorted; sort by severity and score.

## Output schema

`lblkit schema` prints the JSON Schema. `lblkit validate result.json` checks a file. Shape:

```json
{"schema": "lblkit.result/v1", "tool": "gaps", "lblkit_version": "0.1.0",
 "inputs": {...}, "params": {...}, "summary": {"coverage": 0.78, "by_kind": {...}},
 "findings": [{"id": "gaps-000000", "kind": "weak_link", "severity": "medium",
   "score": 0.76, "calibrated": false, "source": ["eu:Article 11(8)"],
   "target": ["us:§ 45.3(a)"], "method": "weak", "reason": "...", "evidence": {...}}],
 "metrics": {}, "warnings": []}
```

## Layout and Rust path

```
lblkit/io.py           clause loading and splitting (shared)
lblkit/schema.py       Result / Finding (shared)
lblkit/cli.py          `lblkit` entry point; tools plug in via lblkit/<tool>/cli.py
lblkit/methods/        method registry + built-in methods (one module each)
lblkit/_optional.py    which extra provides what; MissingExtra; used by `lblkit doctor`
lblkit/calib/          decoy two-groups calibration, recalibration, prediction-powered intervals
lblkit/ot/             partial / unbalanced OT; NumPy kernels in core.py, Rust twins in rust/lblkit-ot-rs
lblkit/twosample/      MMD, witness, ME test; encoders.py for optional learned encoders
lblkit/judges/         data, ds (Dawid–Skene), detect (4 dependence tests), fuse, simulate, baselines
lblkit/gaps/           text.py (TF-IDF, terms, modality), calibrate.py (Venn-Abers, conformal, BH),
                       lattice.py (FCA, rough sets, JSM), cycles.py, natlog.py, core.py (audit)
benchmarks/            reproducible benchmarks
eval/suite/            graded eval suite; eval/scores/ holds per-method score cards
docs/build.py          generates the docs site from the registry and the eval results
rust/lblkit-ot-rs/     companion package with the compiled OT kernels (PyO3, abi3 wheels)
MODULES.md             contract for adding a method or a tool
```

Hot loops are `_kernel_*` functions over NumPy arrays (`_kernel_cosine`, `_kernel_rank_desc`,
`_kernel_pav`, `_kernel_maximal_covered`), and `lattice.py` / `cycles.py` use plain sets, so
they can move to the planned Rust crates (lbl-lattice, lbl-sync) with Python bindings
without changing callers.

Public documents only. No pandas, no matplotlib.

## License

MIT. See [LICENSE](LICENSE).
