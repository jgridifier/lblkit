# Changelog

All notable changes to lblkit. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and versions follow [Semantic Versioning](https://semver.org/); before 1.0 a minor version may
change the API.

## [Unreleased]

### Changed
- `redline`: a deleted clause is reported as merged into another only if the words that set it apart
  from that clause's old text arrived there (splits likewise). Deleting one of two near-identical
  sibling provisions was reported as `content_merged` info ("folded into (a), text still there");
  it is now `obligation_removed`. Ordinal deadlines ("the business day after" -> "the third
  business day after") are `date_changed`, saying whether the deadline moved later or earlier,
  where they were a low `text_modified`. Synthetic CFPB 1005: deleted obligations with the right
  kind 11 -> 14 of 15. Real CFPB amendments (precision 0.992, recall 0.991) and the held-out
  CFTC/EU edits unchanged. Found by an agent trial that read only the docs.
- Faster on large mappings, same results: `audit` on ATT&CK -> NIST 800-53 (5,263 links) 28 s ->
  11 s, DFARS -> FAR (2,965 targets) 42 s -> 19 s; `suggest` 3x faster. The word bridge counts
  word pairs with NumPy and scores sources in blocks, and each clause text is tokenised and
  stemmed once per run. TF-IDF rows are normalised a block at a time, so peak memory on DFARS ->
  FAR falls from 2.7 GB to 2.0 GB. Findings and suggestions are identical on the five cross-domain
  pairs, and every scoreboard row is unchanged.
- Stub targets (headings and lead-ins with sub-clauses, empty list items, placeholders;
  `gaps.core.stub_targets`) are no longer offered as a clause's candidate, suggestion or "closer"
  rival, and don't count when ranking a link's target. Found by an agent trial on the EU-US
  rules, where "(2) The covered swap entity has:" was the top candidate for an EU article. Weak-link
  reasons now say "N% of random clause pairs are at least this similar" instead of "no higher
  than 100% of random pairs". "has", "other", "following" and "means" join the general words that
  are never shown or counted as a missing topic.
- `calib.calibrate`: the "confirmed right" label now tests each link against look-alike decoys
  (`confirm_against="near"`, the default; `"random"` for the old label), whatever decoys the
  probability is fitted on. Against random decoys a look-alike wrong link was confirmed almost
  every time. Held out (`benchmarks/calib_confirm/`), wrong links labelled confirmed: CUAD
  look-alikes 97% -> 31%, ICS 86% -> 22%, KEV 67% -> 18%, NIST random errors 44% -> 0%; fewer
  right links confirmed (CUAD 97% -> 63%). Probabilities are unchanged.
- The uncovered (gap) check now controls false gap calls with Storey's adaptive
  Benjamini-Hochberg (`audit(gap_fdr="adaptive")`, the default; `"bh"` for the old behaviour),
  valid for conformal p-values (Bates et al. 2023, Theorem 3). Plain BH held false flags at
  10% x the share of non-gaps. Held out on NIST, paraphrased gaps found 23% -> 61% (false flags
  10.5% -> 8.0%), same text 68% -> 89%. The estimate is in `metrics["gap_null_share"]` and each
  finding's `evidence["null_share"]`. New helpers `gaps.calibrate.storey_pi0`, `adaptive_bh`.
  `explain(...).gap()` now also gives the audit's own call after that step (`label`, `q`,
  `null_share`) and says when a clause that looks like a gap alone is not called one.

### Added
- From a fourth agent trial: a filtered result (`focus`, `kinds`, `min_severity`) says how many findings it
  left out (`filtered`); info findings only fill the slots other kinds leave in a compact result; `get_clauses`
  with a query cuts a long clause to show the matched words (and its description says every word must match);
  `describe topic=catalogs catalog=<id>` lists a catalog's requirements with their text, and covered requirements
  quote it too; `lblkit tools` prints compact JSON (`--pretty` to indent), 20 KB instead of 36 KB.
- From a fifth agent trial (through the MCP server): repeated warnings are named in `warnings_repeated`
  instead of counted, so a later result does not read as clean; compact and reasons results keep a small
  `params` (the schema requires it); `describe topic=kinds` names every tool that makes a kind (uncovered:
  twosample, ot); twosample's small-concept warning names the concepts; `python -m lblkit` works; `compare_corpora method=ot`
  without a mapping warns that its findings are an untested ranking and points to a mapping or twosample.
- From a sixth agent trial (docs only): `compare_plans` names an unknown catalog id and lists the built-in
  ones (it said "No such file or folder"), accepts combined ids (`a+b`) and plans given as {id: text}, and
  `recovery.compare`/`check` warn when a plan that calls itself a recovery plan is checked against a
  resolution catalog, or the reverse.
- `lblkit describe [TOPIC] [--tool T] [--catalog C]` runs the describe tool from the command line (a trial
  agent typed it before finding `lblkit call describe`).
- `recovery`: `figure_changed` says whether the figures went up or down (`evidence["direction"]`), when
  each old figure has one new figure of the same kind and all move the same way.
- `twosample`: `thin_region` and `test_location` reasons in plain words ("have few close counterparts in
  target; the nearest there are ...", "one of the spots where the two sides differ most"), the statistics
  kept in parentheses and evidence; a thin region's `next` calls also read the closest clauses on the
  other side.
- `twosample.compare(near_q=0.25)`: concepts that miss the BH cut but have q at or below `near_q` come back
  as info `thin_concept` findings labelled `not_significant_thinner_in_<side>`, saying so first. Off by default;
  the agent tool `compare_corpora` turns it on. On NIST 800-171 vs 800-53 (97 vs 1,014 clauses) nothing passes,
  but two topics with 0 clauses in 800-171 (automated mechanisms, 0 vs 74; security and privacy attributes,
  0 vs 62) were invisible before and now come back to read.
- `lblkit call` keeps audits and transport plans on disk (`~/.cache/lblkit` or `LBLKIT_CACHE_DIR`,
  `--no-cache` to skip), keyed by each file's path, size and modification time and the lblkit version:
  follow-up calls from a CLI agent drop from about 3 s to 0.3 s on the EU–US pair. `Workspace(cache_dir=...)`
  does the same in Python.
- `explain_link` adds `second_opinion` and `transport.doubts_link`: whether the transport plan also
  puts little mass on the link (bottom quarter of the mapping). `eval/suite/agent_flow.py` plants wrong and
  deleted links in two real mappings and runs the review workflow with a scripted agent. On EU–US
  margin (held-out seeds), 64% of flagged links are planted errors, and 19 of the 19 that the transport plan
  also doubts are (88-100% across earlier draws). The true target is in suggest_targets' top 3 for 61%
  (EU–US) and 94% (NIST) of fixes. `second_opinion` says which check doubts what, and where the link ranks among the mapping's links by mass received; `transport.note` warns when the plan gives most links little of their share, so a low share alone says little.
- From a third agent trial: `redline` findings carry `old_clause_id` / `new_clause_id`, the ids
  `get_clauses` and the other tools use for the same text (redline reads each version its own way, so
  its ids were `old:(c)(1)#2`), lead their reason with that id, and with `with_text` include the old and
  new wording. Condition changes quote the text's own words ("at least" -> "at most", not "min" ->
  "max"; the class is in `from_class` / `to_class`). Results name the files they were given and the
  agent tool that made them (`agent_tool`). `inconsistent_coverage` findings suggest scoring the twin's
  target for this clause and reading the clause next to its twin.

### Fixed
- `redline`: `definition_changed` only when a defined term is found; "the terms of the agreement"
  or "refers to" alone no longer marks a clause as a changed definition (it was reported with
  `term: null`). The planted-edit, held-out and CFPB results are unchanged.
- `examples/agent_with_claude.py`: Claude reviews a mapping through lblkit's tools with the Anthropic
  Messages API (tools run locally, `--dry-run` calls no API; tested against a stand-in client).
- `gaps.suggest` reads in order: the linked clauses just before and after an unlinked one vote for
  the spot as far along the other document as the clause is from them (`order_weight`, 0 or 0.3,
  picked by cross-validation; `sug.order_weight`; an `order` column in `candidates`). The vote
  counts for less the further the nearest linked clause is, and the rehearsal behind the weights
  and the candidate sets hides linked clauses in stretches shaped like the clauses being asked
  about, so a whole unmapped section gets no credit from it. Held out: DFARS -> FAR (titles
  stripped) top 3 54% -> 77%, 90% candidate sets 127 -> 23 targets on average at the same
  coverage; KEV 72% -> 74%; EU-US units 83% -> 80% and ATT&CK 96.6% -> 95.9% (small losses).
  With a whole section hidden instead, top 3 is unchanged on DFARS and within a point elsewhere
  (EU-US units +7, on 15 clauses).
- Conformal candidate sets for unlinked clauses (`suggest(..., set_alpha=0.1, set_rule="auto")`
  -> `sets`, `set_rule`, `set_rule_sizes`, `set_margin`, `set_calibration`; `audit` evidence
  `candidate_set`). The cut-off is the split-conformal quantile of how far down the right target
  sits for the mapping's linked clauses with their links hidden, measured as a score gap, a gap
  scaled by the clause's top-20 spread, or a rank; "auto" rehearses the three on halves of the
  linked clauses and keeps the shortest sets. `set_exact=True` holds a fifth of the linked
  clauses out of the sets' model for an exact split-conformal guarantee (longer sets). Held out
  (`benchmarks/conformal_sets/`): 90% sets cover 90-100% on seven pairs (KEV checked on 40 seeds:
  90.3%, exact 90.1%); against the score gap alone, mean set size falls KEV 48 -> 8 and
  DFARS -> FAR 976 -> 127, other pairs similar or smaller.
- The uncovered check picks its statistic per pair (`audit(gap_statistic="auto")`, the default;
  `"similarity"` for the old test): it rehearses on the mapping (hides each credible clause's
  links in turn, as a forgotten link and as a gap) and uses the votes of the ten most similar
  linked clauses (`lblkit.gaps.gapstat`) where they separate gaps from forgotten links clearly
  better than similarity. Held out: CUAD from no gap calls to 65% of gaps found at 1.7% false
  calls, ATT&CK -> 800-53 to 23% at 2.4%; KEV ranks gaps better (AUC 0.47 -> 0.59); NIST, ICS and
  DFARS keep similarity. In `metrics["gap_statistic"]`, each finding's `evidence["statistic"]`,
  and `explain(...).gap()`.
- `lblkit mcp`: four workflow prompts (`review_mapping`, `find_gaps`, `compare_versions`,
  `check_plan`) over `prompts/list` and `prompts/get`, and the server instructions now point to
  `redline` and `compare_plans`. `suggest_targets` reports its blend weights and names the
  linked look-alike source clauses behind a candidate (`linked_lookalikes`) when the look-alike
  term is in use. Its note no longer says a score of about 2 "stands well clear": top candidates
  score 5 to 10 even when nothing fits, so the top one now carries `lead_over_next`, and the note says
  how often the top candidate was right above and below a lead of 1 on held-out links. The `compare_versions`
  prompt filters redlines at low, not medium (medium hid a deadline change and a deletion in a trial), and
  AGENTS.md says which tool fits which job, that `describe` runs through `lblkit call`, and that severity is a guess. A call that passes another lblkit tool's arguments (the usual source, target and
  mapping to `get_clauses`) has them dropped and named in `ignored_arguments` instead of failing;
  a misspelt argument still fails.
  `describe topic=workflows` gives the same workflows to clients without MCP prompts.
- `lblkit.agent`: lblkit as tools for AI agents. Fourteen read-only tools (audit_mapping,
- `redline`: `condition_changed` also covers weakened quantifiers (all / every / each to some or
  certain) and softened clocks (promptly / immediately to as soon as practicable / within a
  reasonable period). Held out (`redline_heldout --degree`, seeds 7-9): 48 of 48 and 29 of 29
  flagged, up from 1 and 0, with no rewording overstated and the CFPB benchmark unchanged.
- `audit(..., shapes="monotone")`: the learned combiner gives each clue its own non-decreasing,
  piecewise-linear curve (bends at the clue's quartiles) instead of one weight, after
  InterpretML's EBM shape functions; explanations stay exact. Curves are in
  `summary["combiner"]["curves"]` and `explain(...).shapes()`. Opt-in: held out
  (`benchmarks/shapes/`), DFARS -> FAR look-alikes 0.65 -> 0.72 AUC and CUAD look-alikes
  0.69 -> 0.73, ICS look-alikes -0.02, and more right links flagged at the default threshold
  (CUAD 5% -> 12%). Needs >= 60 links.
- `gaps.suggest` asks the neighbours: each unlinked clause's 10 most similar linked clauses vote
  for their targets (nearest-neighbour collaborative filtering on the mapping), blended with
  tf-idf and the word bridge at weights picked per pair by cross-validation
  (`neighbour_weight`, `cv_grid`, a `neighbours` column, `Suggestions.neighbours()`); `audit()`
  names the linked look-alikes in unlinked-clause findings. Held out (`benchmarks/bridge/`):
  hit@3 ATT&CK -> 800-53 0.48 -> 0.96, CVE -> ATT&CK 0.32 -> 0.72, ICS 0.75 -> 0.88, CUAD
  0.82 -> 0.86; NIST and DFARS unchanged; EU-US 0.83 -> 0.80.
- Cohort, a new wrong-link clue (`gaps.context.source_cohort`, column `cohort`, combiner
  evidence and an `explain` feature): does the source read like the other sources filed under
  its target, or like another target's? A leave-one-out nearest-neighbour check against the
  mapping; 0.5 where a target has no other source. Weighted by the learned combiner only.
  Held out (`benchmarks/cohort/`): CUAD look-alikes 0.46 -> 0.69 AUC, false alarms 21% -> 8%;
  ICS +0.04 to +0.05; no other cell moves by more than 0.015.
- `recovery`: a third held-out sentence-pair set (frozen and run once on main: 3 of 20 same-meaning
  pairs wrongly flagged, 16 of 20 real changes caught) and general fixes for what it found:
  ordinal words compared as numbers, name swaps (capitalised words) reported unless one side is
  the other's initials or legal form, basis points equal to hundredths of a percentage point,
  monitor / ignore as opposites. After (in sample on set 3): 1 of 20 and 20 of 20; the earlier sets
  and the real Capital One pair are unchanged.
- `redline`: two meaning checks that need no duty word. `condition_changed` reports a bound,
  time order, condition or connective replaced by its opposite (at least / at most, before /
  after, if / unless, one "and" to "or"); `party_changed` reports two parties trading places, as the same words reordered or
  as two names swapping slots. On a held-out domain (EU and CFTC margin texts, seeds 7-9) flipped bounds
  go from 0 of 23 flagged to 23 of 23, swapped times from 2 of 35 to 35 of 35, and/or flips from 4
  of 48 to 48 of 48, swapped parties from 3 of 14 to 14 of 14, with no new false alarms; the CFPB
  amendment benchmark is unchanged (`python -m eval.suite.redline_heldout`).
- `twosample`: with `mapping=`, each flagged concept reports `linked_in_mapping`, the share of its
  thicker-side clauses the mapping already links across, and says so in its reason. Mapping ids are
  matched to corpus ids the same way the audit matches them (`eu:Article 5` finds
  `eu_paraphrase:Article 5`), which also lets `align="cca"` find its pairs in that case.
- `twosample`: each flagged concept now names its topic words (lift times rarity), the words the
  thinner side hardly uses, and the clauses nearest its centre on each side (as source and target
  ids, which were empty before because concept labels and strata were compared as different types).
  A style check matches the topic's clauses on the words both sides use: when most have a match on
  the thinner side, the finding says it may be drafting style and drops to medium. On half-split
  cases paraphrased into another vocabulary it catches about 40% of the false flags and demoted none
  of the 3 real gaps flagged (`python -m eval.suite.twosample_style`). Paths keep their file-name
  clause ids, as in every other tool.
- `lblkit.agent`: lblkit as tools for AI agents. Thirteen read-only tools (audit_mapping,
  explain_link, explain_gap, suggest_targets, get_links, compare_pair, locate_quote, get_clauses,
  compare_corpora, calibrate_links, redline, compare_plans, list_files, describe) with JSON Schemas for MCP,
  Anthropic and OpenAI function calling (`lblkit tools --format ...`), a runner that never raises
  (`lblkit.agent.call`, `lblkit call`), and `lblkit mcp`, a stdio MCP server with no extra
  dependencies that confines reads to `--root`. Compact findings carry `next`: the follow-up calls,
  arguments filled in, that check or fix them. `explain_link` scores a proposed link as if it were
  added. Corpora can be paths, `{id: text}` objects or lists of strings.
- `compare_plans`: recovery and resolution plans for agents, two versions section by section and/or
  one plan against a requirement catalog by id (`describe topic=catalogs` lists them).
- Agent friction from a second trial: `describe` kinds take agent tool names (`compare_plans`,
  `audit_mapping`, ...) and give each redline and recovery kind its own meaning; compact findings
  keep the first 10 clause ids per side with a `source_count`/`target_count`; a long-lived workspace
  (the MCP server) says each warning once; markdown/HTML comments are no longer read as clauses;
  recovery says "plan A never uses these words" for keyword-matched strategies and entities, and
  a passing mention reads "mentioned in passing but not described".
  added; for a mapped link it also shows how the optimal transport plan spends the source's mass on it
  (`transport`: share received against the mapping's typical share, the rival target, and the
  wording/structure/competition split from `lblkit.ot.explain`). Corpora can be paths, `{id: text}` objects or lists of strings.
- `KIND_GUIDE` (`describe` tool): what each finding kind means and what to do about it.
- Docs: a "For agents" page with a live output-size chart, `llms.txt` and `llms-full.txt` on the
  site, and AGENTS.md.
- Clause ids typed without quote marks or spaces match the one clause they can mean.
- Agent-ready output and errors. `output="compact"` (CLI `--compact`) drops `evidence` so a
  result fits a model's context; `limit=N` (CLI `--limit N`) keeps at most N findings, an even
  share per kind first, and says what it left out in `truncated` (the summary still counts all).
  On the EU–US margin pair the audit goes from 668 KB of JSON to 8 KB with `--compact --limit 12`.
- `lblkit.errors`: every deliberate error is an `LblkitError` (a `ValueError`) with a stable
  `code`, a `hint` and `details`. The CLI no longer prints tracebacks: it prints one line and a
  hint on stderr, `lblkit.error/v1` JSON on stdout when a program reads it (`LBLKIT_JSON_ERRORS`
  forces it), and exits 2 for bad input, 3 for a missing extra, 1 for a bug. `LBLKIT_DEBUG=1`
  shows the traceback.
- `lblkit.io.reconcile_ids`, used by `gaps`, `calib` and `ot`: a mapping whose ids carry another
  document prefix than the corpora (`eu:Article 5` against a file named `eu_paraphrase.md`) is
  matched by the part after the prefix when exactly one clause fits, with a warning; unmatched
  links are listed with the closest ids that exist; and when no link matches at all the tools
  raise `IdMismatch` instead of auditing an empty mapping. Before this, the EU–US benchmark run
  from the CLI ignored all 296 gold links and reported 0% coverage with exit code 0.
- `SOURCE_DATE_EPOCH` fixes `created`, so repeated runs give byte-identical JSON.
- Corpus graph and readers (`lblkit.graph`, `lblkit.readers`, `lblkit graph`): any corpus is
  read into one graph of text units, section tree, cross-references and defined terms, each
  edge marked `markup` or `inferred`, with a role per unit. Readers for USLM, Akoma Ntoso,
  S1000D, DITA and Markdown take structure from the markup and resolve references across the
  files read together; everything else goes through the text path as before. `load_corpus`
  reads the XML formats; `align_spaces(src_graph=, tgt_graph=)` uses a graph's structure.
  New formats register as a short `XMLProfile` under the `lblkit.readers` entry point.
  `benchmarks/graph_parity` shows no existing result changes (exact on all benchmark pairs).
- Pair calls on plain text: `lblkit.natlog.compare(source_text, target_text)` and
  `redline.compare` on two lists (or dicts) of clauses, plus `lblkit pair natlog|redline`.
  An optional `lexicon.Background` (document frequencies only, shareable as JSON) sets the
  rare-word weights a single pair cannot supply.
- `lblkit.quotes`: find the clause a quoted passage came from (exact, normalized, ellipsis,
  fuzzy), with span, confidence and an ambiguity flag; `resolve`/`to_mapping` for tables and
  `lblkit quotes`. `audit()` accepts a mapping whose target side is a quote column.
- Reasons-only output: `output="reasons"` on results and `--reasons-only` on every command
  give findings with plain reasons and no scores, intervals or probabilities.
- Official-text option for the EU/CFTC margin benchmark: `fetch_official.py` downloads the
  eCFR and EUR-Lex texts with provenance, `run.py --text official` and `--checks` compare
  the conflict and direction checks across wordings.
- `lblkit.explain`: glass-box explanations for wrong-link verdicts. Every score splits exactly
  into a typical link's score plus one push per clue (Shapley values against the average
  link), global importance and shape curves per clue, exact word-level attribution of the
  tf-idf similarity (with a deletion test of faithfulness), and counterfactuals: what would make
  a flagged link pass, one clue at a time; `gap()` shows why an unlinked clause reads as a
  real gap or a missing link (the uncovered check's own p-value). Altair charts with the `charts` extra.
- Reading-order evidence in `gaps.audit` (on with `context=True`): `order_gap` per link and a
  chance-corrected order coherence `order_mu` per mapping. Changes default scores.
- `audit(combine=)`: "fixed", "learned" (`lblkit.gaps.combine.DecoyGAM`, a non-negative
  additive model trained on decoys swapped into the mapping, no labels) and "auto" (default:
  learned only when it separates held-out decoys clearly better). `benchmarks/explain/` has
  the held-out before/after scores on seven corpus pairs.
- `calib.calibrate(combine=)`, default "auto": label-free probabilities from the learned
  combiner, with decoys of `kind` swapped into the mapping and scored by the same model.
  Calibration error falls on four of the five new cross-domain pairs (ATT&CK -> 800-53
  0.040 -> 0.016) and rises on ICS random errors; `benchmarks/explain/calib_results.csv`.
- `lblkit.gaps.suggest`: ranks targets for unlinked clauses with a word bridge learned from
  the mapping's own links (positive PMI over linked pairs), blended with tf-idf at a weight
  chosen by cross-validation on the mapping; `why()` lists the word pairs behind each
  suggestion. `benchmarks/bridge/` has held-out results on seven pairs.
- `lblkit.ot.explain_links`: for every link `ot_mapping_structure` scores, the plan's reason split
  exactly into wording, mapping structure and competition for the target (the plan is a softmax
  per source, so the log mass ratio against the strongest rival is a sum of three terms), plus
  one-clue-dropped counterfactuals at fixed prices. `benchmarks/ot_explain` checks which clue it
  blames for planted wrong links and how far the counterfactuals sit from a fresh solve.

### Changed
- The uncovered (gap) check now controls false gap calls with Storey's adaptive
  Benjamini-Hochberg (`audit(gap_fdr="adaptive")`, the default; `"bh"` for the old behaviour),
  valid for conformal p-values (Bates et al. 2023, Theorem 3). Plain BH held false flags at
  10% x the share of non-gaps. Held out on NIST, paraphrased gaps found 23% -> 61% (false flags
  10.5% -> 8.0%), same text 68% -> 89%. The estimate is in `metrics["gap_null_share"]` and each
  finding's `evidence["null_share"]`. New helpers `gaps.calibrate.storey_pi0`, `adaptive_bh`.
  `explain(...).gap()` now also gives the audit's own call after that step (`label`, `q`,
  `null_share`) and says when a clause that looks like a gap alone is not called one.
- Fixes for what an agent trial on the EU-US margin pair tripped over: placeholders for skipped
  tables or figures, and list items too short to test ("(e) other."), get an info finding
  (`placeholder`, `covered_by_parent`, `too_short`) instead of a gap verdict and stay out of the
  error control and partial-coverage checks; general words ("corresponding", "last") are never
  reported as missing topics, gap patterns or bridge word pairs (`gaps.text.GENERAL_WORDS`);
  `ot.align`'s transported shares stay in [0, 1] (a new `mass_moved_ratio` keeps the raw
  total); calibration never calls a link both confirmed right and likely wrong; clearer wording
  for inconsistent coverage, near-miss unlinked clauses, the order counterfactual and
  `explain.gap()` on a clause that already has a link. Unlinked-clause findings now carry their
  explanation: each candidate's shared and missing key words, and `sim_to_read_as_missing_link`,
  the similarity at which the clause would stop testing as a gap. `twosample` thin-concept
  evidence also names the thicker side (`thicker_in`). Link scores are unchanged.
- Faster with the same numbers: `ot_mapping_structure` (one diffusion per source for all its
  links, no n x n source operator; attack_nist 6.3 s to 3.8 s), co-link support (13x on
  attack_nist), `calibrate.auc` (vectorised tie ranks, 11x) and cached stemming. Scores match
  the previous code to 3e-14. `colink_support` builds its explanation dicts only with
  `explain=True`.
- Sheaf consistency is about 15x faster on large mappings (CVE -> ATT&CK: 61 s -> 4.5 s), same
  scores to 1e-14: the co-link graph between sources is built once instead of per source, and
  the harmonic extension is solved for the one landing vector each link needs instead of for
  every target.
- `gaps.context.ppr_support` walks all links at once (rank-one corrections per removed
  link, batched matrix products): same values, about 2x faster audits on large mappings.
- `recovery`: sentences that say the same thing another way (figures restated in other units or
  formats, dates reformatted, a few plain words swapped, passive voice) are now reported as info
  (`text_restated`, `text_reworded`) instead of changes. Negation, modal, bound, frequency,
  condition, quantifier, role and party-order changes are still caught. False alarms on the
  reworded test copy fell from 315 to 26 per 10,000 words and on restated figures from 157 to 0;
  all 22 labelled real changes are still found.

## [0.1.0] - not yet released

First release as a standalone package (until now the code lived in a research repository).

### Tools
- `gaps`: audit an existing mapping between two corpora (uncovered clauses, weak and wrong
  links, conflicts, direction labels, combination gaps, cycle checks), with the
  mapping-context check for look-alike wrong links on by default.
- `calib`: label-free P(link is wrong) from decoy links (two-groups model), with optional
  recalibration and a prediction-powered error-rate interval from a few checked links.
- `ot`: partial and unbalanced optimal transport between two corpora; gaps on both sides and
  weak links, with an optional Rust core.
- `twosample`: kernel two-sample tests (MMD witness, ME test) for where one corpus is thinner.
- `redline`: clause-aligned redlines with material-change extraction; HTML and Word output.
- `recovery`: compare recovery and resolution plans and check them against requirement lists.
- `judges`: detect judges whose votes are not independent and fuse verdicts counting each
  dependent group once.

### Package
- One CLI with a subcommand per tool, plus `split`, `schema`, `methods`, `validate`, `doctor`.
- Lean base install (Polars, NumPy). Extras: `pdf`, `docx`, `charts`, `judges`, `embeddings`,
  `rust`, `all`, `docs`, `dev`. A missing extra raises `lblkit.MissingExtra` with the pip
  command to fix it; `lblkit doctor` lists what is installed.
- Method plug-ins (`lblkit.methods` entry points) with a score card per method in
  `eval/scores/`.
- Companion package `lblkit-ot-rs` (Rust, PyO3, abi3 wheels for CPython 3.10+) behind the
  `rust` extra; the NumPy kernels are used when it is not installed.
- MIT licence.

[Unreleased]: https://github.com/jgridifier/lblkit/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/jgridifier/lblkit/releases/tag/v0.1.0
