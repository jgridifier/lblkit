# Changelog

All notable changes to lblkit. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and versions follow [Semantic Versioning](https://semver.org/); before 1.0 a minor version may
change the API.

## [Unreleased]

### Added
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
  findings list their clauses again (the concept ids were compared as the wrong type) and name
  the concept's top terms and the thinner side. Link scores are unchanged.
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
