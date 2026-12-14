# Changelog

All notable changes to lblkit. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and versions follow [Semantic Versioning](https://semver.org/); before 1.0 a minor version may
change the API.

## [Unreleased]

### Changed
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
