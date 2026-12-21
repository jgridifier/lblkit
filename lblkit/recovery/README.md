# lblkit.recovery: compare bank recovery and resolution plans

Give it two plans (or two versions of one plan) and, if you like, a requirement catalog.
It tells you which sections line up, what changed, and how well each plan covers each
requirement, with the clause that is the evidence and a confidence score.

"Recovery plan" here means a bank recovery plan (EU BRRD / RTS / EBA indicators) or a US
165(d) resolution plan. Plans can be PDF, DOCX, HTML, Markdown/text or a clause table:
anything `lblkit.io.load_corpus` reads.

## Quickstart (5 minutes)

```bash
pip install -e .                   # once, from the repository root

# 1. what changed between two versions, plus a checklist against EU BRRD Annex A
lblkit recovery compare tests/data/recovery/plan_v1.md tests/data/recovery/plan_v2.md \
    -r brrd -o out.json --report report.html --table findings.csv --min-severity medium

# 2. one plan against the US 165(d) public-section rule
lblkit recovery check my_plan.pdf -r us-165d-public -o checklist.json

# 3. only the section alignment
lblkit recovery align plan_2025.pdf plan_2026.pdf -o alignment.csv

# 4. the built-in requirement catalogs
lblkit recovery catalogs
```

Open `report.html` for a readable report with a coverage chart (Altair). `out.json` is a
standard `lblkit.result/v1` document; `findings.csv` is the same findings as a table.

From Python:

```python
from lblkit.recovery import compare, check, align, tables

res = compare("plan_2025.pdf", "plan_2026.pdf", requirements="us-165d-public")
df = tables(res)["findings"]          # Polars: kind, score, severity, reason, evidence...
checklist = tables(res)["checklist"]  # one row per plan x requirement
alignment = align("plan_2025.pdf", "plan_2026.pdf")
res.to_json("out.json")
```

## What you get

| kind | meaning |
|---|---|
| `section_matched` / `_added` / `_removed` / `_split` / `_merged` | section alignment |
| `text_modified` / `_added` / `_removed` | sentence-level changes inside matched sections; a removed or added sentence carries `closest_in_a` / `closest_in_b` when a similar sentence exists, so you can spot a rewrite |
| `text_restated` / `text_reworded` | (info) a matched sentence that says the same thing another way: the same figures written differently ($4.5 billion / USD 4,500 million, 150 bps / 1.5%, two weeks / 14 days), dates in another format, or a few plain words swapped. The evidence lists what was restated and swapped, so you can still check it |
| `table_changed` | one finding per section for table line items that changed value, appeared or went |
| `threshold_changed` | a recovery indicator's trigger level moved (only figures introduced as a threshold, trigger, minimum, buffer, etc.; reported ratios are ignored) |
| `option_added` / `_removed`, `indicator_*`, `scenario_*`, `strategy_*` | items from the recovery vocabulary (sale, bridge bank, SPOE/MPOE, rights issue, CET1, LCR, idiosyncratic scenario, ...) |
| `entity_added` / `_removed` | legal entities (names with a legal form: N.A., LLC, Inc., AG, plc, ...) |
| `requirement_covered` / `_partial` / `_missing` | checklist result per plan, with section, snippet and confidence |
| `requirement_coverage_changed` | a requirement got better or worse between the versions |

Every finding has a plain-sentence `reason`, a `score` in [0, 1] (not a calibrated
probability), and `source`/`target` clause ids you can trace back to the text.

## Requirement catalogs

| id (alias) | source |
|---|---|
| `us-165d-public` (`us-public`) | 12 CFR 243.11(c)(2): public section of a 165(d) plan, 11 items |
| `us-165d-full` (`us-full`) | 12 CFR 243.5: informational content of a full plan, 30 items |
| `eu-brrd-annex-a` (`brrd`) | BRRD Annex Section A, 20 items |
| `eu-rts-2016-1075` (`rts`) | Delegated Regulation 2016/1075, Articles 3 to 15 |
| `eu-eba-gl-2021-11` (`eba-indicators`) | EBA GL/2021/11 indicator categories and minimum list |

Join catalogs with `+` (`-r brrd+eba-indicators`) or pass your own JSON with the same
shape (see `catalogs.py`): each requirement has `core` term groups (all needed for
"covered") and `detail` groups (half needed). A requirement that is only named in passing
inside a long section on something else is marked partial, not covered.

## How well it works (tested 11 December 2026)

Two test sets, both hand-labelled before any tuning:

* **Synthetic pair** (`tests/data/recovery/`): 10 of 10 labelled changes found, 0 of 4 traps
  flagged, checklist 10 of 14 right.
* **Real pair**: Capital One's public resolution plan sections, October 2025 interim
  submission vs July 2026 plan (transcribed from the Federal Reserve's published PDFs;
  the transcriptions stay local in `eval/recovery/real/`). about 3,400 vs 6,900 words.
  - Section alignment: 9 of 9 pairs and 8 of 8 new sections right.
  - Changes: 22 of 22 labelled changes found (3 major, 10 medium, 9 minor).
  - Traps: no false threshold changes, no false entity changes.
  - Entity findings: 15 of 15 right after fixes (5 of 20 before).
  - Sentence-level findings: 159 (267 before fixes). In a hand check of 25 random ones,
    about 22 were real differences (12 of 25 before); the rest were rewrites reported as
    removed + added, now shown with their closest sentence.
  - Checklist (us-165d-public): 18 of 22 right, 20 of 22 within one step (17 of 22 before).
  - Run time: under 1 second.

The real pair was used both to find problems and to check the fixes, so its after-fix
numbers are in-sample and will be a little optimistic on new plans. The labels were frozen
before any tuning. Rerun with `python3 eval/recovery/run_eval.py`.

## Same meaning written differently (added 14 December 2026)

Before a matched sentence pair is reported as changed, `equivalence.compare_sentences` reduces
both sentences to what carries the meaning, and only reports a change if that differs:

* **Quantities by value:** currency symbols and codes, scale words ($4.5 billion = USD 4,500
  million), %/per cent, basis points to percent, number words, weeks to days, years to months.
  Business days, percentage points and calendar days stay separate. Rounding counts as the same
  value only when the shorter form keeps at least 3 significant figures.
* **Dates** in any common format, regulation citations, and renumbered exhibits/tables.
* **Function phrases** (prior to/before, pursuant to/under, in the event that/if, ...).
* **Protected words** that never count as a swap: modals and negation (must, should, may, will,
  not), bounds (at least, no more than, about), frequency, quantifiers (all, any, only), and/or,
  conditions (if, unless), and opposite pairs (increase/decrease, accept/decline, ...).
* **Roles, entities and their order:** a different role (CRO to CFO) or reversed parties ("the CRO
  reports to the board" / "the board reports to the CRO") is a change; a passive rewrite is not.
* **Small swaps** of up to 3 plain words are allowed as rewording, unless both words are recovery
  terms (liquidity/capital) or both plans use both words elsewhere.

No thesaurus and no rule written for one plan: every setting is a general one, and the defaults
were checked on sentence pairs written and frozen before the build.

Results (before = main, after = this change):

| test | before | after |
|---|---|---|
| reworded copy of the invented plan, false alarms per 10k words | 315 | 26 |
| figures restated, false alarms per 10k words | 157 | 0 |
| OCR-noise copy, false alarms per 10k words | 61 | 17 |
| real Capital One pair, labelled changes found | 22 of 22 | 22 of 22 |
| held-out sentence pairs (run once): same meaning wrongly flagged | 19 of 20 | 2 of 20 |
| held-out sentence pairs (run once): real changes caught | 14 of 20 | 18 of 20 |

A third held-out set (`heldout_pairs_3.json`, 40 pairs, frozen 21 December 2026 and run once on
main before any change) found what the first two had not:

| set 3 | main (out of sample) | after the fixes below (in sample) |
|---|---|---|
| same meaning wrongly flagged | 3 of 20 | 1 of 20 |
| real changes caught | 16 of 20 | 20 of 20 |

The misses were a quarter written in words ("second quarter" / "fourth quarter"), a changed market
or entity name ("Polish" / "Czech", "Bank AG" / "Bank Holdings Ltd") and an unlisted opposite verb
(monitors / disregards); the false alarms were an abbreviation spelled out (CRO / Chief Risk
Officer), basis points against percentage points, and "follows" against "is in accordance with".
The fixes, all general: ordinal words are compared as numbers; a swap that involves a name (a
capitalised word not opening the sentence) is a change unless one side is the other's initials or
legal form (AG / Aktiengesellschaft, Ltd / Limited); basis points equal hundredths of a percentage
point; monitor / ignore joined the opposite pairs. Sets 1 and 2, the synthetic pair and the real
Capital One pair give the same results as before.

Charts: `python3 eval/recovery/charts.py`. Held-out runs: `python3 eval/recovery/heldout.py
--pairs heldout_pairs_2.json`; numbers in `eval/recovery/heldout_results.json`.

## Known limits

* Rewritten sentences with little shared wording show up as one removed + one added.
* Category labels on sentence findings ("resolution strategy", "other matters") are keyword
  guesses and are sometimes off.
* Heading levels come from numbering ("IV.A.", "D.4", "Section 3.2"), because
  `load_corpus` drops Markdown heading depth (see `proposals/recovery-io-heading-depth.md`).
* PDF plans without numbered headings are aligned as one section; differences still work
  at sentence level.
* Scores are rankings, not probabilities (`calibrated=False`).
* Same-meaning checks: an opposite word outside the built-in list (escalates/conceals) reads as
  rewording; so does a one-word swap where only one side is a known recovery term and neither
  plan uses the other word elsewhere (mortgage/trading portfolio). "Would" to "is expected to"
  is kept as a change on purpose, since "is expected to" can be a supervisory expectation.
  A verb phrase rewritten at length ("follows" / "is in accordance with") reads as a change.
  A sentence ending in a year ("Testing finished in Q4 2025.") was read as a table row and so
  never compared as a sentence; it no longer is, which fixed both quarter cases in set 2 (now 1
  of 20 wrongly flagged and 19 of 20 caught, in sample since those cases were looked at). These show up as info findings, not hidden.

## For a later Rust port

The hot loops are in `kernels.py` as pure NumPy functions named `_kernel_*` (TF-IDF,
cosine and Jaccard matrices, section assignment, order bonus, LCS ratio). Everything else is orchestration.
