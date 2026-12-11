# lblkit.recovery: compare bank recovery and resolution plans

Give it two plans (or two versions of one plan) and, if you like, a requirement catalog.
It tells you which sections line up, what changed, and how well each plan covers each
requirement, with the clause that is the evidence and a confidence score.

"Recovery plan" here means a bank recovery plan (EU BRRD / RTS / EBA indicators) or a US
165(d) resolution plan. Plans can be PDF, DOCX, HTML, Markdown/text or a clause table:
anything `lblkit.io.load_corpus` reads.

## Quickstart (5 minutes)

```bash
pip install -e tools/lblkit        # once, from the repository root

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

## Known limits

* Rewritten sentences with little shared wording show up as one removed + one added.
* Category labels on sentence findings ("resolution strategy", "other matters") are keyword
  guesses and are sometimes off.
* Heading levels come from numbering ("IV.A.", "D.4", "Section 3.2"), because
  `load_corpus` drops Markdown heading depth (see `proposals/recovery-io-heading-depth.md`).
* PDF plans without numbered headings are aligned as one section; differences still work
  at sentence level.
* Scores are rankings, not probabilities (`calibrated=False`).

## For a later Rust port

The hot loops are in `kernels.py` as pure NumPy functions named `_kernel_*` (TF-IDF,
cosine and Jaccard matrices, section assignment, order bonus, LCS ratio). Everything else is orchestration.
