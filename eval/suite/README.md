# lblkit eval suite

One harness that scores every lblkit component on the documents we use today (the base tier,
our yardstick) and on graded hard tiers built to be as hard to pass as we can make them.
Every score has a 95% bootstrap interval, a chance or naive baseline next to it, and a gate
that the **lower** end of the interval must clear (for error rates, the upper end must stay
below). Gates are set above what the base tier reaches in places on purpose: the board should
show what is not good enough yet.

```bash
pip install -e .            # lblkit, from the repo root
pip install altair vl-convert-python
python benchmarks/nist_171_53/prepare.py   # downloads the NIST catalogs (not committed)
git clone --depth 1 --filter=blob:none --sparse https://github.com/cfpb/regulations-xml ~/data/regulations-xml
(cd ~/data/regulations-xml && git sparse-checkout set regulation/1002 regulation/1005 notice/1005)
export CFPB_REGML=~/data/regulations-xml

python -m eval.suite.run --quick              # 1 seed, about a minute
python -m eval.suite.run --seeds 3            # the full board (adds the real Reg E amendments)
python -m eval.suite.run --only verify redline --seeds 10
```

Without `CFPB_REGML` the conflict, direction, redline and split components are skipped.

## The idea

Start from a correct answer, break it on purpose in known ways, and count what each method
catches. The base tier (T0) uses the inputs as they are today and reproduces the numbers in
`benchmarks/*/results.json` (see `results/reproduction.csv`). Each hard tier changes one thing:

| tier | what changes | meaning |
|---|---|---|
| T0 base | nothing: today's documents and usage | the yardstick |
| T1 surface | OCR noise, hard line wraps, running page headers, HTML round trip | unchanged |
| T2 wording | paraphrase ("shall" → "must", "prior to" → "before"), a third rulebook's vocabulary, NIST titles stripped | unchanged |
| T3 structure | clauses split, merged, moved, renumbered; wrong links rewired within the same family | unchanged |
| T4 adversarial | look-alike wrong links, near-duplicate decoys that flip the meaning, flips said in other words ("is prohibited from", "permitted, but not required", 50 percent → 50 basis points), meaning-keeping traps ("10 days" → "ten days") | targeted |
| T5 held-out | a document never used to build or tune the method (Reg B for Reg E; calibration fitted on NIST and applied to the EU–US units) | as T0 |

## Components, data and metrics

| component | lblkit call | data | metrics (gate) | baselines |
|---|---|---|---|---|
| retrieve | ranking targets for a source clause | NIST 800-171r3 → 800-53r5 official links (157); CFTC → EU margin units (tier A) | hit@1, hit@3 (≥ .80), recall@10 (≥ .70) | random (exact hypergeometric chance), BM25, char 4-grams, zlib NCD |
| verify | `gaps.audit` weak-link score | same, 10% of links rewired | AUC wrong vs right (≥ .90); ECE of the calibrated probability (≤ .10) | 1 − similarity, random |
| uncovered | `gaps.audit` conformal p-values + BH | same, some requirements' links removed (real gaps) and some hidden (missing links) | AUC gap vs missing (≥ .90), false discovery proportion (≤ .10) | 1 − max similarity |
| conflict | `gaps` natural-logic conflict; `redline` as a pair checker | Reg E paragraphs paired with planted negations, permission flips, threshold changes | balanced accuracy (≥ .90), false alarms (≤ .05), plus false conflicts on the real CFTC–EU links | keyword regex |
| direction | natural-logic broader/narrower | Reg E pairs with scope narrowed or broadened | accuracy (≥ .80) | length ratio |
| redline | `redline.compare` | Reg E with the benchmark's planted edit set, the real Reg E amendments | recall (≥ .95), kind accuracy (≥ .90), spurious material findings per 100 paragraphs (≤ 1), overstated | paragraph `difflib` |
| recovery | `recovery.compare` | invented EU plan v1 → v2 (10 labelled changes); a disturbed copy of v1 for false alarms | recall (≥ .90), false alarms per 10k words (≤ 5) | sentence `difflib` |
| split | `io.split_text`, `io.load_corpus` | Reg E text against the CFPB's own paragraph labels | official address correct (≥ .95), same id after disturbance (≥ .95), same text (≥ .95), spurious clauses per 100 (≤ 1) | split on blank lines, ids by position |

Methods are plain functions in `methods.py`, `links.py` and `pairs.py`; adding one is a
line in the method tuple of the component.

## Outputs (`eval/suite/results/`)

- `scoreboard.html` / `.png`: pass map of the default methods, then one panel per component
  (datasets side by side, tiers on x, each method's score with its interval, dashed gate, grey chance tick)
- `results.csv` / `.parquet`: one row per (component, check, dataset, tier, variant, method, metric)
- `deltas.csv`: every hard-tier score against the same method's base-tier score
- `reproduction.csv`: base tier against the published numbers, with whether each is inside the new interval
- `manifest.json`: versions, seeds, bootstrap count, gates, input file hashes

## Look-alike wrong links (`lookalike.py`)

The verify component's worst cell was EU–CFTC T4: a link swapped to the most similar wrong
target scored as *more* right than the real links (AUC 0.15). Any score built on source–target
similarity fails here by construction. The fix reads the mapping instead of the text
(`lblkit.gaps.context`, default in `audit`): do the sources that link this target also link
the source's other targets? It was designed on seeds 0–4 with NIST and a fixed half of the EU
articles (`dev_articles`), then frozen; `lookalike.py` scores it on seeds 100–119 and only on
links of the other half (the dev half stays in the mapping as unlabelled context).

```bash
python -m eval.suite.lookalike --seeds 20   # results/lookalike.csv, lookalike.html/.png
```

New verify variants (also on the main board): T0s/T4s thin the mapping to half of each
source's links; T4b draws the look-alike from targets the mapping already links near the
source, to attack the fix.

Held-out AUC, 20 seeds, 95% CI (chance 0.5):

| data | tier | text only | text + context | context alone |
|---|---|---|---|---|
| EU→CFTC articles | T0 random | 0.81 [0.77, 0.84] | 0.99 [0.98, 0.99] | 0.96 |
| EU→CFTC articles | T4 look-alike | 0.19 [0.17, 0.21] | 0.92 [0.91, 0.94] | 0.96 |
| EU→CFTC articles | T4p look-alike + paraphrase | 0.19 | 0.90 [0.89, 0.92] | 0.96 |
| EU→CFTC articles | T4b look-alike from the neighbourhood | 0.35 | 0.93 [0.92, 0.95] | 0.96 |
| EU→CFTC articles | T4s look-alike, thinned mapping | 0.12 | 0.27 [0.23, 0.32] | 0.59 |
| EU→CFTC clauses | T4 look-alike | 0.22 | 0.22 (no change) | 0.50 |
| NIST | T0 / T4 | 1.00 / 0.79 | 1.00 / 0.79 (no change) | 0.50 |

Tried and dropped: round-trip rank (the two-corpus cycle check) 0.30 and natural-logic scope
mismatch 0.30 on EU→CFTC T4; both read the same text the look-alike was chosen to match.
Context lifted from clauses to articles on the clause mapping: 0.62 alone, no gain blended.

What it does not fix: the EU–CFTC article mapping is element-level (every article cited for
an element × every CFR paragraph cited for it), so co-links are unusually clean. On a mapping
with one target per clause (cftc_clause, NIST) the context term switches itself off, and with
half the links missing it no longer rescues the score. Calibration fitted on NIST still
transfers badly (ECE 0.35 with context vs 0.37 without).

## Calibration across corpus pairs (`calib_transfer.py`)

```
CFPB_REGML=~/data/regulations-xml python -m eval.suite.calib_transfer --seeds 8 --jobs 4
```

Leave one family out (NIST, EU–CFTC, CFPB): every calibrator that needs labels is fitted on
the other families and scored on the held-out pairs (10 pairs: NIST plain, reworded, OCR noise;
EU–CFTC article units, reworded, clause level; four CFPB regulations against a reworded copy).
Wrong links are planted at 5%, 10% and 25% (random and same-family near-misses), 8 seeds.
Metrics: ECE, Brier skill, AUC, error-rate bias, the wrong share among links confirmed at
α = 0.05, and coverage and width of the mapping's error-rate interval. Results in
`results/calib_transfer.csv`; chart `results/calib_transfer.png`.

At 10% wrong: decoy model ECE 0.006–0.027 on 9 pairs, 0.11 on EU–CFTC clause level; Venn-Abers
fitted on other families 0.05–0.06 on NIST and CFPB, 0.29–0.45 on EU–CFTC. At 25% wrong the
decoy model is 0.02–0.08. Its confirmed sets keep the wrong share at 0.02–0.09 on average for
α = 0.05 (Benjamini-Hochberg rule 0.02–0.06): close to α, not a strict guarantee per run.
Prediction-powered error-rate intervals are 20–35% narrower than Wilson with the same 20 or
50 checked links and cover 93–99% at 10–25% wrong, but only about 80% at 5% wrong with 20
checked links.

Limits: decoys are random links, so they model careless errors; near-miss decoys
(`kind="near"`) were too harsh outside CFPB and are not the default. The EU–CFTC clause-level
gold is an inferred analyst-style mapping, so some "right" links read as random and the
label-free share comes out about twice the planted one. CFPB pairs are a regulation against a
reworded copy of itself, so they are easy. The decoy model needs the mapping-context score:
on the plain text score EU–CFTC decoys and links separate poorly (0.72) and ECE is 0.33; the
model warns when separation is under 0.85.

## Correlated judges (`judges.py`)

Simulated review panels for `lblkit.judges`: 300 links (30% wrong), seven or eight judges, five
panel types (all independent; an echo family as minority or majority; rubber stamps who copy
another judge 85% of the time; a mix). Each runs with harder (60-75% right) and easier (75-90%)
judges, with and without 40 decoys, plus stress runs with 20 or 80 decoys, obvious decoys and
60% vote coverage.

- Detection: AUC, precision, recall and false flags per test over judge pairs, with chance.
- Fusion: accuracy, ECE, Brier and "block wins" (links where a related block was wrong together
  while most other judges were right) for majority vote, Dawid-Skene, crowd-kit DS/GLAD/MACE
  (optional extra, first 10 seeds), each `fuse` variant, the known-groups ceiling, and `fuse` with
  30 checked links (never scored).
- Direction: how often copy detection names the right copier among the true copy pairs it flags.

Defaults were tuned on seeds 0-9 (`--dev`); the reported run uses seeds 1000-1019.

```
python -m eval.suite.judges            # writes results/judges.csv and the five score cards
python -m eval.suite.judges --dev      # tuning seeds, results/judges_dev.csv (not committed)
python -m eval.suite.judges --cards    # rewrite eval/scores/ from an existing judges.csv
```

## Limits

- The recovery pair is invented and the tool was developed on it, so T0–T4 recovery numbers are
  in-sample. The real Capital One pair (T5) is scored only when its local-only transcriptions
  are present; those rows go to `results_local.csv` and are never published.
- CFTC/EU texts are paraphrases written for the benchmark, not official wording.
- Moved definitions (a defined term relocated to another section) are not yet a tier.
- Paraphrase and vocabulary shifts are rule-based. They are harder than T0, but a human
  drafter would vary wording more. Model-written paraphrases would be a stronger T2.
- The planted meaning flips in T4 come from a fixed set of templates; a method tuned to those
  templates could pass T4 without being robust. Keep T4 out of any tuning loop.

## Optimal transport (`ot.py`)

```bash
python -m eval.suite.ot --cards    # seeds 0-2 -> results/ot.csv and eval/scores/unbalanced_ot.json
python -m eval.suite.ot --quick    # one seed -> results/ot_dev.csv (gitignored)
```

Scores `lblkit.ot` on the suite's own mapping checks: the default `OTConfig()` and each switch
alone on top of it (balanced, partial, breadth marginals, co-cluster mask, structure 0.3, top-10).
Settings are read from `OTConfig`; its defaults were tuned on seeds 100-104, so only seeds 0-2
are scored here.

- **verify:** the same rewired links as `links.verify` (T0-T4, T4p, T4b), against lblkit_weak,
  mapping_context, 1 - sim, a popularity prior (target in-degree) and similarity x popularity.
- **uncovered:** `links.uncovered_setup` cases (sources the real mapping never cites are left out
  and scored under natural gaps), AUC of the unclipped gap, FDP and recall of `align`'s
  likely-gap calls at alpha 0.1, against lblkit_conformal and 1 - max sim.
- **natural gaps:** clauses the real mapping never cites against those it cites, with and
  without the mapping (CFTC: 10 EU articles, 43 US units; NIST: 859 800-53 controls).
- **retrieve:** plan rows as a ranking with no mapping, against tfidf_word.
- **kill tests:** similarity rows shuffled across sources (gain over popularity should be
  <= 0.01) and plan minus similarity x popularity, both with paired bootstrap intervals.
- **runtime:** seconds per solve, backend and convergence.

On CFTC -> EU units the planted-gap tier cannot be read: sources share their targets, so deleting
one source's targets orphans most others and only a handful of missing-link cases remain.
