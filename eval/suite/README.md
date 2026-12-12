# lblkit eval suite

One harness that scores every lblkit component on the documents we use today (the base tier,
our yardstick) and on graded hard tiers built to be as hard to pass as we can make them.
Every score has a 95% bootstrap interval, a chance or naive baseline next to it, and a gate
that the **lower** end of the interval must clear (for error rates, the upper end must stay
below). Gates are set above what the base tier reaches in places on purpose: the board should
show what is not good enough yet.

```bash
pip install -e .            # lblkit, from the repo root (tools/lblkit)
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
