# lblkit.twosample: do two rulebooks cover the same ground?

Pour both corpora into one space (TF-IDF by default, or any embedding you pass in) and ask whether the two
clouds of clauses could have come from the same place. If they could not, show where one side is thinner.

```python
from lblkit.twosample import compare, remainder, gap_ledger

r = compare("eu.md", "us.md", a_name="EU", b_name="US")            # everything on
r = compare(eu, us, strata_a=eu_tags, strata_b=us_tags)           # test per shared concept tag
r = compare(eu, us, two_sided=False, stratified=False)            # the plain method from the papers
r = remainder(eu, mapping)            # are the clauses nobody mapped one theme, or scattered leftovers?
r = gap_ledger(eu, us, mapping)       # gaps.audit's uncovered p-values, BH weighted by the witness
```

`python -m lblkit.twosample A B [--tags-a tags.csv] [--base]` does the same from the shell.

## What you get (`lblkit.result/v1`, tool `twosample`)

| kind | means | from |
|---|---|---|
| `thin_concept` | a shared concept takes a smaller share (or a different shape) on one side; q-value after BH | stratified MMD |
| `thin_region` | a group of clauses on one side where the other side has little; family-wise adjusted p per side | two-sided witness |
| `test_location` | the few clauses where the two sides differ most (ME test) | ME test |

`summary.mmd` holds the global test (MMD², p, bandwidth), `summary.me` the ME test and `summary.blocked`
the within-concept test when asked for.

## Switches (all in `Options`, all independent)

| switch | default | what it adds |
|---|---|---|
| `two_sided` | on | witness peaks on both sides, each with its own max-statistic null (base: top 10 on one side, no p) |
| `stratified` | on | one test per shared concept (tags, or clusters of the pooled clauses), BH across concepts |
| `blocked` | off | permutations only within a concept: "do the two sides differ inside concepts?" (blind to shares) |
| `me` | on | ME test: J test locations chosen on half the data, tested on the other half |
| `embed` | `"tfidf"` | `"lsa"` for a 64-dimension reduction; or pass `embeddings=(Za, Zb)` |
| `permutations` | 1000 | permutations for every test |

## Read this before you trust a rejection

The eval (`python -m eval.suite.twosample`, scores in `eval/scores/kernel_two_sample.json`, page
`docs/content/techniques/two-sample.md`) found:

- **Drafting style reads as content.** Paraphrase one half of a rulebook and the global test rejects every
  time, though nothing is missing. A rejection says "these differ", not "this is missing". The concept
  tests hold up much better, because they compare like with like.
- **The witness is a pointer, not a verdict.** At finding individual gap clauses it does no better than
  "how unlike is this clause's best match on the other side", and between EU and US texts it does worse.
- **Look-alikes hide gaps.** A dropped duty replaced by a clause with the same words and the opposite
  meaning is invisible to any bag-of-words kernel.

Hot loops are NumPy (`_kernel_*` in `core.py`), ready for a Rust port.
