# lblkit.twosample: do two rulebooks cover the same ground?

Pour both corpora into one space (TF-IDF by default, or any embedding you pass in) and ask whether the two
clouds of clauses could have come from the same place. If they could not, show where one side is thinner.

```python
from lblkit.twosample import compare, remainder, gap_ledger

r = compare("eu.md", "us.md", a_name="EU", b_name="US")            # everything on
r = compare(eu, us, strata_a=eu_tags, strata_b=us_tags)           # test per shared concept tag
r = compare(eu, us, two_sided=False, stratified=False)            # the plain method from the papers
r = remainder(eu, mapping)            # are the clauses nobody mapped one theme, or scattered leftovers?
r = gap_ledger(eu, us, mapping)       # gaps.audit's uncovered p-values, BH weighted by how concentrated each concept's misses are
r = compare(eu, us, mapping=mapping, align="cca")   # learn the drafting-style difference from mapped pairs first
r = compare(eu, us, polarity=True)    # also tell "shall" from "shall not" (look-alike duties)
```

`python -m lblkit.twosample A B [--tags-a tags.csv] [--mapping m.csv --align cca] [--polarity] [--step-down] [--base]`
does the same from the shell.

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
| `share_by` | `"clauses"` | `"text"` counts a concept's share by text length (clipped to the 10th-90th percentile), so split or merged clauses move it less; helped on NIST, not on the held-out clauses |
| `step_down` | off | flag the strongest concept, take it out, test again (BH stays over all concepts) |
| `peaks` | `"concepts"` | look for the missing clauses only inside flagged concepts, with a within-concept null; base: `"global"` |
| `align` | off | `"cca"`, `"procrustes"` or `"shift"`: a style map fitted on mapped pairs (needs `mapping=`) |
| `polarity` | off | multiply in a kernel on negation, prohibition, permission and obligation cues |
| `embed` | `"tfidf"` | `"lsa"` for a reduction, any callable `texts -> (n, d) array`, or `embeddings=(Za, Zb)` |
| `permutations` | 1000 | permutations for every test |

`gap_ledger(weighted=...)`: `"concept"` (default) weights each uncovered clause by how concentrated its
concept's misses are; `"witness"` is the scout card's version (it failed); `False` is plain BH.

## Plugging in an embedding model

Opt in with the extra; the base install is unchanged and stays on TF-IDF:

```bash
pip install "lblkit[embeddings]"     # adds sentence-transformers and PyTorch
```

```python
r = compare(eu, us, embed="sentence-transformers")                     # all-MiniLM-L6-v2, ~90 MB, offline after first download
r = compare(eu, us, embed="sentence-transformers:all-mpnet-base-v2", mapping=mapping, align="cca")
r = compare(eu, us, embed=my_encoder)                                  # any texts -> (n, d) callable
```

`python -m lblkit.twosample A B --embed sentence-transformers` does the same from the shell. Without the
extra, asking for a sentence encoder stops with an error that says what to install. Rows are
L2-normalised for you, and each model loads once per process. Not on the eval: see the docs page for
where we expect it to help and what it costs.

## Read this before you trust a rejection

The eval (`python -m eval.suite.twosample`, scores in `eval/scores/kernel_two_sample.json`, page
`docs/content/techniques/two-sample.md`) found:

- **Drafting style reads as content.** Paraphrase one half of a rulebook and the global test rejects every
  time, though nothing is missing. A rejection says "these differ", not "this is missing". The concept
  tests hold up much better, because they compare like with like.
- **The witness is a pointer, not a verdict.** At finding individual gap clauses it does no better than
  "how unlike is this clause's best match on the other side", and between EU and US texts it does worse.
- **Look-alikes hide gaps.** A dropped duty replaced by a clause with the same words and the opposite
  meaning is invisible to a plain bag-of-words kernel. `polarity=True` sees the ones worded with the usual
  cues; wording outside its word list (tier T4b) still hides them.
- **Aligning needs pairs, and mapped pairs that are also tested pull the sides together.** With `align`,
  read the concept test and the witness on unmapped clauses; the global p is conservative.

Hot loops are NumPy (`_kernel_*` in `core.py`), ready for a Rust port.
