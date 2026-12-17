---
title: Using lblkit inside an agent
kicker: drop-in calls
dek: An agent rarely holds two whole documents. It holds one pair of passages, or a quote it was shown, and it needs an answer it can repeat to a person. These calls take exactly that and give back reasons, not scores.
---

## What's ours

- **Pair calls with a portable vocabulary.** Natural-logic checks need to know which words are rare. With two passages there is nothing to count, so lblkit ships a fixed default and a `Background` lexicon: document frequencies only, saved as a small JSON file. A team can build one from its own corpus and share it without sharing a word of the text.
- **Quote lookup that refuses to guess.** A quoted passage is found by exact match, then a normalized match that survives curly quotes, dashes and line-break hyphens, then ellipsis pieces in order, then a fuzzy word-window match. Every hit carries the matched span and a confidence. When two clauses match equally well, the result says so and lists both instead of picking one.
- **Reasons-only output that is safe to quote.** `output="reasons"` strips scores, intervals and calibrated probabilities from every result, and also scrubs statistics out of the reason sentences themselves, while keeping facts from the text such as "10 days".

## One pair at a time

```python
import lblkit

lblkit.natlog.compare(
    "Collateral must be posted within 2 days.",
    "Collateral must be posted within 10 days.",
    output="reasons",
)
# {'verdict': 'conflict', 'olir': 'intersects with',
#  'reasons': ['collateral, posted: source 2 day, target 10 day'], ...}
```

The verdict is one of `equivalent`, `narrower`, `broader`, `overlap`, `conflict` or `undetermined`, with the matching NIST OLIR relation word. `missing` and `extra` list the key words one side has and the other lacks.

For two lists of clauses, such as two versions of the same section, `redline.compare` takes plain lists (ids become `old:1`, `old:2` and so on) or dicts of `{clause id: text}`:

```python
from lblkit.redline import compare

res = compare(["Margin is due daily.", "Notice is given in writing."],
              ["Margin is due weekly.", "Notice is given in writing."])
res.to_dict(output="reasons")
```

From the command line, `@file` reads a passage from a file:

```bash
lblkit pair natlog "Parties must exchange margin." "Parties may exchange margin." --reasons-only
lblkit pair redline old.txt new.txt --reasons-only
```

To share a vocabulary instead of the default, build it once and pass it to every call:

```python
from lblkit.lexicon import Background

Background.from_texts(my_clauses).save("background.json")   # frequencies only, no text
lblkit.natlog.compare(a, b, background="background.json")
```

## From a quote to a clause

When a link is written as `(source clause, quoted passage)`, `quotes.locate` finds the clause the quote came from:

```python
from lblkit.quotes import locate

m = locate("posted within two days", target_corpus)
m.clause_id, m.method, m.confidence, (m.start, m.end), m.ambiguous
```

A quote that runs across two neighbouring clauses returns both in `clause_ids`. For a whole table of quote links, `quotes.resolve(links, target)` adds `target_id`, the method, the span and a reason per row, and `quotes.to_mapping` turns the found ones into an ordinary mapping. The audit does this by itself: give `audit()` a mapping with a quote column (`quote`, `quote_text`, `evidence_text`, `excerpt` and similar) and no `target_id`, and it resolves the quotes first, warns about any it could not place, and keeps the lookup in `result.quote_table`.

```bash
lblkit quotes links.csv us.md -o resolved.csv           # quote -> clause, with spans
lblkit quotes links.csv us.md --mapping -o mapping.csv  # ready for lblkit gaps
```

## Reasons without scores

Every result object takes `output="reasons"` in `to_dict`, `to_json`, `write` and `to_frame`, and every command takes `--reasons-only`. In that mode a finding keeps its kind, label, severity, the clauses it is about and a plain reason; scores, confidence intervals, calibrated probabilities and run metrics are left out. `Result.validate()` accepts both shapes.

## Limits

- The pair call has no corpus to learn from, so rare-word weights come from the default or your `Background`. Verdicts on very short passages (a few words) are often `undetermined`, which is the honest answer.
- Fuzzy quote matching is tuned to accept paraphrase-level differences at confidence 0.7. Lower `min_confidence` only if a person reviews the matches.
- Reasons-only output is for passing answers on. Keep the full output when you need to rank, threshold or calibrate.
