---
title: Redline
kicker: technique · version to version
order: 8
tool: lblkit redline
answers: What changed in meaning between two versions of the same text?
status: tested
color: amber
plugins:
dek: A text diff shows every changed word. A redline that matters shows the changes a reviewer acts on: a duty that became a permission, a threshold that moved, a carve-out that narrowed scope, even when paragraphs were renumbered or moved.
---

## The idea

First line the two versions up by content, not by number, so a paragraph that moved is compared with its real self. Then, for each pair, look for the kinds of change that alter what the text requires.

[[fig redline]]

| Kind | Example |
|---|---|
| `deontic_shift` | *shall* became *may* (weakened), *may* became *shall* (strengthened) |
| `negation_change` | a "not" added or removed |
| numbers and dates | $10 billion became $50 billion; 30 days became 45 |
| scope | a new carve-out or condition |
| definitions | a defined term added, removed or changed |
| moved, added, deleted | structure changes, kept apart from meaning changes |

In a mapping workflow this is the "keep current" step: when either document is amended, the redline tells you which links to recheck.

## How we know it works

Three sets: planted edits on Regulation E (we know exactly what changed), eleven real amendments to Regulation E (truth is every paragraph whose text changed in the official XML), and planted edits on Regulation B, held out.

[[evidence component=redline metric=recall methods=lblkit_redline,difflib_paragraphs]]

[[evidence component=redline metric=spurious_per_100 methods=lblkit_redline,difflib_paragraphs]]

What the charts say:

- **It finds planted changes**: [[num redline "cfpb_1005 (2018-01305.xml)" T0 lblkit_redline recall]] at the base tier and [[num redline "cfpb_1005 (2018-01305.xml)" T4 lblkit_redline recall]] when edits are worded differently.
- **It carries over** to the held-out regulation: [[num redline "cfpb_1002 (2017-20417_20220101.xml)" T5 lblkit_redline recall]].
- **OCR noise makes it noisy.** On scanned-looking text it reports spurious changes; the second chart shows how many per 100 paragraphs. Clean text in, clean redline out.

## Limits

- Meaning changes are found by rules on duty words, negation and numbers. A change of meaning through ordinary words ("all" to "most") is reported as a text change, not a meaning change.
- Severity is the tool's judgement of materiality, not a legal opinion.

## Use it

```python
from lblkit.redline import compare

res = compare("rule_2024.pdf", "rule_2025.pdf")
res.changes(min_score=0.5)        # Polars: kind, severity, old_path, new_path, summary, confidence
res.write_docx("redline.docx")    # real tracked changes for Word
```
