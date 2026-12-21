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
| `condition_changed` | *at least* became *at most*, *before* became *after*, *if* became *unless*, *and* became *or* |
| `party_changed` | the same words, but the parties swapped places: who must do what to whom changed |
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

## Meaning changes with no duty word

A redline that looks only for *shall*, *not* and numbers misses edits that flip a rule with ordinary words. "Apply at least the haircuts in Table 1" becoming "apply at most" is a one-word change with the opposite meaning, and before this release it came out as a low-severity rewording.

Two checks catch these:

- **Flipped conditions.** Words are grouped by what they mean: lower bounds (at least, not less than, minimum) against upper bounds (at most, no more than, maximum), before against after, if against unless. A change is reported when one group's phrase is replaced by its opposite around the edit, and when a single "and" becomes "or" or the reverse.
- **Swapped parties.** When an edit keeps exactly the same words but moves them, and the moved words are not just the items of one list ("A and B" to "B and A"), the parties swapped places: "transferred to the posting counterparty if the collecting counterparty defaults" now protects the other side.

### What's ours

- **Opposite pairs, not trigger words.** The bound, time and condition lists pair each phrase with its opposite, so adding "at least" to a clause is not a flip but replacing it with "at most" is.
- **The bag-of-words test for parties.** Same multiset of words, different order, and not a list reorder: that combination is cheap to test and almost never fires on ordinary amendments.

### How we know

Held-out domain: the planted-edit benchmark's edits plus five new kinds, put into the EU margin RTS and the CFTC margin rule (texts the rules were never written on), seeds 7 to 9 (`python -m eval.suite.redline_heldout`). Seed 1 was used while writing the checks.

| edit | flagged as material before | after |
|---|---|---|
| bound flipped (at least to at most) | 0 of 23 | 23 of 23 |
| before and after swapped | 2 of 35 | 33 of 35 |
| one "and" to "or", or back | 4 of 48 | 48 of 48 |
| two parties swapped | 3 of 14 | 11 of 14 |
| if to unless | 27 of 27 | 27 of 27 |
| editorial and neutral rewording overstated | 0 of 74 | 0 of 74 |
| material findings where nothing was planted | 0 | 0 |

On the 33 real CFPB amendments the paragraph-level precision and recall are unchanged (0.992 and 0.991). Of 4,291 findings, 3 now carry the new kinds, and reading them, all three are real meaning changes: one moved a 60-day clock from "prior to" an event to "after" it.

## Limits

- Meaning changes are found by rules on duty words, negation, numbers, opposite pairs and word order. A change of meaning through other ordinary words ("all" to "most", "promptly" to "eventually") is still reported as a text change, not a meaning change.
- A party swap where the edit also changes other words (one party renamed while the roles swap) is not caught: the words are no longer the same.
- Severity is the tool's judgement of materiality, not a legal opinion.

## Use it

```python
from lblkit.redline import compare

res = compare("rule_2024.pdf", "rule_2025.pdf")
res.changes(min_score=0.5)        # Polars: kind, severity, old_path, new_path, summary, confidence
res.write_docx("redline.docx")    # real tracked changes for Word
```
