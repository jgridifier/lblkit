---
title: Direction and conflict
kicker: technique · natural logic
order: 5
tool: lblkit gaps · direction, conflict
answers: Does the target say the same thing, less, more, or the opposite?
status: tested
color: red
plugins:
dek: Two clauses can share most of their words and still point in opposite directions. lblkit reads the duty words, negations, numbers and qualifiers in each and applies a small set of logic rules to label the relation.
---

## The idea

Similarity says "these two are about the same thing". It cannot say whether they agree. For that, lblkit reads the parts of a clause that carry the duty:

- **modality**: *shall*, *must*, *must not*, *may*, *is exempt*
- **negation**: *not*, *no*, *never*, *except*
- **numbers and limits**: *EUR 50 million*, *daily*, *at least quarterly*
- **qualifiers** that narrow scope: *with a financial end user*, *only where*

and then compares them with rules from natural logic, a way of reasoning about meaning directly on the words of a sentence, without turning it into formulas first.

[[fig natlog]]

## The seven relations

Natural logic sorts any pair of statements into one of seven relations. lblkit reports the ones a reviewer acts on:

| lblkit label | Means | Example |
|---|---|---|
| `equivalent` | same duty | "exchange variation margin daily" / "collect and post variation margin daily" |
| `narrower` | the target covers less | EU: all uncleared derivatives; US: swaps *with a financial end user* |
| `broader` | the target covers more | the reverse |
| `conflict` | opposite duties, or different values for the same quantity | "shall not reuse" / "may reuse" |
| `overlap`, `undetermined` | some of each, or not enough to say | |

On the toy example, Article 11(7) ("counterparties shall not reuse initial margin") against § 23.157(a) ("a custodian may rehypothecate or reuse initial margin") is flagged as a conflict: *must not* against *may* on the same action.

<details class="math" markdown="1">
<summary>The maths, if you want it</summary>

MacCartney and Manning's natural logic gives seven basic relations between statements x and y: equivalence (x ≡ y), forward entailment (x ⊏ y), reverse entailment (x ⊐ y), negation (x ^ y), alternation (x | y: cannot both be true), cover (x ‿ y: cannot both be false) and independence (x # y). An edit to a sentence (deleting a qualifier, swapping *must* for *may*, inserting *not*) has a relation of its own, and relations compose along a chain of edits by a fixed join table.

lblkit uses a reduced version: it aligns the modal and the action, treats dropped qualifiers as entailment in one direction, and maps negation and alternation on the same action to `conflict`. For NIST pairs, the labels translate to the OLIR relation names (`evidence.olir`).

</details>

## How we know it works

We take pairs of regulation paragraphs and edit them in known ways: flip a duty, drop a condition, add "not". At T4 the flips use other words, and we add traps that change words but keep the meaning. The held-out set (T5) uses a regulation that was never used to build the rules.

**Conflict:**

[[evidence component=conflict metric=balanced_acc methods=lblkit_natlog,lblkit_redline,keyword_regex]]

[[ref balanced]]

**False alarms on real links.** On EU–US links that the US regulator itself found comparable, any conflict flag is a false alarm:

[[evidence component=conflict metric=false_alarm methods=lblkit_natlog,keyword_regex datasets=cftc_clause]]

**Direction:**

[[evidence component=direction metric=accuracy methods=lblkit_natlog,length_ratio]]

What the charts say:

- **Conflicts are found well** at the base tier, [[num conflict cfpb_1005_pairs T0 lblkit_natlog balanced_acc]], and still at T4, [[num conflict cfpb_1005_pairs T4 lblkit_natlog balanced_acc]].
- **It does not cry wolf on real links**: [[num conflict cftc_clause T0 lblkit_natlog false_alarm]] false-alarm rate on comparable EU–US links, where a keyword rule flags [[num conflict cftc_clause T0 keyword_regex false_alarm]].
- **Direction is the weak spot.** Accuracy is [[num direction cfpb_1005_pairs T0 lblkit_natlog accuracy]] at the base tier and [[num direction cfpb_1005_pairs T4 lblkit_natlog accuracy]] when edits are worded differently. It rarely labels a target "broader".

## Limits

- Rules, not a model: it knows the duty words in its list. A clause that flips meaning through a word it does not know is missed.
- Direction needs the qualifiers to be spelled out. Implicit scope ("covered entities" defined elsewhere) is invisible to it.
- Conflicts on numbers need the same unit and quantity on both sides.

## Use it

```python
result = audit("eu.md", "us.md", "mapping.csv", direction="all")   # a label for every link
result.link_table.select("source_id", "target_id", "direction", "conflicts")
```
