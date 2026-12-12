---
title: Applications
kicker: where the same checks apply
dek: lblkit works on any pair of text collections where clauses on one side should be covered by clauses on the other. The checks do not care whether the text is law, policy, controls or code comments.
---

## The general shape

Every application below has the same three inputs and asks the same three questions.

| Input | Example |
|---|---|
| A **source**: what must be covered | the EU rule, your internal policy, a control framework |
| A **target**: what should cover it | the US rule, the regulation, the stricter framework, your codebase |
| A **mapping**: links someone already drew | an official crosswalk, a consultant's spreadsheet, an agent's output |

The questions are always: is each link right, what has no partner, and does the meaning match. If your problem fits that table, the techniques here apply to it.

## Rule to rule, across jurisdictions

**Example:** the EU margin rules for uncleared derivatives against the US rules for uncleared swaps, line by line.

The two texts were written to reach similar outcomes, so most clauses have a partner, but the wording differs ("counterparty" against "covered swap entity", "derivative" against "swap") and some obligations exist on one side only. This is where look-alike wrong links are most common, because both texts use the same vocabulary for different duties.

What helps most: [wrong-link scoring with mapping context](techniques/wrong-links.html), [conflict and direction](techniques/direction-and-conflict.html), [gap finding](techniques/gaps.html).

Tested on: a paraphrased EU–US margin benchmark (the texts are close paraphrases, not the official wording) with links taken from a published comparability determination.

## Control framework to control framework

**Example:** NIST SP 800-171 controls mapped onto NIST SP 800-53, using NIST's own published links.

Here the mapping is official and nearly complete, which makes it a good yardstick: we can delete links on purpose and check whether lblkit notices, and plant wrong links and check whether it flags them.

What helps most: [finding candidates](techniques/finding-candidates.html), [wrong links](techniques/wrong-links.html), [gaps](techniques/gaps.html).

Tested on: the official 800-171 r3 to 800-53 r5 links.

## Internal policy to regulation

**Example:** a firm's written policies checked against the rules they are meant to implement.

The policy usually covers most of the rule in its own words, and the risk is the clause that was quietly left out or watered down. Partial coverage matters here: a policy can mention the topic and still drop a condition.

What helps most: [gaps](techniques/gaps.html), [partial coverage](techniques/partial-coverage.html), [direction](techniques/direction-and-conflict.html) ("narrower" is the warning sign).

Tested on: not yet on the eval board as its own dataset; the same components are tested on the rule-to-rule sets.

## Code and configuration to policy

**Example:** comments, docstrings, config files or test names mapped to the policy requirements they implement.

Code says things in very few words, so word overlap is thin and the built-in similarities, which read words, will struggle. This is the case for plugging in an embedding model as a [similarity plug-in](methods/index.html). The gap and calibration machinery stays the same.

Tested on: not yet. Treat results here as untested until a dataset is added.

## One version to the next

**Example:** the 2023 and 2024 versions of the same rule, or the same plan.

This is a mapping too: each old paragraph maps to its new self. [Redline](techniques/redline.html) finds what changed in meaning, not only in text, so you know which links in every other mapping need rechecking.

Tested on: real amendments to Regulation E, planted edits, and a held-out regulation (Regulation B).

## Recovery and resolution plans

**Example:** a bank's recovery plan compared year on year, and checked against a list of required sections.

[Recovery](techniques/recovery.html) aligns the two plans by section, flags changed figures and triggers, and checks the newer plan against a requirements catalogue (an EU list and a public US list ship with lblkit).

Tested on: an invented plan pair only, scored in-sample, so its numbers are not an out-of-sample estimate.

## What carries over and what does not

- **Carries over:** the checks themselves, the false-alarm control on gaps, the conflict rules, and the eval harness. None of them is tied to one subject.
- **Does not carry over:** calibration. Probabilities fitted on one pair of documents are badly off on another. See [calibration](techniques/calibration.html) for the numbers and what we are doing about it.
- **Depends on the text:** anything built on word overlap. Very short text (code) or heavily reworded text needs a meaning-based similarity plugged in.
