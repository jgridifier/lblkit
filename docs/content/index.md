---
title: lblkit
kicker: line-by-line checks for one document mapped onto another
dek: You already have a mapping between two documents, made by people, a model or an agent. lblkit checks it, finds what it misses, and says how sure each answer is, with tests behind every number.
---

<p class="hero-logo"><img src="assets/icons/favicon.svg" alt="lblkit logo: clauses linked across two columns, one link flagged red, one clause with no partner in amber" width="112" height="112"></p>

[[ticker]]

## The problem in one picture

Two rulebooks say similar things in different words. Someone has drawn links between their clauses. Some links are right, some are wrong but look right, and some clauses have no partner at all. Reading every pair by hand is slow, and an agent that reads them for you gives you answers without saying how much to trust them.

[[fig problem]]

lblkit is a toolkit for that middle layer. It does not draw the mapping for you. It takes a mapping that mostly exists and asks three questions of it:

- **Is each link right?** It scores every link for how likely it is to be wrong, including look-alike links that share words but not meaning.
- **What is missing?** It flags clauses with no real partner, with a stated false-alarm rate.
- **Did the meaning change?** It spots a "shall" that became "may", a number that moved, or a scope that got narrower.

## Where to start

<div class="mgrid" markdown="1">
<article class="card teal" markdown="1">
<div class="kicker">the big picture</div>
### [Where it fits](workflow.html)
The whole workflow from two documents to a reviewed mapping, which steps lblkit does, and a worked example you can follow line by line.
</article>
<article class="card blue" markdown="1">
<div class="kicker">uses</div>
### [Applications](applications.html)
Any job that maps one body of text onto another: rule to rule, policy to rule, controls to controls, one version to the next.
</article>
<article class="card green" markdown="1">
<div class="kicker">deep dives</div>
### [Techniques](techniques/index.html)
One page per technique: the intuition, a picture, the maths folded away, what we tested and where it breaks.
</article>
<article class="card red" markdown="1">
<div class="kicker">evidence</div>
### [How we test](testing.html)
Six tiers of harder and harder cases, intervals on every number, chance shown next to every score, and gates set to be hard to pass.
</article>
</div>

## Try it

```bash
pip install -e ".[docs]"      # from a clone, until the first release
lblkit gaps examples/toy/eu.md examples/toy/us.md examples/toy/mapping.csv --table
```

```python
from lblkit.gaps import audit

result = audit("examples/toy/eu.md", "examples/toy/us.md", "examples/toy/mapping.csv")
print(result.summary)
print(result.to_frame().select("severity", "kind", "score", "source", "target", "reason"))
result.to_json()      # the same findings in the shared JSON schema, for agents
```

The toy files are a short invented paraphrase of EU and US margin rules, small enough to read in a minute. [Where it fits](workflow.html) walks through what the audit says about them.
