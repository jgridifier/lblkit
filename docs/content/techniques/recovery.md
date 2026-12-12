---
title: Recovery plans
kicker: technique · plan to plan, plan to requirements
order: 9
tool: lblkit recovery
answers: What changed between two versions of a recovery plan, and does it cover what the rules require?
status: partial
color: green
plugins:
dek: A recovery or resolution plan is long, is rewritten every year, and must cover a fixed list of required items. lblkit aligns two versions by section, reports what changed, and checks each version against a requirements catalogue.
---

<p><span class="status partial">partly tested</span> Scored only on an invented plan pair that was also used to build it, so the numbers below are in-sample.</p>

## The idea

[[fig recovery]]

1. **Align sections**, allowing for sections that were split, merged, renamed or moved.
2. **Compare sentences** inside matched sections; changed figures and triggers are reported on their own.
3. **Check coverage** of a requirements catalogue: for each required item, the best evidence clause in the plan and a confidence. Two catalogues ship with lblkit: EU BRRD items and the public section of a US 165(d) plan.

## How we know it works, and the caveat

[[evidence component=recovery metric=recall methods=lblkit_recovery,difflib_sentences]]

[[evidence component=recovery metric=false_alarms_per_10k_words methods=lblkit_recovery,difflib_sentences]]

Recall is high at every tier, but the plan pair is invented and was used while building the tool, so this says it does what it was built to do on that pair, not how it does on a real plan. False alarms rise when the text is noisy or reworded.

## Limits

- In-sample only. A real out-of-sample test needs a second, independent plan pair with known changes.
- Requirement coverage reads words; a plan that meets a requirement in very different language may be marked as weak coverage.

## Use it

```bash
lblkit recovery compare plan_2025.pdf plan_2026.pdf -r brrd -o out.json --report report.html
lblkit recovery catalogs        # list the built-in requirement catalogues
```
