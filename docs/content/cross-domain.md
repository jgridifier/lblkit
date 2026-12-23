---
title: The cross-domain benchmark
kicker: evidence
dek: Six new corpus pairs from cyber security, industrial control systems and contracting, each with an answer key someone else published. None of them was used to build or tune a method, so this is the closest thing we have to how lblkit will do on a corpus pair you bring.
---

## Why a second benchmark

The first benchmarks were good for building methods and too easy to prove anything with. NIST 800-171 is written from 800-53, so the right link is usually the most similar clause. The EU–CFTC texts are paraphrases. And the hard tiers were breakages we made ourselves, on the same pairs the methods were tuned on.

So this benchmark changes three things at once:

- **New domains.** Attack techniques against security controls, attacks on plant control systems against their mitigations, defence contracting rules against the base federal rules, and contract clauses against a lawyer's review checklist.
- **Answer keys written by someone else.** MITRE, the DFARS's own numbering rule and The Atticus Project's lawyers, not us.
- **Real hard cases.** Clauses the publisher says have no counterpart, and links experts published and later took back, next to the usual tiers.

[[fig xdomain-pairs]]

**Which code these numbers come from.** The scores on this page were run on Dec 20, 2026. A quick rerun (1 seed) on Dec 23 code, in `benchmarks/cross_domain/results_quick/`, gave identical finding and link-checking scores on all six pairs. Only the gap test moved, after the gap changes merged since: ATT&CK → 800-53 real gaps rose from 0.49 to 0.83 and contract clauses from 0.53 to 0.71, while the industrial pair fell from 0.69 to 0.48 and the CVE pair from 0.52 to 0.46. Treat the gap rows below as the Dec 20 version.

The full list of documents, licences and pinned commits is in `benchmarks/cross_domain/SOURCES.md`.

## The short answer

On the familiar pairs, today's defaults look close to perfect. On the new pairs they hold up for random wrong links, drop sharply for finding the right target, and fail on look-alike wrong links and on real gaps.

[[chart xdomain-drop]]

Each dot is today's default method on the base tier (T0), with its 95% interval. Grey ticks are a random guess.

- **Finding the right target** falls from [[num retrieve nist T0 tfidf_word hit@3]] on NIST to [[xnum retrieve attack_nist T0 tfidf_word hit@3]] on ATT&CK → 800-53 and [[xnum retrieve kev_attack T0 tfidf_word hit@3]] on CVE → ATT&CK.
- **Flagging random wrong links** mostly holds: [[xnum verify attack_nist T0 lblkit_weak+context auc variant="random wrong target"]] on ATT&CK → 800-53, [[xnum verify dfars_far_hard T0 lblkit_weak+context auc variant="random wrong target"]] on DFARS → FAR without titles.
- **Telling a real gap from a missing link** is close to a coin on most new pairs.

## Hard tiers on real documents

The same tiers as the main suite (T0 to T4), now on documents nobody tuned on. The look-alike tier (T4) is the one that breaks: a link swapped to the most similar wrong target scores as *more* right than the real links, on every new pair.

[[chart xdomain-tiers]]

| pair | random wrong link (T0) | look-alike wrong link (T4) |
|---|---|---|
| ATT&CK → 800-53 | [[xnum verify attack_nist T0 lblkit_weak+context auc variant="random wrong target"]] | [[xnum verify attack_nist T4 lblkit_weak+context auc variant="most similar wrong target"]] |
| ICS attacks → mitigations | [[xnum verify ics_mitigation T0 lblkit_weak+context auc variant="random wrong target"]] | [[xnum verify ics_mitigation T4 lblkit_weak+context auc variant="most similar wrong target"]] |
| DFARS → FAR, no titles | [[xnum verify dfars_far_hard T0 lblkit_weak+context auc variant="random wrong target"]] | [[xnum verify dfars_far_hard T4 lblkit_weak+context auc variant="most similar wrong target"]] |
| contract clauses → checklist | [[xnum verify cuad T0 lblkit_weak+context auc variant="random wrong target"]] | [[xnum verify cuad T4 lblkit_weak+context auc variant="most similar wrong target"]] |

[[ref auc]]

## Real hard cases, not ones we made

**Real gaps (R1).** MITRE's mappers marked 96 ATT&CK techniques as having no 800-53 control that mitigates them, and 6 ICS techniques as having no effective mitigation. The DFARS numbers its defence-only sections 70 and up, which by its own rule have no FAR counterpart. We mix these with linked sources whose links we hide, and ask lblkit which are the real gaps.

| pair | gap vs missing link (AUC) |
|---|---|
| ATT&CK → 800-53 | [[xnum uncovered attack_nist R1 lblkit_conformal auc]] |
| ICS attacks → mitigations | [[xnum uncovered ics_mitigation R1 lblkit_conformal auc]] |
| DFARS → FAR, no titles | [[xnum uncovered dfars_far_hard R1 lblkit_conformal auc]] |

**Retracted links (R2).** MITRE's mapping team published ATT&CK → 800-53 mappings for several ATT&CK releases. Links they published and later removed are mistakes real experts made and then fixed. We put them back and ask whether lblkit ranks them as more likely wrong.

- All 101 retracted links: [[xnum verify attack_nist R2 lblkit_weak+context auc variant="all retracted links"]].
- The 23 removed one at a time (leaving out two bulk removals that look like a scope decision): [[xnum verify attack_nist R2 lblkit_weak+context auc variant="retracted one by one (CA-8, SR-6 bulk removals left out)"]].

## Every method against today's default

The same two tests for every wrong-link checker in lblkit: the look-alike tier, and the real retracted links. Amber is today's default; the dashed line is a coin.

[[chart xdomain-methods]]

## Calibration does not travel

A probability that a link is wrong is only useful if it means the same thing on your documents. Fitted on NIST and used on the new pairs, Venn–Abers is badly off. The label-free decoy method, which never sees a label from the pair it scores, does much better, though not yet well enough to trust as a probability.

[[chart xdomain-calib]]

[[ref ece]]

## What this tells us

- The defaults lean on wording. Where the right target is worded like the source (NIST, DFARS with titles), they look excellent; where it is not (ATT&CK, CVE titles, contract clauses), they drop.
- The look-alike failure is general, not an EU–CFTC quirk. Inside today's default, one ingredient does hold up: the mapping-neighbourhood score on its own (personalised PageRank over the mapping) beats the default on every look-alike cell we ran. How the default combines it with wording is what fails, which makes the combination the first thing to fix.
- On 16 of the 24 look-alike cells, a random score does better than today's default, with intervals that do not overlap. The default is not just weak there, it points the wrong way.
- Two experimental checkers do not scale yet. The sheaf check and OT on the mapping graph ran past the time budget on the larger pairs (over an hour each on ATT&CK → 800-53, the CVE pair and DFARS), so the leaderboard scores them on the pairs they finished and lists the rest as over budget.
- Real gaps are the weakest spot. The conformal gap test makes few or no "likely gap" calls on most new pairs, so its false-discovery control holds by saying very little.
- **Caveat on T4.** The look-alike is chosen as the most similar wrong target under word TF-IDF, the default's own similarity. A checker built on a different similarity (BM25, character n-grams) gets an edge here that it would not get against a look-alike chosen its way. The real retracted links (R2) have no such bias.

## Run it yourself

One command fetches the pinned sources, runs every pair in parallel and writes the leaderboard (`benchmarks/cross_domain/results/leaderboard.html`): each method's mean score per tier group, with a 95% interval, cells won and lost against today's default, and how long each method took.

```bash
python benchmarks/cross_domain/suite.py --quick    # 1 seed, shared tiers only: about 30 minutes on 4 cores
python benchmarks/cross_domain/suite.py            # 3 seeds, every registered method
```

Run time is part of the result: a method that cannot finish a pair within the per-job budget is listed as over budget, not left out.
