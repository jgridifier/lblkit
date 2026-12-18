---
title: Where it fits
kicker: the big picture
dek: lblkit is the checking layer between "we have a draft mapping" and "we trust this mapping". Here is the whole workflow, what each tool does in it, and one small example run end to end.
---

## The workflow

Any line-by-line comparison goes through the same six steps, whether a person, a script or an agent does the work. lblkit does the teal steps. The blue steps are yours: you bring the documents and the first draft of the links, and you make the final calls.

[[fig pipeline]]

| Step | What happens | lblkit tool |
|---|---|---|
| 1. Split | Turn each document into numbered clauses with stable ids, like `eu:Article 11(3)` | `lblkit split` (PDF, DOCX, HTML, text or a clause table) |
| 2. Link | Draft the links: by hand, from an official crosswalk, or by an agent | yours; lblkit's similarity plug-ins rank candidate targets, and the audit suggests them for clauses with no link |
| 3. Audit | Score every link for being wrong, flag missing partners, check direction and conflicts | `lblkit gaps` / `audit()` |
| 4. Score | Turn raw scores into probabilities with honest error ranges | `venn_abers` calibrator |
| 5. Review | A person reads the findings, worst first, and accepts or fixes them | your tool of choice; lblkit writes CSV, JSON and Markdown |
| 6. Keep current | When either document changes, find what moved so only those links are rechecked | `lblkit redline`, `lblkit recovery` |

Working inside an agent that holds one pair of passages or a quote, not whole documents? See [Using lblkit inside an agent](drop-in.html) for the pair calls, quote lookup and reasons-only output.

## Why a toolkit and not another agent

An agent that reads both documents can draft links well. What it cannot do on its own is tell you which of its links to doubt, or prove that it did not skip anything. lblkit is built to sit next to an agent and do exactly that, with methods whose error rates we measure.

[[fig agent-vs-kit]]

## A worked example

The toy files have 9 EU clauses, 7 US clauses and 7 drafted links. Here are the inputs, short enough to hold in your head:

[[fig toy-map]]

Running `audit` on them gives the findings below. Every row comes from the code at the time this page was built.

[[fig toy-findings]]

Reading the table top to bottom:

- **A wrong link that looks fine.** Article 11(8) is about portfolio reconciliation, but it was linked to swap data reporting. The two share the word "counterparties" and little else. A better partner, § 23.502(a), exists and scores higher. lblkit flags the link and names the better target.
- **A conflict.** Article 11(7) says counterparties *must not* reuse initial margin. Its partner, § 23.157(a), says a custodian *may* reuse it. The words overlap a lot; the meaning points the other way. That is a conflict, not a match.
- **Clauses with no partner.** Articles 11(6) and 11(9) (the intragroup exemption and portfolio compression) have nothing on the US side here. lblkit flags them, but says plainly that with only six known matches to learn from it cannot be very sure.

Where does the weak-link score come from? It is three pieces added up. This chart splits each link's score into them:

[[chart toy-weak]]

- **chance**: how likely a link this similar is to be wrong, judged against the other links in the same mapping.
- **rank**: how far down the list of possible targets the chosen one sits. A link to the 6th best match is suspicious.
- **missing**: how much of the source clause's content words are absent from the target.

The [wrong links](techniques/wrong-links.html) page explains each piece and how we tested the mix.

## What each tool helps with

[[techniques-grid]]
