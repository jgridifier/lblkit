# Provenance: us_paraphrase.md (17 CFR §§ 23.150-23.161, CFTC uncleared swap margin)

Date fetched: 2026-12-11 (WebFetch served cached copies of the LII pages; cache dates are noted per section).

## WARNING: no section is verbatim

The WebFetch tool would not return the regulation text verbatim. It enforces a 125-character limit on quotations and returned a paraphrase or structured summary for every section, even when asked for verbatim text. The same happened with the govinfo CFR PDF fallback (CFR-2020-title17-vol1-part23-subpartE.pdf). No shell fetch was used. The brief barred shell access to ecfr.gov and federalregister.gov, and barred looking for other hosts from the shell.

So us_paraphrase.md is a **reconstruction, not the regulation's own words**. It was built like this:

1. The paragraph structure, labels, headings, numbers, dates, thresholds, percentages and cross-references come from the LII fetch of each section, and they match the fetched structure.
2. The wording of each paragraph is the LII paraphrase, rewritten in CFR drafting style ("shall", "pursuant to", and so on). Where the paraphrase was compressed, it was expanded from the model's recall of the CFR text. That expanded wording was **not checked against a fetched source**. It may differ from the official text in word choice, and in a few places in content (see "Highest-risk passages" below).

Do not use this file as ground truth for exact-wording or quotation tests until it has been diffed against the official eCFR or govinfo text. Structure and paragraph alignment tests are reasonable. Semantic or clause-matching tests are usable, but treat the wording as approximate.

## Per-section record

| Section | URL used | LII cache date | Status |
|---|---|---|---|
| § 23.150 Scope | https://www.law.cornell.edu/cfr/text/17/23.150 | 2026-12-11 (live) | Paraphrased/reconstructed. Short section; structure (a), (b)(1)-(3) confirmed. |
| § 23.151 Definitions applicable to margin requirements | https://www.law.cornell.edu/cfr/text/17/23.151 | 2026-11-28 | Paraphrased/reconstructed. All 43 defined terms present, in order. The heading was confirmed as a direct quote. Fetch confirmed "Material swaps exposure" is one unnumbered paragraph. Long definitions ("Eligible master netting agreement", "Financial end user" (1)(i)-(xii), (2)(i)-(vi), "Margin affiliate", "Variation margin amount") were expanded from recall beyond the fetched summary. |
| § 23.152 Collection and posting of initial margin | https://www.law.cornell.edu/cfr/text/17/23.152 | 2026-11-25 | Paraphrased/reconstructed. Structure complete: (a)(1)-(2), (b)(1)-(3), (c)(1)-(2)(ii), (d)(1)-(2)(ii). |
| § 23.153 Collection and posting of variation margin | https://www.law.cornell.edu/cfr/text/17/23.153 | 2026-12-08 | Paraphrased/reconstructed. Structure complete: (a)-(e). LII source note: amended 86 FR 6857 (Jan. 25, 2021). |
| § 23.154 Calculation of initial margin | https://www.law.cornell.edu/cfr/text/17/23.154 | 2026-11-23 | Paraphrased/reconstructed. Structure complete, including (b)(2)(i)-(xv), (b)(3) [Reserved], (b)(5)(ii)(A)-(C) and (c)(2)(ii)(A)-(E). The table values (13 rows) come from the fetch. The formula in (c)(2)(ii) was rebuilt from the fetched description. |
| § 23.155 Calculation of variation margin | https://www.law.cornell.edu/cfr/text/17/23.155 | 2026-10-30 | Paraphrased/reconstructed, close to the fetched wording. Structure complete. |
| § 23.156 Forms of margin | https://www.law.cornell.edu/cfr/text/17/23.156 | 2026-11-16 | Paraphrased/reconstructed. Structure complete. The haircut table (14 rows) and percentages come from the fetch, but the row labels were reworded. LII lists an amendment at 91 FR 45162 (July 17, 2026), which is newer than the model's knowledge. The fetched summary showed no visible change, but the wording of any 2026-amended paragraph is unverified. |
| § 23.157 Custodial arrangements | https://www.law.cornell.edu/cfr/text/17/23.157 | 2026-10-15 | Paraphrased/reconstructed, close to the fetched wording (fetch quoted "legal, valid, binding, and enforceable agreement"). Structure complete. |
| § 23.158 Margin documentation | https://www.law.cornell.edu/cfr/text/17/23.158 | 2026-10-11 | Paraphrased/reconstructed. Structure complete. |
| § 23.159 Special rules for affiliates | https://www.law.cornell.edu/cfr/text/17/23.159 | 2026-11-14 | Paraphrased/reconstructed. Structure complete. Note: (c)(3) refers to "paragraph (c)(1)" for collected initial margin. The fetch said the source text has this cross-reference, which looks like an error in the official text (the collection rule is in (c)(2)). It is kept as fetched. |
| § 23.160 Cross-border application | https://www.law.cornell.edu/cfr/text/17/23.160 | 2026-12-09 | Paraphrased/reconstructed; **high reconstruction share**. The fetch gave a compressed summary. The full wording of (a)(1)-(10), (c)(2)(ii)(A)-(L), (c)(3)(i)-(iv) and (d)-(e) was expanded from recall. The fetch did not list (c)(3)(i)-(iv) as separate items; they were added from recall. LII source note: amended 89 FR 71810 (Sept. 4, 2024). The 2024 amendment wording, including paragraph (e) and the Market Participants Division delegation, is unverified. |
| § 23.161 Compliance dates | https://www.law.cornell.edu/cfr/text/17/23.161 | 2026-11-30 | Paraphrased/reconstructed. **Structure simplified.** The official (a)(1), (a)(3), (a)(4), (a)(5) and (a)(6) each have sub-paragraphs (i)-(iii) (the calculation and counting rules), but the fetch collapsed them. Here they are folded into one block per date, so the (i)-(iii) labels are missing. The dates and thresholds ($3T, $2.25T, $1.5T, $0.75T, $50B; VM March 1, 2017; final IM phase Sept 1, 2022) come from the fetch. |

Fallback source tried: https://www.govinfo.gov/content/pkg/CFR-2020-title17-vol1/pdf/CFR-2020-title17-vol1-part23-subpartE.pdf (from WebSearch). It was also paraphrased by the tool, and it is the 2020 edition, which predates the 2020-2024 amendments. It was not used for the text.

## Highest-risk passages (check first when verifying)

- § 23.151 "Material swaps exposure": the last sentence on excluded security-based swaps is reconstructed. The fetch said only "certain security-based swaps that qualify for exemptions or meet specified criteria under the Securities Exchange Act".
- § 23.151 "Minimum transfer amount": the $50,000 per separately-managed-account wording.
- § 23.156(a)(3)(i) lead-in sentence ("reflect the credit and foreign exchange risk") and the haircut table row labels.
- § 23.160 entire section, especially (b)(2)(ii)(B), (c)(2)-(3) and (e).
- § 23.161(a) sub-paragraphs (i)-(iii), which are missing as separate blocks.

## Counts

- Sections: 12 (§§ 23.150-23.161)
- Paragraph blocks (excluding the 12 headings): 404
- Characters in us_paraphrase.md: 86,357
