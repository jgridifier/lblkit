# Documents used, and where they came from

`build.py` fetches everything below from public GitHub repositories at pinned commits, so a
rebuild gives the same corpora. No document text is committed to this repo; `data/` is ignored.

## The new cross-domain pairs (held out: no lblkit method was built or tuned on them)

| pair | source side | target side | answer key | licence of the text |
|---|---|---|---|---|
| `attack_nist` | MITRE ATT&CK Enterprise v16.1 techniques (565 the mapping reviewed) | NIST SP 800-53 Rev 5 base controls (300) | MITRE CTID Mappings Explorer, ATT&CK 16.1 to 800-53 rev5, "mitigates" (5,263 links) | ATT&CK: MITRE licence (free use, keep MITRE's notice). 800-53: US government work. CTID mappings: Apache-2.0 |
| `kev_attack` | CISA Known Exploited Vulnerabilities, title line only (419 CVEs) | ATT&CK Enterprise v16.1 techniques (656) | CTID KEV mappings, 28 Jul 2025 (1,177 links: exploitation technique, primary and secondary impact) | KEV titles via CTID (Apache-2.0); ATT&CK as above |
| `ics_mitigation` | MITRE ATT&CK for ICS v16.1 techniques: attacks on industrial control systems such as PLCs, safety instrumented systems and operator screens (76 with links, 6 without) | ATT&CK for ICS mitigations (51) | MITRE's own "mitigates" relationships in the ICS STIX bundle (325 links) | MITRE licence, as above |
| `dfars_far` | DFARS sections, defence contracting rules (1,625) | FAR sections, the base federal contracting rules (2,965) | the DFARS numbering rule: DFARS 2xx.yyy supplements FAR xx.yyy (462 links) | US government works |
| `dfars_far_hard` | the same, with titles, section numbers and "FAR x.y" citations removed | the same, likewise | the same | the same |
| `cuad` | 907 clauses from CUAD v1 (510 commercial contracts filed on EDGAR), sampled up to 25 per category | the 37 clause categories of the CUAD review checklist | The Atticus Project's lawyer labels (1,206 links) | CC BY 4.0 (The Atticus Project) |

Extra truth the publishers give, used for the real tiers:

- **Real gaps.** 6 ICS techniques whose only listed mitigation is MITRE's "Mitigation Limited or
  Not Effective" (MITRE's own statement that nothing in the catalogue stops them). 96 ATT&CK techniques that CTID reviewed and marked `non_mappable` (no 800-53
  control mitigates them). 1,163 DFARS sections numbered 70 and up, which by the DFARS's own
  convention have no FAR counterpart. The DFARS rule is about numbering, so a DoD-unique section
  can still touch a FAR topic; read that row with this in mind.
- **Retracted links.** 101 links CTID published for ATT&CK 10.1, 12.1 or 14.1 and removed by 16.1,
  on techniques that are still mapped. 78 of them are two bulk removals (CA-8 penetration testing,
  SR-6 supplier assessments) that look like a scope decision, not a fix; the board also shows the
  23 one-by-one removals on their own.

Pinned sources:

| repo | ref | commit |
|---|---|---|
| github.com/mitre/cti | tag ATT&CK-v16.1 | ad6a981787e48f68f2a076f0ab2d91b9757b5587 |
| github.com/center-for-threat-informed-defense/mappings-explorer | main | c533ebed8f31549b1016c8f7de55e3051b70c7f5 |
| github.com/GSA/GSA-Acquisition-FAR | main (FAC 2025-06) | da52ccbbe114e1f031a7f4c59195c508dbfa485f |
| github.com/GSA/GSA-Acquisition-DFARS | main | 7e609f791af9cc6d8e7d75a7b05c83b1f62c0cb8 |
| github.com/TheAtticusProject/cuad | main | 67faa0e6023b04fcaae6cc09497ab00e5d63a2a2 |
| github.com/usnistgov/oscal-content | main (via `nist_171_53/prepare.py`) | as downloaded; SHA-256 in provenance.json |

## Documents the earlier benchmarks use (for comparison)

1. **NIST SP 800-171 Rev 3 to SP 800-53 Rev 5** (`benchmarks/nist_171_53`): NIST's OSCAL catalogs
   and NIST's own 157 source-control links. Official text, but 800-171 is written from 800-53, so
   the wording is close: the easy case.
2. **EU margin RTS 2016/2251 to CFTC 17 CFR 23.150-161** (`benchmarks/cftc_eu_margin`): close
   paraphrases from legislation.gov.uk and Cornell LII, not the official wording; parts of the US
   side were reconstructed. Answer key from the CFTC's 2017 comparability determination, partly
   assigned by article title.
3. **CFPB regulation histories** (`benchmarks/redline`): Reg B, C, E, X (12 CFR 1002, 1003, 1005,
   1024) and planted edits on Reg E and Reg Z, from github.com/cfpb/regulations-xml.
4. **Capital One resolution plans** (`eval/recovery/real`, local only, never committed).
5. **Invented material**: an EU-style recovery plan (v1 to v2), two frozen sets of reworded plan
   sentences, a toy US/EU example, and the perturbation tiers built from items 1 and 2.

## Not included, and why

- **Heavy-equipment manuals** (Army technical manuals, OEM service manuals): no public set comes
  with an answer key linking them to anything, and OEM manuals are copyrighted.
- **MSHA 30 CFR 56 vs 57** (surface vs underground mines, heavy equipment): the parallel numbering
  would give a real answer key and real gaps, but ecfr.gov and govinfo.gov are not reachable from
  the build environment. `build.py` is the place to add it.
- **ATT&CK to CIS Controls, ISO 27001, CSA CCM**: CTID has the mappings, but the control texts are
  copyrighted.
