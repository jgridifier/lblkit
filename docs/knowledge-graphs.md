# Knowledge graphs and ontologies: what to reference, what to ignore

Status: research note, 2026-12-12. Scope: once a corpus is parsed into clauses,
tagged, and turned into a graph, which open graphs/ontologies should lblkit
reference — as identifier schemes, concept vocabularies, mapping formats, or
matching methods — instead of inventing its own.

Short version: there is no open knowledge graph that already contains
clause-level regulatory mappings we can lift. What exists is (1) identifier and
document-structure standards, (2) concept vocabularies for finance and law,
(3) a mapping interchange format, and (4) mature ontology-matching systems
whose evaluation culture (OAEI) is exactly the eval problem lblkit has.
Reference those; build only the clause graph and the methods on it.

## 1. Document structure and identifiers (adopt the vocabulary)

| Resource | What it is | Use in lblkit |
|---|---|---|
| **ELI** (European Legislation Identifier) + ELI ontology | URI scheme + OWL metadata model for legislation, FRBR work/expression/manifestation; maintained by EU Publications Office | Canonical ids for EU acts and their vintages (`data.europa.eu/eli/reg_del/2016/2251/oj`). Our vintage handling (adopted vs point-in-time vs consolidated) is exactly FRBR expression vs manifestation — name it that way |
| **CELLAR / CDM** (Publications Office Common Data Model) | RDF repository behind EUR-Lex, SPARQL endpoint, CDM ontology | Machine source for EU act metadata, amendment relations (`amends`, `consolidates`), EuroVoc subjects. Amendment edges are free redline/recovery supervision |
| **Akoma Ntoso / OASIS LegalDocML** | XML standard for legislative documents (article/paragraph/point hierarchy, FRBR ids) | The clause-hierarchy vocabulary: our `parent_label`/`heading_level` is a flat version of AKN structure. Reference AKN element names in the graph schema so exports are legible to legal-tech tooling; do not adopt the full XML |
| **LegalRuleML** (OASIS) | Rule interchange: deontic operators (obligation/permission/prohibition), defeasibility, temporal validity | Vocabulary for modality tags and conflict kinds. Our `obligation/permission/prohibition/relief` tags should map to LegalRuleML deontic types; defeasibility (exceptions, derogations) is the formal version of `conflict`/`direction` findings |
| **LKIF-Core** | OWL legal core ontology (norms, roles, actions) from ESTRELLA | Upper-ontology reference for actor/role/norm node types. Cite, don't import — it is unmaintained in practice |
| **schema.org Legislation** | Web vocabulary aligned with ELI | Only if publishing clause graphs on the web; skip otherwise |

## 2. Concept vocabularies (tag against these, don't invent concepts)

| Resource | What it is | Use in lblkit |
|---|---|---|
| **FIBO** (Financial Industry Business Ontology, EDM Council/OMG, MIT, OWL, quarterly releases) | ~2,400 classes: legal entities, contracts, instruments, derivatives, securities | The concept layer for finance corpora. Tag clauses to FIBO classes (counterparty, collateral, derivative contract…) instead of ad-hoc keyword concepts; shared FIBO nodes are what make two jurisdictions' graphs joinable. Import a slice (DER + FBC), never all of it; pin the release |
| **FINOS CDM** (Common Domain Model, ISDA/ISLA/ICMA, open source, Rune DSL) | Executable domain model of trade lifecycle events, legal agreements, collateral/margin processes | Process vocabulary: margin call, segregation, close-out as events with pre/post conditions. Useful where clauses describe procedures (timing, custody) rather than definitions. Heavier than FIBO; reference for event types only |
| **EuroVoc** (EU Publications Office, SKOS, CC0) | ~7,000-concept multilingual thesaurus used to index EU legislation | Subject tags for EU acts at document level; free from CELLAR metadata. Too coarse for clause tagging |
| **GLEIF LEI + relationship data** | Legal entity identifiers, Level 2 ownership graph, RDF, FIBO-linked | Entity nodes when a corpus names firms (recovery plans, resolution). Not needed for rule text |
| **NIST OSCAL / OLIR** | Control catalogs + informative-reference mappings between frameworks | Already a benchmark; OLIR is a source of further gold mappings in the same format |
| Wikidata / DBpedia / ConceptNet | General-purpose KGs | Skip. No regulatory clause semantics; entity linking noise exceeds value at our corpus sizes |

## 3. Mapping format (adopt)

**SSSOM** (Simple Standard for Sharing Ontological Mappings) is the interchange
format ontology matching converged on: each mapping carries subject, predicate,
object, justification, confidence, author. Our gold/predicted mappings should
export to SSSOM TSV with SKOS predicates, which also gives `direction` labels a
standard vocabulary:

- `skos:exactMatch` ≈ equivalent
- `skos:broadMatch` / `skos:narrowMatch` ≈ broader / narrower
- `skos:closeMatch` ≈ partial/alternation
- justification: `semapv:ManualMappingCuration` for gold (determination
  crosswalk), lexical/semantic similarity justifications for predictions

That makes lblkit outputs comparable with OAEI-style tooling and stops us
inventing a mapping schema.

## 4. Matching methods once the graph exists (the actual research surface)

Ontology matching is the same problem as gaps/retrieve at concept level, with
30 years of systems. Reference implementations, all open source:

- **LogMap** (Oxford, Apache-2.0): lexical index + structural extension +
  logic-based repair (finds mappings that create unsatisfiable classes and
  removes the weakest). The repair step is the analogue of our
  `cycle_inconsistency` / `weak_link` checks, done with a reasoner.
- **AgreementMakerLight (AML)**: lexical + structural matchers, background
  knowledge from external KGs.
- **BERTMap / DeepOnto** (Oxford): fine-tuned BERT over labels+context,
  with subsumption prediction (broader/narrower, not just equivalence).
- **OntoAligner**: library wrapping many matchers incl. LLM-based; good
  baseline harness.
- **OAEI** (Ontology Alignment Evaluation Initiative): annual benchmark
  campaign since 2004; reference alignments, precision/recall conventions,
  and the hard lesson that reference alignments are incomplete — the same
  caveat as our inferred clause-level gold.

What transfers to lblkit methods, in order of expected value:

1. **Shared concept nodes as join keys.** Clause → FIBO/concept → clause paths
   give candidate links that lexical retrieval misses when jurisdictions use
   different words for the same thing (own funds vs capital, institution vs
   covered swap entity). Score = path-weighted concept overlap; evaluate as
   an additional retrieve method against gold elements.
2. **Structural similarity.** Neighbourhood overlap in the clause graph
   (parents, cross-references, defined terms used) — the graph version of
   AML/LogMap structural extension. Cross-reference edges are especially
   informative: clauses that cite corresponding provisions tend to correspond.
3. **Repair / consistency.** Mappings that violate transitivity through a
   hub (Basel chapter, crosswalk element) or create modality/number
   conflicts get down-weighted — LogMap repair without the OWL reasoner,
   using our conflict checks as the inconsistency oracle.
4. **Subsumption/direction from graph asymmetry.** If A's concept/actor/
   threshold set is a strict subset of B's, predict narrower; this is
   BERTMap's subsumption task done with explicit features, and it feeds the
   existing `direction` component.
5. **Graph embeddings** (node2vec / GNN link prediction) only after 1–4:
   corpora are hundreds-to-thousands of clauses, so embeddings will mostly
   relearn concept overlap; keep as a baseline, not the headline.

## 5. Bank capital: the triangle is the graph

Bank capital rules are the second eval domain (added 2026-12-12) and they
have a structure margin rules lack: a hub. US Regulation Q (12 CFR 217, plus
OCC 12 CFR 3 and FDIC 12 CFR 324 — near-identical texts, a free
same-rule/different-drafter pair), EU CRR (Regulation 575/2013 as amended by
CRR2/CRR3), and the Basel Framework (CAP/RBC/CRE/MAR/OPE/LEV chapters) form a
triangle: each jurisdiction implements Basel, so EU↔US correspondence can be
scored directly and via Basel chapter nodes, and disagreement between the
direct and via-hub paths is a measurable finding (cycle inconsistency with a
real hub). There is no official EU↔US element crosswalk like the CFTC
determination, so gold is: Basel chapter assignment per unit (hand-labelled,
small) + known divergences (output floor, AOCI, leverage surcharge, SME
supporting factor, etc.) as conflict/direction truth.

Vintage warning, same as margin: EU CRR3 applied 1 Jan 2025 (market risk
deferred to 2027); the US Basel III endgame was re-proposed Mar 2026 and
final rules were announced 10 Dec 2026, so eCFR text pulled 2026-12-10 is
pre-final-rule. Label vintages, never mix silently.

## 6. What we build vs reference

Build: clause graph schema (nodes: document, unit, clause, defined term,
actor, concept, modality, crosswalk element; edges: contains, parent_of,
defines, references, tagged, mentions_actor, has_modality, in_element,
comparable_element), tagging, and the methods in §4.
Reference: ELI/AKN/LegalRuleML vocabulary, FIBO concept slice, SSSOM export,
OAEI evaluation conventions.
Ignore: general-purpose KGs, full OWL imports, triple stores — CSV/JSON graph
tables are enough until a method needs reasoning we can't do with joins.
