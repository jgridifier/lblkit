---
title: Any corpus
kicker: readers · the corpus graph
dek: lblkit started on regulation text. The same checks now run on any pair of corpora (law to law, policy to regulation, an equipment manual to a service contract) because every document is read into one graph first.
---

## What's ours

One graph shape for every corpus, where each piece of structure says where it came from: *stated by the document's markup* or *guessed from the words*. Checks that use structure can trust the first and discount the second, and the same check runs unchanged on a statute, an S1000D maintenance manual or a DITA procedure. A format is described in about twenty lines, not programmed, and every unit carries a role (requirement, definition, procedure, warning, caution, note) taken from the markup where the format states it, so a "shall" in a law and a WARNING in a manual line up as the same kind of thing. Reading plain text through the graph changes no existing result: checked to the last digit on every benchmark pair.

## The picture

[[fig graph-funnel]]

A *unit* is a piece of text a check compares: a paragraph of a law, a step of a procedure, a warning. Units sit in a *section tree*. On top of the tree are *cross-references* ("as set out in paragraph 1", a link to another data module) and *defined terms* ("'operator' means …"). That is the whole graph.

## Why read the markup at all

lblkit has always guessed structure from clause numbers: `§ 23.152(b)(1)` sits under `§ 23.152(b)`. For a rulebook numbered that way, the guess is good, and lblkit keeps making it. Two kinds of corpus break it.

[[fig graph-guess]]

- **No numbering.** Maintenance manuals, product documentation and policies are organised by headed sections, steps and warnings, not by numbers. A guess finds a flat list.
- **Ids that are not numbers.** Structured formats name things with ids like `art_2__list_1__point_a`, and cite other documents by URI or by a data-module code. A guess reads only the numbers and letters in an id, so it gets some of the tree and misses the rest.

The markup already says what the guess tries to recover. On public sample documents:

| document | format | units | tree a guess recovers¹ | cross-references the markup states | of those inside the document, found by guessing |
|---|---|---|---|---|---|
| EU proposal on new psychoactive substances (COM(2013) 619) | Akoma Ntoso | 179 | 0.27 | 115 | 22 of 24 (plus 17 links the markup does not state) |
| US Code title 9, chapter 3 | Akoma Ntoso | 11 | 1.00 | 30 | 2 of 4 |
| Public Law 113-44 | USLM | 16 | 0.74 | 8 (all to other laws) | none inside |
| s1kd-tools manual, two data modules | S1000D | 112 | none: flat | 0 | none |

¹ Rank correlation between distances on the guessed tree and on the marked-up tree, over every pair of units (1 = same tree).

Two things to take from it. On numbered law the guess holds up; on a real EU act it gets the tree mostly wrong, and on a manual it gets nothing. And the markup keeps references to documents that were not read: those 115 references mostly point to other acts, so they are kept with their target written out, unresolved, instead of being dropped or, worse, matched to this act's Article 1.

## Use it

```python
from lblkit.readers import read

manual = read("manuals/excavator/")        # a folder of S1000D data modules -> one graph
contract = read("service-agreement.md")    # Markdown: heading tree and links
law = read("title29.xml")                  # USLM, detected from the root element

manual.summary()                           # units, tree depth, roles, edges by kind and source
manual.clauses()                           # the clause table every lblkit tool takes
manual.terms()                             # defined terms and the unit that defines each
manual.structural_distance(provenance="markup")   # tree + only the references the markup states
```

```bash
lblkit graph manuals/excavator/ -o excavator.graph   # summary, and the graph saved as Parquet
lblkit split title29.xml                             # structured XML now splits along its markup
lblkit graph --formats
```

Every tool takes the clause table, so `lblkit gaps`, `ot`, `twosample`, `redline` and the rest work on any of these formats today. GW alignment takes the graphs directly (`align_spaces(..., src_graph=, tgt_graph=)`) and uses their tree and references in place of the guess.

## Formats

| format | what it is | structure from |
|---|---|---|
| `uslm` | US Code, public laws and bills (GPO / House USLM XML) | markup: sections, `<ref href>`, `<def>`/`<term>` |
| `akn` | Akoma Ntoso / LegalDocML: EU, UK and many other legislatures | markup: articles, points, `<ref>`, `<def>`/`<term>`; references to another act resolve only if that act was read too |
| `s1000d` | S1000D data modules: aerospace, defence, heavy equipment manuals | markup: levelled paragraphs, procedural steps, warnings and cautions, `<dmRef>` between modules, `<internalRef>` |
| `dita` | DITA topics: concepts, tasks, reference, glossary | markup: sections, steps, notes by type, `<xref>` between topics, `<dl>` and glossary terms |
| `markdown` | Markdown files | markup: heading tree, links to headings in the same or another file |
| `text` | PDF, Word, HTML, plain text, clause tables | guessed from the words, exactly as before |

Unknown XML falls back to `text`.

## Add a format

A format is a description. This is the whole of a reader for a made-up requirements language:

```python
from lblkit.readers import XMLProfile, register

register(XMLProfile(
    name="reqspec",
    roots=("spec",),                       # how to recognise the file
    containers=frozenset({"group", "req"}),# what nests
    heading=("name",),                     # what titles a node
    refs=(("see", "to"),),                 # <see to="r1"> is a cross-reference
    defs=("definition",), terms=("term",), # where defined terms are
    roles={"req@level=shall": "requirement", "hazard": "warning"},
))
```

Ship it in your own package under the `lblkit.readers` entry point and `read()` picks it up (see MODULES.md). Formats that are not XML register a `Reader(name, suffixes, fn)` instead; the Markdown reader is the example.

<details class="math" markdown="1">
<summary>Exact definitions</summary>

**Tree distance.** Every node is joined to its parent by an edge of length 1; a unit that continues its parent's text under the same number (a long clause split in two) sits at length 0. With cross-references on, each resolved reference adds an edge of length `xref_length` (default 1). Distance is the shortest path, scaled so the mean over unit pairs is 1. For a graph built from a clause table this is the same function as `lblkit.ot.gw.structural_distance`, entry for entry.

**Resolving a reference.** In order: the reference as a node's own id; a bare fragment (`#art_5`); `document#fragment` where the document is one that was read, known by file name, its own id, or (Akoma Ntoso) its FRBR work and expression URIs; the document itself; and for path-style ids (`/us/usc/t9/s202/a/1`), the longest prefix that is marked up. A fragment is never looked up in a document that was not read.

**Role.** The element's own markup first (an S1000D `<warning>`, a DITA `<note type="caution">`), then an enclosing element's (a paragraph inside a warning is a warning), then the words: a definition pattern, a leading WARNING / CAUTION / NOTE, an obligation verb (shall, must, is required to), an imperative opening a step.

</details>

## How we know nothing else changed

`benchmarks/graph_parity/run.py` reads each side of every benchmark pair (NIST 800-171 → 800-53, EU margin rules → CFTC rules at article and clause level) through the graph, saves and reloads it, and checks:

- the clause table comes back with identical ids and texts, so every text-only method sees identical input;
- each similarity plug-in (`bm25`, `tfidf_word`, `tfidf_char`, `ncd`) gives the same matrix, largest difference 0;
- the graph's structural distance equals today's, largest difference 0, on all six corpora;
- a structure-aware GW alignment gives the same transport plan through the graph, largest difference 0.

The new readers have their own tests on small invented documents in each format (an excavator manual, a service contract, a short act), and were run on the public samples in the table above.

## Limits

- Only the formats above read structure from markup. Word and PDF still go through the text path.
- Akoma Ntoso and USLM files often cite other acts by URIs that differ from the cited act's own; such references stay unresolved rather than guessed.
- Roles from words are a heuristic. Where a format states the role, the markup wins.
- Nothing here is tuned to a benchmark: the parity checks are exact, and the markup comparison has no truth labels to fit.
