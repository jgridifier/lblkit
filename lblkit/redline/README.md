# lblkit.redline: what changed between two versions of a rule

Give it two versions of a regulation, contract or policy (PDF, Word, HTML, text, or a
clause table). It lines the clauses up by content, so renumbered and moved paragraphs are
compared with their real counterpart, and lists the changes that matter: an obligation
added or removed, `shall` turned into `may`, a threshold, number or date that moved, a
carve-out that narrows or widens scope, a new or changed definition. Every finding says
where it is (old and new paragraph), how material it is, and how sure the tool is.

You get three things from one run:

- `result.json`: a standard `lblkit.result/v1` document (for agents and pipelines)
- `redline.html`: a readable page with the change table and an inline redline
- `redline.docx`: a Word file with real tracked changes and a margin comment on each
  material change, so a reviewer can accept or reject in Word

## Quickstart (5 minutes)

```bash
pip install -e ".[pdf,docx,charts]"   # once; the pdf extra includes pdfplumber for PDF layout

# 1. the sample in this repo: everything at once
lblkit redline tests/data/redline/old.pdf tests/data/redline/new.pdf \
    -o result.json --html redline.html --docx redline.docx --table changes.csv

# 2. only what matters
lblkit redline rule_2024.docx rule_2025.docx --min-severity medium --table changes.csv -o result.json

# 3. without the lblkit command
python -m lblkit.redline old.html new.html -o result.json
```

The summary line on stderr reads like
`redline: 5 modified, 2 added, 2 deleted, 1 moved; findings high 6, medium 2, low 2, info 1`.
On the sample that is: shall to may in § 900.3(b), should to shall in § 900.4(c), $10 billion
to $50 billion with a new carve-out in § 900.1(b), 30 to 45 days, a new date, a new
prohibition, a deleted recordkeeping duty, a new definition and a moved definition.

From Python:

```python
from lblkit.redline import compare

res = compare("rule_2024.pdf", "rule_2025.pdf")
df = res.changes(min_score=0.5)     # Polars: kind, severity, old_path, new_path, summary, confidence, texts
res.write_html("redline.html")
res.write_docx("redline.docx")       # needs python-docx
res.write("result.json")             # shared result schema
res.alignment                        # Polars: one row per clause pair (equal/modified/added/deleted)
```

Inputs can also be clause tables from `lblkit.io.load_corpus` (or `lblkit split`), so a
document split once can be compared many times.

## What you get

| kind | severity | meaning |
|---|---|---|
| `deontic_shift` | high | the modal of a clause changed: shall to may (weakened), may to shall (strengthened), shall to shall not (reversed), should to must, "shall be deemed" to "may be deemed" |
| `negation_change` | high | a "not", "no" or "without" added or removed outside a modal |
| `obligation_added` / `obligation_removed` | high | a whole clause with shall/must/may not/required appeared or disappeared |
| `threshold_changed` | high | a number next to a comparative changed ("at least 4.5 percent", "within 30 days", "$10 billion or more"); evidence has old, new, ratio and direction |
| `date_changed` | medium | a calendar date changed |
| `number_changed` | medium | any other number changed |
| `condition_changed` | high | a bound, time order, condition, quantifier, deadline or connective flipped to its opposite: at least / at most, before / after, if / unless, all / some, promptly / within a reasonable period, a single "and" to "or" |
| `party_changed` | high | two parties traded places (who must do what to whom): the same words in a new order, or two names swapping slots, and not a list reorder |
| `scope_changed` | medium | narrowing words added (except, other than, only, provided that, solely...) or broadening ones (including, any, every, regardless, without limitation) |
| `definition_added` / `_removed` / `_changed` | medium | a defined term ("X means...") appeared, disappeared or changed |
| `clause_added` / `clause_deleted` | medium | other added or deleted clauses (a bare heading line is low) |
| `cross_reference_changed` | low | a "§ 1005.18(b)" or "Article 5(2)" reference changed |
| `text_modified` | low | other wording change; the score grows with how much changed |
| `heading_changed` | low | a heading line changed |
| `clause_moved` | low | same clause, new position (found by longest increasing subsequence) |
| `content_split` / `content_merged` | info | a "new" clause is text that already existed elsewhere |
| `renumbered` | info | clauses that only changed number, grouped per section |
| `editorial` | info | punctuation, case or spacing only |
| `resegmented` | info | same words, split into paragraphs differently (page breaks, line wraps) |

A modified clause can carry several of these: the finding's `kind` is the most material
one and `evidence.categories` lists them all. `score` is materiality (severity follows the
shared thresholds); `evidence.confidence` is how sure the pairing and the rule are. Scores
are rule based, not calibrated probabilities (`calibrated: false`), and none of this is
legal advice.

## How it works

1. **Read.** Text, HTML and Word through `lblkit.io`. PDFs are read with line geometry
   (pdfplumber when installed): repeated headers, footers and page numbers are dropped,
   paragraphs that run across a page break are joined, hyphenated line breaks are healed.
2. **Structure.** Enumerators like `(a)(1)(ii)` and units like `§ 1005.18`, `Article 5`,
   `Annex II`, `Paragraph 14(b)(3)` (official interpretations) become a path, so every
   finding has an address.
3. **Align.** Exact matches first (anchors), then TF-IDF cosine for the rest, with a bonus
   for staying near the position the anchors predict; a one-to-one greedy assignment; moves
   are the pairs off the longest increasing subsequence; leftover clauses are checked for
   split and merge; text that was only re-split between two anchors is recognised as such.
   A deleted clause counts as merged only if the words that set it apart from its neighbour's old
   text arrived in that neighbour (likewise for splits), so deleting one of two near-identical
   sibling provisions ("margin posted by ..." / "margin collected by ...") is a removal, not
   "folded into (a), text still there".
4. **Classify.** Token diff of each pair, then rules on the changed spans with their
   context: modal classes (structural "shall mean / shall apply to" is not an obligation),
   negation, dates, numbers with units and comparatives, scope words, definitions, references.

Hot loops are in `_kernels.py` (`_kernel_*`, plain Python and NumPy) for a later Rust port.

## How well it works

Tested on public data only: the CFPB's own machine-readable history of its regulations
(github.com/cfpb/regulations-xml, every published version of each rule plus the list of
paragraphs each final rule changed). Each version was rendered to text, HTML, Word and PDF
and compared with the next. Truth is the paragraph-level difference between the two
versions; the notice column checks the paragraphs each Federal Register notice says it
changed. `benchmarks/redline/` reproduces everything.

| regulation | amendments | changed paragraphs | precision | recall | changed pairs matched | notice paragraphs found |
|---|---|---|---|---|---|---|
| Reg B (ECOA) | 4 | 88 | 1.000 | 1.000 | 19/19 | 20/20 |
| Reg C (HMDA) | 7 | 15 | 1.000 | 1.000 | 7/7 | 8/8 |
| Reg E (EFTA) | 11 | 2,529 | 0.991 | 0.991 | 201/208 | 249/256 |
| Reg X (RESPA) | 11 | 1,853 | 0.993 | 0.990 | 120/127 | 150/153 |
| **all text** | **33** | **4,485** | **0.992** | **0.991** | **347/361** | **427/437** |

Word gives the same numbers as text on Reg B; PDF on Reg B is 1.000 / 1.000 after the
geometry-aware reader (it was 0.10 / 0.22 with plain page text). Most remaining errors are
in the 2016 prepaid-account rewrite of Reg E, where the rule reused paragraph labels for
different content: the tool pairs by content, which is usually the better answer but scores
as a miss against label-based truth.

Change types, on planted edits with exact truth (727 edits in Reg E, Reg X and Reg Z):

| edit | right kind as the headline | caught in any category |
|---|---|---|
| shall to may, may to shall, add "not" | 179/180 | 179/180 |
| numbers, dollar amounts, dates | 143/143 | 143/143 |
| scope narrowed or broadened | 104/104 | 104/104 |
| obligation inserted or deleted | 110/120 | 120/120 |
| moved paragraphs | 60/60 | 60/60 |
| editorial fix or neutral rewording (120 edits, should stay low) | 116/120 | none overstated |
| **all** | **712/727** | **726/727** |

No material finding was reported anywhere an edit was not planted. The one edit not caught
is a correct call: "no person shall falsify" to "no person may falsify" is a prohibition
either way.

Speed: a 1,000-paragraph regulation compares in under a second from text, 2 to 3 seconds
from Word, and about 15 seconds per 80-page PDF (pdfplumber is the slow part).

## Limits

- English modal vocabulary only for now (shall, must, may, should, required to,
  prohibited). EU texts in English work; other languages need their own word lists.
- Rules, not a trained model: a rewording that changes meaning without any of the trigger
  words or opposite pairs shows up as `text_modified` with a score that grows with the size of
  the change. Flipped bounds, times, conditions, connectives and swapped parties are caught
  (`eval/suite/redline_heldout.py`, held-out EU/CFTC texts); see the technique page.
- Tables inside documents are read as text rows; cell-level table diffs are not done.
- Not yet tested on EU consolidated versions (EUR-Lex was not reachable from the build
  environment).
