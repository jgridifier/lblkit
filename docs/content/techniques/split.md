---
title: Splitting into clauses
kicker: technique · split
order: 10
tool: lblkit split
answers: How do we cut a document into clauses whose ids stay the same when the file is messy?
status: tested
color: teal
plugins:
dek: Every other check talks about clauses by id, like eu:Article 11(3). If the ids shift when a PDF is re-extracted, every link breaks. This step reads headings and list markers to give each clause a stable id.
---

## The idea

[[fig split]]

lblkit reads headings ("Article 11", "§ 23.152") and list markers ("1.", "(a)", "(iii)") to build a path for each clause, and uses that path as its id. It handles PDF, Word, HTML and text, and strips page headers, footers and hard line wraps first.

## How we know it works

We split a regulation whose official XML gives every paragraph's label, and compare our ids with the official ones (id correct). Then we mess up the text (OCR noise, hard wraps, page headers, HTML round trips) and check whether each clause keeps the same id (id stability).

[[evidence component=split metric=id_stability methods=lblkit_split,blank_line_split variants=all]]

[[evidence component=split metric=id_correct methods=lblkit_split,blank_line_split variants=all]]

What the charts say:

- **Clean text gets the right ids most of the time**: [[num split "cfpb_1005 (2018-01305.xml)" T0 lblkit_split id_correct]].
- **Ids mostly survive surface noise, but not all noise.** Page breaks and glued lists (T3) hurt the most.
- **Plain headings lose the official labels.** When the text has only plain headings, ids are still stable but no longer match the official numbering.

## Limits

- Ids follow the document's own numbering. A document with no numbering gets ids by position, and those shift when text is inserted.
- Tables and footnotes are kept as text, not as structure.

## Use it

```bash
lblkit split eu.pdf -o eu_clauses.csv     # look at the ids before you draw links
```
