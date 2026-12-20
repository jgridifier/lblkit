# Corpus graph: parity and what markup adds

`python benchmarks/graph_parity/run.py` writes `results.json`.

**Parity** runs on the NIST and EU→CFTC benchmark pairs (NIST data is downloaded by
`benchmarks/nist_171_53/prepare.py`). Every number must be exactly 0 or `true`: reading a
corpus through `CorpusGraph` must not change any existing result.

**Markup vs inferred** runs on the small fixtures in `tests/data/readers/` by default. The
committed `results.json` was run on public sample documents, which are not in this repo:

| file | format | from |
|---|---|---|
| 113publ44-uslm.xml | USLM | github.com/usgpo/uslm, `previous/sample-files/` (Public Law 113-44, public domain) |
| eu_COM(2013)0619_EN-8.xml | Akoma Ntoso | github.com/oasis-open/legaldocml-akomantoso, `csprd02-part2-specs-examples/` (EU proposal on new psychoactive substances) |
| us_Title9-Chap3-eng.xml | Akoma Ntoso | same folder (US Code title 9 chapter 3) |
| DMC-S1KDTOOLS-...-040A / -130A | S1000D | github.com/kibook/s1kd-tools, `doc/` (the tools' own manual) |

To rerun: put those files in a folder and set `LBLKIT_READER_SAMPLES=/that/folder`.
