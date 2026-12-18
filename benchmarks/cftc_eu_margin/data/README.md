# These are paraphrases, not the official rules

`eu_paraphrase.md` and `us_paraphrase.md` are close paraphrases written for this benchmark.
They are **not** the official text of Commission Delegated Regulation (EU) 2016/2251 or
17 CFR 23.150–23.161 and must not be relied on as law. Parts of the US file were
reconstructed and may be incomplete or out of date. See `eu_provenance.md` and
`us_provenance.md` for sources and known gaps.

Official texts: EUR-Lex (Regulation (EU) 2016/2251) and the eCFR (17 CFR part 23, subpart E).

## Official text

`../fetch_official.py` writes `us_official.md`, `eu_official.md` and `official_provenance.json`
(source URL, UTC retrieval time, SHA-256 of the downloaded bytes) from the eCFR versioner API
and EUR-Lex. Those files are the publishers' wording with whitespace normalised; nothing is
paraphrased. Until they are present, every number in this benchmark is on the paraphrases.
