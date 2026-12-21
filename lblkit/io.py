"""Shared input layer: load PDF, DOCX, HTML, Markdown/text, structured XML (USLM, Akoma Ntoso,
S1000D, DITA) or a clause table into one clause table with stable ids. For the document's
structure as well (tree, cross-references, defined terms), use lblkit.readers.read -> CorpusGraph.

Every lblkit module works on the same Polars schema (see CLAUSE_SCHEMA):

    clause_id  str   unique id, "<doc_id>:<label>" or "<doc_id>:p<ordinal>"
    doc_id     str   short name for the document (file stem by default)
    ordinal    i64   position in the document, 0-based
    label      str   clause number as written ("Art. 5(1)", "§ 23.152(a)", "3.1.2"), may be null
    heading    str   nearest heading above the clause, may be null
    page       i64   1-based page for PDFs, else null
    text       str   clause text, whitespace normalised

Public API:
    load_corpus(path_or_table, doc_id=None, split="auto") -> pl.DataFrame
    load_mapping(path) -> pl.DataFrame          # source_id, target_id, score, label
    split_text(text, doc_id) -> pl.DataFrame
    tokens(text) -> list[str]
"""

from __future__ import annotations

import html
import html.parser
import json
import re
import unicodedata
from pathlib import Path
from typing import Iterable

import polars as pl

from ._optional import MissingExtra

CLAUSE_SCHEMA: dict[str, pl.DataType] = {
    "clause_id": pl.String,
    "doc_id": pl.String,
    "ordinal": pl.Int64,
    "label": pl.String,
    "heading": pl.String,
    "page": pl.Int64,
    "text": pl.String,
    "heading_level": pl.Int8,  # depth of `heading` (1 = top), null when unknown
}

MAPPING_SCHEMA: dict[str, pl.DataType] = {
    "source_id": pl.String,
    "target_id": pl.String,
    "score": pl.Float64,
    "label": pl.String,
}

# --------------------------------------------------------------------------- text utils

_WS = re.compile(r"\s+")
_TOKEN = re.compile(r"[a-z0-9]+(?:[.'][a-z0-9]+)*")

STOPWORDS = frozenset(
    """a an the and or of to in on for by with at as from that this these those is are be been
    being it its into any all such which who whom whose than then there their them they he she
    his her not no nor but if when where while within without under over per via upon shall
    must may should will would can could other each either both same also only""".split()
)


def normalize(text: str) -> str:
    return _WS.sub(" ", text.replace(" ", " ")).strip()


def tokens(text: str, drop_stopwords: bool = True) -> list[str]:
    """Lower-case word tokens. Keeps numbers and dotted ids (23.152, 5.1)."""
    toks = _TOKEN.findall(text.lower())
    if drop_stopwords:
        toks = [t for t in toks if t not in STOPWORDS and len(t) > 1]
    return toks


# --------------------------------------------------------------------------- clause splitting

# Clause labels we recognise at the start of a block, most specific first.
_LABEL_PATTERNS = [
    r"§+\s*\d+(?:\.\d+)*(?:\([a-z0-9]+\))*",  # § 23.152(a)(1)
    r"(?:Article|Art\.)\s+\d+[a-z]?(?:\(\d+\))?(?:\([a-z]\))?",  # Article 5(1)(a)
    r"(?:Section|Sec\.)\s+\d+(?:\.\d+)*[a-z]?",  # Section 3.1
    r"(?:Recital)\s+\(?\d+\)?",
    r"\d+(?:\.\d+){1,5}\.?(?=\s)",  # 3.1.2
    r"\d{1,3}[.)](?=\s)",  # 1.  2)
    r"(?:\((?:[a-z]{1,2}|[ivxl]{1,5}|\d{1,3}|[A-Z]{1,2})\)){1,4}(?=\s)",  # (a) (iv) (2) (A) (2)(i)
    r"[A-Z]{2,5}-\d+(?:\(\d+\))?",  # AC-2(1) control ids
]
_LABEL = re.compile(r"^\s*(" + "|".join(_LABEL_PATTERNS) + r")\s*[:.\-–—]?\s*")
_HEADING_HINT = re.compile(r"^(?:chapter|title|part|subpart|annex|appendix|article|section)\b", re.I)


def _is_heading(block: str) -> bool:
    b = block.strip()
    if b.startswith("#"):
        return True
    if len(b) > 120 or b.endswith((".", ";", ":")) and not _HEADING_HINT.match(b):
        return False
    words = b.split()
    if (
        re.match(r"^(?:§|Article|Art\.|Section|Sec\.|Chapter|Part|Subpart|Annex|Title)\s*\S", b)
        and len(words) <= 12
        and not b.endswith((".", ";"))
        and not re.search(r"\b(?:shall|must|may|should|will)\b", b, re.I)
    ):
        return True
    if _HEADING_HINT.match(b) and len(words) <= 14:
        return True
    letters = [c for c in b if c.isalpha()]
    return bool(letters) and len(words) <= 12 and sum(c.isupper() for c in letters) / len(letters) > 0.8


def _blocks_from_text(text: str) -> list[str]:
    """Paragraph blocks: blank-line separated, and also split where a line starts a new label."""
    text = re.sub(r"<!--.*?-->", "\n\n", text, flags=re.S)  # markdown/HTML comments are not content
    out: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        cur: list[str] = []
        for line in para.splitlines():
            if cur and _LABEL.match(line):
                out.append(" ".join(cur))
                cur = []
            cur.append(line.strip())
        if cur:
            out.append(" ".join(cur))
    return [normalize(b) for b in out if normalize(b)]


def _qualify(label: str, heading: str | None) -> str:
    """Prefix a sub-label with the heading's own label: ('(a)', '§ 23.152 Margin') -> '§ 23.152(a)'."""
    if not heading:
        return label
    hm = _LABEL.match(heading)
    if not hm:
        return label
    head = normalize(hm.group(1)).rstrip(".:")
    if label.rstrip(".") == head or label.startswith(head):
        return label
    if label.startswith("("):
        return f"{head}{label}"
    num = re.fullmatch(r"(\d{1,3})[.)]", label)
    if num:
        return f"{head}({num.group(1)})"
    return f"{head} {label}"


_HEAD_EXTRA = re.compile(r"^(?:Annex|Appendix|Chapter|Part|Subpart|Title|Schedule)\s+[IVXLC\d]+[A-Z]?\b", re.I)
_DEFINED = re.compile(r'^["“]([^"”]{1,80})["”]\s+(?:means|has the meaning|is|are|includes|shall mean|refers to)\b')
_ROMAN = re.compile(r"^[ivxl]{1,5}$")


def _roman_value(s: str) -> int:
    vals = {"i": 1, "v": 5, "x": 10, "l": 50}
    total = 0
    for a, b in zip(s, s[1:] + " "):
        v = vals[a]
        total += -v if b != " " and vals.get(b, 0) > v else v
    return total


def _head_label(heading: str | None) -> str | None:
    if not heading:
        return None
    hm = _LABEL.match(heading)
    if hm and not re.fullmatch(r"\(?[a-z0-9ivx]{1,3}[.)]?", hm.group(1).strip()):
        return normalize(hm.group(1)).rstrip(".:")
    hm = _HEAD_EXTRA.match(heading)
    return normalize(hm.group(0)) if hm else None


class _Outline:
    """Track the nesting of enumerated paragraphs under a heading.

    Legal text nests labels by kind: '1.' > '(a)' > '(i)' > '(A)' (EU style) or
    '(a)' > '(1)' > '(i)' > '(A)' (US CFR style). A label of a kind already on the
    stack closes everything below it; a new kind opens a level. '(i)', '(v)', '(x)' are
    read as letters when they follow '(h)', '(u)', '(w)' and as roman numerals otherwise.
    """

    def __init__(self) -> None:
        self.stack: list[tuple[str, str]] = []

    def reset(self) -> None:
        self.stack = []

    def _kind(self, label: str) -> str:
        if re.fullmatch(r"\d{1,3}[.)]", label):
            return "num"
        inner = label.strip("()")
        if re.fullmatch(r"\d{1,3}", inner):
            return "pnum"
        if re.fullmatch(r"[A-Z]{1,2}", inner):
            return "upper"
        if _ROMAN.match(inner):
            kinds = dict(self.stack)
            r = kinds.get("roman")
            if r is not None and _roman_value(r.strip("()")) + 1 == _roman_value(inner):
                return "roman"
            lo = kinds.get("lower")
            if lo is not None and len(inner) == 1 and len(lo) == 3 and ord(lo[1]) + 1 == ord(inner):
                return "lower"
            if inner == "i" or len(inner) > 1:
                return "roman"
        return "lower"

    @staticmethod
    def _value(kind: str, label: str) -> int:
        inner = label.strip("().")
        base = kind.rstrip("'")
        if base in ("num", "pnum"):
            return int(re.sub(r"\D", "", inner) or 0)
        if base == "roman":
            return _roman_value(inner)
        return sum((ord(c.lower()) - 96) * 26**k for k, c in enumerate(reversed(inner)))

    def push(self, label: str) -> str:
        kind = self._kind(label)
        value = self._value(kind, label)
        where = {kk: k for k, (kk, _) in enumerate(self.stack)}
        variants = [v for v in (kind, kind + "'", kind + "''") if v in where]
        chosen = None
        # continue an open list whose last item is this label's predecessor (deepest first)
        for v in sorted(variants, key=lambda v: -where[v]):
            if self._value(v, self.stack[where[v]][1]) + 1 == value:
                chosen = v
                break
        if chosen is None and variants:
            last = max(variants, key=lambda v: where[v])
            if value == 1 and where[last] < len(self.stack) - 1 and len(variants) < 3:
                chosen = kind + "'" * len(variants)  # a new list nested deeper (CFR italic levels)
            else:
                chosen = last
        kind = chosen or kind
        if kind in where:
            del self.stack[where[kind]:]
        self.stack.append((kind, label))
        return self.path()

    def path(self, bare: bool = False) -> str:
        out = []
        for k, (kind, v) in enumerate(self.stack):
            if kind.rstrip("'") == "num":
                v = v if (bare and k == 0) else f"({v[:-1]})"
            out.append(v)
        return "".join(out)

    def top(self) -> str:
        if not self.stack:
            return ""
        kind, v = self.stack[0]
        return f"({v[:-1]})" if kind.rstrip("'") == "num" else v


def split_blocks(
    blocks: Iterable[str | tuple[str, int | None, bool]],
    doc_id: str,
    min_chars: int = 3,
) -> pl.DataFrame:
    """Turn ordered blocks into clause rows.

    A block is either a string or (text, page, is_heading); is_heading may also be an int,
    the heading's level (1 = top), as DOCX styles give it. Headings are not clauses;
    they become the `heading` of the clauses below them. Enumerated paragraphs get
    nested ids under their heading, e.g. '§ 23.152(b)(1)(i)' or 'Article 2(1)(b)';
    a defined term gets '§ 23.151 "Business day"'; other unlabelled paragraphs get
    '<heading label> ¶n' (or 'p<ordinal>' when there is no heading label).
    """
    rows = []
    heading: str | None = None
    heading_level: int | None = None
    head: str | None = None
    outline = _Outline()
    para_n: dict[str, int] = {}
    scope: str | None = None  # head, or head + defined term for lists under a definition
    seen: dict[str, int] = {}
    ordinal = 0
    for b in blocks:
        if isinstance(b, tuple):
            text, page, is_head = b
        else:
            text, page, is_head = b, None, None
        text = normalize(text)
        if len(text) < min_chars:
            continue
        if is_head is None:
            is_head = _is_heading(text)
        if is_head:
            if text.startswith("#"):
                heading_level = len(text) - len(text.lstrip("#"))
            elif isinstance(is_head, int) and not isinstance(is_head, bool):
                heading_level = is_head
            else:
                heading_level = None
            heading = text.lstrip("# ").strip()
            head = _head_label(heading)
            scope = head
            outline.reset()
            continue
        m = _LABEL.match(text)
        label = normalize(m.group(1)) if m else None
        if label and re.fullmatch(r"(?:\d{1,3}[.)]|(?:\((?:[a-z]{1,2}|[ivxl]{1,5}|\d{1,3}|[A-Z]{1,2})\))+)", label):
            for part in (re.findall(r"\([^)]+\)", label) or [label]):
                outline.push(part)
            local = f"{scope}{outline.path()}" if scope else outline.path(bare=True)
        elif label:
            local = _qualify(label, heading)
            outline.reset()
        else:
            d = _DEFINED.match(text)
            if d and head:
                local = scope = f'{head} "{d.group(1).strip()}"'
                outline.reset()
            elif scope:
                anchor = f"{scope}{outline.top()}"
                para_n[anchor] = para_n.get(anchor, 0) + 1
                local = f"{anchor} ¶{para_n[anchor]}"
            else:
                local = f"p{ordinal}"
        base = f"{doc_id}:{local}"
        n = seen.get(base, 0)
        seen[base] = n + 1
        clause_id = base if n == 0 else f"{base}#{n + 1}"
        rows.append(
            {
                "clause_id": clause_id,
                "doc_id": doc_id,
                "ordinal": ordinal,
                "label": label,
                "heading": heading,
                "page": page,
                "text": text,
                "heading_level": heading_level,
            }
        )
        ordinal += 1
    return pl.DataFrame(rows, schema=CLAUSE_SCHEMA)


def split_text(text: str, doc_id: str) -> pl.DataFrame:
    return split_blocks(_blocks_from_text(text), doc_id)


def text_blocks(text: str) -> list[str]:
    """Split raw text into paragraph blocks (blank lines, list items, markdown headings)."""
    return _blocks_from_text(text)


# --------------------------------------------------------------------------- format readers


class _HTMLBlocks(html.parser.HTMLParser):
    BLOCK = {"p", "li", "div", "section", "article", "td", "th", "dd", "dt", "blockquote", "pre", "tr", "br"}
    HEAD = {"h1", "h2", "h3", "h4", "h5", "h6", "caption"}
    SKIP = {"script", "style", "nav", "header", "footer", "noscript", "svg"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[tuple[str, int | None, bool]] = []
        self.buf: list[str] = []
        self.head = False
        self.skip = 0

    def _flush(self) -> None:
        t = normalize("".join(self.buf))
        if t:
            self.blocks.append((t, None, self.head))
        self.buf = []

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip += 1
        elif tag in self.HEAD:
            self._flush()
            self.head = True
        elif tag in self.BLOCK:
            self._flush()

    def handle_endtag(self, tag):
        if tag in self.SKIP:
            self.skip = max(0, self.skip - 1)
        elif tag in self.HEAD:
            self._flush()
            self.head = False
        elif tag in self.BLOCK:
            self._flush()

    def handle_data(self, data):
        if not self.skip:
            self.buf.append(data)

    def close(self):
        super().close()
        self._flush()


def read_html(path: Path) -> list[tuple[str, int | None, bool]]:
    p = _HTMLBlocks()
    p.feed(path.read_text(encoding="utf-8", errors="replace"))
    p.close()
    # a block made of several labelled sub-blocks still gets split
    out: list[tuple[str, int | None, bool]] = []
    for text, page, head in p.blocks:
        if head:
            out.append((text, page, True))
        else:
            out.extend((t, page, False) for t in _blocks_from_text(text))
    return out


def read_pdf(path: Path, layout: bool | None = None) -> list[tuple[str, int | None, bool]]:
    """Blocks from a PDF.

    layout=None (default) uses the layout-aware reader when pdfplumber is installed: it finds
    paragraphs from line gaps, indents and font sizes, drops running headers and footers and
    joins paragraphs across page breaks. layout=False forces plain page text via pypdf.
    """
    if layout is not False:
        try:
            import pdfplumber  # noqa: F401
        except ImportError:
            if layout:
                raise MissingExtra("layout=True needs pdfplumber: pip install 'lblkit[pdf]'")
        else:
            from .redline.loader import pdf_blocks

            return pdf_blocks(path)
    try:
        from pypdf import PdfReader
    except ImportError as e:  # pragma: no cover
        raise MissingExtra("PDF input needs pypdf: pip install 'lblkit[pdf]'") from e
    reader = PdfReader(str(path))
    out: list[tuple[str, int | None, bool]] = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        # rejoin hyphenated line breaks
        text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
        out.extend((b, i, None) for b in _blocks_from_text(text))
    return out  # type: ignore[return-value]


def read_docx(path: Path) -> list[tuple[str, int | None, bool]]:
    try:
        import docx  # python-docx
    except ImportError as e:  # pragma: no cover
        raise MissingExtra("DOCX input needs python-docx: pip install 'lblkit[docx]'") from e
    d = docx.Document(str(path))
    out: list[tuple[str, int | None, bool]] = []
    for para in d.paragraphs:
        style = (para.style.name or "").lower() if para.style is not None else ""
        m = re.match(r"heading\s*(\d+)", style)
        level: bool | int = int(m.group(1)) if m else (1 if style.startswith("title") else False)
        out.append((para.text, None, level))
    for table in d.tables:
        for row in table.rows:
            out.append((" | ".join(c.text for c in row.cells), None, False))
    return out


def _read_table(path: Path) -> pl.DataFrame:
    suf = path.suffix.lower()
    if suf == ".csv":
        return pl.read_csv(path, infer_schema_length=0)
    if suf == ".tsv":
        return pl.read_csv(path, separator="\t", infer_schema_length=0)
    if suf in (".jsonl", ".ndjson"):
        return pl.read_ndjson(path)
    if suf == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data = data.get("clauses") or data.get("rows") or data.get("data") or []
        return pl.DataFrame(data)
    if suf == ".parquet":
        return pl.read_parquet(path)
    raise ValueError(f"not a table: {path}")


_TABLE_SUFFIXES = {".csv", ".tsv", ".jsonl", ".ndjson", ".json", ".parquet"}
_ID_COLS = ("clause_id", "id", "requirement_id", "control_id", "key")
_TEXT_COLS = ("text", "body", "requirement", "description", "content")


def table_to_clauses(df: pl.DataFrame, doc_id: str) -> pl.DataFrame:
    """Accept any table with an id column and a text column (see _ID_COLS/_TEXT_COLS)."""
    cols = {c.lower(): c for c in df.columns}
    idc = next((cols[c] for c in _ID_COLS if c in cols), None)
    txc = next((cols[c] for c in _TEXT_COLS if c in cols), None)
    if txc is None:
        raise ValueError(f"clause table needs a text column, one of {_TEXT_COLS}; got {df.columns}")
    n = df.height
    ids = df[idc].cast(pl.String) if idc else pl.Series([f"{doc_id}:p{i}" for i in range(n)])
    def col(name: str, dtype):
        c = cols.get(name)
        return df[c].cast(dtype, strict=False) if c else pl.Series([None] * n, dtype=dtype)
    doc = col("doc_id", pl.String).fill_null(doc_id)
    return pl.DataFrame(
        {
            "clause_id": ids,
            "doc_id": doc,
            "ordinal": pl.Series(range(n), dtype=pl.Int64),
            "label": col("label", pl.String),
            "heading": col("heading", pl.String),
            "page": col("page", pl.Int64),
            "text": df[txc].cast(pl.String).fill_null("").map_elements(normalize, return_dtype=pl.String),
            "heading_level": col("heading_level", pl.Int8),
        },
        schema=CLAUSE_SCHEMA,
    )


def load_corpus(
    source: str | Path | pl.DataFrame | list[str | Path],
    doc_id: str | None = None,
) -> pl.DataFrame:
    """Load one document, a folder, a list of files or a clause table into the clause schema.

    Tables (.csv/.tsv/.jsonl/.json/.parquet or a DataFrame) are taken as already split:
    they need an id column and a text column. Everything else is split into clauses.
    """
    if isinstance(source, pl.DataFrame):
        return table_to_clauses(source, doc_id or "doc")
    if isinstance(source, list):
        return pl.concat([load_corpus(s) for s in source], how="vertical")
    path = Path(source)
    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.is_file() and not p.name.startswith("."))
        return pl.concat([load_corpus(p) for p in files], how="vertical")
    did = doc_id or re.sub(r"[^A-Za-z0-9_.-]+", "-", path.stem)
    suf = path.suffix.lower()
    if suf in _TABLE_SUFFIXES:
        return table_to_clauses(_read_table(path), did)
    if suf in (".html", ".htm", ".xhtml"):
        return split_blocks(read_html(path), did)
    if suf == ".pdf":
        return split_blocks(read_pdf(path), did)
    if suf == ".docx":
        return split_blocks(read_docx(path), did)
    if suf in (".xml", ".dita", ".akn", ".sgm"):
        # structured XML (USLM, Akoma Ntoso, S1000D, DITA, plug-ins): one unit per marked-up
        # provision, ids from the markup. Unknown XML falls through to plain text below.
        from .readers import read, sniff

        if sniff(path) != "text":
            return read(path, doc_id=doc_id).clauses()
        return split_text(re.sub(r"<[^>]+>", " ", path.read_text(encoding="utf-8", errors="replace")), did)
    return split_text(path.read_text(encoding="utf-8", errors="replace"), did)


def load_mapping(source: str | Path | pl.DataFrame) -> pl.DataFrame:
    """Load a mapping (links between two corpora) into MAPPING_SCHEMA.

    Column names are matched loosely: source/src/from/a, target/tgt/to/b, score/confidence/weight,
    label/relation/relationship/type. Missing score or label columns become null.
    """
    if isinstance(source, pl.DataFrame):
        df = source
    else:
        path = Path(source)
        df = _read_table(path) if path.suffix.lower() in _TABLE_SUFFIXES else pl.read_csv(path, infer_schema_length=0)
    cols = {c.lower(): c for c in df.columns}

    def pick(*names: str) -> str | None:
        return next((cols[n] for n in names if n in cols), None)

    s = pick("source_id", "source", "src", "from", "a", "left", "source_clause")
    t = pick("target_id", "target", "tgt", "to", "b", "right", "target_clause")
    if s is None or t is None:
        from .errors import LblkitError

        raise LblkitError(f"The mapping needs a source column and a target column; it has {df.columns}.",
                          code="bad_mapping",
                          hint="Name them source_id and target_id (also accepted: source/from/src and target/to/tgt). "
                               "A mapping whose target is a quoted passage needs a quote column instead.",
                          details={"columns": list(df.columns)})
    sc = pick("score", "confidence", "weight", "similarity", "prob")
    lb = pick("label", "relation", "relationship", "type", "verdict")
    n = df.height
    out = pl.DataFrame(
        {
            "source_id": df[s].cast(pl.String),
            "target_id": df[t].cast(pl.String),
            "score": df[sc].cast(pl.Float64, strict=False) if sc else pl.Series([None] * n, dtype=pl.Float64),
            "label": df[lb].cast(pl.String) if lb else pl.Series([None] * n, dtype=pl.String),
        },
        schema=MAPPING_SCHEMA,
    )
    return out.filter(pl.col("source_id").is_not_null() & pl.col("target_id").is_not_null()).unique(
        ["source_id", "target_id"], keep="first", maintain_order=True
    )


# ----------------------------------------------------------------------------- id reconciliation
def _id_key(x: str) -> str:
    """Comparison key for a clause id: Unicode-normalised, case-folded, without quote marks or spaces
    (so `us:§23.151 Margin affiliate` finds `us:§ 23.151 "Margin affiliate"`)."""
    x = unicodedata.normalize("NFKC", x).casefold()
    x = re.sub(r"[\u2018\u2019\u201c\u201d\"'`]", "", x)
    return re.sub(r"\s+", "", x)


def _local_id(x: str) -> str:
    """The part of a clause id after its document prefix: 'eu:Article 5(1)' -> 'Article 5(1)'."""
    return x.split(":", 1)[1] if ":" in x else x


class _IdIndex:
    def __init__(self, ids: Iterable[str]) -> None:
        self.ids = list(dict.fromkeys(ids))
        self.exact = set(self.ids)
        self.full: dict[str, list[str]] = {}
        self.local: dict[str, list[str]] = {}
        for i in self.ids:
            self.full.setdefault(_id_key(i), []).append(i)
            self.local.setdefault(_id_key(_local_id(i)), []).append(i)

    def resolve(self, x: str) -> tuple[str | None, str]:
        if x in self.exact:
            return x, "exact"
        hit = self.full.get(_id_key(x), [])
        if len(hit) == 1:
            return hit[0], "normalized"
        hit = self.local.get(_id_key(_local_id(x)), [])
        if len(hit) == 1:
            return hit[0], "local"
        return None, "ambiguous" if len(hit) > 1 else "missing"

    def near(self, x: str, n: int = 3) -> list[str]:
        import difflib

        keys = {_id_key(_local_id(i)): i for i in self.ids}
        close = difflib.get_close_matches(_id_key(_local_id(x)), list(keys), n=n, cutoff=0.6)
        return [keys[k] for k in close]


def reconcile_ids(links: pl.DataFrame, source_ids: Iterable[str], target_ids: Iterable[str],
                  warnings: list[str] | None = None, *, strict: bool = True) -> pl.DataFrame:
    """Match the clause ids a mapping names to the ids the corpora were given, and drop the rest.

    Ids are matched exactly first; then ignoring case, spacing and quote style; then by the part
    after the document prefix ('eu:Article 5(1)' finds 'eu_paraphrase:Article 5(1)'), but only
    when exactly one clause fits, so nothing is guessed. Links still unmatched are dropped with a
    warning that names examples and the closest ids that do exist. With strict=True and links
    given but none matched, raises `lblkit.errors.IdMismatch` instead of auditing nothing.
    """
    from .errors import IdMismatch

    warnings = warnings if warnings is not None else []
    if links.height == 0:
        return links
    si, ti = _IdIndex(source_ids), _IdIndex(target_ids)
    rs = [si.resolve(x) for x in links["source_id"].to_list()]
    rt = [ti.resolve(x) for x in links["target_id"].to_list()]
    out = links.with_columns(pl.Series("source_id", [r[0] for r in rs], dtype=pl.String),
                             pl.Series("target_id", [r[0] for r in rt], dtype=pl.String))
    ok = out["source_id"].is_not_null() & out["target_id"].is_not_null()
    moved = [i for i, (a, b, good) in enumerate(zip(rs, rt, ok.to_list())) if good and (a[1] != "exact" or b[1] != "exact")]
    if moved:
        i = moved[0]
        was, now = ((links["source_id"][i], rs[i][0]) if rs[i][1] != "exact" else (links["target_id"][i], rt[i][0]))
        warnings.append(f"{len(moved)} link(s) matched clause ids after ignoring the document prefix, case or spacing "
                        f"(e.g. {was!r} -> {now!r}); check that these are the documents the mapping meant")
    bad_idx = [i for i, g in enumerate(ok.to_list()) if not g]
    if bad_idx:
        examples = []
        for i in bad_idx[:3]:
            side, raw, idx = (("source", links["source_id"][i], si) if rs[i][0] is None
                              else ("target", links["target_id"][i], ti))
            why = rs[i][1] if side == "source" else rt[i][1]
            examples.append({"side": side, "id": raw, "problem": why, "did_you_mean": idx.near(raw)})
        if len(bad_idx) == links.height and strict:
            ex = examples[0]
            raise IdMismatch(
                f"None of the {links.height} links name clause ids found in the corpora "
                f"(first: {ex['side']} id {ex['id']!r}; corpus ids look like {(si if ex['side'] == 'source' else ti).ids[:2]}).",
                hint="Run `lblkit split FILE` to see the ids each file gets (the prefix before ':' is the file "
                     "name unless you pass doc_id), then fix the mapping or the file names.",
                details={"links": links.height, "examples": examples})
        warnings.append(f"{len(bad_idx)} of {links.height} link(s) name clause ids not found in the corpora and "
                        "were ignored: " + "; ".join(
                            f"{e['side']} {e['id']!r}" + (f" (closest: {', '.join(map(repr, e['did_you_mean']))})"
                                                         if e["did_you_mean"] else "") for e in examples)
                        + (" ..." if len(bad_idx) > 3 else ""))
    return out.filter(ok).unique(["source_id", "target_id"], keep="first", maintain_order=True)


def write_clauses(df: pl.DataFrame, path: str | Path) -> None:
    path = Path(path)
    if path.suffix.lower() == ".csv":
        df.write_csv(path)
    elif path.suffix.lower() == ".parquet":
        df.write_parquet(path)
    else:
        df.write_ndjson(path)


__all__ = [
    "CLAUSE_SCHEMA",
    "MAPPING_SCHEMA",
    "load_corpus",
    "load_mapping",
    "split_text",
    "split_blocks",
    "table_to_clauses",
    "text_blocks",
    "read_pdf",
    "tokens",
    "normalize",
    "write_clauses",
    "reconcile_ids",
]
