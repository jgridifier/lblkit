"""Background word statistics for comparing one pair at a time.

A corpus audit knows which words are common in its documents ("margin" in a margin rulebook
says little); a single pair does not. `Background` carries that knowledge to pair calls:
build it once from any clauses of your domain, save it, and pass it to every pair call.

    from lblkit.lexicon import Background
    bg = Background.from_texts(clauses)        # list of strings or a clause table
    bg.save("margin_background.json")
    natlog.compare(a, b, background="margin_background.json")

Without a background every content word counts the same (stopwords and drafting filler
are already dropped), which is the safe default for an unknown domain.

What's ours: the background stores document frequencies only, never text, so a team can
build it from a confidential corpus and share it without sharing the corpus.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

UNIFORM_IDF = 2.5  # with no background: every content word informative, equally weighted


@dataclass
class Background:
    n_docs: int = 0
    df: dict[str, int] = field(default_factory=dict)

    @classmethod
    def from_texts(cls, texts: Any) -> "Background":
        """Document frequencies from clause texts (list of strings or a table with a text column)."""
        from .gaps.text import terms

        if hasattr(texts, "columns") and "text" in texts.columns:
            texts = texts["text"].to_list()
        df: Counter[str] = Counter()
        n = 0
        for t in texts:
            df.update(set(terms(str(t))))
            n += 1
        return cls(n, dict(df))

    @classmethod
    def load(cls, path: str | Path) -> "Background":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if d.get("format") != "lblkit.background/v1":
            raise ValueError(f"{path} is not an lblkit background file")
        return cls(int(d["n_docs"]), {str(k): int(v) for k, v in d["df"].items()})

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.write_text(json.dumps({"format": "lblkit.background/v1", "n_docs": self.n_docs, "df": self.df},
                                sort_keys=True), encoding="utf-8")
        return p

    @classmethod
    def resolve(cls, x: Any) -> "Background":
        """None -> uniform; Background -> itself; path to a saved file; or texts to count."""
        if x is None:
            return cls()
        if isinstance(x, Background):
            return x
        if isinstance(x, (str, Path)):
            p = Path(x)
            if not p.exists():
                raise ValueError("background must be a list of texts, a clause table, a Background, "
                                 "a saved background .json or a document/table path")
            if p.suffix.lower() == ".json":
                try:
                    return cls.load(p)
                except (ValueError, KeyError):
                    pass
            from .io import load_corpus

            return cls.from_texts(load_corpus(p))
        return cls.from_texts(x)

    def idf(self, term: str) -> float:
        if self.n_docs == 0:
            return UNIFORM_IDF
        # an unseen word is as rare as a word in no document
        return math.log((1 + self.n_docs) / (1 + self.df.get(term, 0))) + 1.0

    def idf_for(self, ts: Iterable[str]) -> dict[str, float]:
        return {t: self.idf(t) for t in set(ts)}
