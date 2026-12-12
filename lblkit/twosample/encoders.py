"""Plug-in encoders for lblkit.twosample: anything that turns texts into vectors.

    from lblkit.twosample import compare
    from lblkit.twosample.encoders import sentence_transformer

    res = compare("eu.md", "us.md", embed="sentence-transformers")   # pip install "lblkit[embeddings]"
    enc = sentence_transformer("all-mpnet-base-v2")          # or pick the model yourself
    res = compare("eu.md", "us.md", embed=enc)              # or Options(embed=enc)
    res = compare("eu.md", "us.md", embed=enc, mapping="links.csv", align="cca")

An encoder is any callable texts -> array of shape (n, d). compare() normalises the rows, so the
kernel sees unit vectors whatever the encoder returns. Precomputed vectors also work:
compare(a, b, embeddings=(Za, Zb)).

Nothing here is installed with the base package: `pip install "lblkit[embeddings]"` adds
sentence-transformers (and PyTorch). Without it, the default (TF-IDF) works as before and asking for
a sentence encoder raises an ImportError that says what to install. The eval does not test encoders. Where a learned encoder is likely to help, and what it
costs, is written up on the docs page (Kernel two-sample tests > Room for an embedding model).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

Encoder = Callable[[list[str]], np.ndarray]


def sentence_transformer(model: str = "all-MiniLM-L6-v2", *, device: str | None = None, batch_size: int = 64,
                         cache_folder: str | None = None) -> Encoder:
    """A sentence-transformers model as an encoder (needs `pip install "lblkit[embeddings]"`,
    which brings sentence-transformers and PyTorch). The model downloads once to `cache_folder` (or the library default);
    after that it runs offline. Untested here: lblkit does not depend on it."""
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore
    except ImportError as e:  # pragma: no cover - optional
        raise ImportError(
            "Sentence embeddings are an optional extra. Install them with:  pip install \"lblkit[embeddings]\"  "
            "(adds sentence-transformers and PyTorch). The default embed='tfidf' needs nothing extra.") from e
    m = SentenceTransformer(model, device=device, cache_folder=cache_folder)

    def encode(texts: list[str]) -> np.ndarray:
        return np.asarray(m.encode(list(texts), batch_size=batch_size, normalize_embeddings=True), dtype=np.float64)

    encode.__name__ = f"sentence_transformer[{model}]"
    return encode


DEFAULT_MODEL = "all-MiniLM-L6-v2"
_BY_NAME: dict[str, Encoder] = {}


def by_name(spec: str) -> Encoder:
    """Resolve `embed="sentence-transformers"` or `"sentence-transformers:<model>"` to a cached encoder,
    loaded once per process."""
    _, _, model = spec.partition(":")
    model = model or DEFAULT_MODEL
    if model not in _BY_NAME:
        _BY_NAME[model] = cached(sentence_transformer(model))
    return _BY_NAME[model]


def cached(encoder: Encoder) -> Encoder:
    """Wrap an encoder so each distinct text is encoded once per process (compare() and the
    remainder check often embed the same clauses again)."""
    memo: dict[str, np.ndarray] = {}

    def encode(texts: list[str]) -> np.ndarray:
        todo = [t for t in dict.fromkeys(texts) if t not in memo]
        if todo:
            for t, v in zip(todo, np.asarray(encoder(todo), dtype=np.float64)):
                memo[t] = v
        return np.vstack([memo[t] for t in texts])

    encode.__name__ = f"cached[{getattr(encoder, '__name__', 'encoder')}]"
    return encode
