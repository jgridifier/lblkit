"""Normalised compression distance with zlib."""

from __future__ import annotations

import zlib

import numpy as np

from lblkit.methods import Method


def ncd(a: list[str], b: list[str]) -> np.ndarray:
    ea = [x.lower().encode() for x in a]
    eb = [x.lower().encode() for x in b]
    ca = [len(zlib.compress(x, 6)) for x in ea]
    cb = [len(zlib.compress(x, 6)) for x in eb]
    S = np.zeros((len(a), len(b)))
    for i, x in enumerate(ea):
        for j, y in enumerate(eb):
            cxy = len(zlib.compress(x + b" " + y, 6))
            S[i, j] = 1.0 - (cxy - min(ca[i], cb[j])) / max(ca[i], cb[j])
    return S


METHOD = Method(
    name="ncd",
    kind="similarity",
    fn=ncd,
    summary="One minus the normalised compression distance (zlib): how much one text helps compress the other.",
    reference="Cilibrasi & Vitanyi 2005, Clustering by compression (after Kolmogorov complexity)",
    status="baseline",
    intuition=(
        "Zip two clauses together. If the pair zips to little more than the bigger one alone, "
        "they share a lot. No vocabulary, no training, any language. Slow: one compression per pair."
    ),
    tags=("compression", "no-training", "kolmogorov"),
)
