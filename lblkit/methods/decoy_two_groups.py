"""Label-free calibration from decoy links made inside the corpus pair being audited."""

from __future__ import annotations

import numpy as np

from lblkit.methods import Method


class DecoyTwoGroups:
    """Calibrator with the optional ``adapt`` hook: ignores labels from other corpus pairs and
    learns P(wrong | score) from this pair's own decoys (known-wrong links)."""

    def __init__(self, n_boot: int = 20, seed: int = 0):
        self.n_boot, self.seed = n_boot, seed
        self.tg = None
        self._boot = []

    def fit(self, scores, labels):  # labels from another pair are exactly what does not travel
        return self

    def adapt(self, link_scores, decoy_scores):
        from lblkit.calib import TwoGroups

        x, d = np.asarray(link_scores, float), np.asarray(decoy_scores, float)
        self.tg = TwoGroups().fit(x, d)
        rng = np.random.default_rng(self.seed)
        self._boot = []
        for _ in range(self.n_boot):
            try:
                self._boot.append(TwoGroups().fit(x[rng.integers(0, len(x), len(x))], d[rng.integers(0, len(d), len(d))]))
            except ValueError:
                pass
        return self

    def predict(self, scores):
        if self.tg is None:
            raise RuntimeError("decoy_two_groups needs adapt(link_scores, decoy_scores) before predict")
        s = np.asarray(scores, float)
        p = self.tg.predict(s)
        if not self._boot:
            return p, p, p
        b = np.vstack([t.predict(s) for t in self._boot])
        return p, np.minimum(p, np.quantile(b, 0.05, axis=0)), np.maximum(p, np.quantile(b, 0.95, axis=0))


def decoy_two_groups():
    return DecoyTwoGroups()


METHOD = Method(
    name="decoy_two_groups",
    kind="calibrator",
    fn=decoy_two_groups,
    summary="Makes known-wrong decoy links inside the pair, scores them like real links, and reads "
            "P(wrong) from how decoy-like each real link looks; needs no labels.",
    reference="Elias & Gygi 2007 (target-decoy); Storey 2002 (share of nulls); Efron 2001 (local false discovery rate)",
    status="experimental",
    intuition=(
        "Wrong links look alike in every corpus pair, right links do not. So build the picture of a wrong "
        "link fresh in each pair: link sources to targets they do not link, score those decoys, and see how "
        "much of the real mapping sits where the decoys sit. That share, spread by score, is the probability."
    ),
    tags=("calibration", "no-labels", "adaptive"),
)
