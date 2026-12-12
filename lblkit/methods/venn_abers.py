"""Inductive Venn-Abers calibration."""

from __future__ import annotations

from lblkit.methods import Method


def venn_abers():
    from lblkit.gaps.calibrate import VennAbers

    return VennAbers()


METHOD = Method(
    name="venn_abers",
    kind="calibrator",
    fn=venn_abers,
    summary="Two isotonic fits, one assuming the new link is right and one assuming it is wrong; "
            "their gap is the probability interval.",
    reference="Vovk & Petej 2014, Venn-Abers predictors",
    status="default",
    intuition=(
        "Sort labelled links by raw score and fit the best staircase through the share that were wrong. "
        "Do it twice, pretending the new link is right, then wrong. Where the two staircases agree "
        "the probability is solid; where they split, there were too few labels nearby."
    ),
    tags=("calibration", "distribution-free"),
)
