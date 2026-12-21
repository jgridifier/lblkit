# Bendable shapes for the learned combiner: held-out before/after

`results.csv` holds two runs of `benchmarks/explain/run.py` on the same seven pairs, tiers and
seeds (100-102): `one weight per clue` (the learned combiner as on main, with the cohort clue)
and `bendable shapes` (`audit(..., shapes="monotone")`):

    python benchmarks/explain/run.py results.csv nist,cftc_units,cuad,dfars_far_hard,kev_attack,ics_mitigation,attack_nist T0,T3,T4 3 benchmarks/cross_domain/data
    BENCH_SHAPES=monotone python benchmarks/explain/run.py ... (same arguments)

`curves.csv` is each clue's learned curve on three real mappings with no errors added:

    python benchmarks/shapes/curves.py curves.csv cuad,dfars_far_hard,kev_attack benchmarks/cross_domain/data

Fixed before the first run and not tuned: bends at the evidence's quartiles (pooled over links
and decoys), the same L2 penalty as the straight-line fit. Two variants were tried afterwards on
four pairs to bring false alarms down, and neither did: bends at the median only, and a 10x
stronger penalty. They are not in the code.
