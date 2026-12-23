# Source-cohort clue: held-out before/after

`results.csv` holds two runs of `benchmarks/explain/run.py` on the same seven pairs, tiers and
seeds (100-102), one on main before the clue (`before (main)`) and one with it (`with cohort
clue`):

    python benchmarks/explain/run.py results.csv nist,cftc_units,cuad,dfars_far_hard,kev_attack,ics_mitigation,attack_nist T0,T3,T4 3 benchmarks/cross_domain/data

Nothing about the clue was tuned: k = 3 nearest cohort members was fixed before the first run,
and the combiner decides per pair how much weight the clue gets.
