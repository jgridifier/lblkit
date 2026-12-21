# Adaptive false-alarm control for gap calls: held-out before/after

`results.csv`: `python benchmarks/gap_fdr/run.py results.csv nist,cftc_units 5` on seeds 100-104,
which the scoreboard (seeds 0-2) never uses. `bh` is plain Benjamini-Hochberg, `adaptive` the new
default. `null_share_mean` is the estimated share of unlinked clauses that are not gaps (truth:
0.5 in every run). Nothing was tuned: lambda = 1/2, moved to the K/(n+1) grid the proof needs.

The cross-domain pairs (CUAD, CISA KEV, ICS, ATT&CK, DFARS -> FAR) were also run during
development: neither version calls any gap there, because a gap's closest target is as close as
real matches are.

`statistic.csv`: `python benchmarks/gap_fdr/statistic.py statistic.csv nist,cuad,kev_attack,ics_mitigation,attack_nist,dfars_far_hard 3 benchmarks/cross_domain/data`
compares `gap_statistic="similarity"` with `"auto"` (the rehearsed choice), seeds 100-102.
Fixed before the first run: ten neighbours, five folds, a 0.02 margin for similarity.
