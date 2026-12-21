"""Which number should the gap test compare: similarity, or what look-alike clauses link to?

The uncovered check asks, for an unlinked clause, whether its best candidate looks like a real
match. On near-copies (NIST 800-171 -> 800-53) the best similarity answers that. Across domains
(a vulnerability and an attack technique, a contract clause and a checklist category) a real
partner often shares few words, so a real gap and a forgotten link look alike by similarity.
There, the mapping itself knows more: the clauses that read most like this one are linked
somewhere, and a forgotten link's clause usually has look-alikes pointing at its target.

`rehearse` decides per pair, from the mapping alone. It hides each credibly linked clause's
own links in turn (leave-one-out) and scores it two ways: as a forgotten link (everything
still there) and as a gap (its own targets taken away). Whichever statistic tells the two apart
better (AUC, with a 0.02 margin in favour of plain similarity) is used, and the forgotten-link
rehearsal scores become the conformal reference, so p-values compare like with like.

The choice is made on the same mapping that supplies the reference, so the false-alarm promise
is approximate when neighbours are chosen (one pick from two); measured false-flag shares are in
docs/content/techniques/gaps.md.
"""

from __future__ import annotations

import numpy as np

from .calibrate import auc

NEIGHBOURS = 10   # look-alike clauses that vote (as in lblkit.gaps.bridge)
MARGIN = 0.02     # neighbours must beat similarity by this much in the rehearsal
MIN_LINKED = 20


def neighbour_votes(SS: np.ndarray, rows: list[int], Y: np.ndarray, k: int = NEIGHBOURS) -> np.ndarray:
    """rows x targets: each row's k most similar linked sources (never itself) vote for their
    targets, weighted by similarity (the same vote as lblkit.gaps.bridge's neighbours)."""
    has = Y.sum(1) > 0
    sim = SS[rows].astype(float).copy()
    sim[:, ~has] = -np.inf
    sim[np.arange(len(rows)), rows] = -np.inf
    out = np.zeros((len(rows), Y.shape[1]))
    kk = min(k, int(has.sum()))
    if kk == 0:
        return out
    idx = np.argpartition(-sim, kk - 1, axis=1)[:, :kk]
    w = np.take_along_axis(sim, idx, 1)
    w = np.where(np.isfinite(w), np.clip(w, 0, None), 0.0)
    for r in range(len(rows)):
        out[r] = w[r] @ Y[idx[r]]
    return out


def rehearse(S: np.ndarray, SS: np.ndarray, own: dict[int, list[int]], unlinked: list[int], seed: int = 0,
             S_cand: np.ndarray | None = None) -> dict:
    """own: source row -> its credible target columns. Returns the chosen statistic ("similarity"
    or "neighbours"), the reference scores (`cal`), the scores of the `unlinked` rows (`best`,
    higher = looks like it has a match), the voted target per unlinked row (`top`, neighbours
    only) and the rehearsal AUC of each statistic. `S_cand`: similarities with non-candidate
    targets (stubs) at -inf, used wherever a best match is taken.

    Each linked clause is rehearsed leave-one-out: its own links are hidden and every other linked
    clause votes, exactly as for an unlinked clause at test time (a clause never votes for itself)."""
    Sc = S if S_cand is None else S_cand
    rows = sorted(own)
    sim_cal = np.array([max(S[i, j] for j in own[i]) for i in rows], dtype=float)
    sim_best = np.array([float(Sc[i].max()) for i in unlinked], dtype=float)
    sim_best[~np.isfinite(sim_best)] = 0.0  # every target a stub: nothing to match
    out = {"statistic": "similarity", "cal": sim_cal, "best": sim_best, "rehearsal_auc": {}}
    if len(rows) < MIN_LINKED or not unlinked:
        return out
    Y = np.zeros((S.shape[0], S.shape[1]))
    for i, js in own.items():
        Y[i, js] = 1.0
    V = neighbour_votes(SS, rows, Y)
    miss = {"similarity": [], "neighbours": []}
    gap = {"similarity": [], "neighbours": []}
    for r, i in enumerate(rows):
        mask = np.zeros(S.shape[1], bool)
        mask[own[i]] = True
        miss["similarity"].append(float(Sc[i].max()))
        gap["similarity"].append(float(Sc[i][~mask].max()) if (~mask).any() else 0.0)
        miss["neighbours"].append(float(V[r].max()))
        gap["neighbours"].append(float(V[r][~mask].max()) if (~mask).any() else 0.0)
    for k in miss:
        x = np.r_[gap[k], miss[k]]
        y = np.r_[np.ones(len(gap[k])), np.zeros(len(miss[k]))]
        out["rehearsal_auc"][k] = float(auc(-x, y))
    ra = out["rehearsal_auc"]
    if ra["neighbours"] >= ra["similarity"] + MARGIN:
        Vu = neighbour_votes(SS, unlinked, Y)
        # top = -1 where no look-alike votes at all: there is no voted target to name
        out.update(statistic="neighbours", cal=np.array(miss["neighbours"]), best=Vu.max(1),
                   top=np.where(Vu.max(1) > 0, Vu.argmax(1), -1))
    return out
