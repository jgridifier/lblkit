"""Does capping the structure weight of ot_mapping_structure help? Held-out seeds 100-102.

    python benchmarks/ot_explain/structure_cap.py [XDOMAIN_DATA_DIR]

The weight is the mapping's redundancy (alpha=1, adapt=True); a cap c scales it to min(redundancy, c)."""
import sys, random
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.argv = ["x", "/tmp", "nist", "1", sys.argv[1] if len(sys.argv) > 1 else "benchmarks/cross_domain/data"]
src_code = open(ROOT / "benchmarks" / "ot_explain" / "run.py").read().split('cause_rows, cf_rows')[0]
exec(src_code)
from lblkit.gaps.calibrate import auc
from lblkit.ot.mapstruct import redundancy, adjacency
rows = []
for nm in ["nist", "cftc_units", "attack_nist", "kev_attack", "cuad", "ics_mitigation"]:
    d = load(nm)
    for tk in ("T0", "T3", "T4"):
        surf, mode = L.VERIFY_TIERS[tk]
        res = {}
        for seed in range(100, 103):
            rng = random.Random(seed * 17 + 1)
            src, tgt = (L.surface(d, surf, seed) if nm in ("nist", "cftc_units") else (d.src, d.tgt))
            S = np.asarray(similarity("tfidf_word", src["text"].to_list(), tgt["text"].to_list()), float)
            sids, tids = src["clause_id"].to_list(), tgt["clause_id"].to_list()
            mc = L._rewire(d.gold, tgt, d.family, rng, mode, S, {c: i for i, c in enumerate(sids)})
            m2 = mc.select("source_id", "target_id")
            rho = redundancy(adjacency(sids, tids, m2))
            for cap in (None, 0.5, 0.7, 0.85):
                a = 1.0 if cap is None or rho <= cap else cap / rho
                mp, sc, _ = mapstruct_scores(S, sids, tids, m2, replace(CONFIG, alpha=a))
                y = (~mp.join(mc, on=["source_id", "target_id"], how="left")["correct"]).to_numpy()
                res.setdefault(cap, ([], []))
                res[cap][0].append(sc); res[cap][1].append(y)
        for cap, (S_, Y_) in res.items():
            rows.append({"dataset": nm, "tier": tk, "cap": str(cap), "auc": auc(np.concatenate(S_), np.concatenate(Y_))})
        print(nm, tk, {r["cap"]: round(r["auc"], 3) for r in rows[-4:]}, flush=True)
pl.DataFrame(rows).write_csv(str(ROOT / "benchmarks" / "ot_explain" / "structure_cap.csv"))
