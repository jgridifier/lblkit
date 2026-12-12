"""Dev-only choice of eps and tau for lblkit.ot (seeds 100-104; the eval scores seeds 0-2).

Run from the repo root: python benchmarks/ot_dev/tune.py. Picks: eps=0.1, tau=0.3 (best balance of
NIST/CFTC verify T0/T4 and gap-vs-missing AUC). The full 18-cell grid was run once on Dec 12;
grid_last_run.csv holds the last (shortened) rerun after the gap score stopped being clipped at 0.
"""
# dev-only tuning on seeds 100-104 (eval uses 0-2): verify T0/T4 link AUC + uncovered AUC
import random, itertools, numpy as np, polars as pl, sys
sys.path.insert(0,'.')
from eval.suite import data as D, links as L, stats
from eval.suite.methods import similarity
from lblkit.ot import transport, OTConfig
from lblkit.gaps.calibrate import auc
lds=D.link_datasets()
def verify_auc(d,cfg,mode,seeds):
    sc,yy=[],[]
    for seed in seeds:
        rng=random.Random(seed*17+1); src,tgt=d.src,d.tgt
        S=similarity("tfidf_word",src["text"].to_list(),tgt["text"].to_list())
        sidx={c:i for i,c in enumerate(src["clause_id"].to_list())}; tidx={c:j for j,c in enumerate(tgt["clause_id"].to_list())}
        mc=L._rewire(d.gold,tgt,d.family,rng,mode,S,sidx)
        al=transport(S,cfg,sids=list(sidx),tids=list(tidx),mapping=mc)
        si=np.array([sidx[s] for s in mc["source_id"]]); ti=np.array([tidx[t] for t in mc["target_id"]])
        sc+=al.link_score(si,ti).tolist(); yy+=(~mc["correct"]).to_list()
    return auc(np.array(sc),np.array(yy,bool))
def unc_auc(d,cfg,seeds):
    Y,G=[],[]
    for seed in seeds:
        rng=random.Random(seed); src,tgt=d.src,d.tgt
        m=d.gold.select("source_id","target_id"); reqs=sorted(set(m["source_id"]))
        nh=max(3,min(15,len(reqs)//6)); pick=rng.sample(reqs,2*nh); hidden,gaps=set(pick[:nh]),set(pick[nh:])
        removed=set(m.filter(pl.col("source_id").is_in(list(gaps)))["target_id"])
        tgt_e=tgt.filter(~pl.col("clause_id").is_in(list(removed)))
        m_e=m.filter(~pl.col("source_id").is_in(list(hidden|gaps))&~pl.col("target_id").is_in(list(removed)))
        S=similarity("tfidf_word",src["text"].to_list(),tgt_e["text"].to_list())
        sids=src["clause_id"].to_list()
        al=transport(S,cfg,sids=sids,tids=tgt_e["clause_id"].to_list(),mapping=m_e)
        for i,s in enumerate(sids):
            if s in hidden or s in gaps: Y.append(s in gaps); G.append(al.source_gap[i])
    return auc(np.array(G),np.array(Y,bool))
seeds=range(100,105)
import itertools
rows=[]
for eps,tau in [(0.1,0.1),(0.1,0.3),(0.3,0.3),(0.03,0.1)]:
    for marg in ["uniform","breadth"]:
        cfg=OTConfig(eps=eps,tau=tau,marginals=marg)
        r=dict(eps=eps,tau=tau,marg=marg)
        for d in lds:
            r[f"{d.name}_T0"]=verify_auc(d,cfg,"random",seeds); r[f"{d.name}_T4"]=verify_auc(d,cfg,"lookalike",seeds); r[f"{d.name}_U"]=unc_auc(d,cfg,seeds)
        rows.append(r); print({k:(round(v,3) if isinstance(v,float) else v) for k,v in r.items()},flush=True)
df=pl.DataFrame(rows); df.write_csv('/tmp/dev_tune.csv')
