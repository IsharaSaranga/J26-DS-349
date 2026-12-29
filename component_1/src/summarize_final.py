"""Summaries, transfer gain, paired review-bootstrap and error evidence."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

def summarize(root):
    df=pd.read_csv(root/'summary.csv'); metrics=['micro_f1','macro_f1','exact_match','precision','recall']; df.groupby(['scenario','model'])[metrics].agg(['mean','std','count']).to_csv(root/'mean_std.csv')
    wide=df.pivot(index=['seed','scenario'],columns='model',values='micro_f1'); gains=pd.DataFrame({f'b4_minus_{b}':wide.b4-wide[b] for b in ['b1','b2','b3'] if b in wide}); gains.to_csv(root/'transfer_gains.csv')
    rows=[]
    for seed in sorted(df.seed.unique()):
        base=root/f'seed_{seed}'; p=pd.read_csv(base/'b4/predictions.csv'); keys=['review_id','canonical_aspect']; rng=np.random.default_rng(int(seed));
        for b in ['b1','b2','b3','b4_no_gate','b4_no_hierarchy','b4_unweighted']:
            q=pd.read_csv(base/b/'predictions.csv'); m=p.merge(q,on=keys,suffixes=('_b4','_other'),validate='one_to_one'); assert len(m)==len(p)==len(q) and (m.gold_b4==m.gold_other).all()
            for suffix in ['b4','other']:
                g=m.gold_b4.astype(bool); pred=m[f'predicted_{suffix}'].astype(bool); m[f'tp_{suffix}']=g&pred; m[f'fp_{suffix}']=~g&pred; m[f'fn_{suffix}']=g&~pred
            agg=m.groupby('review_id')[[f'{c}_{s}' for s in ['b4','other'] for c in ['tp','fp','fn']]].sum(); dom=m.drop_duplicates('review_id').set_index('review_id').loc[agg.index,'domain_b4']; arr=agg.to_numpy(); strata=[np.flatnonzero(dom.to_numpy()==d) for d in dom.unique()]
            def f(v): return 2*v[0]/max(1,2*v[0]+v[1]+v[2])
            def delta(v): return f(v[:3])-f(v[3:])
            boot=[delta(arr[np.concatenate([rng.choice(i,len(i),replace=True) for i in strata])].sum(0)) for _ in range(2000)]
            rows.append({'seed':seed,'comparison':f'b4-{b}','delta':delta(arr.sum(0)),'ci_low':np.quantile(boot,.025),'ci_high':np.quantile(boot,.975),'unit':'review; stratified domain; fixed trained models'})
    pd.DataFrame(rows).to_csv(root/'paired_bootstrap.csv',index=False)
    stats=[]
    for c in gains:
        v=gains.xs('full',level='scenario')[c].dropna(); p=None
        if len(v)>=5 and np.any(v!=0): p=float(wilcoxon(v).pvalue)
        stats.append({'comparison':c,'n_seeds':len(v),'wilcoxon_p':p,'note':'Not performed with fewer than 5 seeds or all zero differences; low power even with 5.'})
    pd.DataFrame(stats).to_csv(root/'seed_statistics.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);summarize(p.parse_args().root)
