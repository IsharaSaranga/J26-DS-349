"""Aggregate actual results, not placeholder scores. Review-paired CIs conditional on each seed."""
import json
from pathlib import Path
import pandas as pd
import numpy as np
from og_report import paired_bootstrap


def summarize_research(root):
    root=Path(root); comparisons=[]; metrics=[]; joints=[]; risks=[]; transfers=[]; params=[]; noaspect=[]; grouped=[]; matched=[]
    manifest=json.loads((root/'manifest.json').read_text()) if (root/'manifest.json').exists() else {}
    data_dir=Path(manifest.get('settings',{}).get('data_dir','data/research_benchmark'))
    reviews=pd.read_csv(data_dir/'reviews.csv') if (data_dir/'reviews.csv').exists() else pd.DataFrame()
    products=reviews.set_index('review_id').product_id.dropna().to_dict() if 'product_id' in reviews else {}
    for sd in sorted(root.glob('seed_*')):
        seed=int(sd.name.split('_')[-1]); scenarios=[sd,*sorted(sd.glob('low_*'))]
        for sc in scenarios:
            label='full' if sc==sd else sc.name
            for folder in sorted(sc.iterdir()):
                if not folder.is_dir():continue
                ident={'seed':seed,'scenario':label,'model':folder.name}
                if (folder/'metrics.csv').exists():
                    f=pd.read_csv(folder/'metrics.csv'); f=f.assign(**ident); metrics.append(f)
                for pc in folder.glob('parameter_counts*.json'):params.append({**ident,'branch':pc.stem,**json.loads(pc.read_text())})
                if (folder/'end_to_end_metrics.json').exists():
                    for key,value in json.loads((folder/'end_to_end_metrics.json').read_text()).items():
                        if isinstance(value,dict) and 'f1' in value:joints.append({**ident,'tuple_type':key,**value})
                if (folder/'joint_risk_coverage.csv').exists():matched.append(pd.read_csv(folder/'joint_risk_coverage.csv').assign(**ident))
                if (folder/'predictions.csv').exists():
                    pr=pd.read_csv(folder/'predictions.csv').groupby('review_id')[['gold','predicted']].max(); empty=pr[pr.gold.eq(0)]; noaspect.append({**ident,'no_scope_reviews':len(empty),'false_positive_review_rate':float(empty.predicted.mean()) if len(empty) else np.nan})
                if (folder/'joint_calibration_metrics.csv').exists():
                    f=pd.read_csv(folder/'joint_calibration_metrics.csv'); risks.append(f.assign(**ident))
            a=sc/'ogust'/'predictions.csv'
            if not a.exists():continue
            for folder in sorted(sc.iterdir()):
                b=folder/'predictions.csv'
                if folder.name=='ogust' or not b.exists():continue
                x=pd.read_csv(a); y=pd.read_csv(b); keys=['review_id','canonical_aspect']; z=x.merge(y,on=keys,suffixes=('_a','_b'),validate='one_to_one')
                if len(z)!=len(x) or len(z)!=len(y) or not z.gold_a.eq(z.gold_b).all():raise ValueError('Unmatched comparison predictions')
                comparisons.append({'seed':seed,'scenario':label,'reference':folder.name,**paired_bootstrap(a,b,n=2000,seed=seed)})
                if all(x in products for x in z.review_id):
                    z['product_id']=z.review_id.map(products); rng=np.random.default_rng(seed)
                    for k in ('a','b'):
                        z['tp_'+k]=z.gold_a*z['predicted_'+k]; z['fp_'+k]=(1-z.gold_a)*z['predicted_'+k]; z['fn_'+k]=z.gold_a*(1-z['predicted_'+k])
                    c=z.groupby('product_id')[[f'{m}_{k}' for k in ('a','b') for m in ('tp','fp','fn')]].sum().to_numpy(); f=lambda v:2*v[0]/max(1,2*v[0]+v[1]+v[2]); delta=lambda v:f(v[:3])-f(v[3:]); vals=[delta(c[rng.integers(0,len(c),len(c))].sum(0)) for _ in range(2000)]
                    grouped.append({'seed':seed,'scenario':label,'reference':folder.name,'products':len(c),'delta_micro_f1':delta(c.sum(0)),'ci_lower':float(np.percentile(vals,2.5)),'ci_upper':float(np.percentile(vals,97.5))})
                for aspect,g in z.groupby('canonical_aspect'):
                    support=int(g.gold_a.sum()); f1=lambda col:2*((g.gold_a==1)&(g[col]==1)).sum()/max(1,g.gold_a.sum()+g[col].sum())
                    transfers.append({'seed':seed,'scenario':label,'reference':folder.name,'aspect':aspect,'group':g.semantic_group_a.iloc[0],'support':support,'delta_f1':f1('predicted_a')-f1('predicted_b') if support else np.nan})
    for name,rows in [('paired_bootstrap_by_seed',comparisons),('joint_tuple_results',joints),('joint_reliability_results',risks),('parameter_counts',params),('aspect_transfer_all_support',transfers),('research_metrics',metrics),('no_aspect_false_positives',noaspect),('product_bootstrap_by_seed',grouped),('joint_matched_coverage',matched)]:
        if rows: (pd.concat(rows,ignore_index=True) if isinstance(rows[0],pd.DataFrame) else pd.DataFrame(rows)).to_csv(root/f'{name}.csv',index=False)
    if metrics:
        m=pd.concat(metrics); cols=['micro_f1','macro_f1','supported_macro_f1']; agg=m.groupby(['scenario','model','slice'])[cols].agg(['mean','std','count']); agg.columns=['_'.join(c) for c in agg.columns]; agg.reset_index().to_csv(root/'research_mean_std.csv',index=False)
    if transfers:
        t=pd.DataFrame(transfers); t=t[t.support>=10].copy(); t['negative']=t.delta_f1<0
        if len(t):t.groupby(['seed','scenario','reference','group']).agg(labels=('aspect','count'),negative_transfer_rate=('negative','mean'),mean_transfer_gain=('delta_f1','mean')).reset_index().to_csv(root/'transfer_by_group.csv',index=False)
if __name__=='__main__':
    import sys
    summarize_research(sys.argv[1])
