"""Re-evaluate saved test predictions without retraining or changing thresholds."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]

def read_predictions(root):
    groups = yaml.safe_load((root/'taxonomy/aspect_taxonomy_v0_2.yaml').read_text())['groups']
    labels = sum(groups.values(), [])
    files = [root/'tests/fixtures/historical/baseline_test_predictions.csv', root/'tests/fixtures/historical/transfer_test_predictions.csv']
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    gold = pd.read_csv(root/'data/processed/mabsa_multilabel_reviews.csv')
    gold = gold[gold.split.eq('test')].set_index('review_id')
    arrays = {}
    for model, part in d.groupby('model'):
        part = part.set_index('review_id').reindex(gold.index)
        if len(d[d.model.eq(model)]) != len(gold) or part.true_aspects.isna().any():
            raise ValueError(f'{model}: incomplete or duplicate test IDs')
        y, p, mask = [], [], []
        for rid, row in part.iterrows():
            actual, pred = set(json.loads(row.true_aspects)), set(json.loads(row.predicted_aspects))
            if actual != set(json.loads(gold.loc[rid,'canonical_aspects'])) or row.domain != gold.loc[rid,'domain']:
                raise ValueError(f'{model}: mismatching gold data {rid}')
            if (actual|pred)-set(labels): raise ValueError('Unknown label')
            valid = set(groups['COMMON']+groups[row.domain.upper()+'_SPECIFIC'])
            y.append([l in actual for l in labels]); p.append([l in pred for l in labels]); mask.append([l in valid for l in labels])
        arrays[model] = tuple(np.array(a, dtype=bool) for a in (y,p,mask))
    return gold, labels, groups, arrays

def stats(y,p,m):
    tp=(y&p&m).sum(0); fp=(~y&p&m).sum(0); fn=(y&~p&m).sum(0)
    denom=2*tp+fp+fn
    f=np.divide(2*tp,denom,out=np.zeros_like(tp,dtype=float),where=denom>0)
    eligible=m.any(0); supported=(y&m).any(0)
    return dict(micro_f1=float(2*tp.sum()/max(1,denom.sum())), macro_f1=float(f[eligible].mean()) if eligible.any() else np.nan,
                macro_f1_gold_supported=float(f[supported].mean()) if supported.any() else np.nan,
                exact_match=float(((y==p)|~m).all(1).mean()), hamming_loss=float(((y!=p)&m).sum()/max(1,m.sum())),
                precision=float(tp.sum()/max(1,(tp+fp).sum())), recall=float(tp.sum()/max(1,(tp+fn).sum())),
                invalid_predictions=int((p&~m).sum()), gold_positive=int((y&m).sum()), predicted_positive=int((p&m).sum()))

def run(root, n_boot=2000):
    gold, labels, groups, arrays=read_predictions(root)
    out=root/'results/audit'; out.mkdir(parents=True,exist_ok=True)
    rows=[]; per=[]; group_rows=[]
    for model,(y,p,m) in arrays.items():
        for segment in ['overall','phone','laptop']:
            ix=np.ones(len(gold),bool) if segment=='overall' else gold.domain.eq(segment).to_numpy()
            for scope,mask in [('domain_valid',m),('global',np.ones_like(m))]:
                rows.append(dict(model=model,segment=segment,scope=scope,reviews=int(ix.sum()),**stats(y[ix],p[ix],mask[ix])))
        for j,label in enumerate(labels):
            eligible=m[:,j]; a=y[eligible,j]; b=p[eligible,j]; tp=int((a&b).sum()); fp=int((~a&b).sum()); fn=int((a&~b).sum())
            per.append(dict(model=model,aspect=label,support=int(a.sum()),predicted=int(b.sum()),tp=tp,fp=fp,fn=fn,f1=2*tp/max(1,2*tp+fp+fn)))
        for group,ls in groups.items():
            j=[labels.index(l) for l in ls]; ix=m[:,j].any(1)
            group_rows.append(dict(model=model,semantic_group=group,reviews=int(ix.sum()),**stats(y[ix][:,j],p[ix][:,j],m[ix][:,j])))
    pd.DataFrame(rows).to_csv(out/'fair_model_comparison.csv',index=False)
    pd.DataFrame(per).to_csv(out/'per_aspect_metrics.csv',index=False)
    pd.DataFrame(group_rows).to_csv(out/'semantic_group_comparison.csv',index=False)
    # Paired review-level bootstrap, stratified by domain, fixed test predictions.
    rng=np.random.default_rng(42); boot=[]
    for scope in ['domain_valid','global']:
        for segment in ['overall','phone','laptop']:
            strata=[np.flatnonzero(gold.domain.eq(d).to_numpy()) for d in ['phone','laptop'] if segment in ('overall',d)]
            ids=np.concatenate(strata); samples=[np.concatenate([rng.choice(s,len(s),replace=True) for s in strata]) for _ in range(n_boot)]
            for base in ['b1','b2','b3']:
                def counts(model):
                    y,p,m=arrays[model]; m=m if scope=='domain_valid' else np.ones_like(m); return np.stack([(y&p&m).sum(1),(~y&p&m).sum(1),(y&~p&m).sum(1)],1)
                a,b=counts('b4'),counts(base)
                def f(c): return 2*c[0]/max(1,2*c[0]+c[1]+c[2])
                delta=f(a[ids].sum(0))-f(b[ids].sum(0)); dist=[f(a[i].sum(0))-f(b[i].sum(0)) for i in samples]
                low,high=np.quantile(dist,[.025,.975]); boot.append(dict(scope=scope,segment=segment,comparison=f'b4-{base}',delta_micro_f1=delta,ci_lower=low,ci_upper=high,bootstrap_replicates=n_boot))
    pd.DataFrame(boot).to_csv(out/'paired_bootstrap.csv',index=False)
    s=pd.read_csv(root/'data/processed/mabsa_aspect_sentiment.csv')
    conflict=s.groupby(['split','review_id','canonical_aspect']).sentiment.nunique().gt(1)
    overlap=s.groupby('text').split.nunique().gt(1)
    report={'test_reviews':len(gold),'sentiment_annotations':len(s),'conflicting_review_aspect_pairs':int(conflict.sum()),'conflicts_by_split':conflict.groupby(level=0).sum().astype(int).to_dict(),'exact_text_cross_split_overlap':int(overlap.sum()),'notes':['Historical predictions only; no retraining or threshold changes.','Domain-valid scope excludes invalid labels for ALL models; global scope penalizes invalid predictions.','Macro averages eligible labels including zero-support labels; gold-supported macro also reported.','Bootstrap CIs describe test-review sampling uncertainty, not training-seed variability.','Conflicting canonical sentiment labels and cross-split overlaps require a clean rerun; historical scores retained.']}
    (out/'data_quality.json').write_text(json.dumps(report,indent=2))
    print(pd.DataFrame(rows).query("segment == 'overall' and scope == 'domain_valid'")[['model','micro_f1','macro_f1','exact_match','invalid_predictions']].to_string(index=False)); print(json.dumps(report,indent=2))
if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--root',type=Path,default=ROOT); parser.add_argument('--bootstrap',type=int,default=2000); args=parser.parse_args(); run(args.root,args.bootstrap)
