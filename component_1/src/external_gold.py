"""Annotation worklist, product-held-out splits and external gold evaluation.
No automatic predictions are treated as human gold. Laptop-ACOS mappings must be reviewed.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score
from train_final import LABELS,GROUPS,DOM,SENT,ROOT
from final_data import text_key
from final_metrics import pair_metrics
from prepare_shared_input import prepare

KEYS=['review_id','product_id','domain','timestamp','text']
ANNOT=['review_id','canonical_aspect','sentiment','explicit_implicit']
def read(path):return pd.read_csv(path,dtype=str,keep_default_na=False)
def worklist(path,out,n,seed):
    r=prepare(read(path),{k:k for k in KEYS}); r=r.assign(_key=r.text.map(text_key)).drop_duplicates('_key').drop(columns='_key'); samples=[]
    for d in DOM:
        x=r[r.domain.eq(d)]; count=n//2 if d=='phone' else n-n//2
        if len(x)<count: raise ValueError(f'Not enough {d} reviews for balanced sample')
        samples.append(x.sample(n=count,random_state=seed))
    r=pd.concat(samples).sample(frac=1,random_state=seed); out.mkdir(parents=True,exist_ok=True); r.to_csv(out/'reviews.csv',index=False); r[['review_id']].assign(review_complete='').to_csv(out/'review_status_template.csv',index=False); pd.DataFrame(columns=ANNOT).to_csv(out/'annotations_template.csv',index=False); r.sample(frac=.2,random_state=seed).to_csv(out/'double_annotation_reviews.csv',index=False)
    print('Worklist only; human labels still required:',len(r))

def validate(r,ann,status):
    if r.review_id.duplicated().any() or status.review_id.duplicated().any() or set(r.review_id)!=set(status.review_id) or not status.review_complete.str.lower().eq('yes').all(): raise ValueError('Every review must be confirmed completely annotated, including no-aspect reviews')
    if not set(ANNOT)<=set(ann) or not set(ann.review_id)<=set(r.review_id): raise ValueError('Invalid annotation IDs or columns')
    if ann.duplicated(['review_id','canonical_aspect']).any(): raise ValueError('One adjudicated canonical pair per review required')
    if not ann.canonical_aspect.isin(LABELS).all() or not ann.sentiment.isin([*SENT,'AMBIGUOUS']).all() or not ann.explicit_implicit.isin(['explicit','implicit','both']).all(): raise ValueError('Invalid annotation labels')
    a=ann[ANNOT].merge(r[['review_id','domain','text','product_id']],on='review_id',validate='many_to_one'); a['semantic_group']=a.canonical_aspect.map(GROUPS)
    if not (a.semantic_group.eq('COMMON')|a.semantic_group.eq(a.domain.str.upper()+'_SPECIFIC')).all():raise ValueError('Domain-incompatible aspect')
    return a

def product_split(r,a,out,seed):
    # Every product remains in one split, stratified by category; at least 3 products/domain.
    if r.groupby('product_id').domain.nunique().max()>1: raise ValueError('Product ID has inconsistent domains')
    rng=np.random.default_rng(seed); mapping={}
    for d in DOM:
        ids=np.array(sorted(r.loc[r.domain.eq(d),'product_id'].unique())); rng.shuffle(ids)
        if len(ids)<3:raise ValueError(f'{d}: at least 3 distinct products required')
        k=max(1,round(len(ids)*.15)); j=max(1,round(len(ids)*.15)); mapping.update({p:'test' if i<k else 'dev' if i<k+j else 'train' for i,p in enumerate(ids)})
    r=r.copy();r['split']=r.product_id.map(mapping); r['_key']=r.text.map(text_key); bad=r.groupby('_key').split.nunique(); r=r[~r._key.isin(bad[bad>1].index)].drop(columns='_key')
    a=a[a.review_id.isin(r.review_id)].copy();a['split']=a.review_id.map(r.set_index('review_id').split); a['term_evidence']=a.explicit_implicit;a['sentiment_eligible']=a.sentiment.ne('AMBIGUOUS');a['sentiment_id']=a.sentiment.map(SENT).fillna(-1).astype(int)
    r['canonical_aspects']=r.review_id.map(a.groupby('review_id').canonical_aspect.agg(lambda x:json.dumps(sorted(set(x))))).fillna('[]');
    if set(r.split)!= {'train','dev','test'} or set(a[a.sentiment_eligible].split)!= {'train','dev','test'}:raise ValueError('Insufficient retained reviews/labels per split')
    out.mkdir(parents=True,exist_ok=True);r.to_csv(out/'reviews.csv',index=False);a.to_csv(out/'gold_pairs.csv',index=False);a[a.sentiment_eligible].to_csv(out/'sentiment.csv',index=False); r[['product_id','domain','split']].drop_duplicates().to_csv(out/'product_split.csv',index=False);print(r.groupby(['domain','split']).size())

def agreement(r,a,b):
    common=set(a.review_id)&set(b.review_id); # callers must supply fully annotated shared review set, including no-aspect status
    ids=set(r.review_id); assert set(a.review_id)<=ids and set(b.review_id)<=ids
    aa=a.set_index(['review_id','canonical_aspect']);bb=b.set_index(['review_id','canonical_aspect']); keys=[(row.review_id,l) for row in r.itertuples() for l in LABELS if GROUPS[l] in ('COMMON',row.domain.upper()+'_SPECIFIC')]; x=[k in aa.index for k in keys];y=[k in bb.index for k in keys]; both=[k for k in keys if k in aa.index and k in bb.index]
    def kap(x,y):
        if not len(x) or len(set(x)|set(y))<2:return None
        return float(cohen_kappa_score(x,y))
    return {'review_count':len(ids),'aspect_kappa':kap(x,y),'shared_aspect_pairs':len(both),'sentiment_kappa':kap([aa.loc[k,'sentiment'] for k in both],[bb.loc[k,'sentiment'] for k in both]),'explicit_implicit_kappa':kap([aa.loc[k,'explicit_implicit'] for k in both],[bb.loc[k,'explicit_implicit'] for k in both])}

def evaluate(r,a,p):
    if not set(p.review_id)<=set(r.review_id) or p.duplicated(['review_id','canonical_aspect']).any():raise ValueError('Prediction ID mismatch or duplicates')
    gold=set(zip(a.review_id,a.canonical_aspect)); pred=set(zip(p.review_id,p.canonical_aspect)); amb=set(zip(a.loc[a.sentiment.eq('AMBIGUOUS'),'review_id'],a.loc[a.sentiment.eq('AMBIGUOUS'),'canonical_aspect'])); g={(x.review_id,x.canonical_aspect,x.sentiment) for x in a.itertuples() if (x.review_id,x.canonical_aspect) not in amb}; q={(x.review_id,x.canonical_aspect,x.predicted_sentiment) for x in p.itertuples() if (x.review_id,x.canonical_aspect) not in amb}; result={'reviews':len(r),'aspect':pair_metrics(gold,pred),'aspect_sentiment':pair_metrics(g,q),'ambiguous_pairs_excluded':len(amb),'explicit_implicit_gold_recall':{}}
    for t,sub in a.groupby('explicit_implicit'):
        k=set(zip(sub.review_id,sub.canonical_aspect)); result['explicit_implicit_gold_recall'][t]={'support':len(k),'recall':len(k&pred)/len(k)}
    return result

def main():
    p=argparse.ArgumentParser(); subs=p.add_subparsers(dest='action',required=True); w=subs.add_parser('sample'); w.add_argument('--input',type=Path,required=True);w.add_argument('--output',type=Path,required=True);w.add_argument('--n',type=int,default=800);w.add_argument('--seed',type=int,default=42)
    for name in ['split','evaluate','agreement']:
        q=subs.add_parser(name);q.add_argument('--reviews',type=Path,required=True);q.add_argument('--annotations',type=Path,required=True);q.add_argument('--status',type=Path,required=True);q.add_argument('--output',type=Path,required=True)
        if name=='split':q.add_argument('--seed',type=int,default=42)
        elif name=='evaluate':q.add_argument('--predictions',type=Path,required=True);q.add_argument('--coverage',type=Path,required=True)
        else:q.add_argument('--second-annotations',type=Path,required=True);q.add_argument('--second-status',type=Path,required=True)
    x=p.parse_args()
    if x.action=='sample':return worklist(x.input,x.output,x.n,x.seed)
    r=read(x.reviews); a=validate(r,read(x.annotations),read(x.status))
    if x.action=='split':return product_split(r,a,x.output,x.seed)
    if x.action=='evaluate':
        cov=read(x.coverage);assert not cov.review_id.duplicated().any() and set(cov.review_id)==set(r.review_id); pred=read(x.predictions); assert set(cov.loc[cov.status.eq('predicted'),'review_id'])==set(pred.review_id) and cov.status.isin(['predicted','no_aspect_detected']).all(); result=evaluate(r,a,pred)
    else:result=agreement(r,a,validate(r,read(x.second_annotations),read(x.second_status)))
    x.output.parent.mkdir(parents=True,exist_ok=True);x.output.write_text(json.dumps(result,indent=2,allow_nan=False));print(result)
if __name__=='__main__':main()
