"""Preserve original benchmark; build leakage-controlled canonical benchmark."""
from pathlib import Path
import argparse, json, re, unicodedata
import pandas as pd
import numpy as np

def text_key(x):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', str(x)).casefold()).strip()

def prepare(root, out):
    raw = root/'data/processed'
    r = pd.read_csv(raw/'mabsa_multilabel_reviews.csv', keep_default_na=False)
    s = pd.read_csv(raw/'mabsa_aspect_sentiment.csv', keep_default_na=False)
    if r.review_id.duplicated().any(): raise ValueError('duplicate review ID')
    assert set(s.review_id) <= set(r.review_id)
    r['text_key'] = r.text.map(text_key)
    priority = {'train':0,'dev':1,'test':2}
    r['_priority'] = r.split.map(priority)
    if r._priority.isna().any(): raise ValueError('invalid split')
    # Protect test first, then dev; retain same-split distinct annotated IDs.
    keep = r._priority.eq(r.groupby('text_key')._priority.transform('max'))
    dropped = r.loc[~keep].drop(columns=['_priority','text_key'])
    r = r.loc[keep].drop(columns=['_priority','text_key'])
    s = s[s.review_id.isin(r.review_id)].copy()
    keys=['review_id','canonical_aspect']
    s['null_flag']=s.is_null_aspect_term.astype(str).str.lower().eq('true')
    def evidence(x):
        return 'null_only' if x.all() else 'explicit_term' if not x.any() else 'mixed_term'
    a=s.groupby(keys,sort=False).agg(sentiment_count=('sentiment','nunique'),sentiment_set=('sentiment',lambda x:'|'.join(sorted(set(x)))), term_evidence=('null_flag',evidence)).reset_index()
    a=a.merge(s.drop_duplicates(keys)[['review_id','canonical_aspect','domain','split','text','semantic_group','sentiment','sentiment_id']],on=keys,validate='one_to_one')
    conflict=a.sentiment_count.gt(1)
    a['sentiment_eligible']=~conflict
    a.loc[conflict,'sentiment']='AMBIGUOUS'; a.loc[conflict,'sentiment_id']=-1
    # The 3-class classifier never sees conflicting review/aspect labels.
    eligible=a[a.sentiment_eligible].copy()
    out.mkdir(parents=True,exist_ok=True)
    r.to_csv(out/'reviews.csv',index=False); a.to_csv(out/'gold_pairs.csv',index=False)
    eligible.to_csv(out/'sentiment.csv',index=False); dropped.to_csv(out/'cross_split_exclusions.csv',index=False)
    a[conflict].to_csv(out/'ambiguous_sentiment_pairs.csv',index=False)
    counts=a.groupby(['domain','split','semantic_group','canonical_aspect']).size().rename('positive_support').reset_index()
    counts.to_csv(out/'aspect_support.csv',index=False)
    report={'original_review_count':len(keep),'retained_reviews':len(r),'cross_split_exclusions':len(dropped),'original_annotation_rows':len(pd.read_csv(raw/'mabsa_aspect_sentiment.csv')),'retained_annotation_rows':len(s),'canonical_pairs':len(a),'ambiguous_pairs':int(conflict.sum()),'eligible_sentiment_pairs':len(eligible),'review_split_counts':r.groupby('split').size().to_dict(),'term_evidence_counts':a.term_evidence.value_counts().to_dict(),'policy':'test > dev > train for normalized duplicate text; same-split distinct IDs retained; ambiguous canonical sentiments excluded only from 3-class targets; null_only is proxy, not verified implicit gold'}
    (out/'data_quality.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2)); return report

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]); p.add_argument('--output',type=Path); a=p.parse_args(); prepare(a.root,a.output or a.root/'data/final')
