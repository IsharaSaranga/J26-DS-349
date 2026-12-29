"""Import official Laptop-ACOS TSV and evaluate only after taxonomy mapping approval.
Source: https://github.com/NUSTM/ACOS ; Cai, Xia and Yu (ACL 2021).
Official format: sentence TAB aspect_span category polarity opinion_span (repeated).
No fake product identifiers or gold labels. NULL (-1,-1) is annotated implicit aspect.
"""
import argparse,json
from pathlib import Path
import pandas as pd
from train_final import LABELS,GROUPS,ROOT
from external_gold import evaluate
from final_data import text_key
from inference import load_models,infer_aspects,infer_sentiment
import torch

def parse(path):
    rows=[]
    for i,line in enumerate(path.read_text(encoding='utf-8').splitlines(),1):
        text,*quads=line.split('\t'); rid=f'acos_{path.stem}_{i:05}'
        for q in quads:
            if not q.strip():continue
            asp,category,pol,op=q.split(); rows.append({'review_id':rid,'text':text,'source_category':category,'sentiment':{'0':'negative','1':'neutral','2':'positive'}[pol],'explicit_implicit':'implicit' if asp=='-1,-1' else 'explicit'})
    return pd.DataFrame(rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('--tsv',type=Path,required=True);p.add_argument('--mapping',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args(); raw=parse(a.tsv);a.output.mkdir(parents=True,exist_ok=True)
    if not a.mapping:
        raw.groupby('source_category').size().rename('support').reset_index().assign(canonical_aspect='',approved='').to_csv(a.output/'mapping_review_template.csv',index=False); print('Complete approved category mapping before evaluation. Use EXCLUDE for out-of-taxonomy categories.');return
    mp=pd.read_csv(a.mapping,dtype=str,keep_default_na=False)
    if mp.source_category.duplicated().any() or not set(raw.source_category)<=set(mp.source_category) or not mp.approved.str.lower().eq('yes').all() or not mp.canonical_aspect.isin([*LABELS,'EXCLUDE']).all():raise ValueError('Incomplete or invalid approved mapping')
    r=raw.merge(mp[['source_category','canonical_aspect']],on='source_category',validate='many_to_one'); r=r[r.canonical_aspect.ne('EXCLUDE')].copy()
    if not r.canonical_aspect.map(GROUPS).isin(['COMMON','LAPTOP_SPECIFIC']).all():raise ValueError('Invalid laptop aspect mapping')
    # Exclude overlaps against all M-ABSA texts from external assessment.
    original=pd.read_csv(ROOT/'data/processed/mabsa_multilabel_reviews.csv'); overlap=set(original.text.map(text_key)); r=r[~r.text.map(text_key).isin(overlap)]
    if r.empty:raise ValueError('No mapped nonoverlap ACOS reviews')
    a_gold=r.groupby(['review_id','canonical_aspect']).agg(sentiment=('sentiment',lambda x:x.iloc[0] if x.nunique()==1 else 'AMBIGUOUS'),explicit_implicit=('explicit_implicit',lambda x:x.iloc[0] if x.nunique()==1 else 'both')).reset_index(); reviews=r[['review_id','text']].drop_duplicates().assign(domain='laptop'); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); am,at,ac,sm,st,sc=load_models(ROOT,device); rows=[]
    for _,review in reviews.iterrows():
        for asp in infer_aspects(review,am,at,ac,device):
            if asp['canonical_aspect'] not in set(mp.canonical_aspect)-{'EXCLUDE'}: continue
            rows.append({'review_id':review.review_id,**asp,**infer_sentiment(review.text,asp['canonical_aspect'],sm,st,sc,device)})
    preds=pd.DataFrame(rows,columns=['review_id','canonical_aspect','semantic_group','aspect_probability','aspect_threshold','predicted_sentiment','p_negative','p_neutral','p_positive','sentiment_confidence','sentiment_score']);preds.to_csv(a.output/'predictions.csv',index=False);a_gold.to_csv(a.output/'mapped_gold.csv',index=False); result=evaluate(reviews,a_gold,preds); result.update({'original_annotations':len(raw),'mapped_nonoverlap_annotations':len(r),'scope':'mapped subset; explicit/implicit gold recall; excluded categories not evaluated'});(a.output/'metrics.json').write_text(json.dumps(result,indent=2));print(result)
if __name__=='__main__':main()
