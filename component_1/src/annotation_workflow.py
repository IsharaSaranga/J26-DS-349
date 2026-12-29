"""Prepare independent representative and targeted human-annotation worklists, not generated labels."""
import argparse, json,re
from pathlib import Path
import pandas as pd
from train_final import ROOT,LABELS,GROUPS,DOM
from og_ontology import load_ontology,GROUP_NAMES
from prepare_shared_input import prepare
from final_data import text_key
from external_gold import worklist

def ontology_template(out):
    ont=load_ontology();out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame([{'aspect':l,'group':GROUPS[l],'cluster':ont.clusters[ont.cluster_id[j]],'definition':ont.descriptions[j],'reviewer_1_approve':'','reviewer_2_approve':'','category_mask_valid':'','proposed_revision':'','rationale':''} for j,l in enumerate(LABELS)]).to_csv(out/'ontology_review.csv',index=False)
    pd.DataFrame([{'aspect_a':l,'aspect_b':k,'cluster':ont.clusters[ont.cluster_id[i]],'reviewer_1_related':'','reviewer_2_related':'','rationale':''} for i,l in enumerate(LABELS) for j,k in enumerate(LABELS) if i<j and ont.cluster_id[i]==ont.cluster_id[j]]).to_csv(out/'ontology_edges_review.csv',index=False)

def sample(input,out,n,seed):
    if out.exists() and any(out.iterdir()):raise ValueError('Choose new empty annotation directory')
    r=prepare(pd.read_csv(input,dtype=str,keep_default_na=False),{k:k for k in ['review_id','product_id','domain','timestamp','text']}); known=set()
    for path in (ROOT/'data/raw/mabsa').glob('*/en/*.txt'):known.update(text_key(l.rsplit('####',1)[0]) for l in path.read_text(encoding='utf-8').splitlines() if '####' in l)
    r=r[~r.text.map(text_key).isin(known)].copy();r=r.loc[~r.text.map(text_key).duplicated()].copy();out.mkdir(parents=True,exist_ok=True);r.to_csv(out/'eligible_pool.csv',index=False)
    worklist(out/'eligible_pool.csv',out/'representative',n,seed)
    held=pd.read_csv(out/'representative/reviews.csv',dtype=str); pool=r[~r.product_id.isin(held.product_id)].copy(); ont=load_ontology(); support=pd.read_csv(ROOT/'data/research_benchmark/support_all_labels.csv'); rare=support[(support.split.eq('train')) & (support.support<30)]; rows=[]
    for item in rare.itertuples():
        j=LABELS.index(item.aspect); words=[w for w in re.findall(r'\w+',item.aspect.replace('_',' ')+' '+ont.descriptions[j]) if len(w)>2 and w not in {'quality','overall','system','power','speed'}]; pattern=r'\b(?:'+ '|'.join(re.escape(w) for w in sorted(set(words)))+r')\b'; hits=pool[pool.domain.eq(item.domain)&pool.text.str.contains(pattern,case=False,regex=True,na=False)]
        if len(hits):rows.append(hits.sample(min(50,len(hits)),random_state=seed).assign(sampling_hint=item.aspect))
    if rows:
        t=pd.concat(rows); hints=t.groupby('review_id').sampling_hint.agg(lambda x:'|'.join(sorted(set(x)))); t=t.drop_duplicates('review_id').drop(columns='sampling_hint'); td=out/'targeted';td.mkdir();t.to_csv(td/'reviews.csv',index=False);t[['review_id']].assign(review_complete='').to_csv(td/'review_status_template.csv',index=False);pd.DataFrame(columns=['review_id','canonical_aspect','sentiment','explicit_implicit']).to_csv(td/'annotations_template.csv',index=False);t[['review_id']].assign(sampling_hint=t.review_id.map(hints)).to_csv(td/'sampling_hints_not_gold.csv',index=False);t.sample(frac=.2,random_state=seed).to_csv(td/'double_annotation_reviews.csv',index=False)
    print('Human labels required. Targeted reviews excluded by representative product ID; do not mix challenge and representative metrics.')
if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='action',required=True);o=sub.add_parser('ontology');o.add_argument('--output',type=Path,required=True);s=sub.add_parser('sample');s.add_argument('--input',type=Path,required=True);s.add_argument('--output',type=Path,required=True);s.add_argument('--n',type=int,default=1000);s.add_argument('--seed',type=int,default=42);a=p.parse_args();ontology_template(a.output) if a.action=='ontology' else sample(a.input,a.output,a.n,a.seed)
