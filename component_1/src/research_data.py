"""Build scope-aware benchmark and prepare genuinely independent external test data."""
import argparse, ast, json
from pathlib import Path
import pandas as pd
from train_final import ROOT,LABELS,GROUPS,DOM
from final_data import text_key
from external_gold import read,validate

def audit(r,g,out):
    out.mkdir(parents=True,exist_ok=True); rows=[]
    for d in DOM:
        for split in ('train','dev','test'):
            for l in LABELS:
                if GROUPS[l] not in ('COMMON',d.upper()+'_SPECIFIC'):continue
                n=int((g.domain.eq(d)&g.split.eq(split)&g.canonical_aspect.eq(l)).sum()); rows.append({'domain':d,'split':split,'aspect':l,'support':n,'below_10':n<10,'absent':n==0})
    pd.DataFrame(rows).to_csv(out/'support_all_labels.csv',index=False)
    r.assign(no_in_scope_aspect=r.canonical_aspects.map(lambda x:len(json.loads(x))==0)).groupby(['domain','split']).agg(reviews=('review_id','size'),no_in_scope_aspect=('no_in_scope_aspect','sum')).reset_index().to_csv(out/'review_counts.csv',index=False)
    g.groupby(['domain','split','sentiment']).size().rename('pairs').reset_index().to_csv(out/'sentiment_support.csv',index=False)
    if r.review_id.duplicated().any() or g.duplicated(['review_id','canonical_aspect']).any():raise ValueError('duplicate IDs/pairs')
    if r.assign(key=r.text.map(text_key)).groupby('key').split.nunique().max()>1:raise ValueError('cross-split text leakage')
    if not set(g.review_id)<=set(r.review_id):raise ValueError('unmatched gold')
    # Test on canonical positive labels, not independently inferred text labels.
    truth=g.groupby('review_id').canonical_aspect.agg(set).to_dict()
    if any(set(json.loads(x.canonical_aspects))!=truth.get(x.review_id,set()) for x in r.itertuples()):raise ValueError('review/pair labels disagree')

def benchmark(out):
    src=ROOT/'data/final';r=pd.read_csv(src/'reviews.csv');g=pd.read_csv(src/'gold_pairs.csv');s=pd.read_csv(src/'sentiment.csv'); mp=pd.read_csv(ROOT/'taxonomy/mabsa_taxonomy_mapping_v0_2.csv',keep_default_na=False); lookup={(x.domain,x.source_label):x.include for x in mp.itertuples()}; existing=set(r.review_id); seen=set(r.text.map(text_key)); new=[]; raw_count=0; skipped=0
    # Only source reviews with ALL source categories explicitly mapped out-of-scope are valid scoped negatives.
    for d in DOM:
        for split in ('test','dev','train'):
            path=ROOT/f'data/raw/mabsa/{d}/en/{split}.txt'
            for i,line in enumerate(path.read_text(encoding='utf-8').splitlines(),1):
                if not line.strip():continue
                raw_count+=1; text,ann=line.rsplit('####',1); ann=ast.literal_eval(ann); rid=f'{d}_{split}_{i:05d}'
                if rid in existing or text_key(text) in seen:continue
                if not all(lookup.get((d,a[1]))=='no' for a in ann):skipped+=1;continue
                seen.add(text_key(text));new.append({'review_id':rid,'domain':d,'split':split,'text':text,'canonical_aspects':'[]','semantic_groups':'[]','aspect_ids':'[]','num_canonical_aspects':0,'is_multi_label':False})
    r=pd.concat([r,pd.DataFrame(new)],ignore_index=True);out.mkdir(parents=True,exist_ok=True);r.to_csv(out/'reviews.csv',index=False);g.to_csv(out/'gold_pairs.csv',index=False);s.to_csv(out/'sentiment.csv',index=False);audit(r,g,out);(out/'dataset_manifest.json').write_text(json.dumps({'raw_reviews':raw_count,'added_scope_negatives':len(new),'unknown_or_in_scope_unretained_skipped':skipped,'scope':'Only verified mapping exclusions; not universally aspect-free. Historical test remains exploratory.'},indent=2));print('Benchmark reviews',len(r),'added scoped negatives',len(new))

def external(reviews,annotations,status,benchmark_dir,out):
    # Independent external test only; no external gold used for training or calibration in this protocol.
    r=read(reviews);a=validate(r,read(annotations),read(status));b=pd.read_csv(benchmark_dir/'reviews.csv');bg=pd.read_csv(benchmark_dir/'gold_pairs.csv');bs=pd.read_csv(benchmark_dir/'sentiment.csv'); known=set()
    for path in (ROOT/'data/raw/mabsa').glob('*/en/*.txt'):
        known.update(text_key(line.rsplit('####',1)[0]) for line in path.read_text(encoding='utf-8').splitlines() if '####' in line)
    known.update(b.text.map(text_key)); r=r[~r.text.map(text_key).isin(known)].copy();r=r.loc[~r.text.map(text_key).duplicated()].copy()
    if r.empty or set(r.domain)!=set(DOM):raise ValueError('Need nonoverlapping externally annotated reviews in both domains')
    if set(r.review_id)&set(b.review_id):raise ValueError('External review IDs collide with benchmark')
    if 'product_id' in b and set(r.product_id)&set(b.product_id.dropna()):raise ValueError('External test product overlaps training/benchmark products with known IDs')
    if r.groupby('product_id').domain.nunique().max()>1:raise ValueError('inconsistent product domain')
    a=a[a.review_id.isin(r.review_id)].copy();a['split']='test';a['term_evidence']=a.explicit_implicit;a['sentiment_eligible']=a.sentiment.ne('AMBIGUOUS');a['sentiment_id']=a.sentiment.map({'negative':0,'neutral':1,'positive':2}).fillna(-1).astype(int);r['split']='test';r['canonical_aspects']=r.review_id.map(a.groupby('review_id').canonical_aspect.agg(lambda x:json.dumps(sorted(set(x))))).fillna('[]');r2=pd.concat([b[b.split.ne('test')],r],ignore_index=True);g2=pd.concat([bg[bg.split.ne('test')],a],ignore_index=True);s2=pd.concat([bs[bs.split.ne('test')],a[a.sentiment_eligible]],ignore_index=True);audit(r2,g2,out);r2.to_csv(out/'reviews.csv',index=False);g2.to_csv(out/'gold_pairs.csv',index=False);s2.to_csv(out/'sentiment.csv',index=False);r[['review_id','product_id','domain']].to_csv(out/'external_test_products.csv',index=False);(out/'dataset_manifest.json').write_text(json.dumps({'protocol':'M-ABSA train/dev only; external Amazon test only; normalized exact text overlap removed; benchmark product IDs unavailable so cross-source product disjointness cannot be certified','external_reviews':len(r),'excluded':len(read(reviews))-len(r)},indent=2));print('External test reviews',len(r))

def augment(reviews,annotations,status,benchmark_dir,heldout_reviews,out):
    r=read(reviews);a=validate(r,read(annotations),read(status));h=read(heldout_reviews)
    b=pd.read_csv(benchmark_dir/'reviews.csv');bg=pd.read_csv(benchmark_dir/'gold_pairs.csv');bs=pd.read_csv(benchmark_dir/'sentiment.csv')
    known=set(b.text.map(text_key))|set(h.text.map(text_key))
    for path in (ROOT/'data/raw/mabsa').glob('*/en/*.txt'):
        known.update(text_key(line.rsplit('####',1)[0]) for line in path.read_text(encoding='utf-8').splitlines() if '####' in line)
    r=r[~r.product_id.isin(h.product_id)&~r.text.map(text_key).isin(known)].copy();r=r.loc[~r.text.map(text_key).duplicated()].copy()
    if r.empty or set(r.review_id)&set(b.review_id):raise ValueError('No independent augmentation reviews or duplicate review IDs')
    a=a[a.review_id.isin(r.review_id)].copy();a['split']='train';a['term_evidence']=a.explicit_implicit;a['sentiment_eligible']=a.sentiment.ne('AMBIGUOUS');a['sentiment_id']=a.sentiment.map({'negative':0,'neutral':1,'positive':2}).fillna(-1).astype(int);r['split']='train';r['canonical_aspects']=r.review_id.map(a.groupby('review_id').canonical_aspect.agg(lambda x:json.dumps(sorted(set(x))))).fillna('[]')
    r2=pd.concat([b,r],ignore_index=True);g2=pd.concat([bg,a],ignore_index=True);s2=pd.concat([bs,a[a.sentiment_eligible]],ignore_index=True);audit(r2,g2,out);r2.to_csv(out/'reviews.csv',index=False);g2.to_csv(out/'gold_pairs.csv',index=False);s2.to_csv(out/'sentiment.csv',index=False);(out/'dataset_manifest.json').write_text(json.dumps({'protocol':'Benchmark plus independently human-annotated targeted training reviews; representative held-out products and exact text excluded','added_training_reviews':len(r),'heldout_products':int(h.product_id.nunique())},indent=2));print('Added annotated training reviews',len(r))

if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='action',required=True);b=sub.add_parser('benchmark');b.add_argument('--output',type=Path,required=True);e=sub.add_parser('external');
    for k in ['reviews','annotations','status','benchmark-dir','output']:e.add_argument('--'+k,type=Path,required=True)
    u=sub.add_parser('augment')
    for k in ['reviews','annotations','status','benchmark-dir','heldout-reviews','output']:u.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    if a.action=='benchmark':benchmark(a.output)
    elif a.action=='augment':augment(a.reviews,a.annotations,a.status,a.benchmark_dir,a.heldout_reviews,a.output)
    else:external(a.reviews,a.annotations,a.status,a.benchmark_dir,a.output)
