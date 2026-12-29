"""Reproducible RoBERTa experiments; never overwrite historical historical results."""
import argparse, json, random, gc, hashlib, platform
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from scipy.special import softmax, expit
from sklearn.metrics import confusion_matrix
import yaml
from final_metrics import binary_metrics, tune_thresholds, threshold_matrix, temperature, calibration, pair_metrics
from final_data import prepare
from research_selection import selection, supported_macro

ROOT=Path(__file__).resolve().parents[1]
TAX=yaml.safe_load((ROOT/'taxonomy/aspect_taxonomy_v0_2.yaml').read_text())['groups']
LABELS=sum([TAX[k] for k in ('COMMON','PHONE_SPECIFIC','LAPTOP_SPECIFIC')],[])
GROUPS={l:g for g,ls in TAX.items() for l in ls}
DOM={'phone':0,'laptop':1}; SENT={'negative':0,'neutral':1,'positive':2}

def dump(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(obj,indent=2,allow_nan=False))

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def mask_for(domains):
    return np.array([[GROUPS[l] in ('COMMON',d.upper()+'_SPECIFIC') for l in LABELS] for d in domains],dtype=bool)

def labels_for(df):
    return np.array([[l in set(json.loads(x)) for l in LABELS] for x in df.canonical_aspects],dtype=np.float32)

class AspectModel(nn.Module):
    def __init__(self, encoder, kind, projection=256, dropout=.2):
        super().__init__(); self.encoder=encoder; self.kind=kind; h=encoder.config.hidden_size
        if kind in ('b1','b2'):
            self.classifier=nn.Sequential(nn.Dropout(dropout),nn.Linear(h,len(LABELS))); return
        def proj(): return nn.Sequential(nn.Linear(h,projection),nn.Tanh(),nn.Dropout(dropout))
        self.shared_proj=proj(); self.phone_private=proj(); self.laptop_private=proj()
        if kind=='b3': self.classifier=nn.Linear(2*projection,len(LABELS)); return
        self.gate=nn.Linear(2*projection,projection)
        if kind=='b4_no_hierarchy': self.classifier=nn.Linear(projection,len(LABELS)); return
        self.common_head=nn.Linear(projection,len(TAX['COMMON'])); self.phone_head=nn.Linear(projection,len(TAX['PHONE_SPECIFIC'])); self.laptop_head=nn.Linear(projection,len(TAX['LAPTOP_SPECIFIC']))
    def forward(self,input_ids,attention_mask,domain_id):
        pooled=self.encoder(input_ids=input_ids,attention_mask=attention_mask).last_hidden_state[:,0,:]
        if self.kind in ('b1','b2'): return self.classifier(pooled)
        shared=self.shared_proj(pooled); private=torch.where(domain_id[:,None]==0,self.phone_private(pooled),self.laptop_private(pooled))
        if self.kind=='b3': return self.classifier(torch.cat([shared,private],1))
        gate=torch.sigmoid(self.gate(torch.cat([shared,private],1)))
        specific=private if self.kind=='b4_no_gate' else gate*shared+(1-gate)*private
        if self.kind=='b4_no_hierarchy': return self.classifier(specific)
        phone=self.phone_head(specific); laptop=self.laptop_head(specific)
        phone=torch.where(domain_id[:,None]==0,phone,torch.full_like(phone,-20)); laptop=torch.where(domain_id[:,None]==1,laptop,torch.full_like(laptop,-20))
        return torch.cat([self.common_head(shared),phone,laptop],1)

class Rows(Dataset):
    def __init__(self,df,tok,maxlen,sentiment=False):
        self.df=df.reset_index(drop=True); self.sentiment=sentiment
        args=[self.df.text.astype(str).tolist()]
        if sentiment: args.append(('Aspect: '+self.df.canonical_aspect).tolist())
        self.enc=tok(*args,truncation=True,padding='max_length',max_length=maxlen,return_tensors='pt')
        self.y=torch.tensor(self.df.sentiment_id.to_numpy(),dtype=torch.long) if sentiment else torch.tensor(labels_for(self.df))
        self.mask=None if sentiment else torch.tensor(mask_for(self.df.domain))
    def __len__(self): return len(self.df)
    def __getitem__(self,i):
        item={k:v[i] for k,v in self.enc.items()}; item['y']=self.y[i]
        if not self.sentiment: item.update(mask=self.mask[i],domain_id=torch.tensor(DOM[self.df.domain.iloc[i]]))
        return item

def loader(df,tok,a,shuffle=False,sentiment=False):
    return DataLoader(Rows(df,tok,a.sent_maxlen if sentiment else a.maxlen,sentiment),batch_size=a.batch,shuffle=shuffle)

def logits_of(model,b,sentiment):
    if sentiment: return model(**{k:v for k,v in b.items() if k!='y'}).logits
    return model(b['input_ids'],b['attention_mask'],b['domain_id'])

@torch.no_grad()
def predict(model,ld,device,sentiment=False):
    model.eval(); results=[]
    for b in ld:
        b={k:v.to(device) for k,v in b.items()}; results.append(logits_of(model,b,sentiment).cpu().numpy())
    if not results: return np.empty((0,3 if sentiment else len(LABELS)))
    return np.concatenate(results)

def fit(model,train,dev,tok,a,device,sentiment=False,weighted=True):
    from transformers import get_linear_schedule_with_warmup
    model.to(device); tr=loader(train,tok,a,True,sentiment); dv=loader(dev,tok,a,False,sentiment)
    if not len(tr) or not len(dv): raise ValueError('empty train/dev')
    if sentiment:
        counts=np.bincount(train.sentiment_id,minlength=3); w=np.clip(len(train)/(3*np.maximum(counts,1)),.5,10)
    else:
        y=labels_for(train); eligible=mask_for(train.domain).sum(0); positives=y.sum(0); w=np.clip((eligible-positives)/np.maximum(positives,1),1,12)
    weights=torch.tensor(w,dtype=torch.float32,device=device) if weighted else None
    params=model.parameters()
    if getattr(a,'matched_head_lr',False):
        encoder=model.base_model if sentiment else model.encoder
        enc=list(encoder.parameters()); ids={id(p) for p in enc}; heads=[p for p in model.parameters() if id(p) not in ids]
        params=[{'params':enc,'lr':a.lr},{'params':heads,'lr':a.head_lr}]
    optim=torch.optim.AdamW(params,lr=a.lr,weight_decay=.01); steps=a.epochs*len(tr); sched=get_linear_schedule_with_warmup(optim,int(.1*steps),steps)
    history=[]; best=-np.inf; state=None; chosen=None
    for epoch in range(a.epochs):
        model.train(); losses=[]
        for batch in tr:
            b={k:v.to(device) for k,v in batch.items()}; optim.zero_grad(set_to_none=True); z=logits_of(model,b,sentiment)
            if sentiment: loss=F.cross_entropy(z,b['y'],weight=weights)
            else:
                loss=F.binary_cross_entropy_with_logits(z,b['y'],pos_weight=weights,reduction='none'); loss=(loss*b['mask']).sum()/b['mask'].sum()
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); optim.step(); sched.step(); losses.append(float(loss.detach()))
        val=predict(model,dv,device,sentiment)
        if sentiment:
            met,_=calibration(dev.sentiment_id.to_numpy(),softmax(val,axis=1)); score=met['macro_f1']; th=None
        else:
            y=labels_for(dev); m=mask_for(dev.domain); prob=expit(val); th=tune_thresholds(y,prob,m,dev.domain,LABELS,GROUPS,getattr(a,'threshold_objective','micro')); pred=prob>=threshold_matrix(dev.domain,LABELS,GROUPS,th); score=selection(y,pred,m,LABELS,GROUPS) if getattr(a,'research_selection',False) else binary_metrics(y,pred,m)['micro_f1']
        history.append({'epoch':epoch+1,'train_loss':float(np.mean(losses)),'dev_score':score}); print(history[-1],flush=True)
        if score>best:
            best=score; chosen=th; state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(state); del state,optim,sched; return model,chosen,history

def eval_aspect(test,probs,thresholds,gold,out):
    y=labels_for(test).astype(bool); mask=mask_for(test.domain); pred=probs>=thresholds; p=pred&mask
    rows=[]
    def add(name,m): rows.append({'slice':name,**binary_metrics(y,p,m),'supported_macro_f1':supported_macro(y,p,m)})
    add('overall',mask)
    for d in DOM: add(d,mask&(test.domain.to_numpy()[:,None]==d))
    for g in TAX: add(g,mask&np.array([GROUPS[l]==g for l in LABELS])[None,:])
    for l in LABELS: add(l,mask&np.array([k==l for k in LABELS])[None,:])
    pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
    index={r:i for i,r in enumerate(test.review_id)}; li={l:i for i,l in enumerate(LABELS)}
    evidence=gold[gold.review_id.isin(index)].copy(); evidence['detected']=[bool(p[index[r],li[l]]) for r,l in zip(evidence.review_id,evidence.canonical_aspect)]
    evidence.groupby(['domain','term_evidence']).detected.agg(['count','sum','mean']).rename(columns={'mean':'gold_aspect_recall'}).to_csv(out/'term_evidence_recall.csv')
    data=[]
    for i,r in enumerate(test.itertuples()):
        for j,l in enumerate(LABELS):
            if mask[i,j]: data.append({'review_id':r.review_id,'domain':r.domain,'canonical_aspect':l,'semantic_group':GROUPS[l],'gold':int(y[i,j]),'predicted':int(p[i,j]),'probability':float(probs[i,j]),'threshold':float(thresholds[i,j])})
    pd.DataFrame(data).to_csv(out/'predictions.csv',index=False)
    pd.DataFrame(data).query('gold != predicted').to_csv(out/'errors.csv',index=False)
    return rows[0],p

def run_aspect(kind,tr,dv,te,gold,tok,a,device,out,seed,save=False):
    from transformers import AutoModel
    out.mkdir(parents=True,exist_ok=True); probs=np.zeros((len(te),len(LABELS))); thmat=np.ones_like(probs); history=[]; configs={}
    models=[(d,tr[tr.domain.eq(d)],dv[dv.domain.eq(d)],np.flatnonzero(te.domain.eq(d))) for d in DOM if te.domain.eq(d).any()] if kind=='b1' else [('pooled',tr,dv,np.arange(len(te)))]
    for name,train,dev,indices in models:
        seed_all(seed); model=AspectModel(AutoModel.from_pretrained(a.model), 'b4' if kind=='b4_unweighted' else kind)
        dump(out / f'parameter_counts_{name}.json', {'total':sum(p.numel() for p in model.parameters()),'trainable':sum(p.numel() for p in model.parameters() if p.requires_grad)}); model,th,hist=fit(model,train,dev,tok,a,device,weighted=kind!='b4_unweighted'); subset=te.iloc[indices]; probs[indices]=expit(predict(model,loader(subset,tok,a),device)); thmat[indices]=threshold_matrix(subset.domain,LABELS,GROUPS,th); history.extend([{'branch':name,**r} for r in hist]); configs[name]=th
        if save:
            art=ROOT/'artifacts/aspect_b4'; art.mkdir(parents=True,exist_ok=True); torch.save(model.state_dict(),art/'b4_hgss_state_dict.pt'); tok.save_pretrained(art/'tokenizer'); model.encoder.config.save_pretrained(art/'encoder_config')
            dump(art/'b4_inference_config.json',{'model_name':a.model,'model_version':f'b4_final_seed{seed}','max_length':a.maxlen,'projection_dim':256,'dropout':.2,'threshold':th['global'],'thresholds':th,'common_labels':TAX['COMMON'],'phone_specific_labels':TAX['PHONE_SPECIFIC'],'laptop_specific_labels':TAX['LAPTOP_SPECIFIC'],'global_labels':LABELS,'semantic_group_by_aspect':GROUPS,'taxonomy_version':'0.2','domain_to_id':DOM})
        del model; gc.collect(); torch.cuda.empty_cache()
    pd.DataFrame(history).to_csv(out/'training_history.csv',index=False); dump(out/'thresholds.json',configs)
    return eval_aspect(te,probs,thmat,gold,out)[0]

def run_sentiment(s,gold,test,tok,a,device,out,seed,aspect_predictions,save=False):
    from transformers import AutoModelForSequenceClassification
    out.mkdir(parents=True,exist_ok=True); seed_all(seed); model=AutoModelForSequenceClassification.from_pretrained(a.model,num_labels=3,label2id=SENT,id2label={v:k for k,v in SENT.items()})
    tr=s[s.split.eq('train')]; dv=s[s.split.eq('dev')]; te=s[s.split.eq('test')].copy(); model,_,hist=fit(model,tr,dv,tok,a,device,sentiment=True)
    val=predict(model,loader(dv,tok,a,sentiment=True),device,True); temp=temperature(val,dv.sentiment_id.to_numpy()); z=predict(model,loader(te,tok,a,sentiment=True),device,True); metrics=[]; bins=[]
    for name,t in [('uncalibrated',1.),('calibrated',temp)]:
        pr=softmax(z/t,axis=1); m,b=calibration(te.sentiment_id.to_numpy(),pr); metrics.append({'stage':name,'temperature':t,**m}); bins.extend([{'stage':name,**r} for r in b])
    pd.DataFrame(metrics).to_csv(out/'calibration_metrics.csv',index=False); pd.DataFrame(bins).to_csv(out/'reliability_bins.csv',index=False); pd.DataFrame(hist).to_csv(out/'training_history.csv',index=False)
    prob=softmax(z/temp,axis=1); te['predicted_sentiment_id']=prob.argmax(1); te[['p_negative','p_neutral','p_positive']]=prob; te['confidence']=prob.max(1); te.to_csv(out/'gold_aspect_predictions.csv',index=False); pd.DataFrame(confusion_matrix(te.sentiment_id,prob.argmax(1),labels=[0,1,2]),index=list(SENT),columns=list(SENT)).to_csv(out/'confusion_matrix.csv')
    ap=pd.read_csv(aspect_predictions); ap=ap[ap.predicted.eq(1)][['review_id','canonical_aspect']].merge(test[['review_id','text','domain']],on='review_id',validate='many_to_one'); ap['sentiment_id']=0
    az=predict(model,loader(ap,tok,a,sentiment=True),device,True) if len(ap) else np.empty((0,3)); pp=softmax(az/temp,axis=1); ap['predicted_sentiment']=[list(SENT)[i] for i in pp.argmax(1)]; ap[['p_negative','p_neutral','p_positive']]=pp; ap['confidence']=pp.max(1); ap.to_csv(out/'end_to_end_predictions.csv',index=False)
    g=gold[gold.split.eq('test')]; ambiguous=set(zip(g.loc[~g.sentiment_eligible,'review_id'],g.loc[~g.sentiment_eligible,'canonical_aspect'])); pred={(r.review_id,r.canonical_aspect,r.predicted_sentiment) for r in ap.itertuples() if (r.review_id,r.canonical_aspect) not in ambiguous}; truth=set(zip(te.review_id,te.canonical_aspect,te.sentiment)); dump(out/'end_to_end_metrics.json',{'aspect_sentiment_tuple':pair_metrics(truth,pred),'ambiguous_gold_pairs_excluded':len(ambiguous),'review_count':len(test)})
    if save:
        art=ROOT/'artifacts/sentiment'; art.mkdir(parents=True,exist_ok=True); torch.save(model.state_dict(),art/'sentiment_model_state_dict.pt'); tok.save_pretrained(art/'tokenizer'); model.config.save_pretrained(art/'model_config'); dump(art/'sentiment_inference_config.json',{'model_name':a.model,'model_version':f'sentiment_final_seed{seed}','calibration_version':f'temperature_dev_seed{seed}','temperature':temp,'max_length':a.sent_maxlen,'sentiment_to_id':SENT,'id_to_sentiment':{v:k for k,v in SENT.items()}})
    del model; gc.collect(); torch.cuda.empty_cache()

def main():
    p=argparse.ArgumentParser(); p.add_argument('--model',default='roberta-base'); p.add_argument('--epochs',type=int,default=4); p.add_argument('--batch',type=int,default=8); p.add_argument('--maxlen',type=int,default=192); p.add_argument('--sent-maxlen',type=int,default=224); p.add_argument('--lr',type=float,default=2e-5); p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44]); p.add_argument('--low-resource',type=float,nargs='*',default=[.1,.25,.5]); p.add_argument('--output',type=Path,default=ROOT/'results/final_experiments'); p.add_argument('--data-dir',type=Path,default=ROOT/'data/final'); p.add_argument('--no-export',action='store_true'); a=p.parse_args()
    if min(a.epochs,a.batch,a.maxlen,a.sent_maxlen)<1 or not all(0<f<1 for f in a.low_resource): p.error('invalid hyperparameters')
    if a.output.exists() and any(a.output.iterdir()): p.error('choose a new empty output path to avoid overwriting results')
    if a.data_dir==ROOT/'data/final': prepare(ROOT,a.data_dir)
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(a.model); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); print('Device:',device,flush=True)
    r=pd.read_csv(a.data_dir/'reviews.csv'); g=pd.read_csv(a.data_dir/'gold_pairs.csv'); s=pd.read_csv(a.data_dir/'sentiment.csv'); tr,dv,te=[r[r.split.eq(k)].reset_index(drop=True) for k in ('train','dev','test')]
    if not all(len(x) for x in (tr,dv,te)): raise ValueError('missing split')
    if (labels_for(r).astype(bool)&~mask_for(r.domain)).any(): raise ValueError('invalid domain aspect gold')
    hashes={n:hashlib.sha256((a.data_dir/n).read_bytes()).hexdigest() for n in ['reviews.csv','gold_pairs.csv','sentiment.csv']}; dump(a.output/'manifest.json',{'settings':{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},'data_sha256':hashes,'torch':torch.__version__,'python':platform.python_version(),'device':str(device),'status':'running','protocol':'all models use domain-valid BCE and identical train-only clipped weights; unweighted B4 ablation; development-only threshold/epoch selection; first seed is predeclared deployment candidate; B3 vs B4 hierarchy + gate, B4 no_gate removes selective fusion; no_hierarchy keeps gated fusion but replaces hierarchy heads with flat head'})
    summaries=[]
    for seed in a.seeds:
        base=a.output/f'seed_{seed}'
        for kind in ['b1','b2','b3','b4','b4_no_gate','b4_no_hierarchy','b4_unweighted']:
            print(seed,kind,flush=True); m=run_aspect(kind,tr,dv,te,g,tok,a,device,base/kind,seed,save=kind=='b4' and seed==a.seeds[0] and not a.no_export); summaries.append({'seed':seed,'scenario':'full','model':kind,**m}); pd.DataFrame(summaries).to_csv(a.output/'summary.csv',index=False)
        run_sentiment(s,g,te,tok,a,device,base/'sentiment',seed,base/'b4/predictions.csv',save=seed==a.seeds[0] and not a.no_export)
        for d in DOM:
            for frac in a.low_resource:
                target=tr[tr.domain.eq(d)].sample(frac=frac,random_state=seed); source=tr[~tr.domain.eq(d)]; mixed=pd.concat([target,source],ignore_index=True); val=dv[dv.domain.eq(d)]; test=te[te.domain.eq(d)]
                for kind in ['b1','b2','b3','b4']:
                    scenario=f'low_{d}_{frac}'; m=run_aspect(kind,target if kind=='b1' else mixed,val,test,g,tok,a,device,base/scenario/kind,seed); summaries.append({'seed':seed,'scenario':scenario,'model':kind,**m}); pd.DataFrame(summaries).to_csv(a.output/'summary.csv',index=False)
    from summarize_final import summarize
    summarize(a.output); m=json.loads((a.output/'manifest.json').read_text()); m['status']='completed'; dump(a.output/'manifest.json',m)

if __name__=='__main__': main()
