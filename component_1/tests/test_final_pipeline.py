import sys,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from torch import nn
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from train_final import AspectModel, LABELS, GROUPS, mask_for, labels_for, eval_aspect
from final_data import prepare,text_key
from final_metrics import binary_metrics,tune_thresholds,threshold_matrix,temperature,calibration,pair_metrics
from external_gold import validate,product_split,evaluate
from laptop_acos import parse

class Tiny(nn.Module):
    def __init__(self):super().__init__();self.config=SimpleNamespace(hidden_size=8);self.emb=nn.Embedding(32,8)
    def forward(self,input_ids,attention_mask):return SimpleNamespace(last_hidden_state=self.emb(input_ids))

def test_all_architectures_backward():
    ids=torch.randint(0,32,(2,4)); dom=torch.tensor([0,1]); mask=torch.tensor(mask_for(['phone','laptop']));
    for kind in ['b1','b2','b3','b4','b4_no_gate','b4_no_hierarchy']:
        model=AspectModel(Tiny(),kind,projection=4); z=model(ids,torch.ones_like(ids),dom); assert z.shape==(2,27); assert torch.isfinite(z).all();
        if kind in ['b4','b4_no_gate']:assert (z[~mask]==-20).all()
        loss=(torch.nn.functional.binary_cross_entropy_with_logits(z,torch.zeros_like(z),reduction='none')*mask).sum();loss.backward();assert model.encoder.emb.weight.grad is not None

def test_cleaned_data(tmp_path):
    m=prepare(ROOT,tmp_path); assert m['retained_reviews']==2278 and m['ambiguous_pairs']==89
    r=pd.read_csv(tmp_path/'reviews.csv'); assert r.assign(key=r.text.map(text_key)).groupby('key').split.nunique().max()==1
    s=pd.read_csv(tmp_path/'sentiment.csv'); assert not s.duplicated(['review_id','canonical_aspect']).any(); assert s.sentiment_id.between(0,2).all()
    assert not (labels_for(r).astype(bool)&~mask_for(r.domain)).any()

def test_metrics_threshold_calibration():
    domains=['phone','laptop'];m=mask_for(domains);y=np.zeros_like(m);y[:,0]=1;p=np.where(y,.8,.1); th=tune_thresholds(y,p,m,domains,LABELS,GROUPS); assert binary_metrics(y,p>=threshold_matrix(domains,LABELS,GROUPS,th),m)['micro_f1']==1
    z=np.array([[4.,0.,0.],[0.,4.,0.],[0.,0.,4.]]); t=temperature(z,np.arange(3)); assert t>0;from scipy.special import softmax
    met,b=calibration(np.arange(3),softmax(z/t,axis=1));assert met['accuracy']==1 and sum(x['count'] for x in b)==3
    assert pair_metrics({('x','a')},{('x','a')})['f1']==1

def test_external_product_split(tmp_path):
    r=pd.DataFrame([{'review_id':f'{d}{i}','product_id':f'{d}_p{i}','domain':d,'timestamp':'2026-01-01','text':f'{d} review {i}'} for d in ['phone','laptop'] for i in range(6)])
    a=pd.DataFrame({'review_id':r.review_id,'canonical_aspect':'battery','sentiment':'positive','explicit_implicit':'implicit'});status=r[['review_id']].assign(review_complete='yes'); gold=validate(r,a,status); product_split(r,gold,tmp_path,42);x=pd.read_csv(tmp_path/'reviews.csv');assert x.groupby('product_id').split.nunique().max()==1; assert set(x.split)=={'train','dev','test'}
    pred=a.rename(columns={'sentiment':'predicted_sentiment'});assert evaluate(r,gold,pred)['aspect_sentiment']['f1']==1

def test_acos_format(tmp_path):
    f=tmp_path/'test.tsv';f.write_text('example sentence\t-1,-1 BATTERY#GENERAL 0 0,1\t0,1 DISPLAY#GENERAL 2 -1,-1\n');a=parse(f);assert a.explicit_implicit.tolist()==['implicit','explicit'] and a.sentiment.tolist()==['negative','positive']

def test_training_smoke(tmp_path,monkeypatch):
    """Actual optimization and evaluation with a small synthetic encoder; not research performance."""
    import types
    import train_final as tr
    class Tok:
        def __call__(self,texts,*args,max_length=8,**kw):
            ids=torch.tensor([[1+(len(str(x))%30)]*max_length for x in texts],dtype=torch.long);return {'input_ids':ids,'attention_mask':torch.ones_like(ids)}
    class TinySent(nn.Module):
        def __init__(self):super().__init__();self.encoder=Tiny();self.classifier=nn.Linear(8,3)
        def forward(self,input_ids,attention_mask):return SimpleNamespace(logits=self.classifier(self.encoder(input_ids,attention_mask).last_hidden_state[:,0]))
    mod=types.ModuleType('transformers');mod.AutoModel=SimpleNamespace(from_pretrained=lambda *a,**k:Tiny());mod.AutoModelForSequenceClassification=SimpleNamespace(from_pretrained=lambda *a,**k:TinySent());mod.get_linear_schedule_with_warmup=lambda opt,*a,**k:torch.optim.lr_scheduler.LambdaLR(opt,lambda _:1.);monkeypatch.setitem(sys.modules,'transformers',mod)
    a=SimpleNamespace(model='synthetic_test_only',maxlen=4,sent_maxlen=4,batch=4,epochs=1,lr=.01); rows=[]; pairs=[]
    for split in ['train','dev','test']:
        for d in ['phone','laptop']:
            for i in range(3):
                rid=f'{split}_{d}_{i}'; rows.append(dict(review_id=rid,domain=d,text=f'{rid} words',split=split,canonical_aspects='["battery"]'));pairs.append(dict(review_id=rid,domain=d,text=f'{rid} words',split=split,canonical_aspect='battery',sentiment_id=i,sentiment=['negative','neutral','positive'][i],sentiment_eligible=True,term_evidence='explicit_term'))
    r=pd.DataFrame(rows); g=pd.DataFrame(pairs); train,dev,test=[r[r.split.eq(s)].reset_index(drop=True) for s in ['train','dev','test']]; tok=Tok();device=torch.device('cpu');
    for kind in ['b1','b2','b3','b4','b4_no_gate','b4_no_hierarchy','b4_unweighted']:
        tr.run_aspect(kind,train,dev,test,g,tok,a,device,tmp_path/kind,42,False)
    tr.run_sentiment(g,g,test,tok,a,device,tmp_path/'sentiment',42,tmp_path/'b4/predictions.csv',False)
    assert (tmp_path/'sentiment/end_to_end_metrics.json').exists()
