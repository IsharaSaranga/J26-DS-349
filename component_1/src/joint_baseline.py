"""B6 direct joint classifier: one NONE/negative/neutral/positive prediction per valid aspect.
Ambiguous gold sentiments are masked, not incorrectly labelled NONE.
"""
import numpy as np, pandas as pd, torch
from torch import nn
from scipy.special import softmax
from train_final import LABELS, GROUPS, SENT, loader, seed_all, eval_aspect, mask_for, dump
from final_metrics import pair_metrics, tune_thresholds, threshold_matrix
from research_selection import selection

class JointModel(nn.Module):
    def __init__(self,encoder,dropout=.2):
        super().__init__(); self.encoder=encoder; self.head=nn.Sequential(nn.Dropout(dropout),nn.Linear(encoder.config.hidden_size,len(LABELS)*4))
    def forward(self,ids,mask):
        return self.head(self.encoder(input_ids=ids,attention_mask=mask).last_hidden_state[:,0]).reshape(len(ids),len(LABELS),4)

def targets(r,gold):
    idx={k:i for i,k in enumerate(r.review_id)}; labels={l:j for j,l in enumerate(LABELS)}
    y=np.zeros((len(r),len(LABELS)),dtype=np.int64); y[~mask_for(r.domain)]=-100
    for q in gold[gold.review_id.isin(idx)].itertuples():
        y[idx[q.review_id],labels[q.canonical_aspect]]=SENT.get(q.sentiment,-101)+1
    return y

def run_joint_baseline(tr,dv,te,gold,tok,a,device,out,seed):
    from transformers import AutoModel,get_linear_schedule_with_warmup
    out.mkdir(parents=True,exist_ok=True); seed_all(seed); model=JointModel(AutoModel.from_pretrained(a.model),a.dropout).to(device)
    dump(out/'parameter_counts.json',{'total':sum(p.numel() for p in model.parameters()),'trainable':sum(p.numel() for p in model.parameters() if p.requires_grad)})
    def dataset(df):
        data=loader(df,tok,a).dataset; y=torch.tensor(targets(df,gold)); return torch.utils.data.TensorDataset(data.enc['input_ids'],data.enc['attention_mask'],y)
    train=torch.utils.data.DataLoader(dataset(tr),batch_size=a.batch,shuffle=True)
    dev=torch.utils.data.DataLoader(dataset(dv),batch_size=a.batch); test=torch.utils.data.DataLoader(dataset(te),batch_size=a.batch)
    opt=torch.optim.AdamW([{'params':model.encoder.parameters(),'lr':a.lr},{'params':model.head.parameters(),'lr':a.head_lr}],weight_decay=.01)
    sched=get_linear_schedule_with_warmup(opt,int(.1*a.epochs*len(train)),a.epochs*len(train)); best=-1; history=[]
    yy=targets(tr,gold); count=np.bincount(yy[yy>=0],minlength=4); w=torch.tensor(np.clip(count.sum()/(4*np.maximum(count,1)),.25,12),dtype=torch.float32,device=device)
    @torch.no_grad()
    def predict(ld):
        model.eval(); return softmax(np.concatenate([model(x.to(device),m.to(device)).cpu().numpy() for x,m,_ in ld]),axis=2)
    from train_final import labels_for
    for epoch in range(a.epochs):
        model.train(); losses=[]
        for x,m,y in train:
            opt.zero_grad(); z=model(x.to(device),m.to(device)); loss=nn.functional.cross_entropy(z.reshape(-1,4),y.to(device).flatten(),weight=w,ignore_index=-100); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step(); sched.step(); losses.append(float(loss.detach()))
        v=1-predict(dev)[:,:,0]; y=labels_for(dv); mask=mask_for(dv.domain); th=tune_thresholds(y,v,mask,dv.domain,LABELS,GROUPS,'supported_macro'); score=selection(y,v>=threshold_matrix(dv.domain,LABELS,GROUPS,th),mask,LABELS,GROUPS); history.append({'epoch':epoch+1,'loss':float(np.mean(losses)),'dev_score':score})
        if score>best: best=score; state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; chosen=th
    model.load_state_dict(state); p=predict(test); _,selected=eval_aspect(te,1-p[:,:,0],threshold_matrix(te.domain,LABELS,GROUPS,chosen),gold,out)
    rows=[]; sentiments=list(SENT)
    for i,r in enumerate(te.itertuples()):
        for j,l in enumerate(LABELS):
            if selected[i,j]: rows.append({'review_id':r.review_id,'canonical_aspect':l,'predicted_sentiment':sentiments[int(p[i,j,1:].argmax())]})
    pred=pd.DataFrame(rows,columns=['review_id','canonical_aspect','predicted_sentiment']); pred.to_csv(out/'end_to_end_predictions.csv',index=False)
    g=gold[gold.review_id.isin(te.review_id)]; amb=set(zip(g[g.sentiment.eq('AMBIGUOUS')].review_id,g[g.sentiment.eq('AMBIGUOUS')].canonical_aspect)); truth={(r.review_id,r.canonical_aspect,r.sentiment) for r in g.itertuples() if (r.review_id,r.canonical_aspect) not in amb}; q={(r.review_id,r.canonical_aspect,r.predicted_sentiment) for r in pred.itertuples() if (r.review_id,r.canonical_aspect) not in amb}
    dump(out/'end_to_end_metrics.json',{'point_tuple':pair_metrics(truth,q),'note':'Ambiguous pairs excluded from tuple scoring; masked in joint training.'}); pd.DataFrame(history).to_csv(out/'training_history.csv',index=False)
