"""Metrics computed from held-out predictions; all thresholds fitted on dev."""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score, log_loss
from scipy.special import softmax
from scipy.optimize import minimize_scalar

def binary_metrics(y,p,mask):
    y,p,mask=map(np.asarray,(y,p,mask)); y=y.astype(bool);p=p.astype(bool);mask=mask.astype(bool)
    if not mask.any(): return {'micro_f1':None,'macro_f1':None,'exact_match':None,'precision':None,'recall':None,'support':0,'n_reviews':0}
    yp,pp=y[mask],p[mask]; scores=[f1_score(y[mask[:,j],j],p[mask[:,j],j],zero_division=0) for j in range(y.shape[1]) if mask[:,j].any()]
    return {'micro_f1':float(f1_score(yp,pp,zero_division=0)),'macro_f1':float(np.mean(scores)), 'exact_match':float((~((y!=p)&mask).any(1))[mask.any(1)].mean()),'precision':float(precision_score(yp,pp,zero_division=0)),'recall':float(recall_score(yp,pp,zero_division=0)),'support':int(yp.sum()),'n_reviews':int(mask.any(1).sum())}

def threshold_matrix(domains,labels,groups,thresholds):
    return np.array([[thresholds.get(f'{d}:{groups[l]}',thresholds['global']) for l in labels] for d in domains])

def tune_thresholds(y,probs,mask,domains,labels,groups,objective='micro'):
    grid=np.arange(.10,.91,.05)
    def choose(y,p,m):
        def score(t):
            if objective=='supported_macro':
                from research_selection import supported_macro
                v=supported_macro(y,p>=t,m)
                return -1. if v is None else v
            a=y.astype(bool)&m; b=(p>=t)&m; return 2*(a&b).sum()/max(1,a.sum()+b.sum())
        return float(max(grid,key=lambda t:(score(t),-abs(t-.5))))
    g=choose(y,probs,mask); result={'global':g}; domains=np.asarray(domains)
    for d in sorted(set(domains)):
        for group in sorted(set(groups.values())):
            m=mask & (domains[:,None]==d) & np.array([groups[l]==group for l in labels])[None,:]
            if (y.astype(bool)&m).sum()>=10: result[f'{d}:{group}']=choose(y,probs,m)
    return result

def temperature(logits,y):
    opt=minimize_scalar(lambda logt:log_loss(y,softmax(logits/np.exp(logt),axis=1),labels=[0,1,2]),bounds=(-3,3),method='bounded')
    return float(np.exp(opt.x))

def calibration(y,probs,bins=10):
    p=np.asarray(probs); y=np.asarray(y,dtype=int); pred=p.argmax(1); conf=p.max(1); correct=pred==y; rows=[]
    for i in range(bins):
        m=(conf>=i/bins)&((conf<(i+1)/bins) if i<bins-1 else (conf<=1)); n=int(m.sum()); rows.append({'lower':i/bins,'upper':(i+1)/bins,'count':n,'accuracy':float(correct[m].mean()) if n else None,'confidence':float(conf[m].mean()) if n else None})
    return {'accuracy':float(accuracy_score(y,pred)),'macro_f1':float(f1_score(y,pred,labels=[0,1,2],average='macro',zero_division=0)),'nll':float(log_loss(y,p,labels=[0,1,2])),'brier':float(np.mean(np.sum((p-np.eye(3)[y])**2,axis=1))),'ece':float(sum(r['count']/len(y)*abs(r['accuracy']-r['confidence']) for r in rows if r['count']))},rows

def pair_metrics(gold,pred):
    gold=set(gold); pred=set(pred); tp=len(gold&pred); fp=len(pred-gold); fn=len(gold-pred)
    return {'tp':tp,'fp':fp,'fn':fn,'precision':tp/(tp+fp) if tp+fp else 0.,'recall':tp/(tp+fn) if tp+fn else 0.,'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.}
