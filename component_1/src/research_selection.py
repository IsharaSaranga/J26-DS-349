"""Predeclared development selection; never use test labels for model selection."""
import numpy as np

def supported_macro(y, p, m):
    y, p, m = np.asarray(y,bool), np.asarray(p,bool), np.asarray(m,bool)
    tp=(y&p&m).sum(0); fp=(~y&p&m).sum(0); fn=(y&~p&m).sum(0)
    ok=(tp+fn)>0
    return float(np.mean(2*tp[ok]/(2*tp[ok]+fp[ok]+fn[ok]))) if ok.any() else None

def selection(y,p,m,labels,groups):
    macro=supported_macro(y,p,m)
    specific=supported_macro(y,p,m & np.array([groups[l]!='COMMON' for l in labels])[None,:])
    common=supported_macro(y,p,m & np.array([groups[l]=='COMMON' for l in labels])[None,:])
    # Fixed composite, same for all architectures; no unsupported label treated as zero.
    values=[(macro,.25),(specific,.5),(common,.25)]
    valid=[(v,w) for v,w in values if v is not None]
    if not valid: raise ValueError('no supported development aspects')
    return sum(v*w for v,w in valid)/sum(w for v,w in valid)
