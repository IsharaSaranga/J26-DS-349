"""Group-aware pair reliability, fitted only on automatically predicted calibration pairs.
No product quality/helpfulness claim; no conditional correctness guarantee.
"""
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from og_uncertainty import binary_calibration
from final_data import text_key

GROUPS = ['COMMON', 'PHONE_SPECIFIC', 'LAPTOP_SPECIFIC']
SENTIMENTS = ['negative', 'neutral', 'positive']


def split_dev(dev, seed=2026):
    """Text-grouped, fixed selection / probability+pair / conformal split (40/30/30)."""
    dev = dev.copy(); dev['_key'] = dev.text.map(text_key)
    unique = dev.drop_duplicates('_key'); rng = np.random.default_rng(seed); mapping = {}
    for _, g in unique.groupby('domain'):
        keys = rng.permutation(g['_key'].to_numpy()); n = len(keys); a = int(.4*n); b = int(.7*n)
        mapping.update(zip(keys, ['selection']*a + ['probability_pair']*(b-a) + ['conformal']*(n-b)))
    dev['calibration_role'] = dev['_key'].map(mapping); dev = dev.drop(columns='_key')
    parts = tuple(dev[dev.calibration_role.eq(role)].reset_index(drop=True) for role in ('selection','probability_pair','conformal'))
    if any(len(p)==0 for p in parts): raise ValueError('Insufficient independent development reviews')
    return parts


def pair_targets(pred, gold):
    """False detected aspects are negative pairs; conflicting gold sentiments are unscored."""
    g = gold[['review_id','canonical_aspect','sentiment','sentiment_eligible']].copy()
    if g.duplicated(['review_id','canonical_aspect']).any(): raise ValueError('duplicate gold pairs')
    x = pred.merge(g, on=['review_id','canonical_aspect'], how='left', validate='many_to_one')
    eligible = x.sentiment_eligible.astype(str).str.lower().eq('true')
    ambiguous = x.sentiment.notna() & ~eligible
    x['pair_correct'] = np.where(ambiguous, np.nan, (eligible & x.predicted_sentiment.eq(x.sentiment)).astype(float))
    return x.drop(columns=['sentiment','sentiment_eligible'])


def features(df, group=False):
    ap = logit(np.clip(df.aspect_probability.to_numpy(float), 1e-6, 1-1e-6))
    sp = logit(np.clip(df.sentiment_confidence.to_numpy(float), 1e-6, 1-1e-6))
    x = [ap, sp]
    if group:
        if not df.semantic_group.isin(GROUPS).all(): raise ValueError('invalid semantic group')
        x += [df.semantic_group.eq(g).to_numpy(float) for g in GROUPS[1:]]
    return np.column_stack(x)


def fit_joint(df, min_group=30, required_groups=GROUPS):
    """Pooled regularized models; no fabricated probabilities when one class is missing."""
    d = df[df.pair_correct.notna()]; y = d.pair_correct.to_numpy(int)
    result = {'n':len(d),'positives':int(y.sum()),'global':None,'group':None,'group_support':d.semantic_group.value_counts().to_dict()}
    if len(np.unique(y)) != 2: return result
    for key, group in [('global',False),('group',True)]:
        if group and (any(result['group_support'].get(g,0)<min_group for g in required_groups) or any(d.loc[d.semantic_group.eq(g),'pair_correct'].nunique()<2 for g in required_groups)): continue
        m = LogisticRegression(C=1.0, max_iter=1000).fit(features(d,group),y)
        result[key] = {'coef':m.coef_[0].tolist(),'intercept':float(m.intercept_[0])}
    return result


def apply_joint(df, model, acceptance=.8):
    d = df.copy(); d['joint_product'] = d.aspect_probability*d.sentiment_confidence
    for key, group in [('global',False),('group',True)]:
        m = model[key]; d['pair_'+key] = expit(features(d,group)@np.array(m['coef'])+m['intercept']) if m else np.nan
    use = 'group' if model['group'] else 'global' if model['global'] else None
    d['pair_confidence'] = d['pair_'+use] if use else np.nan
    d['pair_acceptance_threshold'] = float(acceptance)
    d['pair_calibration_method'] = use or 'unavailable'
    d['pair_status'] = np.where(d.pair_confidence.isna(),'unavailable',np.where(d.pair_confidence>=acceptance,'accepted','low_confidence'))
    return d


def evaluate_joint(df):
    """Compare rankings at identical numbers of accepted, evaluable predictions; AURC + calibration."""
    d = df[df.pair_correct.notna()].copy(); metrics=[]; curves=[]
    for name,col in [('J1_sentiment','sentiment_confidence'),('J2_product','joint_product'),('J3_global','pair_global'),('J4_group','pair_group')]:
        if not len(d) or d[col].isna().any(): continue
        p=d[col].to_numpy(float); y=d.pair_correct.to_numpy(float)
        # deterministic tie-break shared across methods, not dependent on labels
        order=np.lexsort((d.canonical_aspect.astype(str),d.review_id.astype(str),-p)); risk=np.cumsum(1-y[order])/np.arange(1,len(d)+1)
        cal=binary_calibration(p,y,np.ones(len(d),bool)); metrics.append({'method':name,'aurc':float(risk.mean()),**cal})
        for coverage in (.25,.5,.75,.9,1.):
            k=max(1,int(np.ceil(coverage*len(d)))); curves.append({'method':name,'accepted':k,'coverage':k/len(d),'risk':float(risk[k-1])})
    return pd.DataFrame(metrics,columns=['method','aurc','ece','brier','nll','n']),pd.DataFrame(curves,columns=['method','accepted','coverage','risk'])
