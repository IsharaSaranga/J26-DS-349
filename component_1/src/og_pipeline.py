"""Shared training/inference candidate and evidence output functions."""
import numpy as np
import pandas as pd
from scipy.special import expit, logit, softmax
from og_ontology import GROUP_NAMES
from og_joint import SENTIMENTS


def aspect_candidates(reviews, logits, ont, point_thresholds, temperature, conformal_q):
    """Union of point and conformal candidates; retain both selection flags."""
    p = expit(logits / temperature); valid = ont.valid_mask(reviews.domain)
    rows=[]
    for i,r in enumerate(reviews.itertuples(index=False)):
        for j,l in enumerate(ont.labels):
            if not valid[i,j]: continue
            group=GROUP_NAMES[ont.group_id[j]]; cell=f'{r.domain}:{group}'
            pt=float(expit(logit(np.clip(point_thresholds.get(cell,point_thresholds['global']),1e-8,1-1e-8))/temperature))
            ct=float(np.clip(1-conformal_q.get(cell,conformal_q['global']),0,1))
            point=bool(p[i,j]>=pt); conformal=bool(p[i,j]>=ct)
            if not (point or conformal): continue
            probability = float(p[i, j])
            clipped = np.clip(probability, 1e-12, 1 - 1e-12)
            entropy = float(-(clipped * np.log(clipped) + (1 - clipped) * np.log(1 - clipped)) / np.log(2))
            # aspect_threshold retains its legacy meaning: the point-prediction threshold.
            rows.append([r.review_id, r.domain, r.text, l, group, ont.clusters[ont.cluster_id[j]],
                         probability, pt, entropy, pt, ct, point, conformal,
                         cell if cell in conformal_q else 'pooled_fallback'])
    return pd.DataFrame(rows, columns=['review_id', 'domain', 'text', 'canonical_aspect',
        'semantic_group', 'concept_cluster', 'aspect_probability', 'aspect_threshold',
        'aspect_uncertainty', 'point_threshold', 'conformal_threshold', 'point_selected',
        'aspect_in_conformal_set', 'aspect_calibration_cell'])


def sentiment_evidence(candidates, logits, temperature, sentiment_q):
    d=candidates.copy(); p=softmax(logits/temperature,axis=1) if len(d) else np.empty((0,3)); sets=(1-p)<=np.array([sentiment_q.get(str(c),1.) for c in range(3)])
    d['predicted_sentiment']=[SENTIMENTS[i] for i in p.argmax(1)]; d[['p_negative','p_neutral','p_positive']]=p
    d['sentiment_confidence']=p.max(1); d['confidence']=d.sentiment_confidence; d['sentiment_score']=p[:,2]-p[:,0]
    d['sentiment_set']=['|'.join(k for k,b in zip(SENTIMENTS,row) if b) for row in sets]
    d['is_singleton']=sets.sum(1)==1; d['singleton_matches_argmax']=d.is_singleton & d.sentiment_set.eq(d.predicted_sentiment)
    return d


def review_coverage(reviews, pairs):
    d=reviews[['review_id','domain']].copy(); d['aspect_count']=d.review_id.map(pairs.groupby('review_id').size()).fillna(0).astype(int)
    d['status']=np.where(d.aspect_count>0,'predicted','no_aspect_detected'); return d
