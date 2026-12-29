import sys
from pathlib import Path
import numpy as np, pandas as pd
import pytest
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
from og_joint import split_dev,pair_targets,fit_joint,apply_joint,evaluate_joint
from og_pipeline import aspect_candidates,sentiment_evidence,review_coverage
from og_ontology import load_ontology
from final_data import text_key
from og_uncertainty import SentimentConformal


def test_actual_dev_split_disjoint():
    d=pd.read_csv(ROOT/'data/final/reviews.csv').query("split == 'dev'")
    parts=split_dev(d); sets=[set(p.text.map(text_key)) for p in parts]
    assert sum(map(len,parts))==len(d) and all(not sets[i]&sets[j] for i,j in [(0,1),(0,2),(1,2)])
    assert all(p.domain.nunique()==2 for p in parts)


def test_pair_targets_false_aspect_and_ambiguous():
    pred=pd.DataFrame({'review_id':['a','a','b','c'],'canonical_aspect':['battery','keyboard','battery','battery'],'predicted_sentiment':['positive','positive','negative','positive']})
    gold=pd.DataFrame({'review_id':['a','b','c'],'canonical_aspect':['battery']*3,'sentiment':['positive','positive','AMBIGUOUS'],'sentiment_eligible':[True,True,False]})
    result=pair_targets(pred,gold).pair_correct.to_numpy(); assert np.array_equal(result[:3],[1,0,0]) and np.isnan(result[3])


def test_joint_group_fit_and_matched_coverage():
    rng=np.random.default_rng(3); n=300; x=pd.DataFrame({'review_id':np.arange(n),'canonical_aspect':'battery','semantic_group':np.repeat(['COMMON','PHONE_SPECIFIC','LAPTOP_SPECIFIC'],100),'aspect_probability':rng.uniform(.1,.99,n),'sentiment_confidence':rng.uniform(.34,.99,n)})
    x['pair_correct']=(rng.random(n)<x.aspect_probability*x.sentiment_confidence).astype(int)
    model=fit_joint(x); assert model['group'] is not None
    out=apply_joint(x,model); assert out.pair_confidence.between(0,1).all(); m,c=evaluate_joint(out); assert len(m)==4 and c.groupby('coverage').accepted.nunique().max()==1
    fallback=fit_joint(x[x.semantic_group.eq('COMMON')]); assert fallback['group'] is None and fallback['global'] is not None
    assert apply_joint(x,fit_joint(x.assign(pair_correct=1))).pair_status.eq('unavailable').all()


def test_candidate_union_domain_mask_and_singleton():
    ont=load_ontology(); r=pd.DataFrame({'review_id':['a','b'],'domain':['phone','laptop'],'text':['x','y']}); z=np.full((2,27),-10.); j=ont.labels.index('battery'); z[0,j]=0.; z[0,ont.labels.index('keyboard')]=10.
    cand=aspect_candidates(r,z,ont,{'global':.8},1.,{'global':.6}); assert list(cand.canonical_aspect)==['battery'] and not cand.point_selected.iloc[0] and cand.aspect_in_conformal_set.iloc[0]
    assert cand.aspect_threshold.iloc[0] == cand.point_threshold.iloc[0] == .8
    out=sentiment_evidence(cand,np.array([[3.,2.,0.]]),1.,{'0':.01,'1':.9,'2':.01}); assert out.is_singleton.iloc[0] and not out.singleton_matches_argmax.iloc[0]
    assert list(review_coverage(r,out).status)==['predicted','no_aspect_detected']
    empty=sentiment_evidence(cand.iloc[:0],np.empty((0,3)),1.,{}); assert empty.empty and 'sentiment_score' in empty


def test_missing_class_conformal_conservative():
    cp=SentimentConformal(.1,'class').fit(np.tile([.9,.05,.05],(30,1)),np.zeros(30,int)); assert cp.predict_sets(np.array([[.99,.005,.005]]))[0,1:].all()


def test_shared_export_preserves_new_fields_and_metadata():
    from export_c1_shared import export
    ont=load_ontology(); source=pd.DataFrame({'review_id':['a','b'],'product_id':['p1','p2'],'domain':['phone','laptop'],'timestamp':['2023-01-01','2023-01-02'],'text':['good battery','other']})
    z=np.full((2,27),-10.); z[0,ont.labels.index('battery')]=3.
    cand=aspect_candidates(source,z,ont,{'global':.8},1.,{'global':.3}); ev=sentiment_evidence(cand,np.array([[0.,0.,3.]]),1.,{'0':.1,'1':.1,'2':.2}); ev=apply_joint(ev,{'global':{'coef':[0.0,0.0],'intercept':0.0},'group':None},acceptance=.8)
    ev=ev.merge(source[['review_id','product_id','timestamp']],on='review_id').assign(aspect_model_version='v2',sentiment_model_version='v2',taxonomy_version='0.2',calibration_version='v2',run_id='test')
    status=review_coverage(source,ev).merge(source[['review_id','product_id']],on='review_id').assign(run_id='test')
    full,cov=export(source,ev,status)
    assert len(full)==1 and full.pair_status.iloc[0]=='low_confidence' and full.pair_calibration_method.iloc[0]=='global' and 'sentiment_set' in full and len(cov)==2
    from export_c1_shared import REQUIRED, OGUST_COLUMNS
    assert list(full.columns[:len(REQUIRED)]) == REQUIRED
    assert list(cov.columns) == ['review_id', 'product_id', 'domain', 'aspect_count', 'status']
    assert all(c in full.columns for c in OGUST_COLUMNS)
    assert 'confidence' not in full.columns
    assert full.aspect_threshold.iloc[0] == full.point_threshold.iloc[0]
    assert full.pair_acceptance_threshold.iloc[0] == .8
    assert abs(full.pair_confidence.iloc[0] - .5) < 1e-7
    no_calibrator=ev.copy(); no_calibrator['pair_confidence']=np.nan; no_calibrator['pair_global']=np.nan; no_calibrator['pair_group']=np.nan; no_calibrator['pair_calibration_method']='unavailable'; no_calibrator['pair_status']='unavailable'
    unavailable, _ = export(source,no_calibrator,status)
    assert unavailable.pair_status.iloc[0] == 'unavailable'
    broken=ev.copy(); broken['is_singleton']=~broken.is_singleton
    with pytest.raises(ValueError): export(source,broken,status)
    incomplete=ev.drop(columns=['pair_status'])
    with pytest.raises(ValueError): export(source,incomplete,status)


def test_conformal_only_candidate_stays_out_of_legacy_shared_csv():
    from export_c1_shared import export, point_only
    ont=load_ontology()
    source=pd.DataFrame({'review_id':['a','b'],'product_id':['p1','p2'],'domain':['phone','laptop'],
        'timestamp':['2023-01-01','2023-01-02'],'text':['maybe battery','nothing relevant']})
    z=np.full((2,27),-10.); z[0,ont.labels.index('battery')]=0.
    cand=aspect_candidates(source,z,ont,{'global':.8},1.,{'global':.6})
    assert len(cand)==1 and not cand.point_selected.iloc[0] and cand.aspect_in_conformal_set.iloc[0]
    ev=sentiment_evidence(cand,np.array([[0.,0.,3.]]),1.,{'0':.1,'1':.1,'2':.2})
    ev=apply_joint(ev,{'global':None,'group':None})
    ev=ev.merge(source[['review_id','product_id','timestamp']],on='review_id').assign(
        aspect_model_version='v2',sentiment_model_version='v2',taxonomy_version='0.2',
        calibration_version='v2',run_id='test')
    status=review_coverage(source,ev).merge(source[['review_id','product_id']],on='review_id').assign(run_id='test')
    all_candidates,coverage=export(source,ev,status)
    assert len(all_candidates)==1 and len(point_only(all_candidates))==0
    assert coverage.aspect_count.tolist()==[0,0]
    assert 'candidate_aspect_count' not in coverage.columns
    assert coverage.status.tolist()==['no_aspect_detected','no_aspect_detected']
