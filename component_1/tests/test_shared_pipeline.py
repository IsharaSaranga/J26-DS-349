import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import pandas as pd
import pytest
from prepare_shared_input import prepare
from export_c1_shared import export, KEYS, REQUIRED
from audit_predictions import read_predictions, stats

@pytest.fixture
def inputs():
    s=pd.DataFrame([['001','P1','phone','2025-01-01','Test review'],['002','P2','laptop','2025-01-02','Second review']],columns=KEYS)
    p=pd.DataFrame([dict(zip(KEYS,s.iloc[0]))|dict(canonical_aspect='battery',semantic_group='COMMON',aspect_probability=.8,aspect_threshold=.25,predicted_sentiment='positive',p_negative=.1,p_neutral=.2,p_positive=.7,sentiment_confidence=.7,sentiment_score=.6,aspect_model_version='test',sentiment_model_version='test',taxonomy_version='test',calibration_version='test',run_id='test')],columns=REQUIRED)
    status=pd.DataFrame([['002','P2','laptop','no_aspect_detected','test']],columns=['review_id','product_id','domain','status','run_id'])
    return s,p,status

def test_export(inputs):
    p,c=export(*inputs); assert p.review_id.tolist()==['001']; assert c.aspect_count.tolist()==[1,0]
def test_bad_score(inputs):
    s,p,t=inputs;p.loc[0,'sentiment_score']=.9
    with pytest.raises(ValueError): export(s,p,t)
def test_missing_coverage(inputs):
    s,p,t=inputs
    with pytest.raises(ValueError): export(s,p,t.iloc[:0])
def test_wrong_product(inputs):
    s,p,t=inputs;p.loc[0,'product_id']='wrong'
    with pytest.raises(ValueError): export(s,p,t)
def test_duplicate_id(inputs):
    s,p,t=inputs
    with pytest.raises(ValueError): prepare(pd.concat([s,s]),{k:k for k in KEYS})
def test_saved_predictions():
    root=Path(__file__).resolve().parents[1]; gold,labels,groups,arrays=read_predictions(root); assert len(gold)==573; assert set(arrays)=={'b1','b2','b3','b4'}; assert abs(stats(*arrays['b4'])['micro_f1']-.5404996215)<1e-8
