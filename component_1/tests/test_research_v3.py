import sys,json
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch import nn
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from research_selection import supported_macro,selection
from og_ontology import load_ontology
from og_model import OGUSTModel
from joint_baseline import targets
from research_data import benchmark,audit
from train_final import LABELS,GROUPS

def test_supported_macro_ignores_unobserved_labels():
    y=np.array([[1,0],[0,0]]);p=np.array([[1,1],[0,1]]);m=np.ones_like(y,bool)
    assert supported_macro(y,p,m)==1
    assert supported_macro(y[:,1:],p[:,1:],m[:,1:]) is None

def test_shuffled_control_and_gate_capacity():
    o=load_ontology();s=o.shuffled();assert np.array_equal(s.group_id,o.group_id);assert np.array_equal(s.membership.sum(1),o.membership.sum(1));assert not np.array_equal(s.cluster_id,o.cluster_id)
    class E(nn.Module):
        def __init__(self):super().__init__();self.config=SimpleNamespace(hidden_size=8);self.e=nn.Embedding(10,8)
        def forward(self,input_ids,attention_mask):return SimpleNamespace(last_hidden_state=self.e(input_ids))
    a=OGUSTModel(E(),o,d=8);b=OGUSTModel(E(),o,d=8,use_uncertainty=False);c=OGUSTModel(E(),s,d=8)
    assert sum(x.numel() for x in a.parameters())==sum(x.numel() for x in b.parameters())==sum(x.numel() for x in c.parameters())
    x=torch.ones((2,4),dtype=torch.long); assert torch.isfinite(b(x,x,torch.tensor([0,1]))['logits']).all()

def test_joint_targets_mask_invalid_and_ambiguous():
    r=pd.DataFrame({'review_id':['p'],'domain':['phone']});g=pd.DataFrame({'review_id':['p','p'],'canonical_aspect':['battery','camera'],'sentiment':['AMBIGUOUS','positive']});y=targets(r,g);assert y[0,LABELS.index('battery')]==-100 and y[0,LABELS.index('camera')]==3 and y[0,LABELS.index('keyboard')]==-100 and y[0,LABELS.index('display')]==0

def test_rebuilt_benchmark_includes_verified_scoped_negatives(tmp_path):
    benchmark(tmp_path);r=pd.read_csv(tmp_path/'reviews.csv');g=pd.read_csv(tmp_path/'gold_pairs.csv'); assert len(r)==4221 and sum(r.canonical_aspects.eq('[]'))==1943;assert len(g)==3069;assert len(pd.read_csv(tmp_path/'support_all_labels.csv'))==117
    audit(r,g,tmp_path)
