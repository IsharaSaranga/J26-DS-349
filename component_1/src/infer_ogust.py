"""Run the saved full OG-UST model on a verified shared review pool. No gold labels required."""
import argparse, json
from pathlib import Path
import shutil
from types import SimpleNamespace
import numpy as np, pandas as pd, torch
from og_pipeline import aspect_candidates, sentiment_evidence, review_coverage
from og_joint import apply_joint
from prepare_shared_input import prepare
from export_c1_shared import export, point_only
from train_ogust import ONT, hint, predict_og
from train_final import loader, predict
from og_model import OGUSTModel

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seed-dir', type=Path, required=True)
    p.add_argument('--input', type=Path, required=True)
    # Keep the same C2-C4 handoff folder used by the previous C1 component.
    p.add_argument('--output', type=Path, default=ROOT / 'results' / 'shared')
    p.add_argument('--batch', type=int, default=16)
    a = p.parse_args()
    return infer(a.seed_dir, a.input, a.output, a.batch)

def infer(seed_dir, input_path, output, batch=4):
    a = SimpleNamespace(seed_dir=Path(seed_dir), input=Path(input_path), output=Path(output), batch=batch)
    if a.output.exists() and not a.output.is_dir():
        raise ValueError('output path exists and is not a directory')
    if a.output.exists():
        allowed = {'OUTPUT_SCHEMA.md', 'C2_C3_C4_HANDOFF.md'}
        unexpected = [item.name for item in a.output.iterdir() if item.name not in allowed]
        if unexpected:
            raise ValueError('output folder already contains generated or unrelated files; archive them before creating a new handoff')
    from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoTokenizer
    rd=lambda path:json.loads(path.read_text()); ar=a.seed_dir/'ogust'; sr=a.seed_dir/'sentiment_og'; cfg=rd(ar/'model/ogust_inference_config.json'); ac=rd(ar/'aspect_reliability.json'); sc=rd(sr/'reliability_config.json')
    if cfg['variant']!='ogust' or cfg['labels']!=ONT.labels: raise ValueError('unexpected model/label version')
    source=prepare(pd.read_csv(a.input,dtype=str,keep_default_na=False),{k:k for k in ['review_id','product_id','domain','timestamp','text']})
    if source.empty: raise ValueError('empty review pool')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); settings=SimpleNamespace(batch=a.batch,maxlen=cfg['max_length'],sent_maxlen=sc['max_length'])
    at=AutoTokenizer.from_pretrained(ar/'model/tokenizer'); encoder=AutoModel.from_config(AutoConfig.from_pretrained(ar/'model/encoder_config'))
    am=OGUSTModel(encoder,ONT,d=cfg['proj'],dropout=cfg['dropout'],gate_mode=cfg['gate_mode'],use_uncertainty=cfg['use_uncertainty'],use_ontology=cfg['use_ontology']); am.load_state_dict(torch.load(ar/'model/ogust_state_dict.pt',map_location='cpu',weights_only=True)); am.to(device)
    inp=source.assign(canonical_aspects='[]'); z,_=predict_og(am,loader(inp,at,settings),device); del am,encoder
    candidates=aspect_candidates(source,z,ONT,ac['point_thresholds'],ac['temperature'],ac['conformal_q']); si=candidates.copy(); si['canonical_aspect']=si.canonical_aspect.map(hint) if sc['ontology_hint'] else si.canonical_aspect; si['sentiment_id']=0
    sm=AutoModelForSequenceClassification.from_pretrained(sr/'model').to(device); st=AutoTokenizer.from_pretrained(sr/'model'); sz=predict(sm,loader(si,st,settings,sentiment=True),device,True) if len(si) else np.empty((0,3))
    evidence=apply_joint(sentiment_evidence(candidates,sz,sc['temperature'],sc['sentiment_q']),sc['joint'],sc['pair_acceptance']); evidence=evidence.merge(source[['review_id','product_id','timestamp']],on='review_id',validate='many_to_one')
    run_id=f'ogust_v3_seed{cfg["seed"]}'; evidence=evidence.assign(aspect_model_version=run_id,sentiment_model_version=run_id,taxonomy_version='0.2+ontology_v1',calibration_version='ogust_v3',run_id=run_id)
    status=review_coverage(source,evidence).merge(source[['review_id','product_id']],on='review_id',validate='one_to_one').assign(run_id=run_id)
    full, cov = export(source, evidence, status)
    a.output.mkdir(parents=True, exist_ok=True)
    # Keep the old shared filename point-only; publish the complete point+conformal
    # candidate union in a separate v2 file so legacy consumers do not change behavior.
    point_output = point_only(full)
    point_output.to_csv(a.output / 'c1_shared_output.csv', index=False)
    full.to_csv(a.output / 'c1_candidate_evidence.csv', index=False)
    cov.to_csv(a.output / 'c1_review_coverage.csv', index=False)
    for name in ['OUTPUT_SCHEMA.md', 'C2_C3_C4_HANDOFF.md']:
        shutil.copy2(ROOT / name, a.output / name)
    print(f'{len(point_output)} point predictions; {len(full)} total point/conformal candidates; {len(cov)} input reviews.')
    print(f'C2-C4 handoff folder: {a.output.resolve()}')
    print('Conformal candidates are not confirmed aspects; inspect point_selected and pair_status.')

if __name__=='__main__': main()
