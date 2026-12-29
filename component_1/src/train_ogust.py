"""OG-UST experiments: Ontology-Guided, Uncertainty-aware Selective Transfer for low-resource cross-category ABSA.

Reuses the frozen M-ABSA pipeline (final_data, train_final helpers, final_metrics). Never overwrites earlier results.
  python src/train_ogust.py --seeds 42 43 44 --epochs 8 --output results/ogust_main
  python src/train_ogust.py --seeds 42 --epochs 1 --max-train 200 --variants ogust --baselines b2 --low-resource --output results/ogust_smoke   # sanity only
"""
import argparse, gc, hashlib, json, platform, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, torch
from torch.nn import functional as F
from scipy.special import expit, softmax
from train_final import (ROOT, LABELS, GROUPS, DOM, SENT, dump, seed_all, mask_for, labels_for, loader, predict, eval_aspect, run_aspect, fit as fit_baseline)
from final_metrics import binary_metrics, tune_thresholds, threshold_matrix, temperature, calibration, pair_metrics
from final_data import prepare
from og_ontology import load_ontology
from og_model import OGUSTModel, cluster_noisy_or_loss, ontology_supcon, gate_prior_loss, label_init_from_encoder
import og_report
from research_selection import selection
from og_joint import split_dev, pair_targets, fit_joint, apply_joint, evaluate_joint
from og_pipeline import aspect_candidates, sentiment_evidence, review_coverage
from og_uncertainty import AspectConformal, SentimentConformal

ONT = load_ontology()
assert ONT.labels == LABELS, 'ontology label order must equal train_final.LABELS'

VARIANTS = {
    'b5_aspect_query': dict(model=dict(use_ontology=False, gate_mode='shared', use_uncertainty=False), lam=dict(cluster=0., supcon=0., gate=0.)),
    'ogust_shuffled_ontology': dict(model=dict(use_ontology=True, gate_mode='dynamic', use_uncertainty=True), lam=dict(cluster=.3, supcon=.2, gate=.1), shuffled=True),
    'ogust':                    dict(model=dict(use_ontology=True, gate_mode='dynamic', use_uncertainty=True), lam=dict(cluster=.3, supcon=.2, gate=.1)),
    'ogust_no_ontology':        dict(model=dict(use_ontology=False, gate_mode='dynamic', use_uncertainty=True), lam=dict(cluster=0., supcon=.2, gate=.1), flat=True),
    'ogust_no_supcon':          dict(model=dict(use_ontology=True, gate_mode='dynamic', use_uncertainty=True), lam=dict(cluster=.3, supcon=0., gate=.1)),
    'ogust_no_cluster_aux':     dict(model=dict(use_ontology=True, gate_mode='dynamic', use_uncertainty=True), lam=dict(cluster=0., supcon=.2, gate=.1)),
    'ogust_fixed_gate':         dict(model=dict(use_ontology=True, gate_mode='fixed', use_uncertainty=True), lam=dict(cluster=.3, supcon=.2, gate=0.)),
    'ogust_no_uncertainty_gate': dict(model=dict(use_ontology=True, gate_mode='dynamic', use_uncertainty=False), lam=dict(cluster=.3, supcon=.2, gate=.1)),
}


@torch.no_grad()
def predict_og(model, ld, device, diagnostics=False):
    model.eval(); logits, gates, branches = [], [], []
    for b in ld:
        o = model(b['input_ids'].to(device), b['attention_mask'].to(device), b['domain_id'].to(device)); logits.append(o['logits'].cpu().numpy()); gates.append(o['gate'].cpu().numpy())
        if diagnostics: branches.append(np.stack([o['z_shared'].cpu().numpy(),o['z_private'].cpu().numpy()],axis=-1))
    result=(np.concatenate(logits), np.concatenate(gates))
    return (*result,np.concatenate(branches)) if diagnostics else result


def fit_og(model, train, dev, tok, a, device, lam):
    from transformers import get_linear_schedule_with_warmup
    model.to(device); tr, dv = loader(train, tok, a, True), loader(dev, tok, a, False)
    y = labels_for(train); eligible, pos = mask_for(train.domain).sum(0), y.sum(0)
    pos_w = torch.tensor(np.clip((eligible - pos) / np.maximum(pos, 1), 1, 12), dtype=torch.float32, device=device)       # identical to B1-B4
    enc = list(model.encoder.parameters()); rest = [p for n, p in model.named_parameters() if not n.startswith('encoder.')]
    opt = torch.optim.AdamW([{'params': enc, 'lr': a.lr}, {'params': rest, 'lr': a.head_lr}], weight_decay=.01)
    steps = a.epochs * len(tr); sched = get_linear_schedule_with_warmup(opt, int(.1 * steps), steps)
    best, state, chosen, best_dev, hist = -np.inf, None, None, None, []
    for ep in range(a.epochs):
        model.train(); parts = []
        for batch in tr:
            b = {k: v.to(device) for k, v in batch.items()}; opt.zero_grad(set_to_none=True)
            o = model(b['input_ids'], b['attention_mask'], b['domain_id']); m = b['mask'].float()
            bce = (F.binary_cross_entropy_with_logits(o['logits'], b['y'], pos_weight=pos_w, reduction='none') * m).sum() / m.sum()
            lc = cluster_noisy_or_loss(o['logits'], b['y'], o['valid'], model.membership) if lam['cluster'] > 0 else bce * 0
            ls = ontology_supcon(o['proj'], b['y'], o['valid'], model.sim, a.tau) if lam['supcon'] > 0 else bce * 0
            lg = gate_prior_loss(o['gate'], o['valid'], model.gate_prior) if lam['gate'] > 0 else bce * 0
            loss = bce + lam['cluster'] * lc + lam['supcon'] * ls + lam['gate'] * lg
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.); opt.step(); sched.step()
            parts.append([float(x.detach()) for x in (loss, bce, lc, ls, lg)])
        dz, _ = predict_og(model, dv, device); yd, md = labels_for(dev), mask_for(dev.domain); prob = expit(dz)
        th = tune_thresholds(yd, prob, md, dev.domain, LABELS, GROUPS, 'supported_macro'); pred=prob >= threshold_matrix(dev.domain, LABELS, GROUPS, th); score = selection(yd,pred,md,LABELS,GROUPS); micro=binary_metrics(yd,pred,md)['micro_f1']
        p = np.mean(parts, 0); hist.append(dict(zip(['epoch', 'loss', 'bce', 'cluster', 'supcon', 'gate_prior', 'dev_selection_score','dev_micro_f1'], [ep + 1, *p, score,micro]))); print(hist[-1], flush=True)
        if score > best: best, chosen, best_dev, state = score, th, dz, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state); return model, chosen, hist, best_dev


def run_og(name, tr, dv, te, gold, tok, a, device, out, seed, save=False, pc=None, cc=None):
    from transformers import AutoModel
    spec = VARIANTS[name]; out.mkdir(parents=True, exist_ok=True); seed_all(seed); ont = ONT.shuffled() if spec.get('shuffled') else ONT.flat() if spec.get('flat') else ONT
    enc = AutoModel.from_pretrained(a.model)
    init = label_init_from_encoder(enc, tok, ont.descriptions)
    model = OGUSTModel(enc, ont, label_init=init, d=a.proj, dropout=a.dropout, **spec['model'])
    dump(out/'parameter_counts.json', {'total':sum(p.numel() for p in model.parameters()),'trainable':sum(p.numel() for p in model.parameters() if p.requires_grad)})
    model, th, hist, dev_logits = fit_og(model, tr, dv, tok, a, device, spec['lam'])
    tz, tg, branches = predict_og(model, loader(te, tok, a), device,diagnostics=True); probs = expit(tz)
    metrics = eval_aspect(te, probs, threshold_matrix(te.domain, LABELS, GROUPS, th), gold, out)[0]
    pd.DataFrame(hist).to_csv(out / 'training_history.csv', index=False); dump(out / 'thresholds.json', th)
    pc = dv if pc is None else pc; cc = dv if cc is None else cc
    pz, _ = predict_og(model, loader(pc, tok, a), device); cz, _ = predict_og(model, loader(cc, tok, a), device)
    np.savez(out / 'logits.npz', dev_logits=pz, dev_y=labels_for(pc), dev_domain=pc.domain.to_numpy(dtype=str), conformal_logits=cz, conformal_y=labels_for(cc), conformal_domain=cc.domain.to_numpy(dtype=str), test_logits=tz, test_y=labels_for(te), test_domain=te.domain.to_numpy(dtype=str))
    valid, y = mask_for(te.domain), labels_for(te).astype(bool)                                                               # gate diagnostics
    pd.DataFrame([{'label': l, 'group': GROUPS[l], 'ontology_prior': float(ont.gate_prior[j]), 'mean_gate_all_valid': float(tg[valid[:, j], j].mean()) if valid[:, j].any() else np.nan,
                   'mean_gate_when_present': float(tg[valid[:, j] & y[:, j], j].mean()) if (valid[:, j] & y[:, j]).any() else np.nan,
                   'mean_gate_when_absent': float(tg[valid[:, j] & ~y[:, j], j].mean()) if (valid[:, j] & ~y[:, j]).any() else np.nan} for j, l in enumerate(LABELS)]).to_csv(out / 'gate_by_label.csv', index=False)
    ps,pp=expit(branches[:,:,0]),expit(branches[:,:,1]); ii,jj=np.where(valid)
    ent=lambda p:-(p*np.log(np.clip(p,1e-8,1))+(1-p)*np.log(np.clip(1-p,1e-8,1)))
    pd.DataFrame({'review_id':te.review_id.to_numpy()[ii],'domain':te.domain.to_numpy()[ii],'aspect':np.array(LABELS)[jj],'gold':y[ii,jj].astype(int),'gate':tg[ii,jj],'shared_probability':ps[ii,jj],'private_probability':pp[ii,jj],'disagreement':np.abs(ps-pp)[ii,jj],'shared_entropy':ent(ps)[ii,jj],'private_entropy':ent(pp)[ii,jj]}).to_csv(out/'gate_diagnostics.csv',index=False)
    T = og_report.aspect_uncertainty(out, ont, alphas=a.alpha)
    ac = AspectConformal(ont.labels, GROUPS, a.export_alpha).fit(expit(cz/T), labels_for(cc), mask_for(cc.domain), cc.domain.to_numpy())
    aq = {k:min(1.,float(v)) for k,v in ac.q.items()}
    dump(out/'aspect_reliability.json', {'temperature':T,'alpha':a.export_alpha,'point_thresholds':th,'conformal_q':aq,'fallback':'pooled_not_group_guarantee'})
    aspect_candidates(pc,pz,ont,th,T,aq).to_csv(out/'pair_fit_candidates.csv',index=False)
    aspect_candidates(te,tz,ont,th,T,aq).to_csv(out/'evidence_candidates.csv',index=False)
    if save:
        art = out / 'model'; art.mkdir(parents=True, exist_ok=True); torch.save(model.state_dict(), art / 'ogust_state_dict.pt'); tok.save_pretrained(art / 'tokenizer'); model.encoder.config.save_pretrained(art / 'encoder_config')
        dump(art / 'ogust_inference_config.json', {'model_name': a.model, 'variant': name, 'seed': seed, 'max_length': a.maxlen, 'proj': a.proj, 'dropout':a.dropout, 'thresholds': th, 'labels': LABELS, 'ontology': 'taxonomy/ontology_v1.yaml', **spec['model']})
    del model, enc; gc.collect(); torch.cuda.empty_cache(); return metrics


def hint(row_aspect):
    j = LABELS.index(row_aspect); return f"{row_aspect} | {ONT.clusters[ONT.cluster_id[j]].lower().replace('_', ' ')} | {['common', 'phone specific', 'laptop specific'][ONT.group_id[j]]}"


def run_sentiment_og(s, test_reviews, aspect_dir, tok, a, device, out, seed, gold, dv, pc, cc, use_hint=True, save=False):
    """Fit on train, select on dev, calibrate on disjoint reviews, score predicted pairs."""
    from transformers import AutoModelForSequenceClassification
    out.mkdir(parents=True, exist_ok=True); seed_all(seed); s=s.copy(); s['aspect_orig']=s.canonical_aspect
    if use_hint: s['canonical_aspect']=s.aspect_orig.map(hint)
    tr=s[s.split.eq('train')]; ds=s[s.review_id.isin(dv.review_id)]; ps=s[s.review_id.isin(pc.review_id)]; cs=s[s.review_id.isin(cc.review_id)]; te=s[s.review_id.isin(test_reviews.review_id)]
    model=AutoModelForSequenceClassification.from_pretrained(a.model,num_labels=3,label2id=SENT,id2label={v:k for k,v in SENT.items()})
    model,_,hist=fit_baseline(model,tr,ds,tok,a,device,sentiment=True)
    def scores(df): return predict(model,loader(df,tok,a,sentiment=True),device,True)
    pz,cz,tz=map(scores,(ps,cs,te))
    np.savez(out/'sentiment_logits.npz',dev_logits=pz,dev_y=ps.sentiment_id.to_numpy(),dev_domain=ps.domain.to_numpy(dtype=str),conformal_logits=cz,conformal_y=cs.sentiment_id.to_numpy(),conformal_domain=cs.domain.to_numpy(dtype=str),test_logits=tz,test_y=te.sentiment_id.to_numpy(),test_domain=te.domain.to_numpy(dtype=str))
    pd.DataFrame(hist).to_csv(out/'training_history.csv',index=False); T=og_report.sentiment_uncertainty(out,a.alpha)
    cp=SentimentConformal(a.export_alpha,'class').fit(softmax(cz/T,1),cs.sentiment_id.to_numpy(),cs.domain.to_numpy())
    sq={str(c):min(1.,float(cp.q.get(c,1.))) for c in range(3)}
    def evidence(path):
        cand=pd.read_csv(path); inp=cand.copy(); inp['canonical_aspect']=inp.canonical_aspect.map(hint) if use_hint else inp.canonical_aspect; inp['sentiment_id']=0
        return sentiment_evidence(cand,scores(inp) if len(inp) else np.empty((0,3)),T,sq)
    fit_pairs=pair_targets(evidence(aspect_dir/'pair_fit_candidates.csv'),gold)
    jm=fit_joint(fit_pairs,required_groups=['COMMON',*[d.upper()+'_SPECIFIC' for d in sorted(set(pc.domain))]]); fit_pairs.to_csv(out/'joint_fit_audit.csv',index=False)
    ap=apply_joint(evidence(aspect_dir/'evidence_candidates.csv'),jm,a.pair_acceptance)
    evaluated=pair_targets(ap,gold); m,curves=evaluate_joint(evaluated); m.to_csv(out/'joint_calibration_metrics.csv',index=False); curves.to_csv(out/'joint_risk_coverage.csv',index=False)
    ap.to_csv(out/'end_to_end_predictions.csv',index=False); evaluated.to_csv(out/'joint_test_audit.csv',index=False); review_coverage(test_reviews,ap).to_csv(out/'review_coverage.csv',index=False)
    truth=set(zip(te.review_id,te.aspect_orig,te.sentiment)); ev=evaluated[evaluated.pair_correct.notna()]; point=ev[ev.point_selected.astype(bool)]
    pred=lambda d:set(zip(d.review_id,d.canonical_aspect,d.predicted_sentiment))
    sets={(r.review_id,r.canonical_aspect,c) for r in ev[ev.aspect_in_conformal_set.astype(bool)].itertuples() for c in str(r.sentiment_set).split('|') if c}
    dump(out/'end_to_end_metrics.json',{'point_tuple':pair_metrics(truth,pred(point)),'union_tuple':pair_metrics(truth,pred(ev)),'conformal_tuple_set':pair_metrics(truth,sets),'joint_group_available':jm['group'] is not None,'conformal_alpha_each_stage':a.export_alpha,'note':'Empirical pair-set recall, not a joint coverage guarantee.'})
    dump(out/'reliability_config.json',{'temperature':T,'sentiment_q':sq,'joint':jm,'pair_acceptance':a.pair_acceptance,'ontology_hint':use_hint,'max_length':a.sent_maxlen})
    if save: model.save_pretrained(out/'model'); tok.save_pretrained(out/'model')
    del model; gc.collect(); torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='roberta-base'); p.add_argument('--epochs', type=int, default=8); p.add_argument('--batch', type=int, default=16)
    p.add_argument('--maxlen', type=int, default=192); p.add_argument('--sent-maxlen', type=int, default=224); p.add_argument('--lr', type=float, default=2e-5); p.add_argument('--head-lr', type=float, default=5e-4)
    p.add_argument('--proj', type=int, default=256); p.add_argument('--dropout', type=float, default=.2); p.add_argument('--tau', type=float, default=.1)
    p.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44]); p.add_argument('--variants', nargs='+', default=list(VARIANTS), choices=list(VARIANTS))
    p.add_argument('--baselines', nargs='*', default=['b1', 'b2', 'b3', 'b4']); p.add_argument('--low-resource', type=float, nargs='*', default=[]); p.add_argument('--alpha', type=float, nargs='+', default=[.05, .1, .2])
    p.add_argument('--export-alpha', type=float, default=.1); p.add_argument('--pair-acceptance',type=float,default=.8); p.add_argument('--no-sentiment', action='store_true'); p.add_argument('--no-sent-hint', action='store_true'); p.add_argument('--max-train', type=int, default=0, help='smoke tests only')
    p.add_argument('--output', type=Path, default=ROOT / 'results/ogust_main'); p.add_argument('--data-dir', type=Path, default=ROOT / 'data/final'); p.add_argument('--save-first-seed', action='store_true'); p.add_argument('--compare-sent-hint',action='store_true'); p.add_argument('--low-resource-sentiment',action='store_true'); p.add_argument('--joint-baseline',action='store_true'); a = p.parse_args()
    a.matched_head_lr=True; a.research_selection=True; a.threshold_objective='supported_macro'
    if not (0<a.export_alpha<1 and 0<a.pair_acceptance<1): p.error('invalid alpha/acceptance')
    if a.output.exists() and any(a.output.iterdir()): p.error('choose a new empty output path (never overwrite results)')
    if a.data_dir == ROOT / 'data/final': prepare(ROOT, a.data_dir)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model); device = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); print('Device:', device, flush=True)
    r = pd.read_csv(a.data_dir / 'reviews.csv'); g = pd.read_csv(a.data_dir / 'gold_pairs.csv'); s = pd.read_csv(a.data_dir / 'sentiment.csv')
    tr, dv, te = [r[r.split.eq(k)].reset_index(drop=True) for k in ('train', 'dev', 'test')]
    if a.max_train:
        def small(df):
            return pd.concat([x.sample(min(a.max_train,len(x)),random_state=0) for _,x in df.groupby('domain')],ignore_index=True)
        tr,dv,te=map(small,(tr,dv,te)); s=s[s.review_id.isin(set(tr.review_id)|set(dv.review_id)|set(te.review_id))]
    if a.epochs<1 or a.batch<1 or any(not 0<f<=1 for f in a.low_resource): p.error('Invalid epochs/batch/fractions')
    dv, pc, cc = split_dev(dv)
    a.output.mkdir(parents=True,exist_ok=True); pd.concat([dv,pc,cc])[['review_id','domain','calibration_role']].to_csv(a.output/'calibration_split.csv',index=False)
    hashes = {n: hashlib.sha256((a.data_dir / n).read_bytes()).hexdigest() for n in ['reviews.csv', 'gold_pairs.csv', 'sentiment.csv']}
    dump(a.output / 'manifest.json', {'settings': {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}, 'data_sha256': hashes, 'ontology_sha256':hashlib.sha256((ROOT/'taxonomy/ontology_v1.yaml').read_bytes()).hexdigest(), 'taxonomy_sha256':hashlib.sha256((ROOT/'taxonomy/aspect_taxonomy_v0_2.yaml').read_bytes()).hexdigest(), 'torch': torch.__version__, 'python': platform.python_version(), 'device': str(device), 'status': 'running','smoke_only':bool(a.max_train), 'dataset_protocol':json.loads((a.data_dir/'dataset_manifest.json').read_text()) if (a.data_dir/'dataset_manifest.json').exists() else 'original benchmark',
          'protocol': 'same splits, domain-valid BCE, train-only clipped pos_weight, predeclared supported-macro composite selection for all rerun aspect models; matched head LR; disjoint review-text-grouped selection/probability-pair/conformal partitions; historical test exploratory only.'})
    for seed in a.seeds:
        base = a.output / f'seed_{seed}'
        for kind in a.baselines: print(seed, kind, flush=True); run_aspect(kind, tr, dv, te, g, tok, a, device, base / kind, seed, False)
        for v in a.variants: print(seed, v, flush=True); run_og(v, tr, dv, te, g, tok, a, device, base / v, seed, save=a.save_first_seed and seed == a.seeds[0] and v == 'ogust', pc=pc, cc=cc)
        if not a.no_sentiment and 'ogust' in a.variants: run_sentiment_og(s, te, base / 'ogust', tok, a, device, base / 'sentiment_og', seed, g,dv,pc,cc,not a.no_sent_hint,save=a.save_first_seed and seed==a.seeds[0])
        if a.compare_sent_hint and not a.no_sentiment and 'ogust' in a.variants: run_sentiment_og(s,te,base/'ogust',tok,a,device,base/'sentiment_no_hint',seed,g,dv,pc,cc,False)
        if a.joint_baseline:
            from joint_baseline import run_joint_baseline
            run_joint_baseline(tr,dv,te,g,tok,a,device,base/'b6_joint',seed)
        for d in DOM:
            for frac in a.low_resource:
                pool=tr[tr.domain.eq(d)]; target = pool.sample(n=max(1,round(frac*len(pool))), random_state=seed); mixed = pd.concat([target, tr[~tr.domain.eq(d)]], ignore_index=True); val, test = dv[dv.domain.eq(d)].reset_index(drop=True), te[te.domain.eq(d)].reset_index(drop=True); sc = f'low_{d}_{frac}'
                for kind in [k for k in a.baselines if k in ('b1', 'b2')]: run_aspect(kind, target if kind == 'b1' else mixed, val, test, g, tok, a, device, base / sc / kind, seed, False)
                lp,lc=pc[pc.domain.eq(d)],cc[cc.domain.eq(d)]
                run_og('ogust', mixed, val, test, g, tok, a, device, base / sc / 'ogust', seed,pc=lp,cc=lc)
                if a.low_resource_sentiment and not a.no_sentiment:
                    ss=s[~s.split.eq('train') | s.review_id.isin(mixed.review_id)]
                    run_sentiment_og(ss,test,base/sc/'ogust',tok,a,device,base/sc/'sentiment_og',seed,g,val,lp,lc)
    og_report.summarize(a.output); from research_report import summarize_research; summarize_research(a.output); m = json.loads((a.output / 'manifest.json').read_text()); m['status'] = 'completed'; dump(a.output / 'manifest.json', m)


if __name__ == '__main__': main()
