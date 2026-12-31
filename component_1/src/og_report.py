"""Post-hoc analysis for OG-UST: calibration, conformal, seed aggregation, transfer gain, paired bootstrap.
numpy/pandas/scipy only -> runs on CPU from saved logits/predictions."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit, softmax
from og_uncertainty import (fit_binary_temperature, binary_calibration, AspectConformal, SentimentConformal, set_metrics)

GROUP_SLICES = ['COMMON', 'PHONE_SPECIFIC', 'LAPTOP_SPECIFIC']
NON_LABEL = {'overall', 'phone', 'laptop', *GROUP_SLICES}


def aspect_uncertainty(out, ont, alphas=(0.05, 0.1, 0.2), min_cell=20):
    """Reads dev/test logits saved by train_ogust; writes aspect_calibration.csv + aspect_conformal.csv."""
    out = Path(out); z = np.load(out / 'logits.npz', allow_pickle=True)
    dz, tz, dy, ty = z['dev_logits'], z['test_logits'], z['dev_y'], z['test_y']; dd, td = z['dev_domain'], z['test_domain']
    dm, tm = ont.valid_mask(dd), ont.valid_mask(td); groups = {l: ['COMMON', 'PHONE_SPECIFIC', 'LAPTOP_SPECIFIC'][g] for l, g in zip(ont.labels, ont.group_id)}
    T = fit_binary_temperature(dz, dy, dm); rows = []
    for name, t in [('raw', 1.0), ('temperature_scaled', T)]:
        r = binary_calibration(expit(tz / t), ty, tm); rows.append({'stage': name, 'temperature': t, 'slice': 'overall', **r})
        for g in GROUP_SLICES:
            gm = tm & (np.array([groups[l] == g for l in ont.labels])[None, :])
            if (ty.astype(bool) & gm).sum() >= 5: rows.append({'stage': name, 'temperature': t, 'slice': g, **binary_calibration(expit(tz / t), ty, gm)})
    pd.DataFrame(rows).to_csv(out / 'aspect_calibration.csv', index=False)
    cz, cy, cd = (z['conformal_logits'], z['conformal_y'], z['conformal_domain']) if 'conformal_logits' in z else (dz, dy, dd)
    cm = ont.valid_mask(cd); dp, tp = expit(cz / T), expit(tz / T); crows = []
    for alpha in alphas:
        cp = AspectConformal(ont.labels, groups, alpha, min_cell).fit(dp, cy, cm, cd)
        crows += [{'alpha': alpha, 'n_calibration_positives': int((cy.astype(bool) & cm).sum()), 'independent_conformal_split': 'conformal_logits' in z, **r} for r in cp.evaluate(tp, ty, tm, td)]
    pd.DataFrame(crows).to_csv(out / 'aspect_conformal.csv', index=False)
    return T


def sentiment_uncertainty(out, alphas=(0.05, 0.1, 0.2)):
    out = Path(out); z = np.load(out / 'sentiment_logits.npz', allow_pickle=True)
    from final_metrics import temperature, calibration
    T = temperature(z['dev_logits'], z['dev_y']); cz, cy, cd = (z['conformal_logits'], z['conformal_y'], z['conformal_domain']) if 'conformal_logits' in z else (z['dev_logits'], z['dev_y'], z['dev_domain']); dp, tp = softmax(cz / T, 1), softmax(z['test_logits'] / T, 1); rows = []
    cal, _ = calibration(z['test_y'], tp); rows.append({'method': 'argmax_calibrated', 'alpha': np.nan, 'coverage': cal['accuracy'], 'avg_set_size': 1.0, 'singleton_rate': 1.0, **{'ece': cal['ece'], 'nll': cal['nll'], 'brier': cal['brier']}})
    for alpha in alphas:
        for strata in ('none', 'class', 'domain_class'):
            sc = SentimentConformal(alpha, strata).fit(dp, cy, cd)
            rows.append({'method': f'conformal_{strata}', 'alpha': alpha, 'temperature': T, **set_metrics(sc.predict_sets(tp, z['test_domain']), z['test_y'], z['test_domain'])})
    pd.DataFrame(rows).to_csv(out / 'sentiment_conformal.csv', index=False); return T


# ------------------------------------------------------------------ aggregation across seeds / models
def _model_dirs(seed_dir):
    return [d for d in sorted(Path(seed_dir).iterdir()) if d.is_dir() and (d / 'metrics.csv').exists()]


def summarize(root, min_support=10):
    root = Path(root); frames = []
    for sd in sorted(root.glob('seed_*')):
        for md in _model_dirs(sd):
            m = pd.read_csv(md / 'metrics.csv'); m['seed'] = int(sd.name.split('_')[1]); m['model'] = md.name; frames.append(m)
    if not frames: raise FileNotFoundError('no metrics.csv found')
    df = pd.concat(frames, ignore_index=True); df.to_csv(root / 'all_metrics_long.csv', index=False)
    agg = df.groupby(['model', 'slice'])[['micro_f1', 'macro_f1', 'precision', 'recall', 'exact_match']].agg(['mean', 'std']); agg.columns = ['_'.join(c) for c in agg.columns]
    agg.reset_index().to_csv(root / 'mean_std.csv', index=False)
    lab = df[~df['slice'].isin(NON_LABEL)]
    collapse = lab[lab.support.fillna(0) > 0].groupby(['model', 'seed']).micro_f1.apply(lambda s: int((s.fillna(0) > 0).sum())).rename('labels_with_nonzero_f1').reset_index()
    collapse.groupby('model').labels_with_nonzero_f1.agg(['mean', 'std']).reset_index().to_csv(root / 'rare_label_collapse.csv', index=False)
    gains, ntr = [], []
    for ref in ('b1', 'b2'):
        r = lab[lab.model == ref][['seed', 'slice', 'micro_f1', 'support']].rename(columns={'micro_f1': 'f1_ref'})
        for model in sorted(set(lab.model) - {ref}):
            x = lab[lab.model == model][['seed', 'slice', 'micro_f1']].merge(r, on=['seed', 'slice']); x = x[x.support >= min_support]
            x['transfer_gain'] = x.micro_f1.fillna(0) - x.f1_ref.fillna(0); x['reference'], x['model'] = ref, model; gains.append(x)
            ntr.append({'model': model, 'reference': ref, 'labels_compared': x['slice'].nunique(), 'negative_transfer_rate': float((x.transfer_gain < 0).mean()), 'mean_transfer_gain': float(x.transfer_gain.mean())})
    from og_ontology import load_ontology
    ont = load_ontology(); crow = []
    for sd in sorted(root.glob('seed_*')):
        for md in _model_dirs(sd):
            if (md / 'predictions.csv').exists(): crow.append({'seed': int(sd.name.split('_')[1]), 'model': md.name, **cluster_level_f1(md / 'predictions.csv', ont)})
    if crow:
        C = pd.DataFrame(crow); C.to_csv(root / 'cluster_level_f1_long.csv', index=False); C.groupby('model').cluster_micro_f1.agg(['mean', 'std']).reset_index().to_csv(root / 'cluster_level_f1.csv', index=False)
    low = []
    for sd in sorted(root.glob('seed_*')):
        for sc in sorted(sd.glob('low_*')):
            for md in _model_dirs(sc):
                m = pd.read_csv(md / 'metrics.csv'); m = m[m['slice'] == 'overall'].iloc[0]; low.append({'seed': int(sd.name.split('_')[1]), 'scenario': sc.name, 'model': md.name, 'micro_f1': m.micro_f1, 'macro_f1': m.macro_f1})
    if low:
        L = pd.DataFrame(low); L.to_csv(root / 'low_resource_long.csv', index=False)
        L.groupby(['scenario', 'model'])[['micro_f1', 'macro_f1']].agg(['mean', 'std']).reset_index().to_csv(root / 'low_resource_mean_std.csv', index=False)
    if gains: pd.concat(gains).to_csv(root / 'label_transfer_gain.csv', index=False); pd.DataFrame(ntr).to_csv(root / 'negative_transfer_rate.csv', index=False)
    return agg


def cluster_level_f1(pred_csv, ont):
    """Hierarchical back-off metric: a cluster is 'present' if ANY of its (domain-valid) leaves is. Rare leaves (<10 test
    positives) are statistically unevaluable; cluster-level F1 is the ontology's natural evaluation level for them."""
    p = pd.read_csv(pred_csv); cl = dict(zip(ont.labels, [ont.clusters[c] for c in ont.cluster_id]))
    p['cluster'] = p.canonical_aspect.map(cl); g = p.groupby(['review_id', 'cluster'])[['gold', 'predicted']].max()
    tp, fp, fn = ((g.gold == 1) & (g.predicted == 1)).sum(), ((g.gold == 0) & (g.predicted == 1)).sum(), ((g.gold == 1) & (g.predicted == 0)).sum()
    return {'cluster_micro_f1': float(2 * tp / max(1, 2 * tp + fp + fn)), 'tp': int(tp), 'fp': int(fp), 'fn': int(fn)}


def paired_bootstrap(pred_a, pred_b, n=2000, seed=0):
    """Micro-F1 difference A-B over review resampling; inputs = predictions.csv written by train_final.eval_aspect."""
    def counts(path):
        p = pd.read_csv(path); p['tp'] = ((p.gold == 1) & (p.predicted == 1)).astype(int); p['fp'] = ((p.gold == 0) & (p.predicted == 1)).astype(int); p['fn'] = ((p.gold == 1) & (p.predicted == 0)).astype(int)
        return p.groupby('review_id')[['tp', 'fp', 'fn']].sum()
    a, b = counts(pred_a), counts(pred_b); idx = a.index.intersection(b.index);
    if len(idx)!=len(a) or len(idx)!=len(b) or not len(idx): raise ValueError('paired bootstrap requires identical nonempty review sets')
    a, b = a.loc[idx].to_numpy(), b.loc[idx].to_numpy()
    f1 = lambda c: 2 * c[0] / max(1, 2 * c[0] + c[1] + c[2]); rng = np.random.default_rng(seed); deltas = []
    for _ in range(n):
        s = rng.integers(0, len(idx), len(idx)); deltas.append(f1(a[s].sum(0)) - f1(b[s].sum(0)))
    return {'delta_micro_f1': f1(a.sum(0)) - f1(b.sum(0)), 'ci_lower': float(np.percentile(deltas, 2.5)), 'ci_upper': float(np.percentile(deltas, 97.5)), 'reviews': int(len(idx))}
