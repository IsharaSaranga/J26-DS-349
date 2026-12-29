import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src'))
from og_ontology import load_ontology
import og_report as R


def _fake_run(tmp, seed, model, f1_by_label):
    d = tmp / f'seed_{seed}' / model; d.mkdir(parents=True)
    rows = [{'slice': 'overall', 'micro_f1': np.mean(list(f1_by_label.values())), 'macro_f1': .1, 'exact_match': .1, 'precision': .5, 'recall': .5, 'support': 100, 'n_reviews': 50}]
    rows += [{'slice': l, 'micro_f1': f, 'macro_f1': f, 'exact_match': f, 'precision': f, 'recall': f, 'support': 20, 'n_reviews': 20} for l, f in f1_by_label.items()]
    pd.DataFrame(rows).to_csv(d / 'metrics.csv', index=False)


def test_summarize_transfer_gain_and_collapse(tmp_path):
    for s in (1, 2):
        _fake_run(tmp_path, s, 'b1', {'battery': .7, 'camera': 0., 'keyboard': .5})
        _fake_run(tmp_path, s, 'b2', {'battery': .8, 'camera': .6, 'keyboard': .85})
        _fake_run(tmp_path, s, 'ogust', {'battery': .85, 'camera': .6, 'keyboard': .4})
    R.summarize(tmp_path)
    n = pd.read_csv(tmp_path / 'negative_transfer_rate.csv').set_index(['model', 'reference'])
    assert abs(n.loc[('ogust', 'b2'), 'negative_transfer_rate'] - 1 / 3) < 1e-9       # only keyboard is worse than b2
    assert n.loc[('ogust', 'b1'), 'negative_transfer_rate'] == 1 / 3                   # keyboard .4 < .5
    c = pd.read_csv(tmp_path / 'rare_label_collapse.csv').set_index('model'); assert c.loc['b1', 'mean'] == 2 and c.loc['b2', 'mean'] == 3


def test_paired_bootstrap(tmp_path):
    rng = np.random.default_rng(0); rows_a, rows_b = [], []
    for r in range(200):
        g = int(rng.random() < .5)
        for a in range(3):
            rows_a.append({'review_id': r, 'gold': g, 'predicted': g}); rows_b.append({'review_id': r, 'gold': g, 'predicted': int(rng.random() < .5)})
    pd.DataFrame(rows_a).to_csv(tmp_path / 'a.csv', index=False); pd.DataFrame(rows_b).to_csv(tmp_path / 'b.csv', index=False)
    res = R.paired_bootstrap(tmp_path / 'a.csv', tmp_path / 'b.csv', n=300); assert res['ci_lower'] > 0 and res['delta_micro_f1'] > 0.2


def test_uncertainty_reports_from_saved_logits(tmp_path):
    ont = load_ontology(); rng = np.random.default_rng(0)
    from scipy.special import expit
    def draw(n):
        dom = rng.choice(['phone', 'laptop'], n); m = ont.valid_mask(dom); g = rng.normal(-1.5, 2, (n, 27)); y = (rng.random((n, 27)) < expit(g)) & m
        return 3 * g, y.astype(np.float32), dom                                      # model logits are 3x over-confident
    dz, dy, dd = draw(1500); tz, ty, td = draw(1500)
    np.savez(tmp_path / 'logits.npz', dev_logits=dz, dev_y=dy, dev_domain=dd, test_logits=tz, test_y=ty, test_domain=td)
    T = R.aspect_uncertainty(tmp_path, ont); assert 2.3 < T < 3.7
    cal = pd.read_csv(tmp_path / 'aspect_calibration.csv'); r = cal[cal.slice == 'overall'].set_index('stage'); assert r.loc['temperature_scaled', 'nll'] < r.loc['raw', 'nll']
    cf = pd.read_csv(tmp_path / 'aspect_conformal.csv'); o = cf[(cf.cell == 'overall') & (cf.alpha == .1)].iloc[0]; assert o.empirical_recall >= .9 - .03
    from scipy.special import softmax
    def sdraw(n):
        y = rng.choice(3, n, p=[.25, .1, .65]); l = rng.normal(0, 1, (n, 3)); l[np.arange(n), y] += 2; return l, y, rng.choice(['phone', 'laptop'], n)
    a, b, c = sdraw(800); d, e, f = sdraw(1500); np.savez(tmp_path / 'sentiment_logits.npz', dev_logits=a, dev_y=b, dev_domain=c, test_logits=d, test_y=e, test_domain=f)
    R.sentiment_uncertainty(tmp_path); s = pd.read_csv(tmp_path / 'sentiment_conformal.csv'); k = s[(s.method == 'conformal_class') & (s.alpha == .1)].iloc[0]; assert k.coverage >= .86 and k.coverage_class_1 >= .8


def test_cluster_level_f1(tmp_path):
    ont = load_ontology()
    rows = [{'review_id': 'r1', 'canonical_aspect': 'keyboard', 'gold': 1, 'predicted': 0}, {'review_id': 'r1', 'canonical_aspect': 'usability', 'gold': 0, 'predicted': 1},   # same cluster: hit at cluster level
            {'review_id': 'r1', 'canonical_aspect': 'battery', 'gold': 1, 'predicted': 1}, {'review_id': 'r1', 'canonical_aspect': 'price', 'gold': 0, 'predicted': 1}]
    pd.DataFrame(rows).to_csv(tmp_path / 'p.csv', index=False); r = R.cluster_level_f1(tmp_path / 'p.csv', ont)
    assert (r['tp'], r['fp'], r['fn']) == (2, 1, 0)
