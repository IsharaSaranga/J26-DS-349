"""numpy-only tests: ontology, calibration, conformal validity on synthetic exchangeable data."""
import sys
from pathlib import Path
import numpy as np
from scipy.special import expit, softmax
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src'))
from og_ontology import load_ontology
from og_uncertainty import (fit_binary_temperature, binary_calibration, conformal_quantile, AspectConformal, SentimentConformal, set_metrics)


def test_ontology_consistent_with_taxonomy():
    o = load_ontology()
    assert o.n_labels == 27 and o.n_clusters == 10 and o.membership.sum(0).tolist() == [1] * 27
    assert np.allclose(o.sim, o.sim.T) and np.allclose(np.diag(o.sim), 1)
    i = {l: k for k, l in enumerate(o.labels)}
    assert o.sim[i['keyboard'], i['usability']] == .5            # cross-group bridge through INPUT_INTERACTION
    assert o.sim[i['keyboard'], i['camera']] == 0                # unrelated specific aspects across groups
    assert o.gate_prior[i['battery']] == .8 and o.gate_prior[i['camera']] == .1 and o.gate_prior[i['keyboard']] == .35
    m = o.valid_mask(['phone', 'laptop']); assert m.sum(1).tolist() == [18, 21] and not m[0, i['keyboard']] and not m[1, i['camera']]
    f = o.flat(); assert (f.sim == np.eye(27)).all() and (f.gate_prior == .5).all() and (f.group_id == o.group_id).all()


def test_conformal_quantile_finite_sample():
    assert conformal_quantile(np.arange(1, 9) / 10, .1) == float('inf')       # n=8 -> k=ceil(9*.9)=9>8 -> include everything
    assert conformal_quantile(np.arange(1, 100) / 100, .1) == 0.90            # n=99, k=ceil(100*.9)=90


def test_temperature_recovers_overconfidence():
    rng = np.random.default_rng(0); z = rng.normal(0, 2, 20000); y = rng.random(20000) < expit(z / 3)   # truth is softer by T=3
    T = fit_binary_temperature(z, y, np.ones_like(z, dtype=bool)); assert 2.6 < T < 3.4
    before = binary_calibration(expit(z), y, np.ones_like(z, dtype=bool)); after = binary_calibration(expit(z / T), y, np.ones_like(z, dtype=bool))
    assert after['ece'] < before['ece'] and after['nll'] < before['nll']


def test_aspect_conformal_recall_guarantee():
    rng = np.random.default_rng(1); labels = ['a', 'b', 'c', 'd']; groups = {'a': 'COMMON', 'b': 'COMMON', 'c': 'PHONE_SPECIFIC', 'd': 'LAPTOP_SPECIFIC'}
    def draw(n):
        domains = rng.choice(['phone', 'laptop'], n); mask = np.array([[g == 'COMMON' or g.startswith(d.upper()) for g in groups.values()] for d in domains])
        y = (rng.random((n, 4)) < .3) & mask; probs = np.clip(np.where(y, rng.beta(4, 2, (n, 4)), rng.beta(1.5, 5, (n, 4))), 0, 1); return probs, y, mask, domains
    pc, yc, mc, dc = draw(6000); pt, yt, mt, dt = draw(6000)
    for alpha in (.05, .1, .2):
        cp = AspectConformal(labels, groups, alpha, min_cell=20).fit(pc, yc, mc, dc); rows = cp.evaluate(pt, yt, mt, dt)
        overall = [r for r in rows if r['cell'] == 'overall'][0]; assert overall['empirical_recall'] >= 1 - alpha - .02, (alpha, overall)
        for r in rows:
            if r['positives'] > 300: assert r['empirical_recall'] >= 1 - alpha - .04, (alpha, r)
    assert np.all(cp.predict(pt, mt, dt) <= mt)                                # never predicts a domain-invalid aspect


def test_sentiment_conformal_class_conditional_coverage():
    rng = np.random.default_rng(2)
    def draw(n):
        y = rng.choice(3, n, p=[.25, .1, .65]); logits = rng.normal(0, 1, (n, 3)); logits[np.arange(n), y] += 2.0; return softmax(logits, 1), y, rng.choice(['phone', 'laptop'], n)
    pc, yc, dc = draw(4000); pt, yt, dt = draw(8000)
    sc = SentimentConformal(.1, 'class').fit(pc, yc, dc); m = set_metrics(sc.predict_sets(pt, dt), yt, dt)
    assert m['coverage'] >= .88 and all(m[f'coverage_class_{c}'] >= .86 for c in range(3)), m          # minority 'neutral' class is covered too
    plain = SentimentConformal(.1, 'none').fit(pc, yc); mp = set_metrics(plain.predict_sets(pt), yt)
    assert mp['coverage_class_1'] < m['coverage_class_1']                                          # marginal CP under-covers the rare class
    assert m['avg_set_size'] >= 1.0
