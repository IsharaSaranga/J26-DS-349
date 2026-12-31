"""Calibration + conformal prediction for OG-UST (numpy/scipy only).

Aspect detection : per-cell (domain x semantic group) split-conformal RECALL control.
                   For a fresh true (review, aspect) positive in a cell, P(aspect in predicted set) >= 1-alpha
                   under exchangeability of calibration/test positives in that cell (within-review dependence
                   makes this approximate; we therefore always REPORT empirical coverage, never assume it).
Sentiment        : class-conditional (Mondrian) split-conformal LAC sets, optionally also by domain.
"""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit

EPS = 1e-9


# ---------------------------------------------------------------- calibration
def fit_binary_temperature(logits, y, mask):
    """Single temperature T>0 minimising masked BCE of sigmoid(logits/T) on the dev set."""
    z, t = np.asarray(logits)[mask.astype(bool)], np.asarray(y)[mask.astype(bool)].astype(float)
    def nll(logT):
        p = np.clip(expit(z / np.exp(logT)), EPS, 1 - EPS); return -np.mean(t * np.log(p) + (1 - t) * np.log(1 - p))
    return float(np.exp(minimize_scalar(nll, bounds=(-3, 3), method='bounded').x))


def binary_calibration(p, y, mask, bins=10):
    """Pooled (review,aspect) calibration: ECE / Brier / NLL over domain-valid cells."""
    p, y = np.asarray(p)[mask.astype(bool)], np.asarray(y)[mask.astype(bool)].astype(float)
    pc = np.clip(p, EPS, 1 - EPS); ece = 0.; edges = np.linspace(0, 1, bins + 1)
    for i in range(bins):
        m = (p >= edges[i]) & ((p < edges[i + 1]) if i < bins - 1 else (p <= 1))
        if m.any(): ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return {'ece': float(ece), 'brier': float(np.mean((p - y) ** 2)), 'nll': float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc))), 'n': int(len(y))}


# ---------------------------------------------------------------- conformal core
def conformal_quantile(scores, alpha):
    """Finite-sample split-conformal quantile; +inf (=> include everything) if too few scores."""
    s = np.sort(np.asarray(scores, dtype=float)); n = len(s)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return float('inf') if n == 0 or k > n else float(s[k - 1])


class AspectConformal:
    """Mondrian-by-(domain:group) conformal recall control for multi-label aspect detection."""
    def __init__(self, labels, groups, alpha=0.1, min_cell=20):
        self.labels, self.groups, self.alpha, self.min_cell = list(labels), groups, alpha, min_cell
        self.group_of = np.array([groups[l] for l in labels])
        self.q = {}

    def _cells(self, domains):
        domains = np.asarray(domains)
        for d in sorted(set(domains)):
            for g in sorted(set(self.group_of)):
                yield f'{d}:{g}', (domains[:, None] == d) & (self.group_of[None, :] == g)

    def fit(self, probs, y, mask, domains):
        y, mask = y.astype(bool), mask.astype(bool); pos = y & mask
        self.q = {'global': conformal_quantile(1 - probs[pos], self.alpha)}
        for name, cell in self._cells(domains):
            sel = pos & cell
            if sel.sum() >= self.min_cell: self.q[name] = conformal_quantile(1 - probs[sel], self.alpha)
        return self

    def threshold_matrix(self, domains):
        """Include aspect iff 1-p <= q  <=>  p >= 1-q."""
        t = np.full((len(domains), len(self.labels)), 1 - self.q['global'])
        for name, cell in self._cells(domains):
            if name in self.q: t[cell] = 1 - self.q[name]
        return np.clip(t, 0., 1.)

    def predict(self, probs, mask, domains):
        return (probs >= self.threshold_matrix(domains)) & mask.astype(bool)

    def evaluate(self, probs, y, mask, domains):
        y, mask = y.astype(bool), mask.astype(bool); pred = self.predict(probs, mask, domains); domains = np.asarray(domains)
        rows = []
        def row(name, sel):
            tp, pos, npred = (pred & y & sel).sum(), (y & sel).sum(), (pred & sel).sum()
            rows.append({'cell': name, 'calibration_source': 'pooled' if name == 'overall' else ('cell' if name in self.q else 'pooled_fallback'), 'nominal_coverage': 1 - self.alpha, 'empirical_recall': float(tp / pos) if pos else np.nan,
                         'positives': int(pos), 'precision': float(tp / npred) if npred else np.nan, 'predicted_per_review': float(npred / max(1, sel.any(1).sum()))})
        row('overall', mask)
        for name, cell in self._cells(domains): row(name, mask & cell)
        return rows


class SentimentConformal:
    """Class-conditional split-conformal sets with LAC score 1-p(c). strata: 'class' | 'domain_class' | 'none'."""
    def __init__(self, alpha=0.1, strata='class'):
        self.alpha, self.strata, self.q = alpha, strata, {}

    def _key(self, c, d): return (int(c), d) if self.strata == 'domain_class' else int(c) if self.strata == 'class' else 0

    def fit(self, probs, y, domains=None):
        probs, y = np.asarray(probs), np.asarray(y, dtype=int); domains = np.asarray(domains) if domains is not None else np.array([''] * len(y))
        keys = {self._key(c, d) for c, d in zip(y, domains)}
        self.q = {k: conformal_quantile([1 - probs[i, y[i]] for i in range(len(y)) if self._key(y[i], domains[i]) == k], self.alpha) for k in keys}
        self.fallback = conformal_quantile(1 - probs[np.arange(len(y)), y], self.alpha)
        return self

    def predict_sets(self, probs, domains=None):
        probs = np.asarray(probs); domains = np.asarray(domains) if domains is not None else np.array([''] * len(probs)); out = np.zeros(probs.shape, dtype=bool)
        for i in range(len(probs)):
            for c in range(probs.shape[1]): out[i, c] = (1 - probs[i, c]) <= self.q.get(self._key(c, domains[i]), float('inf'))
        return out


def set_metrics(sets, y, domains=None):
    sets, y = np.asarray(sets, dtype=bool), np.asarray(y, dtype=int); size = sets.sum(1); covered = sets[np.arange(len(y)), y]
    m = {'coverage': float(covered.mean()), 'avg_set_size': float(size.mean()), 'singleton_rate': float((size == 1).mean()), 'empty_rate': float((size == 0).mean()),
         'singleton_accuracy': float(covered[size == 1].mean()) if (size == 1).any() else np.nan, 'n': int(len(y))}
    for c in range(sets.shape[1]):
        if (y == c).any(): m[f'coverage_class_{c}'] = float(covered[y == c].mean())
    if domains is not None:
        domains = np.asarray(domains)
        for d in sorted(set(domains)): m[f'coverage_{d}'] = float(covered[domains == d].mean()); m[f'avg_set_size_{d}'] = float(size[domains == d].mean())
    for s in (1, 2, 3):
        if (size == s).any(): m[f'coverage_size_{s}'] = float(covered[size == s].mean())
    return m
