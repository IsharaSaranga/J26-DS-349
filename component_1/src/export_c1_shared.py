"""Validate and export C1 predictions plus complete review coverage."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from prepare_shared_input import prepare

KEYS = ['review_id', 'product_id', 'domain', 'timestamp', 'text']
REQUIRED = KEYS + [
    'canonical_aspect', 'semantic_group', 'aspect_probability', 'aspect_threshold',
    'predicted_sentiment', 'p_negative', 'p_neutral', 'p_positive',
    'sentiment_confidence', 'sentiment_score', 'aspect_model_version',
    'sentiment_model_version', 'taxonomy_version', 'calibration_version', 'run_id'
]

# v2 additions are appended after the legacy columns so existing C2-C4 readers
# can continue to use the original field names and ordering.
OGUST_COLUMNS = [
    'concept_cluster', 'aspect_uncertainty', 'point_selected', 'point_threshold',
    'aspect_in_conformal_set', 'conformal_threshold', 'aspect_calibration_cell',
    'sentiment_set', 'is_singleton', 'singleton_matches_argmax', 'joint_product',
    'pair_global', 'pair_group', 'pair_confidence', 'pair_acceptance_threshold',
    'pair_calibration_method', 'pair_status'
]
OGUST_REQUIRED = OGUST_COLUMNS
VALID_SENTIMENTS = {'negative', 'neutral', 'positive'}


def _boolean_column(series, name):
    values = series.astype(str).str.strip().str.lower()
    mapped = values.map({'true': True, 'false': False, '1': True, '0': False})
    if mapped.isna().any():
        raise ValueError(f'Invalid boolean values in {name}')
    return mapped.to_numpy(dtype=bool)


def _optional_probability(series, name):
    values = pd.to_numeric(series.replace('', np.nan), errors='coerce')
    invalid_text = series.replace('', np.nan).notna() & values.isna()
    if invalid_text.any() or not values.dropna().between(0, 1).all():
        raise ValueError(f'Invalid {name}')
    return values.to_numpy(dtype=float)


def _validate_ogust(pred):
    present = set(OGUST_REQUIRED).intersection(pred.columns)
    if not present:
        return False
    missing = set(OGUST_REQUIRED) - set(pred.columns)
    if missing:
        raise ValueError(f'Incomplete OG-UST v2 output columns: {sorted(missing)}')

    point = _boolean_column(pred.point_selected, 'point_selected')
    conformal = _boolean_column(pred.aspect_in_conformal_set, 'aspect_in_conformal_set')
    singleton = _boolean_column(pred.is_singleton, 'is_singleton')
    matches = _boolean_column(pred.singleton_matches_argmax, 'singleton_matches_argmax')
    if not np.logical_or(point, conformal).all():
        raise ValueError('Every OG-UST row must be selected by point or conformal selection')

    for col in ['aspect_uncertainty', 'point_threshold', 'conformal_threshold',
                'joint_product', 'pair_acceptance_threshold']:
        vals = pd.to_numeric(pred[col], errors='raise').to_numpy(dtype=float)
        if not np.isfinite(vals).all() or not ((vals >= 0) & (vals <= 1)).all():
            raise ValueError(f'Invalid {col}')

    ap = pd.to_numeric(pred.aspect_probability, errors='raise').to_numpy(dtype=float)
    pt = pd.to_numeric(pred.point_threshold, errors='raise').to_numpy(dtype=float)
    legacy_threshold = pd.to_numeric(pred.aspect_threshold, errors='raise').to_numpy(dtype=float)
    if not np.allclose(pt, legacy_threshold, atol=1e-7):
        raise ValueError('aspect_threshold must preserve the legacy point-threshold meaning')
    if np.any(point & (ap < pt - 1e-7)):
        raise ValueError('Point-selected aspect is below its point threshold')
    if np.any(conformal & (ap < pd.to_numeric(pred.conformal_threshold, errors='raise').to_numpy(dtype=float) - 1e-7)):
        raise ValueError('Conformal-selected aspect is below its conformal threshold')

    uncertainty = pd.to_numeric(pred.aspect_uncertainty, errors='raise').to_numpy(dtype=float)
    expected_entropy = -(np.clip(ap, 1e-12, 1-1e-12) * np.log(np.clip(ap, 1e-12, 1-1e-12)) +
                         (1-np.clip(ap, 1e-12, 1-1e-12)) * np.log(1-np.clip(ap, 1e-12, 1-1e-12))) / np.log(2)
    if not np.allclose(uncertainty, expected_entropy, atol=1e-5):
        raise ValueError('aspect_uncertainty does not match normalized binary predictive entropy')

    sentiment_sets = []
    for value in pred.sentiment_set.fillna('').astype(str):
        labels = [x for x in value.split('|') if x]
        if len(labels) != len(set(labels)) or not set(labels).issubset(VALID_SENTIMENTS):
            raise ValueError('Invalid sentiment_set labels')
        sentiment_sets.append(labels)
    expected_singleton = np.array([len(x) == 1 for x in sentiment_sets], dtype=bool)
    if not np.array_equal(singleton, expected_singleton):
        raise ValueError('is_singleton must match the number of labels in sentiment_set')
    expected_match = np.array([
        len(labels) == 1 and labels[0] == str(sentiment)
        for labels, sentiment in zip(sentiment_sets, pred.predicted_sentiment)
    ], dtype=bool)
    if not np.array_equal(matches, expected_match):
        raise ValueError('singleton_matches_argmax does not match sentiment_set and predicted_sentiment')

    for col in ['pair_global', 'pair_group', 'pair_confidence']:
        _optional_probability(pred[col], col)
    pair_product = pd.to_numeric(pred.joint_product, errors='raise').to_numpy(dtype=float)
    if not np.allclose(pair_product, ap * pd.to_numeric(pred.sentiment_confidence, errors='raise').to_numpy(dtype=float), atol=1e-5):
        raise ValueError('joint_product must equal aspect_probability * sentiment_confidence')
    method = pred.pair_calibration_method.astype(str)
    status = pred.pair_status.astype(str)
    if not method.isin(['group', 'global', 'unavailable']).all():
        raise ValueError('Unknown pair_calibration_method')
    if not status.isin(['accepted', 'low_confidence', 'unavailable']).all():
        raise ValueError('Unknown pair_status')
    conf = _optional_probability(pred.pair_confidence, 'pair_confidence')
    unavailable = pd.isna(pd.to_numeric(pred.pair_confidence.replace('', np.nan), errors='coerce'))
    if np.any(unavailable & ((method.to_numpy() != 'unavailable') | (status.to_numpy() != 'unavailable'))):
        raise ValueError('Missing pair_confidence must use unavailable method and status')
    if np.any(~unavailable & ((method.to_numpy() == 'unavailable') | (status.to_numpy() == 'unavailable'))):
        raise ValueError('Available pair_confidence cannot use unavailable method or status')
    acceptance = pd.to_numeric(pred.pair_acceptance_threshold, errors='raise').to_numpy(dtype=float)
    expected_status = np.where(unavailable, 'unavailable', np.where(conf >= acceptance, 'accepted', 'low_confidence'))
    if not np.array_equal(status.to_numpy(), expected_status):
        raise ValueError('pair_status does not match pair_confidence and pair_acceptance_threshold')
    return True


def point_only(pred):
    """Return OG-UST rows selected by the legacy point-prediction rule."""
    if 'point_selected' not in pred.columns:
        return pred.copy()
    return pred.loc[_boolean_column(pred.point_selected, 'point_selected')].copy()


def export(source, pred, status):
    source = prepare(source, {k: k for k in KEYS})
    if set(REQUIRED) - set(pred):
        raise ValueError('Missing prediction columns')
    if pred.duplicated(['review_id', 'canonical_aspect']).any():
        raise ValueError('Duplicate prediction keys')
    if not {'review_id', 'product_id', 'domain', 'status', 'run_id'}.issubset(status):
        raise ValueError('Missing status columns')
    if status.review_id.duplicated().any():
        raise ValueError('Duplicate status IDs')
    if not status.status.isin(['no_aspect_detected', 'predicted']).all():
        raise ValueError('Unknown status')

    pred = pred.drop(columns=['confidence'], errors='ignore').copy()
    is_ogust = _validate_ogust(pred)
    lookup = source.set_index('review_id')
    detected = set(pred.review_id)
    missing = set(status.loc[status.status.eq('no_aspect_detected'), 'review_id'])
    if detected & missing or detected | missing != set(source.review_id):
        raise ValueError('Input coverage mismatch')
    if not set(status.review_id) <= set(source.review_id):
        raise ValueError('Unknown status review')
    if set(status.loc[status.status.eq('predicted'), 'review_id']) - detected:
        raise ValueError('Incorrect predicted status')

    for data, columns in [(pred, KEYS[1:]), (status, ['product_id', 'domain'])]:
        for col in columns:
            if not data[col].astype(str).eq(data.review_id.map(lookup[col]).astype(str)).all():
                raise ValueError(f'Metadata mismatch: {col}')

    prob = pred[['p_negative', 'p_neutral', 'p_positive']].apply(pd.to_numeric, errors='raise').to_numpy()
    for col in ['aspect_probability', 'aspect_threshold', 'sentiment_confidence']:
        if not pd.to_numeric(pred[col], errors='raise').between(0, 1).all():
            raise ValueError(f'Invalid {col}')
    if not np.isfinite(prob).all() or not ((prob >= 0) & (prob <= 1)).all() or not np.allclose(prob.sum(1), 1, atol=1e-5):
        raise ValueError('Invalid sentiment probabilities')
    if not np.allclose(pd.to_numeric(pred.sentiment_score), prob[:, 2] - prob[:, 0], atol=1e-5):
        raise ValueError('Invalid sentiment score')
    if not np.allclose(pd.to_numeric(pred.sentiment_confidence), prob.max(1), atol=1e-5):
        raise ValueError('Invalid confidence')
    if not np.array_equal(pred.predicted_sentiment.to_numpy(), np.array(['negative', 'neutral', 'positive'])[prob.argmax(1)]):
        raise ValueError('Invalid sentiment label')
    if not is_ogust and not (pd.to_numeric(pred.aspect_probability) >= pd.to_numeric(pred.aspect_threshold) - 1e-7).all():
        raise ValueError('Below threshold')
    if pred.run_id.nunique() + status.run_id.nunique() and len(set(pred.run_id) | set(status.run_id)) != 1:
        raise ValueError('Mixed inference runs')

    coverage = source[['review_id', 'product_id', 'domain']].copy()
    point_predictions = point_only(pred) if is_ogust else pred
    point_counts = point_predictions.groupby('review_id').size()
    coverage['aspect_count'] = coverage.review_id.map(point_counts).fillna(0).astype(int)
    coverage['status'] = np.where(coverage.aspect_count > 0, 'predicted', 'no_aspect_detected')

    # Stable legacy-first field order, followed by all validated v2 fields.
    if is_ogust:
        ordered = REQUIRED + OGUST_COLUMNS
        remaining = [c for c in pred.columns if c not in ordered]
        pred = pred[ordered + remaining]
    else:
        pred = pred[REQUIRED + [c for c in pred.columns if c not in REQUIRED]]
    return pred.copy(), coverage


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--predictions', type=Path, required=True)
    p.add_argument('--status', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, default=Path('results/shared'))
    a = p.parse_args()
    read = lambda f: pd.read_csv(f, dtype=str, keep_default_na=False)
    out, cov = export(read(a.input), read(a.predictions), read(a.status))
    a.output_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.output_dir / 'c1_shared_output.csv', index=False)
    cov.to_csv(a.output_dir / 'c1_review_coverage.csv', index=False)
    print(f'{len(out)} predictions from {sum(cov.aspect_count > 0)}/{len(cov)} input reviews')


if __name__ == '__main__':
    main()
