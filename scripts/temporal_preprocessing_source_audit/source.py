"""Fold-matched acquisition and frozen-embedding probes, with sparse-source accounting."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from common import AUDIT, LOCAL, OUT, align, cohort, csv, sha, sources, write

TIMING = ['median_dt_positive', 'time_min_observed_step', 'duplicate_dt_fraction',
          'invalid_dt_fraction', 'large_gap_fraction']
SIGNALS = ['x', 'y', 'pressure', 'azimuth', 'tilt']
QUALITY = TIMING + [f'{key}_{suffix}' for key in SIGNALS for suffix in
                    ['min_observed_step', 'integer_fraction', 'std', 'min', 'max']]
ACQUISITION = QUALITY + ['estimated_rate_per_source_time', 'duration_source_time',
                         'pen_down_fraction', 'x_range', 'y_range', 'negative_dt',
                         'tiny_positive_dt', 'large_gaps', 'nonfinite', 'header_matches']
VARIANTS = ['raw', 'rounded_time', 'rounded_time_pruned']
MIN_RANGE = 1e-8  # absolute range in the original feature units, Train only


def summarize_acquisition(quality, ids):
    recordings = pd.read_csv(AUDIT / 'sensor_quality_by_recording.csv', float_precision='round_trip')
    recordings = recordings[recordings.selected & recordings.participant_id.isin(ids)].copy()
    assert len(recordings) == len(ids) * 14 and not recordings.duplicated(['participant_id', 'task']).any()
    rows = []
    for level, frame, by_task in [('participant', quality, False), ('recording', recordings, False),
                                  ('task', recordings, True)]:
        for source in ['id_city', 'id_school_ppp']:
            for keys, part in frame.groupby([source, 'task'] if by_task else [source], dropna=False):
                name, task = keys if by_task else (keys[0], 'all')
                for feature in ACQUISITION:
                    if feature not in part:
                        continue
                    v = pd.to_numeric(part[feature], errors='raise').dropna().astype(float)
                    result = dict(min=v.min(), p25=v.quantile(.25), median=v.median(),
                                  p75=v.quantile(.75), max=v.max(), mean=v.mean())
                    rows.append(dict(level=level, source_field=source, source=name, task=task,
                                     feature=feature, n=len(v), participants=part.participant_id.nunique(),
                                     missing=len(part)-len(v), **result))
    csv(OUT / 'ACQUISITION_ANALYSIS.csv', rows)
    precision = pd.read_csv(AUDIT / 'acquisition_precision_sensitivity.csv', float_precision='round_trip')
    csv(OUT / 'ACQUISITION_PRECISION.csv', precision)
    return recordings


def score(y, predicted, probabilities, labels):
    observed, n = np.unique(y, return_counts=True)
    tp = np.array([np.count_nonzero((y == label) & (predicted == label)) for label in observed])
    predicted_n = np.array([np.count_nonzero(predicted == label) for label in observed])
    true_p = probabilities[np.arange(len(y)), np.searchsorted(labels, y)]
    return dict(accuracy=np.mean(y == predicted), f1_macro=np.mean(2*tp / (n+predicted_n)),
                balanced_accuracy=np.mean(tp / n),
                log_loss=-np.log(np.maximum(true_p, np.finfo(float).eps)).mean())


def run_probe(frame, target, group, folds, variant, blocks):
    y = frame[target].fillna('').astype(str).to_numpy()
    pool = (frame.group.to_numpy() == group) if group is not None else np.ones(len(frame), bool)
    pool &= y != ''
    counts = pd.Series(y[pool]).value_counts()
    labels = np.array(sorted(counts[counts >= (6 if group is not None else 1)].index))
    eligible = pool & np.isin(y, labels)
    if len(labels) < 2 or any(len(np.unique(y[eligible & (folds != f)])) < 2 for f in range(6)):
        return [dict(status='insufficient', fold='pooled', n=int(eligible.sum()), available=int(pool.sum()),
                     classes=len(labels))], []
    methods = ['logistic', 'train_majority', 'train_prior'] if variant in ('raw', 'embedding') else ['logistic']
    collected = {method: [] for method in methods}
    rows, coefficients = [], []
    for fold, (train_features, test_features) in enumerate(blocks):
        tr = eligible & (folds != fold)
        te = eligible & (folds == fold)
        if not te.any():
            continue
        x_train = train_features.loc[tr[folds != fold]].copy()
        x_test = test_features.loc[te[folds == fold]].copy()
        if variant.startswith('rounded'):
            for key in ('median_dt_positive', 'time_min_observed_step'):
                x_train[key] = x_train[key].round(9)
                x_test[key] = x_test[key].round(9)
        keep = x_train.notna().any().to_numpy()
        if variant.endswith('pruned'):
            keep &= ((x_train.max() - x_train.min()) > MIN_RANGE).to_numpy()
        train_counts = pd.Series(y[tr]).value_counts().reindex(labels, fill_value=0).to_numpy()
        prior = (train_counts + 1) / (tr.sum() + len(labels))
        probability = np.tile(prior, (te.sum(), 1))
        if keep.any():
            imputer = SimpleImputer(strategy='median')
            xt = imputer.fit_transform(x_train.loc[:, keep])
            xe = imputer.transform(x_test.loc[:, keep])
            scaler = StandardScaler()
            model = LogisticRegression(C=1., max_iter=2000, random_state=42)
            model.fit(scaler.fit_transform(xt), y[tr])
            probability = np.zeros_like(probability)
            probability[:, np.searchsorted(labels, model.classes_)] = model.predict_proba(scaler.transform(xe))
            if variant != 'embedding':
                coefficients.extend(dict(fold=fold, feature=feature, coefficient_rms=value)
                                    for feature, value in zip(x_train.columns[keep], np.sqrt(np.mean(model.coef_**2, axis=0))))
        for method in methods:
            values = probability if method == 'logistic' else np.tile(prior, (te.sum(), 1))
            predicted = labels[values.argmax(1)]
            if method == 'train_majority':
                values = np.eye(len(labels))[values.argmax(1)]
            collected[method].append((y[te], predicted, values, np.isin(y[te], labels[train_counts > 0])))
            rows.append(dict(status='completed', method=method, fold=fold, n=int(te.sum()),
                             available=int(pool.sum()), classes=len(labels), test_classes=len(np.unique(y[te])),
                             train_classes=int(np.count_nonzero(train_counts)),
                             unseen_test=int((~np.isin(y[te], labels[train_counts > 0])).sum()),
                             features=int(keep.sum()) if method == 'logistic' else 0,
                             **score(y[te], predicted, values, labels)))
    for method, parts in collected.items():
        yy, predicted, p, seen = (np.concatenate(items) for items in zip(*parts))
        assert len(yy) == eligible.sum()
        rows.append(dict(status='completed', method=method, fold='pooled', n=len(yy),
                         available=int(pool.sum()), classes=len(labels), test_classes=len(np.unique(yy)),
                         unseen_test=int((~seen).sum()), **score(yy, predicted, p, labels)))
    return rows, coefficients


def main(embedding=False):
    ids, y, _, assignments, _ = cohort()
    folds = assignments.fold.to_numpy()
    frame = align(pd.read_csv(AUDIT / 'sensor_quality_by_participant.csv', float_precision='round_trip'), ids)
    assert frame.group.eq(y).all() and frame.included.all() and frame.recordings.eq(14).all()
    assert frame[sources(ids, y, folds).columns].equals(sources(ids, y, folds))
    if not embedding:
        summarize_acquisition(frame, ids)
        blocks = [(frame.loc[folds != f, QUALITY].reset_index(drop=True),
                   frame.loc[folds == f, QUALITY].reset_index(drop=True)) for f in range(6)]
    else:
        from temporal import variants
        for name in variants():
            paths = [LOCAL / 'fits' / name / f'fold{fold}' / 'embeddings.npz' for fold in range(6)]
            if not all(path.is_file() and path.with_suffix('.json').is_file() for path in paths):
                continue
            dest = OUT / f'S2_{name}.csv'
            marker = LOCAL / f's2_{name}_fit.json'
            inputs = [digest for path in paths for digest in (sha(path), sha(path.with_suffix('.json')))]
            inputs += [sha(Path(__file__)), sha(AUDIT / 'sensor_quality_by_participant.csv')]
            previous = json.loads(marker.read_text()) if marker.is_file() else {}
            if dest.is_file() and previous.get('inputs') == inputs and previous.get('output') == sha(dest):
                continue
            blocks = []
            for fold, path in enumerate(paths):
                with np.load(path) as z:
                    result = json.loads(path.with_suffix('.json').read_text(encoding='utf8'))
                    assert result['embedding_sha256'] == sha(path) and result['frozen']
                    assert result['checkpoint_sha256'] == sha(result['checkpoint'])
                    np.testing.assert_array_equal(z['train_ids'], ids[folds != fold])
                    np.testing.assert_array_equal(z['test_ids'], ids[folds == fold])
                    blocks.append((pd.DataFrame(z['train']), pd.DataFrame(z['test'])))
            results, _ = all_probes(frame, folds, blocks, ['embedding'], 'S2', name)
            csv(dest, results)
            write(marker, dict(inputs=inputs, output=sha(dest)))
        merge_results()
        return
    results, importance = all_probes(frame, folds, blocks, VARIANTS, 'S1', 'quality')
    csv(OUT / 'S1_QUALITY.csv', results)
    csv(OUT / 'SOURCE_FEATURE_COEFFICIENTS.csv', importance)
    merge_results()
    write(LOCAL / 'source_status.json', dict(S1='completed', S3='completed', participants=len(ids)))


def all_probes(frame, folds, blocks, variants, stage, representation):
    results, importance = [], []
    for target in ['id_city', 'id_school_ppp']:
        for group in [None, 0, 1]:
            for variant in variants:
                meta = dict(stage=stage, representation=representation, target=target,
                            group='all' if group is None else group, variant=variant)
                rows, coefficients = run_probe(frame, target, group, folds, variant, blocks)
                results.extend(dict(**meta, **row) for row in rows)
                importance.extend(dict(**meta, **row) for row in coefficients)
    return results, importance


def merge_results():
    paths = [OUT / 'S1_QUALITY.csv', *sorted(OUT.glob('S2_*.csv'))]
    csv(OUT / 'SOURCE_PROBE_RESULTS.csv', pd.concat([pd.read_csv(p) for p in paths if p.is_file()]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--embedding', action='store_true')
    main(parser.parse_args().embedding)
