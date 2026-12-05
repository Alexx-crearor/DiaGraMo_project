"""Match predictions by participant and resample within fold and label."""
import json

import numpy as np
import pandas as pd

from common import AUDIT, LITE, LOCAL, OUT, ROOT, cohort, csv, sources, write
from raw_temporal_v2_common import metrics
from shortcut_audit.core import bootstrap_f1

VARIANTS = ('T0', 'T1', 'T2', 'T3', 'T4_clock', 'T4_motion', 'T4_scale', 'T4_metadata')
MEASURES = ['accuracy', 'f1_macro', 'auc', 'balanced_accuracy', 'sensitivity', 'specificity']
BOOTSTRAPS = 5000


def matching_frame(frame, ids, y, folds):
    merged = pd.DataFrame(dict(participant_id=ids, label=y, fold=folds)).merge(
        frame[['participant_id', 'label', 'fold', 'probability']], on=['participant_id', 'label', 'fold'],
        how='inner', validate='one_to_one')
    assert len(merged) == len(frame) and merged.probability.between(0, 1).all()
    return merged


def baseline(ids, y, folds):
    paths = [LITE / 'fits' / f'stroke_transformer_fold{f}' / 'oof_predictions.csv' for f in range(6)]
    frame = matching_frame(pd.concat([pd.read_csv(path) for path in paths]), ids, y, folds)
    assert len(frame) == len(ids) == 258
    audit = pd.read_csv(AUDIT / 'matched_model_metrics.csv').set_index('model').loc['Stroke_Temporal']
    for measure, value in metrics(frame.label, frame.probability).items():
        if measure in audit.index:
            np.testing.assert_allclose(value, audit[measure], atol=1e-12, rtol=0)
    return frame


def boot_auc(y, probability, index):
    # Count resampling multiplicities, then accumulate positive/negative pairs
    # in probability order with half credit for ties.
    order = np.argsort(probability, kind='stable')
    starts = np.r_[0, np.flatnonzero(np.diff(probability[order])) + 1]
    n = len(y)
    key = index + n * np.arange(len(index))[:, None]
    weights = np.bincount(key.ravel(), minlength=len(index)*n).reshape(len(index), n)[:, order]
    pos = np.add.reduceat(weights * y[order], starts, axis=1)
    neg = np.add.reduceat(weights * (1-y[order]), starts, axis=1)
    return (pos * (neg.cumsum(1) - .5 * neg)).sum(1) / (pos.sum(1) * neg.sum(1))


def bootstrap(y, p, index):
    guess = p > .5
    right = (guess == y)[index]
    yy = y[index]
    return dict(accuracy=right.mean(1), f1_macro=bootstrap_f1(y, guess, index), auc=boot_auc(y, p, index),
                balanced_accuracy=((right*yy).sum(1)/yy.sum(1) + (right*(1-yy)).sum(1)/(1-yy).sum(1))/2)


def paired(frame, reference, name, mode, stratum, reference_name='T0'):
    match = frame.merge(reference, on=['participant_id', 'label', 'fold'], validate='one_to_one', suffixes=('', '_reference'))
    y = match.label.to_numpy()
    n0, n1 = np.bincount(y, minlength=2)
    if len(y) < 10:
        return [dict(experiment=name, reference=reference_name, mode=mode, source=stratum, n=len(y), n0=n0, n1=n1,
                     folds=match.fold.nunique(), status='insufficient_for_source_CI')]
    pv, pr = match.probability.to_numpy(), match.probability_reference.to_numpy()
    rng = np.random.default_rng(42)
    groups = match.groupby(['fold', 'label']).indices.values()
    index = np.concatenate([rng.choice(g, size=(BOOTSTRAPS, len(g)), replace=True) for g in groups], axis=1)
    if min(n0, n1) >= 6:
        resampled, resampled_ref = bootstrap(y, pv, index), bootstrap(y, pr, index)
        point, point_ref = metrics(y, pv), metrics(y, pr)
    else:
        correct, baseline_correct = (pv > .5) == y, (pr > .5) == y
        resampled = dict(accuracy=correct[index].mean(1))
        resampled_ref = dict(accuracy=baseline_correct[index].mean(1))
        point, point_ref = dict(accuracy=correct.mean()), dict(accuracy=baseline_correct.mean())
    rows = []
    for measure in resampled:
        low, high = np.quantile(resampled[measure] - resampled_ref[measure], [.025, .975])
        rows.append(dict(experiment=name, reference=reference_name, mode=mode, source=stratum, n=len(y), n0=n0, n1=n1,
                         folds=match.fold.nunique(), status='computed', metric=measure, value=point[measure],
                         reference_value=point_ref[measure], delta=point[measure]-point_ref[measure], low95=low, high95=high,
                         replicates=BOOTSTRAPS))
    return rows


def model_scores(frame):
    n0, n1 = np.bincount(frame.label, minlength=2)
    if not n0 or not n1:
        accuracy = float(np.mean((frame.probability > .5) == frame.label))
        scores = dict(accuracy=accuracy, sensitivity=accuracy if n1 else None, specificity=accuracy if n0 else None)
    else:
        values = metrics(frame.label, frame.probability)
        scores = {key: values[key] for key in MEASURES}
    return dict(n=len(frame), n0=n0, n1=n1, **scores)


def analyses():
    ids, labels, _, assignments, _ = cohort()
    folds = assignments.fold.to_numpy()
    original = baseline(ids, labels, folds)
    src = sources(ids, labels, folds).assign(participant_id=ids)
    scores, fold_scores, deltas, sensitivities = [], [], [], []
    physical_controls = {}
    cpu = LOCAL / 'source_status.json'
    status = json.loads(cpu.read_text()) if cpu.exists() else dict(S1='pending', S3='pending')
    status['S2'] = {}
    status['experiments'] = {}
    for name in VARIANTS:
        run_state = []
        for fold in range(6):
            folder = LOCAL / 'fits' / name / f'fold{fold}'
            path = folder / 'run.json'
            item = json.loads(path.read_text()) if path.is_file() else dict(status='pending', epochs_completed=0)
            if (folder / 'result.json').is_file():
                item['status'] = 'reused' if name == 'T0' else 'completed'
                if name == 'T0':
                    replay = json.loads((folder / 'result.json').read_text())
                    item.update(epochs_completed=28, max_logit_replay_error=replay['max_logit_error'])
            run_state.append(dict(fold=fold, **item))
        status['S2'][name] = dict(embeddings=sum((LOCAL / 'fits' / name / f'fold{fold}' / 'embeddings.json').is_file() for fold in range(6)),
                                 probe='completed' if (OUT / f'S2_{name}.csv').is_file() else 'pending')
        cache = LOCAL / 'cache' / name
        cached = [json.loads(p.read_text()) for p in cache.glob('*.json')] if cache.is_dir() else None
        status['experiments'][name] = dict(cache_participants=len(cached) if cached is not None else None,
            float32_moment_participants=sum(row.get('moment_source') == 'float32_prepacking_values' for row in cached)
            if cached is not None else None, fixed_recipe=run_state, frozen_completed=0)
        for mode, stream in [('fixed_recipe', 'fits'), ('frozen_input_stress', 'frozen')]:
            if name == 'T0' and stream == 'frozen':
                continue
            paths = [LOCAL / stream / name / f'fold{f}' for f in range(6)]
            finished = [p / 'oof.csv' for p in paths if (p / 'result.json').is_file() and (p / 'oof.csv').is_file()]
            if stream == 'frozen':
                status['experiments'][name]['frozen_completed'] = len(finished)
            if name != 'T0' and not finished:
                scores.append(dict(experiment=name, mode=mode, status='pending', folds=0, n=0))
                continue
            frame = original if name == 'T0' else matching_frame(pd.concat([pd.read_csv(p) for p in finished]), ids, labels, folds)
            n_folds = frame.fold.nunique()
            assert len(frame) == n_folds * 43
            meta = dict(experiment=name, mode=mode, status='reused' if name == 'T0' else 'completed' if n_folds == 6 else 'partial')
            scores.append(dict(**meta, folds=n_folds, **model_scores(frame)))
            for fold, part in frame.groupby('fold'):
                fold_scores.append(dict(**meta, fold=fold, **model_scores(part)))
            if name != 'T0':
                deltas.extend(paired(frame, original, name, mode, 'all'))
            if name == 'T1':
                physical_controls[mode] = frame
            elif name in ('T2', 'T3') and mode in physical_controls:
                common_folds = set(frame.fold) & set(physical_controls[mode].fold)
                if common_folds:
                    deltas.extend(paired(frame, physical_controls[mode], name, mode, 'all', 'T1'))
            for city, part in frame.merge(src, validate='one_to_one').groupby('id_city'):
                if len(part) >= 10:
                    sensitivities.append(dict(**meta, source=city, **model_scores(part)))
                    if name != 'T0':
                        deltas.extend(paired(part, original, name, mode, city))
    csv(OUT / 'EXPERIMENT_METRICS.csv', scores)
    csv(OUT / 'FOLD_METRICS.csv', fold_scores)
    csv(OUT / 'PAIRED_COMPARISON.csv', deltas, ['experiment', 'reference', 'mode', 'source', 'n', 'n0', 'n1', 'folds', 'status',
                                               'metric', 'value', 'reference_value', 'delta', 'low95', 'high95', 'replicates'])
    csv(OUT / 'SOURCE_SENSITIVITY.csv', sensitivities)
    pipeline = LOCAL / 'pipeline_status.json'
    if pipeline.is_file():
        status['pipeline'] = json.loads(pipeline.read_text())
    superseded = LOCAL / 'superseded_half_moments_T1_fold0' / 'run.json'
    if superseded.is_file():
        status['superseded_attempt'] = dict(experiment='T1', fold=0, counts_as_completed=False,
            reason='Recompute Train moments from float32 before float16 packing to match T0',
            progress=json.loads(superseded.read_text()))
    fixed_folds = [fold for name, info in status['experiments'].items() if name != 'T0' for fold in info['fixed_recipe']]
    status['fold_counts'] = dict(planned_fixed_recipe=len(fixed_folds),
        completed_fixed_recipe=sum(fold['status'] == 'completed' for fold in fixed_folds),
        planned_frozen_input_stress=6*(len(VARIANTS)-1),
        completed_frozen_input_stress=sum(info['frozen_completed'] for info in status['experiments'].values()))
    status.update(cohort=len(ids), folds=6, seed=42, bootstrap_replicates=BOOTSTRAPS,
                  git_base='120a699', inference='exploratory', worker_summary='See per-fold checkpoint state')
    write(OUT / 'RUN_STATUS.json', status)


if __name__ == '__main__':
    analyses()
