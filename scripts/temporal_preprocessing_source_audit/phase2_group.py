"""Participant-matched decision changes under existing joint T4 interventions."""
import json

import numpy as np
import pandas as pd

from common import LOCAL, OUT, ROOT, cohort, csv, sha, sources
from evaluation import baseline, matching_frame, model_scores

INTERVENTIONS = ('T4_scale', 'T4_clock', 'T4_motion', 'T4_metadata')


def summarize(part):
    n = len(part)
    if n < 6:
        return dict(n=n, status='limited_support')
    point = model_scores(part)
    original = model_scores(part.assign(probability=part.t0_probability))
    return dict(**point, status='descriptive', t0_accuracy=original['accuracy'],
                t0_f1_macro=original.get('f1_macro'), t0_auc=original.get('auc'),
                t0_balanced_accuracy=original.get('balanced_accuracy'),
                mean_abs_delta=part.delta_probability.abs().mean(), mean_delta=part.delta_probability.mean(),
                label_switches=int(part.prediction.ne(part.t0_prediction).sum()),
                corrected=int(part.outcome.eq('corrected').sum()), regressed=int(part.outcome.eq('regressed').sum()),
                stable_correct=int(part.outcome.eq('unchanged_correct').sum()),
                stable_wrong=int(part.outcome.eq('unchanged_wrong').sum()))


def changes(frame):
    frame = frame.assign(prediction=frame.probability.gt(.5), t0_prediction=frame.t0_probability.gt(.5),
                         delta_probability=frame.probability-frame.t0_probability)
    before = frame.t0_prediction == frame.label
    after = frame.prediction == frame.label
    return frame.assign(outcome=np.select([~before & after, before & ~after, before & after],
                                          ['corrected', 'regressed', 'unchanged_correct'], default='unchanged_wrong'))


def main():
    ids, labels, _, foldmap, _ = cohort()
    fold = foldmap.fold.to_numpy()
    meta = sources(ids, labels, fold).assign(participant_id=ids)
    t0 = baseline(ids, labels, fold).rename(columns={'probability': 't0_probability'})
    rows, all_cases = [], []
    for name in INTERVENTIONS:
        folders = [LOCAL/'frozen'/name/f'fold{idx}' for idx in range(6)]
        for folder in folders:
            saved = json.loads((folder/'result.json').read_text())
            assert saved['status'] == 'frozen_input_stress' and saved['sha256'] == sha(ROOT/saved['checkpoint'])
        predictions = matching_frame(pd.concat([pd.read_csv(f/'oof.csv') for f in folders]), ids, labels, fold)
        frame = changes(predictions.merge(t0, validate='one_to_one').merge(meta, validate='one_to_one'))
        assert len(frame) == 258 and (frame.prediction.ne(frame.t0_prediction) == frame.outcome.isin(['corrected', 'regressed'])).all()
        all_cases.append(frame.assign(experiment=name))
        rows.append(dict(experiment=name, scope='all', source='all', label='all', **summarize(frame)))
        for label, part in frame.groupby('label'):
            rows.append(dict(experiment=name, scope='all', source='all', label=label, **summarize(part)))
        for field in ['id_city', 'id_school_ppp']:
            for key, part in frame.groupby(field, dropna=False):
                rows.append(dict(experiment=name, scope=field, source=key, label='all', **summarize(part)))
                rows.extend(dict(experiment=name, scope=field, source=key, label=label, **summarize(data))
                            for label, data in part.groupby('label'))
    csv(OUT/'GROUP_DECISION_SENSITIVITY.csv', rows)
    csv(LOCAL/'phase2_group_individual_changes.csv', pd.concat(all_cases, ignore_index=True))


if __name__ == '__main__':
    main()
