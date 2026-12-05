"""Paired fidelity summaries and synthetic frequency response."""
import json

import numpy as np
import pandas as pd

from common import LOCAL, OUT, ROOT, cohort, csv, sources
from signals import CADENCE, transform


def synthetic():
    t1 = np.arange(0., .165, .005)
    t1[1:] += .0015 * np.sin(np.arange(1, len(t1)) * 1.7)
    t1 = np.insert(t1, 16, t1[15])  # distinct coordinates at the same clock value
    up = np.arange(.165, .195, .005)
    t2 = np.r_[np.arange(.195, .255, .005), np.arange(.31, .46, .005)]
    t = np.r_[t1, up, t2]
    pen = np.r_[np.ones(len(t1)), np.zeros(len(up)), np.ones(len(t2))]
    example = record_at(t, pen, 20.)
    example['x'][16] += .18
    return example


def record_at(t, pen, frequency):
    x = np.sin(2 * np.pi * frequency * t)
    return dict(time=t, pen_status=pen, x=x, y=np.cos(2 * np.pi * frequency * t),
                pressure=pen * (2 + .4 * x), azimuth=np.full_like(t, 70.), tilt=np.full_like(t, 55.))


def frequency_response():
    rows = []
    t = np.arange(400) * CADENCE
    for frequency in [5, 10, 20, 40, 80]:
        raw = record_at(t, np.ones(len(t)), frequency)
        p, _ = transform(raw, 'T3')
        gain = np.linalg.norm(p['x'][1:-1]) / np.linalg.norm(raw['x'][1:-1])
        expected = np.cos(np.pi * frequency * CADENCE)**2
        np.testing.assert_allclose(gain, expected, atol=1e-12)
        rows.append(dict(signal='synthetic_uniform_sine', frequency_per_source_second=frequency,
                         amplitude_ratio=gain, expected_amplitude_ratio=expected))
    csv(OUT / 'SYNTHETIC_SMOOTHING_RESPONSE.csv', rows)


def cadence_distribution():
    ids, y, _, folds, _ = cohort()
    raw = pd.read_csv(ROOT / 'results/raw_temporal/audit/recordings.csv', float_precision='round_trip')
    raw = raw[raw.participant_id.isin(ids)]
    assert len(raw) == len(ids)*14 and not raw.duplicated(['participant_id', 'task']).any()
    meta = sources(ids, y, folds.fold.to_numpy()).assign(participant_id=ids)
    raw = raw.merge(meta, validate='many_to_one')
    fields = ['dt_positive_median', 'dt_positive_p01', 'dt_positive_p99', 'dt_positive_cv',
              'dt_max', 'effective_hz', 'median_positive_hz']
    rows = []
    for mode, groups in [('all', [('all', raw)]), ('task', raw.groupby('task')),
                         ('city', raw.groupby('id_city')), ('site', raw.groupby('id_school_ppp'))]:
        for group, part in groups:
            for field in fields:
                people = part.groupby('participant_id')[field].median().dropna()
                rows.append(dict(group_field=mode, group=group, feature=field, n=len(people),
                                 recordings=len(part), min=people.min(), p25=people.quantile(.25),
                                 median=people.median(), p75=people.quantile(.75), max=people.max()))
    csv(OUT / 'CADENCE_DISTRIBUTION.csv', rows)


def motion_fidelity():
    ids, y, _, folds, _ = cohort()
    names = ('T1', 'T2', 'T3')
    data = {}
    for name in names:
        base = LOCAL / 'cache' / name
        if not all((base / f'{pid}.json').is_file() for pid in ids):
            return
        data[name] = pd.DataFrame([dict(participant=pid, **row) for pid in ids for row in
                                   json.loads((base / f'{pid}.json').read_text())['diagnostics']]).set_index(['participant', 'task'])
    control = data['T1']
    rows = []
    for name, frame in data.items():
        assert frame.index.equals(control.index)
        assert frame.pen_transitions.eq(control.pen_transitions).all() and frame.duration.eq(control.duration).all()
        for scope, part in [('all', frame), *frame.groupby(level='task')]:
            ref = control.loc[part.index]
            for metric in ['samples', 'segments', 'pen_transitions', 'duration', 'duplicate', 'negative', 'tiny',
                           'large_gap', 'contact_path', 'contact_time', 'velocity_valid', 'acceleration_valid',
                           'velocity_rms', 'acceleration_rms', 'jerk_rms']:
                values = part[metric] - ref[metric]
                aggregate = values.groupby(level='participant').median().dropna()
                ratios = (part[metric] / ref[metric].where(ref[metric] > 0)).groupby(level='participant').median().dropna()
                rows.append(dict(experiment=name, reference='T1', task=scope, metric=metric,
                                 n_participants=len(aggregate), n_recordings=int(values.notna().sum()),
                                 changed_recordings=int((values.notna() & values.ne(0)).sum()),
                                 sum_value=float(part[metric].sum()), median_delta=aggregate.median(),
                                 p25_delta=aggregate.quantile(.25), p75_delta=aggregate.quantile(.75),
                                 median_ratio=ratios.median(), p25_ratio=ratios.quantile(.25), p75_ratio=ratios.quantile(.75)))
    csv(OUT / 'MOTION_FIDELITY.csv', rows)
    original = pd.read_csv(ROOT / 'results/raw_temporal/audit/prepared_inventory.csv').set_index(['participant_id', 'task'])
    original.index.names = control.index.names
    original = original.loc[control.index]
    actual = sources(ids, y, folds.fold.to_numpy()).assign(participant=ids).set_index('participant')
    rows = []
    for stratum, idx in [('all', control.index), *control.groupby(level='task').groups.items()]:
        part = control.loc[idx]
        ref = original.loc[idx]
        for field, old in [('segments', 'segments'), ('velocity_valid', 'valid_velocity'),
                           ('acceleration_valid', 'valid_acceleration'), ('samples', 'raw_samples')]:
            delta = part[field] - ref[old]
            rows.append(dict(scope='task' if stratum != 'all' else 'all', value=stratum, metric=field,
                             participants=len(delta.groupby(level='participant')), recordings=len(delta),
                             t0_sum=int(ref[old].sum()), t1_sum=int(part[field].sum()),
                             median_delta_per_participant=delta.groupby(level='participant').sum().median()))
    for city, pre in control.reset_index().join(actual, on='participant').groupby('id_city'):
        part = pre.set_index(['participant', 'task'])
        ref = original.loc[part.index]
        for field, old in [('segments', 'segments'), ('velocity_valid', 'valid_velocity'),
                           ('acceleration_valid', 'valid_acceleration')]:
            delta = part[field] - ref[old]
            rows.append(dict(scope='id_city', value=city, metric=field,
                             participants=len(delta.groupby(level='participant')), recordings=len(delta),
                             t0_sum=int(ref[old].sum()), t1_sum=int(part[field].sum()),
                             median_delta_per_participant=delta.groupby(level='participant').sum().median()))
    csv(OUT / 'TIMESTAMP_COMPARISON.csv', rows)


if __name__ == '__main__':
    frequency_response()
    cadence_distribution()
    motion_fidelity()
