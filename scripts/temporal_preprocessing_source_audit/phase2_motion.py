"""Stroke-matched signal fidelity with a common spectral analysis grid."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import detrend

from cache import atomic_numpy, cache_signature, manifest
from common import LOCAL, OUT, ROOT, cohort, csv, sha
from raw_temporal_common import raw_svc_path, recording_map
from signals import bounds, transform

NAMES = ('raw_T0_formula', 'T1', 'T2', 'T3')
FIELDS = ('samples', 'duration', 'path_length', 'velocity_rms', 'acceleration_rms', 'jerk_rms',
          'pressure_sd', 'xy_hf_rms', 'pressure_hf_rms', 'dt_p05', 'dt_median', 'dt_p95')
DT_EDGES = np.array([-np.inf, np.nextafter(0., 1.), .0045, .0055, .0065, .04, np.inf])
DT_LABELS = ('nonpositive', 'positive_below_4.5ms', '4.5_to_5.5ms', '5.5_to_6.5ms',
             '6.5_to_40ms', '40ms_or_more')
MOTION_DIR = LOCAL/'phase2_strokes'


def rms(x):
    return np.sqrt(np.mean(x*x)) if len(x) else np.nan


def spectral(t, values):
    """Hann-weighted 20–80 cycles/source second, common 400-Hz analysis grid."""
    n = int(np.floor((t[-1]-t[0])*400 + 1e-9))+1
    if n < 129 or len(t) < 33:
        return np.nan, np.nan
    grid = t[0] + np.arange(n)/400
    window = np.hanning(n)
    linear = np.column_stack([np.interp(grid, t, values[:, col]) for col in range(3)])
    spectrum = np.fft.rfft(window[:, None]*detrend(linear, axis=0), axis=0)
    bins = np.fft.rfftfreq(n, .0025)
    band = (bins >= 20) & (bins <= 80)
    power = 2*np.square(np.abs(spectrum[band])).sum(0)/(n*np.square(window).sum())
    return np.sqrt(power[:2].sum()), np.sqrt(power[2])


def stroke_metrics(t, values, legacy=False):
    dt = np.diff(t)
    movement = np.diff(values[:, :2], axis=0)
    velocity = movement/dt[:, None]
    mid = t[:-1] + dt/2
    acc_time = mid[:-1] + np.diff(mid)/2
    accel = np.diff(velocity, axis=0) / (dt[1:] if legacy else np.diff(mid))[:, None]
    jerk = np.diff(accel, axis=0)/np.diff(acc_time)[:, None]
    cadence = np.quantile(dt, [.05, .5, .95]) if len(dt) else [np.nan]*3
    hf_xy, hf_pressure = spectral(t, values)
    return (len(t), t[-1]-t[0], np.linalg.norm(movement, axis=1).sum(), rms(np.linalg.norm(velocity, axis=1)),
            rms(np.linalg.norm(accel, axis=1)), rms(np.linalg.norm(jerk, axis=1)), values[:, 2].std(),
            hf_xy, hf_pressure, *cadence)


def histogram(x):
    return np.bincount(np.digitize(x, DT_EDGES[1:-1]), minlength=len(DT_LABELS))


def audit_record(record):
    transformed = [transform(record, name) for name in NAMES[1:]]
    indexes = [list(bounds(pre['boundary'])) for _, pre in transformed]
    raw_arrays = [(r['time'], np.column_stack([r[k] for k in ('x', 'y', 'pressure')]), r['pen_status'])
                  for r, _ in transformed]
    assert len({len(i) for i in indexes}) == 1
    samples, df_contact = [], np.zeros((3, len(DT_LABELS)), dtype='int64')
    for triplet in zip(*indexes):
        windows = [(t[a:b], x[a:b], pen[a]) for (a, b), (t, x, pen) in zip(triplet, raw_arrays)]
        t0, x0, state = windows[0]
        for t, _, pen in windows[1:]:
            assert t[0] == t0[0] and t[-1] == t0[-1] and pen == state
        if not state:
            for t, x, _ in windows[1:]:
                np.testing.assert_array_equal(t, t0)
                np.testing.assert_array_equal(x, x0)
            continue
        baseline = stroke_metrics(t0, x0)
        legacy = list(baseline)
        if len(t0) >= 3:
            legacy[4:6] = stroke_metrics(t0, x0, legacy=True)[4:6]
        samples.append([legacy, baseline, *(stroke_metrics(t, x) for t, x, _ in windows[1:])])
        for idx, (t, _, _) in enumerate(windows):
            df_contact[idx] += histogram(np.diff(t))
    totals = np.stack([histogram(np.diff(t)) for t, _, _ in raw_arrays])
    record_meta = [[len(t), t[-1]-t[0], np.count_nonzero(np.diff(pen)), len(index), len(samples)]
                   for (t, _, pen), index in zip(raw_arrays, indexes)]
    return np.asarray(samples).reshape(-1, len(NAMES), len(FIELDS)), totals, df_contact, record_meta


def collect(job):
    pid, tasks, signature = job
    target = MOTION_DIR/f'{pid}.npz'
    if target.is_file():
        with np.load(target) as existing:
            if str(existing['signature']) == signature:
                return
    records, _, merged = recording_map(pid, tasks)
    original = manifest()[pid]
    assert sha(merged) == original['source_sha256']
    arrays = {'signature': np.asarray(signature)}
    for ti, task in enumerate(tasks):
        key, r = records[task]
        assert sha(raw_svc_path(pid, key)) == original['raw_source_sha256'][task]
        for name, value in zip(('data', 'all_dt', 'contact_dt', 'record'), audit_record(r)):
            arrays[f'{name}_{ti}'] = value
    atomic_numpy(target, np.savez_compressed, **arrays)


def person_values(x, field):
    index = FIELDS.index(field)
    delta = x[:, 0, index] - x[:, 1, index]
    reference, candidate = x[:, 1, index], x[:, 0, index]
    take = np.isfinite(reference) & np.isfinite(candidate)
    ratio = candidate[take & (reference > 0)]/reference[take & (reference > 0)]
    return (int(take.sum()), int(np.count_nonzero(np.abs(delta[take]) > 1e-10)),
            np.median(delta[take]) if take.any() else np.nan, np.median(ratio) if len(ratio) else np.nan,
            candidate[take].sum() if take.any() else np.nan)


def summaries(ids, tasks, signature):
    rows, dt_rows, record_rows = [], [], []
    for pid in ids:
        with np.load(MOTION_DIR/f'{pid}.npz') as src:
            assert str(src['signature']) == signature
            data = [src[f'data_{i}'] for i in range(len(tasks))]
            for task, x in [('all', np.concatenate(data)), *zip(tasks, data)]:
                for name, ref in [('raw_T0_formula', 'T1'), ('T2', 'T1'), ('T3', 'T1')]:
                    pair = x[:, [NAMES.index(name), NAMES.index(ref)], :]
                    for field in FIELDS:
                        n, changed, delta, ratio, total = person_values(pair, field)
                        rows.append(dict(pid=pid, task=task, experiment=name, reference=ref, metric=field,
                                         n_strokes=n, changed_strokes=changed, delta=delta, ratio=ratio, total=total))
            for ti, task in enumerate(tasks):
                for i, name in enumerate(NAMES[1:]):
                    for field in ['all_dt', 'contact_dt']:
                        dt_rows.extend(dict(task=task, experiment=name, scope=field, bin=b, count=int(n))
                                       for b, n in zip(DT_LABELS, src[f'{field}_{ti}'][i]))
                    record_rows.append(dict(pid=pid, task=task, experiment=name, **dict(zip(
                        ('samples', 'duration', 'pen_transitions', 'segments', 'contact_strokes'), src[f'record_{ti}'][i]))))
    stroke = pd.DataFrame(rows)
    agg = []
    for keys, part in stroke.groupby(['experiment', 'reference', 'task', 'metric']):
        agg.append(dict(zip(['experiment', 'reference', 'task', 'metric'], keys), level='stroke',
                        n_participants=part.delta.notna().sum(), n_strokes=part.n_strokes.sum(),
                        changed_strokes=part.changed_strokes.sum(), sum_value=part.total.sum(min_count=1),
                        median_delta=part.delta.median(), p25_delta=part.delta.quantile(.25), p75_delta=part.delta.quantile(.75),
                        median_ratio=part.ratio.median(), p25_ratio=part.ratio.quantile(.25), p75_ratio=part.ratio.quantile(.75)))
    csv(OUT/'MOTION_FIDELITY_STROKE.csv', agg)
    old = pd.read_csv(OUT/'MOTION_FIDELITY.csv')
    old = old[old.level.eq('recording')] if 'level' in old else old.assign(level='recording')
    csv(OUT/'MOTION_FIDELITY.csv', pd.concat([old, pd.DataFrame(agg)], ignore_index=True))
    dt = pd.DataFrame(dt_rows)
    dt = pd.concat([dt, dt.assign(task='all')]).groupby(['task', 'experiment', 'scope', 'bin'], as_index=False)['count'].sum()
    dt['fraction'] = dt['count']/dt.groupby(['task', 'experiment', 'scope'])['count'].transform('sum')
    csv(OUT/'RESAMPLING_DT_DISTRIBUTION.csv', dt)
    recordings = pd.DataFrame(record_rows).set_index(['pid', 'task', 'experiment']).unstack()
    contrasts = []
    for field in ['samples', 'duration', 'pen_transitions', 'segments', 'contact_strokes']:
        for name in ['T2', 'T3']:
            left, right = recordings[field][name], recordings[field]['T1']
            if field != 'samples':
                np.testing.assert_array_equal(left, right)
            contrasts.append(dict(experiment=name, metric=field, n_recordings=len(left),
                                  changed=int(left.ne(right).sum()), before=right.sum(), after=left.sum()))
    csv(OUT/'RESAMPLING_VALIDATION.csv', contrasts)


def main():
    ids, _, schema, _, _ = cohort()
    tasks = schema['tasks']
    MOTION_DIR.mkdir(parents=True, exist_ok=True)
    signature = hashlib.sha256((cache_signature()+sha(Path(__file__))).encode()).hexdigest()
    with ProcessPoolExecutor(max_workers=3) as pool:
        for index, _ in enumerate(pool.map(collect, [(pid, tasks, signature) for pid in ids]), 1):
            if index % 25 == 0 or index == len(ids):
                print('STROKE AUDIT', index, '/', len(ids), flush=True)
    summaries(ids, tasks, signature)


if __name__ == '__main__':
    main()
