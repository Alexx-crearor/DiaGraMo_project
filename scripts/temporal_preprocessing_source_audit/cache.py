"""Per-participant cache, reusable across all outer folds."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np

from common import CONFIG, LOCAL, ROOT, cohort, sha, write
from raw_temporal_common import raw_svc_path, recording_map
from diagramo.temporal.segmentation import groups, windows
from signals import PATCH, RAW_VARIANTS, motion_summary, transform

BASE = ROOT / 'results/raw_temporal/cache'
EARLY_HALF_MOMENTS = '2a4c10487d5838678ad2a3d73c3acf92c4a98f0c7ec5f6881ad4c5aeb8d0255a'


@lru_cache(maxsize=1)
def cache_signature():
    paths = [CONFIG, BASE / 'manifest.json', ROOT / 'data/derived/schema.json',
             ROOT / 'src/diagramo/temporal/preprocessing.py', ROOT / 'src/diagramo/temporal/segmentation.py',
             ROOT / 'scripts/raw_temporal_common.py', ROOT / 'scripts/prepare.py', Path(__file__),
             Path(__file__).with_name('signals.py')]
    return hashlib.sha256(''.join(sha(path) for path in paths).encode()).hexdigest()


@lru_cache(maxsize=1)
def manifest():
    return {row['participant_id']: row for row in json.loads((BASE / 'manifest.json').read_text())}


def make_arrays(tasks, records, name):
    patches, lengths, relations, patch_tasks, patch_segments, segment_tasks, diagnostics = ([] for _ in range(7))
    offset = 0
    feature_sum = np.zeros(21, dtype=np.float64)
    feature_sq_sum = feature_sum.copy()
    for task_id, task in enumerate(tasks):
        record = records[task][1]
        raw, pre = transform(record, name)
        inventory = windows(pre, PATCH)
        length = (inventory[:, 1] - inventory[:, 0]).astype('int32')
        # Match the historical statistics recipe before half-storage packing.
        full = pre['values'].astype('float64')
        feature_sum += full.sum(0)
        feature_sq_sum += np.square(full).sum(0)
        values = pre['values'].astype('float16')
        assert np.isfinite(values).all()
        width = np.arange(PATCH)[None, :]
        where = inventory[:, 0, None].astype(int) + width
        present = width < length[:, None]
        patch = np.zeros((len(length), PATCH, 21), dtype='float16')
        patch[present] = values[where[present]]
        local = inventory[:, 2].astype('int64')
        starts = np.flatnonzero(pre['boundary'])
        ends = np.r_[starts[1:], len(values)] - 1
        n = len(starts)
        xy = values[:, :2].astype('float32')
        xy = np.sign(xy) * np.expm1(np.abs(xy))
        centers = np.add.reduceat(xy.astype('float64'), starts, axis=0) / (ends-starts+1)[:, None]
        clock = pre['time'] - pre['time'][0]
        relation = np.column_stack([clock[starts], clock[ends], clock[ends] - clock[starts], centers,
                                    pre['pen'][starts], np.arange(n)]).astype('float32')
        assert np.all(relation[:, 2] >= 0)
        assert np.count_nonzero(np.diff(raw['pen_status'])) == np.count_nonzero(np.diff(record['pen_status']))
        if name in ('T1', 'T2', 'T3'):
            assert (raw['time'][0], raw['time'][-1]) == (record['time'][0], record['time'][-1])
            diagnostics.append(dict(task=task, **motion_summary(raw, pre)))
        patches.append(patch)
        lengths.append(length)
        relations.append(relation)
        segment_tasks.append(np.full(n, task_id, dtype='int64'))
        patch_tasks.append(np.full(len(length), task_id, dtype='int64'))
        patch_segments.append(local + offset)
        offset += n
    x = np.concatenate(patches)
    length = np.concatenate(lengths)
    patch_segment = np.concatenate(patch_segments)
    segment_task = np.concatenate(segment_tasks)
    task_groups = groups(segment_task, 32)
    rows = dict(length=length, patch_task=np.concatenate(patch_tasks), patch_segment=patch_segment,
                segment_relation=np.concatenate(relations), segment_task=segment_task,
                task_groups=task_groups, task_group_task=segment_task[task_groups[:, 0]],
                statistics=np.stack([feature_sum, feature_sq_sum]) / length.sum())
    return x, rows, diagnostics


def atomic_numpy(path, save, *args, **kwargs):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('wb') as file:
        save(file, *args, **kwargs)
    temporary.replace(path)


def prepare_person(job):
    pid, tasks, planned = job
    signature = cache_signature()
    pending = []
    for name in planned:
        base = LOCAL / 'cache' / name / pid
        marker = base.with_suffix('.json')
        if marker.exists():
            prior = json.loads(marker.read_text())
            if prior['signature'] == EARLY_HALF_MOMENTS:
                pending.append((name, base, True))
                continue
            assert prior['signature'] == signature, (name, pid, 'cache signature mismatch')
            assert all(path.stat().st_size == size for path, size in
                       zip([base.with_suffix('.npy'), base.with_suffix('.npz')], prior['size']))
        else:
            pending.append((name, base, False))
    if not pending:
        return
    records, _, path = recording_map(pid, tasks)
    historic = manifest()[pid]
    assert sha(path) == historic['source_sha256']
    for task, (key, _) in records.items():
        assert sha(raw_svc_path(pid, key)) == historic['raw_source_sha256'][task], (pid, task)
    for name, base, migrate in pending:
        x, arrays, diagnostics = make_arrays(tasks, records, name)
        path, meta = base.with_suffix('.npy'), base.with_suffix('.npz')
        if migrate:
            np.testing.assert_array_equal(np.load(path, mmap_mode='r'), x)
            with np.load(meta) as old:
                for key in old.files:
                    if key != 'statistics':
                        np.testing.assert_array_equal(old[key], arrays[key])
        else:
            atomic_numpy(path, np.save, x)
        atomic_numpy(meta, np.savez_compressed, **arrays)
        write(base.with_suffix('.json'), dict(signature=signature, diagnostics=diagnostics,
                                               moment_source='float32_prepacking_values',
                                               half_cache_verified_identical=migrate,
                                               size=[path.stat().st_size, meta.stat().st_size]))


@lru_cache(maxsize=258)
def person(name, pid):
    base = LOCAL / 'cache' / name / pid
    with np.load(base.with_suffix('.npz')) as data:
        arrays = {key: data[key] for key in data.files}
    arrays.pop('statistics')
    arrays['x'] = np.load(base.with_suffix('.npy'), mmap_mode='c')
    return arrays


def prepare(planned, workers):
    ids, _, schema, _, _ = cohort()
    jobs = [(pid, schema['tasks'], planned) for pid in ids]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for index, _ in enumerate(pool.map(prepare_person, jobs), 1):
            if index % 25 == 0 or index == len(ids):
                print(f'CACHE {planned}: {index}/{len(ids)}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('variants', nargs='+', choices=RAW_VARIANTS)
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    prepare(args.variants, args.workers)
