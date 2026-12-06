"""Audit, resume T1 then T2, and refresh phase-two outputs after each fold."""
import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import psutil

from cache import cache_signature
from common import LOCAL, OUT, ROOT, cohort, csv, sha, write
from evaluation import analyses, matching_frame
from raw_temporal_v2_common import LOCAL as GPU_LOCAL
from temporal import contract, fit_signature, historic, statistics, torch, TrainNormalizer

HERE = Path(__file__).resolve().parent
NAMES = ('T1', 'T2')
PHASE = LOCAL/'phase2_queue_status.json'


def today():
    return datetime.now(timezone(timedelta(hours=7))).isoformat(timespec='seconds')


def owner(path):
    if path.is_file():
        meta = json.loads(path.read_text())
        try:
            process = psutil.Process(meta['pid'])
            if abs(process.create_time()-meta['created']) < .01:
                return process
        except psutil.NoSuchProcess:
            pass
    return None


def done(name, fold):
    return (LOCAL/'fits'/name/f'fold{fold}'/'result.json').is_file()


def protocol_audit():
    ids, y, _, assignments, splits = cohort()
    cfg = contract()
    candidate = cfg['candidates']['stroke_transformer']
    assert np.all(np.bincount(assignments.fold) == 43) and cfg['seed'] == 42
    rows = []
    for name in ('T0', *NAMES):
        if name != 'T0':
            for pid in ids:
                p = LOCAL/'cache'/name/f'{pid}.json'
                meta = json.loads(p.read_text())
                assert (meta['signature'], meta['moment_source']) == (cache_signature(), 'float32_prepacking_values')
        for fold, (train, test) in enumerate(splits):
            assert not np.intersect1d(ids[train], ids[test]).size
            folder = LOCAL/'fits'/name/f'fold{fold}'
            details = dict(experiment=name, fold=fold, train_n=len(train), test_n=len(test), split_disjoint=True,
                           cache_moments='float32_before_packing', model_input_scope='signals_and_segment_structure',
                           fixed_epochs=28, seed=42)
            if name == 'T0':
                path, checkpoint, oof = historic(fold, ids[train], ids[test])
                result_type = 'historical_reuse'
            elif done(name, fold):
                path = folder/'final.pt'
                outcome = json.loads((folder/'result.json').read_text())
                checkpoint = torch.load(path, map_location='cpu', weights_only=False)
                assert outcome['sha256'] == sha(path) and checkpoint['signature'] == outcome['signature'] == fit_signature()
                assert outcome['optimizer_steps'] == 756 and outcome['status'] == 'completed'
                oof = pd.read_csv(folder/'oof.csv')
                result_type = 'retrained'
            else:
                progress_path = folder/'run.json'
                progress = json.loads(progress_path.read_text()) if progress_path.is_file() else {}
                evidence = 'pending'
                resume = folder/'resume.pt'
                if resume.is_file():
                    evidence = 'active_step_checkpoint'
                    if owner(GPU_LOCAL/'gpu_worker.lock') is None or progress.get('status') == 'paused_budget':
                        saved = torch.load(resume, map_location='cpu', weights_only=False)
                        assert (saved['signature'], saved['name'], saved['fold']) == (fit_signature(), name, fold)
                        assert saved['train_ids'] == ids[train].tolist() and 0 <= saved['epoch'] <= 28
                        assert saved['steps'] == saved['epoch']*27 + saved['cursor']//8
                        if saved['order'] is not None:
                            np.testing.assert_array_equal(np.sort(saved['order']), train)
                        evidence = 'resume_signature_order_cursor_verified'
                rows.append(dict(**details, evidence=evidence, prediction_type='none_available',
                                 epochs_completed=progress.get('epochs_completed',0)))
                continue
            assert checkpoint['normalizer'].fit_ids == checkpoint['fit_ids'] == ids[train].tolist()
            assert checkpoint['evaluation_ids'] == ids[test].tolist()
            assert checkpoint['architecture'] == candidate['architecture'] and checkpoint['fixed_epochs'] == 28
            assert checkpoint['seed'] == cfg['seed']
            np.testing.assert_array_equal(oof.participant_id, ids[test])
            assert len(matching_frame(oof, ids, y, assignments.fold)) == 43
            normalizer = checkpoint['normalizer']
            if name == 'T0':
                expected = TrainNormalizer().fit(statistics(name, ()), train, ids[train])
            else:
                expected = TrainNormalizer().fit(statistics(name, tuple(ids[train])), np.arange(len(train)), ids[train])
            np.testing.assert_allclose(normalizer.mean, expected.mean, rtol=0, atol=1e-12)
            np.testing.assert_allclose(normalizer.scale, expected.scale, rtol=0, atol=1e-12)
            rows.append(dict(**details, evidence='checkpoint_and_train_moments_verified', prediction_type=result_type,
                             epochs_completed=28, checkpoint_sha256=sha(path)))
    csv(OUT/'PHASE2_PROTOCOL_AUDIT.csv', rows)


def outputs():
    protocol_audit()
    analyses()
    for original, dest in [('EXPERIMENT_METRICS','RETRAINED_MODEL_METRICS'), ('FOLD_METRICS','RETRAINED_FOLD_METRICS'),
                           ('PAIRED_COMPARISON','RETRAINED_PAIRED_COMPARISON')]:
        data = pd.read_csv(OUT/f'{original}.csv')
        subset = data[data['mode'].eq('fixed_recipe') & data.experiment.isin(['T0', *NAMES])]
        csv(OUT/f'{dest}.csv', subset)
    status_path = OUT/'RUN_STATUS.json'
    status = json.loads(status_path.read_text())
    counts = {name:sum(done(name, f) for f in range(6)) for name in NAMES}
    probe = LOCAL/'phase2_probe_status.json'
    probe_status = json.loads(probe.read_text()) if probe.is_file() else {}
    complete = sum(counts.values()) == 12 and all(probe_status.get(name) == 'complete' for name in ('quality', 'T0', *NAMES))
    queue = json.loads(PHASE.read_text()) if PHASE.is_file() else {}
    worker = owner(GPU_LOCAL/'gpu_worker.lock')
    status['phase2'] = dict(**counts, complete_fits=sum(counts.values()), planned_fits=12,
        state='COMPLETE' if complete else 'PARTIAL', probe=probe_status,
        stroke_participants=len(list((LOCAL/'phase2_strokes').glob('*.npz'))),
        gpu_pid=worker.pid if worker is not None else None, queue=queue, updated_at_bangkok=today())
    write(status_path, status)
    run('phase2_figures')
    run('phase2_report')


def run(name, *args):
    subprocess.run([sys.executable, str(HERE/f'{name}.py'), *map(str,args)], cwd=ROOT, check=True)


def t2_precheck():
    path = OUT/'RESAMPLING_VALIDATION.csv'
    if not path.is_file():
        run('phase2_motion')
    checks = pd.read_csv(path).query('experiment == "T2"').set_index('metric')
    assert checks.n_recordings.eq(3612).all()
    assert checks.loc[['duration','pen_transitions','segments','contact_strokes'],'changed'].eq(0).all()
    print('T2 PRECHECK VERIFIED', flush=True)


def train():
    lease = LOCAL/'phase2_supervisor.lock'
    if owner(lease) is not None:
        raise RuntimeError('Phase 2 supervisor is already running')
    lease.unlink(missing_ok=True)
    with lease.open('x') as f:
        json.dump(dict(pid=os.getpid(), created=psutil.Process().create_time()), f)
    prior = (None, None)
    try:
        while (existing := owner(GPU_LOCAL/'gpu_worker.lock')) is not None:
            progress = tuple(sum(done(name, f) for f in range(6)) for name in NAMES)
            if progress != prior:
                write(PHASE, dict(status='waiting_for_existing_gpu_worker', pid=os.getpid(), gpu_pid=existing.pid,
                                  updated_at_bangkok=today()))
                outputs()
                prior = progress
            time.sleep(30)
        for name in NAMES:
            if name == 'T2':
                t2_precheck()
            for fold in range(6):
                if done(name, fold):
                    continue
                write(PHASE, dict(status='training', experiment=name, fold=fold, pid=os.getpid(), updated_at_bangkok=today()))
                outputs()
                run('temporal', 'fit', name, '--folds', fold, '--minutes', 60)
                if not done(name, fold):
                    write(PHASE, dict(status='paused_fold_budget', experiment=name, fold=fold, updated_at_bangkok=today()))
                    return
                outputs()
        run('phase2_probe')
        write(PHASE, dict(status='completed', updated_at_bangkok=today()))
    except Exception as error:
        write(PHASE, dict(status='failed', error=str(error), updated_at_bangkok=today()))
        raise
    finally:
        lease.unlink(missing_ok=True)
        outputs()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['outputs','train'])
    args = parser.parse_args()
    (train if args.stage == 'train' else outputs)()
