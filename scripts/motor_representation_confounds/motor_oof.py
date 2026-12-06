"""Evaluate the fixed Phase 3 motor representation on the six historical folds."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from development import make_normalizer, make_tensor, predictions
from diagnostics import authenticated_checkpoint, score
from motor import motor_signature
from p3_common import LOCAL, ROOT, cohort, csv, sha, write
from raw_temporal_v2_common import DEVICE, gpu_worker, resource_check, seed_all, torch
from raw_temporal_v2_lite_common import atomic_checkpoint, awake_during_session, restore_rng, rng_state
from shortcut_audit.core import signature
from temporal_preprocessing_source_audit.evaluation import matching_frame, paired
from temporal_preprocessing_source_audit.temporal import build_model, collate_people, contract, fit_signature

OUT = ROOT / 'results/motor_temporal_followup'
RUN = LOCAL / 'fixed_oof'
NAME = 'motor_raw'
KEYS = ['participant_id', 'label', 'fold']


@lru_cache(maxsize=1)
def recipe():
    paths = [Path(__file__), Path(__file__).with_name('development.py'),
             ROOT / 'configs/raw_temporal_v2/phase4_lite.json']
    return signature([motor_signature(), fit_signature(), *(sha(path) for path in paths)])


def load_fold(fold, ids, y, train, test):
    folder = RUN / f'fold{fold}'
    marker = folder / 'result.json'
    if not marker.is_file():
        return None
    result = json.loads(marker.read_text(encoding='utf8'))
    assert result['signature'] == recipe() and result['fold'] == fold
    assert result['train_ids'] == ids[train].tolist() and result['test_ids'] == ids[test].tolist()
    assert result['checkpoint_sha256'] == sha(folder / 'final.pt')
    assert result['oof_sha256'] == sha(folder / 'oof.csv')
    frame = pd.read_csv(folder / 'oof.csv')
    assert frame.participant_id.tolist() == ids[test].tolist() and frame.fold.eq(fold).all()
    np.testing.assert_array_equal(frame.label, y[test])
    assert frame.probability.between(0, 1).all()
    return frame


def fit_fold(fold, ids, y, train, test, deadline):
    if load_fold(fold, ids, y, train, test) is not None:
        return True
    cfg = contract()
    candidate = cfg['candidates']['stroke_transformer']
    policy = cfg['training']
    epochs = candidate['fixed_epochs']
    assert epochs == 28 and len(train) == 215 and len(test) == 43
    assert not np.intersect1d(train, test).size
    seed_all(cfg['seed'])
    generator = np.random.default_rng(cfg['seed'])
    network = build_model(candidate['architecture']).to(DEVICE)
    optimizer = torch.optim.AdamW(network.parameters(), lr=policy['learning_rate'], weight_decay=policy['weight_decay'])
    norm = make_normalizer(NAME, ids, train)
    train_ids = ids[train].tolist()
    assert norm.fit_ids == train_ids
    folder = RUN / f'fold{fold}'
    resume = folder / 'resume.pt'
    fold_recipe = recipe()
    epoch, cursor, steps, order = 0, 0, 0, None
    if resume.is_file():
        saved = torch.load(resume, map_location=DEVICE, weights_only=False)
        assert (saved['signature'], saved['fold'], saved['train_ids']) == (fold_recipe, fold, train_ids)
        network.load_state_dict(saved['state'])
        optimizer.load_state_dict(saved['optimizer'])
        restore_rng(saved['rng'], generator)
        epoch, cursor, steps, order = (saved[key] for key in ('epoch', 'cursor', 'steps', 'order'))

    def persist(status):
        atomic_checkpoint(dict(signature=fold_recipe, fold=fold, train_ids=train_ids, state=network.state_dict(),
                               optimizer=optimizer.state_dict(), rng=rng_state(generator),
                               epoch=epoch, cursor=cursor, steps=steps, order=order), resume)
        write(folder / 'run.json', dict(status=status, epoch=epoch, cursor=cursor, optimizer_steps=steps))

    while epoch < epochs:
        if time.monotonic() >= deadline:
            persist('PAUSED')
            return False
        network.train()
        if order is None:
            order = generator.permutation(train)
        group = order[cursor:cursor+policy['effective_batch']]
        optimizer.zero_grad(set_to_none=True)
        for start in range(0, len(group), policy['micro_batch']):
            positions = group[start:start+policy['micro_batch']]
            batch = collate_people([make_tensor(NAME, pid, norm) for pid in ids[positions]])
            logits = network(batch)
            target = torch.as_tensor(y[positions], device=DEVICE, dtype=torch.float32)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
            assert torch.isfinite(loss)
            (loss * len(positions) / len(group)).backward()
        gradient = torch.nn.utils.clip_grad_norm_(network.parameters(), policy['gradient_clip'])
        assert torch.isfinite(gradient)
        optimizer.step()
        cursor += len(group)
        steps += 1
        if cursor == len(order):
            epoch, cursor, order = epoch + 1, 0, None
            print(f'MOTOR OOF fold {fold} epoch {epoch}/{epochs}', flush=True)
            resource_check()
        persist('RUNNING')

    final = folder / 'final.pt'
    test_ids = ids[test].tolist()
    atomic_checkpoint(dict(signature=fold_recipe, state=network.state_dict(), normalizer=norm,
                           architecture=candidate['architecture'], seed=cfg['seed'], fixed_epochs=epochs,
                           fit_ids=train_ids, evaluation_ids=test_ids), final)
    p = predictions(network, NAME, ids[test], norm)
    oof = folder / 'oof.csv'
    csv(oof, dict(participant_id=test_ids, label=y[test], fold=fold, probability=p))
    write(folder / 'result.json', dict(signature=fold_recipe, fold=fold, train_ids=train_ids, test_ids=test_ids,
                                     fixed_epochs=epochs, optimizer_steps=steps, checkpoint_sha256=sha(final),
                                     oof_sha256=sha(oof)))
    write(folder / 'run.json', dict(status='COMPLETED', epoch=epochs, optimizer_steps=steps))
    return True


def summarize():
    ids, y, _, assignment, splits = cohort()
    baseline, completed, states, fold_scores = [], [], [], []
    for fold, (train, test) in enumerate(splits):
        folder = RUN / f'fold{fold}'
        state = folder / 'run.json'
        motor = load_fold(fold, ids, y, train, test)
        states.append(dict(fold=fold, **(dict(status='COMPLETED', epoch=28) if motor is not None
                     else json.loads(state.read_text(encoding='utf8')) if state.is_file()
                     else dict(status='NOT RUN', epoch=0))))
        if motor is None:
            continue
        _, _, frozen = authenticated_checkpoint('T2', fold, ids, train, test)
        frozen = matching_frame(frozen, ids, y, assignment.fold.to_numpy())
        assert len(frozen) == 43 and frozen.fold.eq(fold).all()
        for name, frame in [('T2', frozen), (NAME, motor)]:
            fold_scores.append(dict(fold=fold, model=name, n=len(frame), **score(frame.label, frame.probability)))
        baseline.append(frozen)
        completed.append(motor)

    n = sum(len(frame) for frame in completed)
    if fold_scores:
        csv(OUT / 'FOLD_METRICS.csv', fold_scores)
    if len(completed) == len(splits):
        frozen, motor = [pd.concat(frames, ignore_index=True) for frames in (baseline, completed)]
        assert n == len(ids) == len(frozen) and motor.participant_id.nunique() == n
        mode = 'fixed_28_six_fold_exploratory'
        rows = paired(motor[KEYS+['probability']], frozen[KEYS+['probability']], NAME, mode, 'all', 'T2')
        csv(OUT / 'PAIRED_OOF.csv', rows)
        csv(OUT / 'OOF_METRICS.csv', [dict(model=name, n=n, **score(frame.label, frame.probability))
                                     for name, frame in [('T2', frozen), (NAME, motor)]])
    status = 'COMPLETED' if len(completed) == len(splits) else 'PARTIAL' if any(
        item['status'] != 'NOT RUN' for item in states) else 'NOT RUN'
    write(OUT / 'RUN_STATUS.json', dict(status=status, complete_folds=len(completed), participants=n, folds=states))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['fit', 'summarize'])
    parser.add_argument('--minutes', type=float, help='Pause safely at the next optimizer update after this limit')
    args = parser.parse_args()
    if args.mode == 'summarize':
        summarize()
    else:
        ids, y, _, _, splits = cohort()
        cache = json.loads((LOCAL / 'C_cache.json').read_text(encoding='utf8'))
        assert cache['status'] == 'COMPLETED' and cache['participants'] == len(ids)
        assert cache['signature'] == motor_signature() and DEVICE == 'cuda'
        deadline = time.monotonic() + 60 * args.minutes if args.minutes is not None else float('inf')
        with gpu_worker(), awake_during_session():
            try:
                for fold, (train, test) in enumerate(splits):
                    if not fit_fold(fold, ids, y, train, test, deadline):
                        break
                    summarize()
            finally:
                summarize()
