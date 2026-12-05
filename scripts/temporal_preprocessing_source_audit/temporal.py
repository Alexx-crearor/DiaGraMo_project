"""Original Stroke Transformer, fixed recipe, local step-resume and frozen replay."""
import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from common import CONFIG, LITE, LOCAL, ROOT, cohort, csv, sha, write
from cache import BASE, RAW_VARIANTS, atomic_numpy, cache_signature, person
from raw_temporal_v2_common import DEVICE, gpu_worker, resource_check, seed_all, torch
from raw_temporal_v2_lite_common import atomic_checkpoint, awake_during_session, restore_rng, rng_state
from raw_temporal_v2_training import build_model, metadata
from diagramo.temporal.dataset import TrainNormalizer, collate_people, load_person


def variants():
    return ('T0', 'T1', 'T2', 'T3', 'T4_clock', 'T4_motion', 'T4_scale', 'T4_metadata')


@lru_cache(maxsize=1)
def contract():
    cfg = json.loads(CONFIG.read_text())
    assert sha(ROOT / 'results/cv/fold_assignments.csv') == cfg['existing_fold_assignments_sha256']
    return cfg


@lru_cache(maxsize=1)
def fit_signature():
    paths = [Path(__file__), ROOT / 'results/cv/fold_assignments.csv', BASE / 'statistics.npz',
             ROOT / 'src/diagramo/temporal/dataset.py', ROOT / 'src/diagramo/temporal_v2/multiscale.py',
             ROOT / 'results/raw_temporal_v2/phase2_temporal/relationship_manifest.json']
    return hashlib.sha256((cache_signature() + ''.join(sha(p) for p in paths)).encode()).hexdigest()


def historic(fold, train_ids, test_ids):
    root = LITE / 'fits' / f'stroke_transformer_fold{fold}'
    result = json.loads((root / 'result.json').read_text())
    path = ROOT / result['checkpoint']
    assert result['complete'] and sha(path) == result['checkpoint_sha256']
    loaded = torch.load(path, map_location='cpu', weights_only=False)
    candidate = contract()['candidates']['stroke_transformer']
    for value in (result, loaded):
        assert value['fit_ids'] == value['normalizer_fit_ids'] == train_ids.tolist()
        assert value['evaluation_ids'] == test_ids.tolist() and not value['validation_ids']
        assert value['architecture'] == candidate['architecture']
        assert value['fixed_epochs'] == candidate['fixed_epochs'] and value['seed'] == contract()['seed']
    assert not set(train_ids) & set(test_ids)
    assert loaded['normalizer'].fit_ids == train_ids.tolist()
    return path, loaded, pd.read_csv(root / 'oof_predictions.csv')


def tensor(name, pid, normalizer):
    if name in RAW_VARIANTS:
        item = normalizer.transform(person(name, pid), DEVICE, 'cnn')
    else:
        old = load_person(str(BASE), pid)
        fields = ('x', 'length', 'patch_task', 'patch_segment', 'segment_task', 'task_groups', 'task_group_task')
        slim = {key: old[key] for key in fields}
        slim['segment_relation'] = metadata(pid)['segment_relation']
        item = normalizer.transform(slim, DEVICE, 'cnn')
    if name == 'T4_clock':
        item['x'][:, 5:7] = 0
        item['x'][:, 15:20] = 0
        relation = item['segment_relation'].clone()
        ordinal = relation[:, 6]
        relation[:, 0] = ordinal
        relation[:, 1] = ordinal + 1
        relation[:, 2] = 1
        item['segment_relation'] = relation
    if name == 'T4_motion':
        item['x'][:, 8:15] = 0
    if name == 'T4_scale':
        item['x'][:, 2] = 0
    if name == 'T4_metadata':
        relation = item['segment_relation'].clone()
        relation[:, :3] = 0
        item['segment_relation'] = relation
    return item


@torch.inference_mode()
def predict(model, normalizer, name, ids):
    model.eval()
    output, embedding = [], []
    for start in range(0, len(ids), 2):
        batch = collate_people([tensor(name, pid, normalizer) for pid in ids[start:start+2]])
        logits, details = model(batch, return_details=True)
        output.append(logits.cpu().numpy())
        embedding.append(details['person'].cpu().numpy())
    logits, representation = np.concatenate(output).astype('float64'), np.concatenate(embedding)
    assert np.isfinite(logits).all() and np.isfinite(representation).all()
    return logits, representation


def save_embeddings(path, model, normalizer, name, checkpoint, train_ids, test_ids, test_embedding):
    _, train_embedding = predict(model, normalizer, name, train_ids)
    atomic_numpy(path, np.savez_compressed, train_ids=train_ids, test_ids=test_ids,
                 train=train_embedding, test=test_embedding)
    write(path.with_suffix('.json'), dict(frozen=True, checkpoint=str(checkpoint),
         checkpoint_sha256=sha(checkpoint), embedding_sha256=sha(path)))


def ready(name, ids):
    if name not in RAW_VARIANTS:
        return True
    base = LOCAL / 'cache' / name
    return all((base / f'{pid}.json').is_file() for pid in ids)


def replay(name, fold, ids, labels, train, test):
    kind = 'fits' if name == 'T0' else 'frozen'
    folder = LOCAL / kind / name / f'fold{fold}'
    if (folder / 'result.json').is_file():
        return
    path, loaded, baseline = historic(fold, ids[train], ids[test])
    model = build_model(loaded['architecture']).to(DEVICE)
    model.load_state_dict(loaded['state'])
    model.requires_grad_(False)
    logits, embedding = predict(model, loaded['normalizer'], name, ids[test])
    probability = 1 / (1 + np.exp(-logits))
    if name == 'T0':
        np.testing.assert_array_equal(baseline.participant_id, ids[test])
        np.testing.assert_array_equal(baseline.label, labels[test])
        np.testing.assert_allclose(logits, baseline.logit, atol=3e-5, rtol=0)
        save_embeddings(folder / 'embeddings.npz', model, loaded['normalizer'], name, path,
                        ids[train], ids[test], embedding)
    else:
        csv(folder / 'oof.csv', dict(participant_id=ids[test], label=labels[test], fold=fold, probability=probability))
    write(folder / 'result.json', dict(status='reused' if name == 'T0' else 'frozen_input_stress',
          checkpoint=str(path.relative_to(ROOT)), sha256=sha(path), signature=fit_signature(),
          max_logit_error=float(np.max(np.abs(logits-baseline.logit))) if name == 'T0' else None))
    print('REPLAY COMPLETE', name, fold, flush=True)


@lru_cache(maxsize=1)
def statistics(name, id_tuple):
    if name not in RAW_VARIANTS:
        with np.load(BASE / 'statistics.npz') as data:
            return data['statistics']
    rows = []
    for pid in id_tuple:
        base = LOCAL / 'cache' / name / pid
        marker = json.loads(base.with_suffix('.json').read_text())
        assert marker['signature'] == cache_signature()
        with np.load(base.with_suffix('.npz')) as data:
            rows.append(data['statistics'])
    return np.stack(rows)


def fit(name, fold, ids, labels, train, test, deadline):
    folder = LOCAL / 'fits' / name / f'fold{fold}'
    run_path = folder / 'run.json'
    resume = folder / 'resume.pt'
    final = folder / 'final.pt'
    signature = fit_signature()
    if (folder / 'result.json').is_file():
        result = json.loads((folder / 'result.json').read_text())
        assert result['signature'] == signature and result['sha256'] == sha(final)
        return True
    cfg = contract()
    candidate = cfg['candidates']['stroke_transformer']
    policy = cfg['training']
    seed_all(cfg['seed'])
    generator = np.random.default_rng(cfg['seed'])
    model = build_model(candidate['architecture']).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=policy['learning_rate'], weight_decay=policy['weight_decay'])
    if name in RAW_VARIANTS:
        # Other folds' feature statistics are never loaded during fitting.
        train_stats = statistics(name, tuple(ids[train]))
        normalizer = TrainNormalizer().fit(train_stats, np.arange(len(train)), ids[train])
    else:
        normalizer = TrainNormalizer().fit(statistics(name, ()), train, ids[train])
    epoch, cursor, steps, order = 0, 0, 0, None
    if resume.is_file():
        state = torch.load(resume, map_location=DEVICE, weights_only=False)
        assert (state['signature'], state['name'], state['fold']) == (signature, name, fold)
        assert state['train_ids'] == ids[train].tolist()
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        restore_rng(state['rng'], generator)
        epoch, cursor, steps, order = (state[key] for key in ('epoch', 'cursor', 'steps', 'order'))
    start = time.monotonic()
    max_epochs = candidate['fixed_epochs']

    def persist(status):
        atomic_checkpoint(dict(signature=signature, name=name, fold=fold, model=model.state_dict(),
            optimizer=optimizer.state_dict(), rng=rng_state(generator), train_ids=ids[train].tolist(),
            epoch=epoch, cursor=cursor, steps=steps, order=order), resume)
        write(run_path, dict(status=status, epochs_completed=epoch, fixed_epochs=max_epochs,
                            next_cursor=cursor, optimizer_steps=steps, worker_seconds=time.monotonic()-start))

    while epoch < max_epochs:
        model.train()
        if order is None:
            order = generator.permutation(train)
        if time.monotonic() >= deadline:
            persist('paused_budget')
            return False
        group = order[cursor:cursor+policy['effective_batch']]
        optimizer.zero_grad(set_to_none=True)
        for offset in range(0, len(group), policy['micro_batch']):
            at = group[offset:offset+policy['micro_batch']]
            batch = collate_people([tensor(name, ids[i], normalizer) for i in at])
            logits = model(batch)
            target = torch.as_tensor(labels[at], device=DEVICE, dtype=torch.float32)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
            assert torch.isfinite(loss)
            (loss * len(at) / len(group)).backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), policy['gradient_clip'])
        assert torch.isfinite(norm)
        optimizer.step()
        cursor += len(group)
        steps += 1
        if cursor == len(order):
            epoch, cursor, order = epoch + 1, 0, None
            print('FIT', name, fold, f'{epoch}/{max_epochs}', flush=True)
            resource_check()
        persist('training')
    atomic_checkpoint(dict(signature=signature, state=model.state_dict(), normalizer=normalizer,
        fit_ids=ids[train].tolist(), evaluation_ids=ids[test].tolist(), fixed_epochs=max_epochs,
        architecture=candidate['architecture'], seed=cfg['seed']), final)
    model.requires_grad_(False)
    logits, z = predict(model, normalizer, name, ids[test])
    csv(folder / 'oof.csv', dict(participant_id=ids[test], label=labels[test], fold=fold,
                                probability=1 / (1 + np.exp(-logits))))
    save_embeddings(folder / 'embeddings.npz', model, normalizer, name, final, ids[train], ids[test], z)
    write(folder / 'result.json', dict(status='completed', signature=signature, sha256=sha(final),
                                      fixed_epochs=max_epochs, optimizer_steps=steps))
    write(run_path, dict(status='completed', epochs_completed=epoch, optimizer_steps=steps))
    print('FIT COMPLETE', name, fold, flush=True)
    return True


def main(args):
    ids, labels, _, _, splits = cohort()
    assert DEVICE == 'cuda', 'Use CUDA for the fixed historical training recipe'
    seed_all(42)
    deadline = time.monotonic() + args.minutes * 60 if args.minutes is not None else float('inf')
    for name in args.names:
        if not ready(name, ids):
            raise RuntimeError(f'Cache incomplete: {name}')
        for fold in args.folds:
            if time.monotonic() >= deadline:
                return
            train, test = splits[fold]
            if name == 'T0' or args.mode == 'replay':
                replay(name, fold, ids, labels, train, test)
            elif not fit(name, fold, ids, labels, train, test, deadline):
                return


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['fit', 'replay'])
    parser.add_argument('names', nargs='+', choices=variants())
    parser.add_argument('--folds', nargs='+', type=int, choices=range(6), default=range(6))
    parser.add_argument('--minutes', type=float)
    with gpu_worker(), awake_during_session():
        main(parser.parse_args())
