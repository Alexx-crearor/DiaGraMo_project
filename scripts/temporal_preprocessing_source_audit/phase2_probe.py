"""Fold-locked source probes and a feature-alignment permutation control."""
import json

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from common import AUDIT, LOCAL, OUT, align, cohort, csv, sha, sources, write
from source import QUALITY
from temporal import fit_signature, historic, torch

PERMUTATIONS = 99
NAMES = ('quality', 'T0', 'T1', 'T2')
TASKS = tuple((target, group) for target in ('id_city', 'id_school_ppp') for group in ('all', '0', '1'))
METRICS = ('accuracy', 'f1_macro', 'balanced_accuracy')


def heldout_blocks(name, ids, splits):
    folders = [LOCAL/'fits'/name/f'fold{fold}' for fold in range(6)]
    if not all((folder/'result.json').is_file() for folder in folders):
        return None
    grids = []
    for fold, (folder, (tr, te)) in enumerate(zip(folders, splits)):
        zpath = folder/'embeddings.npz'
        record = json.loads((folder/'embeddings.json').read_text())
        checkpoint = folder/'final.pt'
        if name == 'T0':
            checkpoint, state, _ = historic(fold, ids[tr], ids[te])
        else:
            outcome = json.loads((folder/'result.json').read_text())
            assert outcome['status'] == 'completed' and outcome['signature'] == fit_signature()
            assert outcome['sha256'] == sha(checkpoint)
            state = torch.load(checkpoint, map_location='cpu', weights_only=False)
            assert state['signature'] == outcome['signature'] and state['fixed_epochs'] == 28 and state['seed'] == 42
        assert state['fit_ids'] == state['normalizer'].fit_ids == ids[tr].tolist()
        assert state['evaluation_ids'] == ids[te].tolist()
        assert not set(state['fit_ids']) & set(state['evaluation_ids'])
        assert record['frozen'] and record['embedding_sha256'] == sha(zpath)
        assert record['checkpoint_sha256'] == sha(checkpoint)
        with np.load(zpath) as z:
            np.testing.assert_array_equal(z['train_ids'], ids[tr])
            np.testing.assert_array_equal(z['test_ids'], ids[te])
            features = np.empty((len(ids), 32), dtype='float64')
            features[tr], features[te] = z['train'], z['test']
            assert np.isfinite(features).all()
        grids.append(features)
    return grids


def alignment_bank(folds, group, eligible):
    rng = np.random.default_rng(42)
    bank = np.tile(np.arange(len(folds)), (PERMUTATIONS+1, 1))
    for fold in range(6):
        for label in [0, 1]:
            available = np.flatnonzero((folds == fold) & (group == label) & eligible)
            for row in bank[1:]:
                row[available] = rng.permutation(available)
    return bank


def source_scope(frame, target, group):
    y = frame[target].fillna('').astype(str).to_numpy()
    pool = np.ones(len(y), dtype=bool) if group == 'all' else frame.group.eq(int(group)).to_numpy()
    counts = pd.Series(y[pool & (y != '')]).value_counts()
    floor = 1 if group == 'all' else 6
    labels = np.array(sorted(counts[counts >= floor].index))
    return y, pool, labels, pool & np.isin(y, labels), counts


def fit_scope(frame, folds, blocks, target, group, representation):
    y, pool, labels, eligible, counts = source_scope(frame, target, group)
    meta = dict(representation=representation, target=target, group=group, n=int(eligible.sum()),
                pool_n=int(pool.sum()), classes=len(labels), missing_n=int((pool & (y == '')).sum()))
    support = []
    for label, count in counts.items():
        n_by_fold = [int((eligible & (folds == f) & (y == label)).sum()) for f in range(6)]
        support.append(dict(**meta, source=label, participants=count, eligible=label in labels,
                            min_train=min(sum(n_by_fold)-n for n in n_by_fold),
                            test_without_train=sum(n for n in n_by_fold if n == sum(n_by_fold))))
    train_classes = [len(np.unique(y[eligible & (folds != f)])) for f in range(6)]
    if len(labels) < 2 or min(train_classes) < 2:
        return [dict(**meta, status='insufficient_class_support', fold='pooled')], [], support
    bank = alignment_bank(folds, frame.group.to_numpy(), eligible)
    pred = np.empty(bank.shape, dtype=object)
    majority = np.empty(len(y), dtype=object)
    unseen = np.zeros(len(y), dtype=bool)
    for fold, grid in enumerate(blocks):
        te = np.flatnonzero(eligible & (folds == fold))
        tr = np.flatnonzero(eligible & (folds != fold))
        if not len(te):
            continue
        keep = np.any(np.isfinite(grid[tr]), axis=0)
        imp = SimpleImputer(strategy='median').fit(grid[tr][:, keep])
        scaler = StandardScaler().fit(imp.transform(grid[tr][:, keep]))
        x = scaler.transform(imp.transform(grid[:, keep]))
        counts_train = pd.Series(y[tr]).value_counts().reindex(labels, fill_value=0)
        majority[te] = labels[counts_train.to_numpy().argmax()]
        unseen[te] = ~np.isin(y[te], np.unique(y[tr]))
        for i, order in enumerate(bank):
            model = LogisticRegression(C=1., max_iter=2000, random_state=42)
            model.fit(x[order[tr]], y[tr])
            pred[i, te] = model.predict(x[order[te]])
    rows, confusion = [], []
    scopes = [('pooled', eligible), *((f, eligible & (folds == f)) for f in range(6))]
    for fold, chosen in scopes:
        if not chosen.any():
            continue
        truth, actual, prior = y[chosen], pred[0, chosen], majority[chosen]
        row = dict(meta, fold=fold, n=int(chosen.sum()), unseen_test=int(unseen[chosen].sum()),
                   test_classes=len(np.unique(truth)), status='complete')
        observed = hard_scores(truth, actual)
        baseline = hard_scores(truth, prior)
        null = np.array([list(hard_scores(truth, alt[chosen]).values()) for alt in pred[1:]])
        for method, values in [('logistic', observed), ('train_majority', baseline)]:
            rows.append(dict(**row, method=method, **values))
        means = dict(zip(METRICS, null.mean(0)))
        limits = {f'{metric}_{bound}': q for bound, values in zip(('null_low95', 'null_high95'),
                  np.quantile(null, [.025, .975], axis=0)) for metric, q in zip(METRICS, values)}
        tails = {f'{m}_null_upper_tail': (1+np.count_nonzero(null[:, i] >= observed[m]-1e-12))/(PERMUTATIONS+1)
                 for i, m in enumerate(METRICS)}
        rows.append(dict(**row, method='permuted_feature_alignment', replicates=PERMUTATIONS, **means, **limits, **tails))
        if fold == 'pooled':
            for method, guesses in [('logistic', actual), ('train_majority', prior)]:
                for expected in labels:
                    for predicted in labels:
                        confusion.append(dict(representation=representation, target=target, group=group,
                                              method=method, actual=expected, predicted=predicted,
                                              count=int(np.count_nonzero((truth == expected) & (guesses == predicted)))))
    return rows, confusion, support


def hard_scores(y, pred):
    labels, support = np.unique(y, return_counts=True)
    hits = np.array([np.count_nonzero((y == c) & (pred == c)) for c in labels])
    guesses = np.array([np.count_nonzero(pred == c) for c in labels])
    return dict(accuracy=float(np.mean(y == pred)), f1_macro=float(np.mean(2*hits/(support+guesses))),
                balanced_accuracy=float(np.mean(hits/support)))


def main():
    ids, y, _, assignment, splits = cohort()
    folds = assignment.fold.to_numpy()
    features = align(pd.read_csv(AUDIT/'sensor_quality_by_participant.csv', float_precision='round_trip'), ids)
    frame = sources(ids, y, folds).assign(group=y)
    assert features.group.eq(y).all() and features[frame.columns[:-1]].equals(frame.drop(columns='group'))
    assert frame.loc[frame.group.eq(0), 'id_city'].nunique() == 1
    quality = features[QUALITY].to_numpy()
    metrics, confusion, support, states = [], [], [], {}
    with threadpool_limits(limits=1):
        for name in NAMES:
            blocks = [quality]*6 if name == 'quality' else heldout_blocks(name, ids, splits)
            paths = [LOCAL/f'probe_validation_{name}.{suffix}' for suffix in ('json', 'pkl')]
            digests = [sha(AUDIT/'sensor_quality_by_participant.csv'), sha(AUDIT/'audit_cohort.csv'),
                       sha(__file__), sha(OUT.parent/'cv/fold_assignments.csv')]
            if blocks is None:
                states[name] = 'pending_six_completed_encoders'
                metrics.append(dict(representation=name, status=states[name], fold='pooled'))
                continue
            if name != 'quality':
                digests.extend(sha(LOCAL/'fits'/name/f'fold{fold}'/'embeddings.npz') for fold in range(6))
            record = json.loads(paths[0].read_text()) if paths[0].is_file() else {}
            if paths[1].is_file() and record.get('inputs') == digests and record.get('artifact') == sha(paths[1]):
                m, c, s = pd.read_pickle(paths[1])
            else:
                m, c, s = [], [], []
                for target, group in TASKS:
                    a, b, d = fit_scope(frame, folds, blocks, target, group, name)
                    m.extend(a); c.extend(b); s.extend(d)
                temp = paths[1].with_suffix('.tmp')
                pd.to_pickle((m, c, s), temp)
                temp.replace(paths[1])
                write(paths[0], dict(inputs=digests, artifact=sha(paths[1])))
            metrics.extend(m); confusion.extend(c); support.extend(s)
            states[name] = 'complete'
            print('SOURCE PROBE VALIDATED', name, flush=True)
    csv(OUT/'SOURCE_PROBE_VALIDATION.csv', metrics)
    csv(OUT/'SOURCE_PROBE_CONFUSION.csv', confusion)
    csv(OUT/'SOURCE_PROBE_SUPPORT.csv', support)
    write(LOCAL/'phase2_probe_status.json', states)


if __name__ == '__main__':
    main()
