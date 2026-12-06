"""Conditional randomization of labels within fixed source-by-fold cells."""
from concurrent.futures import ThreadPoolExecutor
import json
from math import comb, log10

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from p3_common import AUDIT, LOCAL, OUT, ROOT, cohort, csv, sha, sources, write
from shortcut_audit.core import align, baseline_modules, metrics, signature

REPLICATES = 99
SEED = 42003
FIELDS = ['id_city', 'id_school_ppp']
SCOPES = ['all', 'mixed_sources', 'within_source_pairs']


def blocks(source, folds):
    return [np.flatnonzero((source == group) & (folds == fold))
            for group in np.unique(source) for fold in range(6) if np.any((source == group) & (folds == fold))]


def shuffled(y, partition, field_index, i):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, field_index, i]))
    result = y.copy()
    for cell in partition:
        result[cell] = rng.permutation(y[cell])
    return result


def measure(y, p, source):
    rows = [dict(scope='all', n=len(y), **metrics(y, p>.5, p))]
    mixed = [np.flatnonzero(source == group) for group in np.unique(source)]
    mixed = [ind for ind in mixed if len(np.unique(y[ind])) == 2]
    supported = np.concatenate(mixed)
    rows.append(dict(scope='mixed_sources', n=len(supported), **metrics(y[supported], p[supported]>.5, p[supported])))
    weights = [(y[ind] == 1).sum()*(y[ind] == 0).sum() for ind in mixed]
    rows.append(dict(scope='within_source_pairs', n=len(supported),
                     auc=float(np.average([roc_auc_score(y[ind], p[ind]) for ind in mixed], weights=weights))))
    return rows


def main():
    ids, y, _, assignments, splits = cohort()
    with np.load(ROOT/'data/derived/kinematic.npz') as data:
        np.testing.assert_array_equal(data['ids'], ids)
        np.testing.assert_array_equal(data['y'], y)
        x = data['X']
    assert x.shape == (258,1036) and np.isfinite(x).all()
    folds = assignments.fold.to_numpy()
    src = sources(ids,y,folds)
    evaluate, _ = baseline_modules()
    params = json.loads((ROOT/'results/cv/settings.json').read_text())['classifiers']['LightGBM']
    estimator = evaluate.classifiers(42)['LightGBM']
    assert estimator.get_params() == params
    oof_path = ROOT/'results/cv/kinematic__LightGBM.oof.csv'
    original = align(pd.read_csv(oof_path),ids)
    np.testing.assert_array_equal(original.label,y)
    np.testing.assert_array_equal(original.fold,folds)
    old_source = align(pd.read_csv(AUDIT/'metadata_shortcut_control.csv').query('control == "id_city"'),ids)
    assert old_source.label.eq(y).all()
    signature_value = signature([sha(path) for path in [__file__, oof_path, ROOT/'results/cv/settings.json',
                              ROOT/'results/cv/fold_assignments.csv', ROOT/'data/derived/kinematic.npz',
                              ROOT/'scripts/evaluate.py', AUDIT/'audit_cohort.csv']])
    parts = []
    for train, test in splits:
        pipe = evaluate.build_pipeline('LightGBM',estimator)
        pre = pipe[:-1].fit(x[train])
        parts.append((train,test,pre.transform(x[train]),pre.transform(x[test])))

    def predict(label, pool):
        def fold(item):
            train,test,xtr,xte = item
            # Preprocessors have no y-dependent steps and were fit on this Train fold.
            model = evaluate.classifiers(42)['LightGBM']
            model.fit(xtr,label[train])
            return test,model.predict_proba(xte)[:,1]
        p = np.empty(len(y))
        for index, score in pool.map(fold,parts):
            p[index] = score
        return p

    rows, specs, observed, summaries = [], [], [], []
    with ThreadPoolExecutor(max_workers=3) as pool:
        replay = predict(y,pool)
        np.testing.assert_allclose(replay,original.probability,rtol=0,atol=1e-12)
        for j, field in enumerate(FIELDS):
            source = src[field].fillna('<missing>').to_numpy(str)
            partition = blocks(source,folds)
            exchangeable = [cell for cell in partition if len(np.unique(y[cell])) == 2]
            mixed_sources = sum(len(np.unique(y[source == code])) == 2 for code in np.unique(source))
            support = sum(log10(comb(len(cell),int(y[cell].sum()))) for cell in exchangeable)
            specs.append(dict(condition=field, participants=len(y), sources=len(np.unique(source)), mixed_sources=mixed_sources,
                              mixed_cells=len(exchangeable), exchangeable_participants=sum(map(len,exchangeable)),
                              log10_distinct_permutations=support))
            seen = []
            for i in range(REPLICATES):
                mark = LOCAL/'permutation'/field/f'{i:03}.json'
                if mark.is_file():
                    saved = json.loads(mark.read_text())
                    assert saved['signature'] == signature_value
                    result = saved['metrics']
                else:
                    label = shuffled(y,partition,j,i)
                    assert all(label[cell].sum() == y[cell].sum() for cell in partition)
                    result = measure(label,predict(label,pool),source)
                    write(mark, dict(signature=signature_value, metrics=result))
                seen.extend(dict(condition=field, replicate=i, **record) for record in result)
                if (i+1)%10 == 0 or i+1 == REPLICATES:
                    csv(OUT/'PERMUTATION_NULL.csv', rows+seen)
                    print('PERMUTATION', field, i+1, '/', REPLICATES,flush=True)
            rows.extend(seen)
            ref = align(pd.read_csv(AUDIT/'metadata_shortcut_control.csv').query('control == @field'),ids)
            for mode,p in [('kinematic',original.probability.to_numpy()),('source_only',ref.probability.to_numpy())]:
                observed.extend(dict(condition=field, model=mode, **record) for record in measure(y,p,source))
    null = pd.DataFrame(rows)
    for point in observed:
        if point['model'] != 'kinematic':
            continue
        data = null[(null.condition == point['condition']) & (null.scope == point['scope'])]
        for metric in ['f1_macro','auc']:
            if metric not in point:
                continue
            v=data[metric].to_numpy()
            q=np.quantile(v,[.025,.5,.975])
            summaries.append(dict(condition=point['condition'],scope=point['scope'],metric=metric,n=point['n'],
                                  observed=point[metric],q025=q[0],q500=q[1],q975=q[2],
                                  upper_p=(1+np.count_nonzero(v>=point[metric]-1e-12))/(len(v)+1),replicates=len(v)))
    csv(OUT/'PERMUTATION_SUPPORT.csv',specs)
    csv(OUT/'PERMUTATION_OBSERVED.csv',observed)
    csv(OUT/'PERMUTATION_SUMMARY.csv',summaries)
    write(LOCAL/'A.json',dict(status='COMPLETED',replicates_per_condition=REPLICATES,seed=SEED,baseline_exact=True))


if __name__ == '__main__':
    main()
