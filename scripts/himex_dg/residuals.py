"""Cross-task differences and reference residuals isolated to training controls."""
from common import np
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def task_pairs(adaptation, tasks):
    by_task = dict(zip(tasks, np.moveaxis(adaptation, 1, 0)))
    pairs=[]
    for task in ('small-spiral','lower-loops','combined-loops'):
        pairs.append((by_task[f'{task}-precise'],by_task[f'{task}-fast']))
    pairs.append((by_task['big-spiral-fast'],by_task['small-spiral-fast']))
    controls = np.mean([by_task[name] for name in ('small-spiral-precise','lower-loops-precise',
                                                   'combined-loops-precise','saw-fast','rainbow-fast')],axis=0)
    pairs.extend((controls,by_task[task]) for task in ('copy','dictation'))
    return pairs


def reference(x, target, y, fit, predict):
    controls = fit[y[fit]==0]
    assert len(controls)>=10 and not np.intersect1d(fit,predict).size
    ridge=make_pipeline(StandardScaler(),Ridge(alpha=10.))
    ridge.fit(x[controls],target[controls])
    return target[predict]-ridge.predict(x[predict])


def cross_task(pairs,y,train,test):
    assert not np.intersect1d(train,test).size
    cross=list(StratifiedKFold(3,shuffle=True,random_state=2031).split(train,y[train]))
    train_features,test_features=[],[]
    for raw_x,raw_target in pairs:
        x,target=np.log1p(np.maximum(raw_x,0)),np.log1p(np.maximum(raw_target,0))
        # The final channel is pressure-speed correlation, which is signed.
        x[:,-1]=raw_x[:,-1]
        target[:,-1]=raw_target[:,-1]
        ratio=target[:,:-1]-x[:,:-1]
        differences=raw_target-raw_x
        res=np.empty_like(target[train])
        for fit,held in cross:
            res[held]=reference(x,target,y,train[fit],train[held])
        train_features.extend([differences[train],ratio[train],res])
        test_features.extend([differences[test],ratio[test],reference(x,target,y,train,test)])
    return np.column_stack(train_features),np.column_stack(test_features)


def conditional_null(data, block, pairs):
    """Re-fit one prespecified P4 diagnostic under source-by-fold label permutations."""
    import json
    from pathlib import Path

    from common import LOCAL, OUT, ROOT, csv, measures, pd, write
    from nested import predict
    from shortcut_audit.core import align, sha, signature

    ids, y, folds = (data[key] for key in ('ids','y','fold'))
    cohort_path = ROOT/'results/data_audit_v3/audit_cohort.csv'
    source = align(pd.read_csv(cohort_path), ids)
    np.testing.assert_array_equal(source.label,y)
    spec=('LightGBM',1,48)
    stamp = signature([sha(cohort_path),sha(Path(__file__)),sha(Path(__file__).with_name('nested.py')),
                       sha(Path(__file__).with_name('representations.py')),
                       np.asarray(block).shape,sha(ROOT/'data/derived/kinematic.npz'),
                       sha(ROOT/'results/cv/fold_assignments.csv')])

    def assess(labels):
        p=np.empty(len(labels))
        for fold in range(6):
            train,test=np.flatnonzero(folds!=fold),np.flatnonzero(folds==fold)
            a,b=cross_task(pairs,labels,train,test)
            p[test]=predict((np.column_stack([block[train],a]),np.column_stack([block[test],b])),labels[train],spec)
        return measures(labels,p,p>.5)

    observed=assess(y)
    rows,summary=[],[]
    for field_index,field in enumerate(('id_city','id_school_ppp')):
        values=source[field].fillna('<missing>').to_numpy()
        groups=[np.flatnonzero((values==key)&(folds==fold)) for key in np.unique(values) for fold in range(6)]
        mixed=[group for group in groups if np.unique(y[group]).size==2]
        ledger=[]
        for i in range(39):
            path=LOCAL/'P4/conditional_null'/field/f'{i:02}.json'
            if path.exists():
                saved=json.loads(path.read_text(encoding='utf8'))
                assert saved['signature']==stamp
                scores=saved['scores']
            else:
                rng=np.random.default_rng(np.random.SeedSequence([42004,field_index,i]))
                labels=y.copy()
                for index in mixed:
                    labels[index]=rng.permutation(labels[index])
                scores=assess(labels)
                write(path,dict(signature=stamp,scores=scores))
            ledger.append(dict(source=field,replicate=i,**scores))
            if (i+1)%10==0:
                print('P4 conditional null',field,i+1,'/ 39',flush=True)
        rows.extend(ledger)
        for key in ('f1_macro','auc'):
            null=np.array([row[key] for row in ledger])
            lo,med,hi=np.quantile(null,[.025,.5,.975])
            summary.append(dict(source=field,metric=key,observed=observed[key],mixed_cells=len(mixed),
                                exchangeable_n=sum(map(len,mixed)),q025=lo,q50=med,q975=hi,
                                upper_p=(1+(null>=observed[key]-1e-12).sum())/40))
    csv(OUT/'P4/Conditional_null.csv',rows)
    csv(OUT/'P4/Conditional_summary.csv',summary)
