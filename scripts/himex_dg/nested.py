"""Nested evaluation with private, atomic fold checkpoints and inner-only selection."""
from collections import defaultdict
import hashlib
import json

from common import LOCAL, OUT, ROOT, csv, inputs, measures, np, paired, pd, workbook, write
from shortcut_audit.core import align, sha
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import f1_score, roc_auc_score

THRESHOLDS = [.5, .45, .55, .4, .6, .35, .65, .3, .7]


def family(name, level):
    if name == 'LightGBM':
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=[200,100,300][level], num_leaves=[15,7,15][level],
                              learning_rate=.05, n_jobs=4, random_state=42, verbosity=-1)
    if name == 'CatBoost':
        from catboost import CatBoostClassifier
        return CatBoostClassifier(iterations=[250,150,350][level], depth=[4,3,5][level], learning_rate=.05,
                                  thread_count=4, random_seed=42, verbose=False, allow_writing_files=False)
    if name == 'SVM':
        from sklearn.svm import SVC
        return SVC(C=[1,.25,4][level], probability=True, random_state=42)
    if name == 'ElasticNet':
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(penalty='elasticnet', solver='saga', C=[.1,.025,.5][level],
                                  l1_ratio=[.5,.2,.8][level], max_iter=6000, random_state=42)
    if name == 'EBM':
        from interpret.glassbox import ExplainableBoostingClassifier
        return ExplainableBoostingClassifier(interactions=0, max_bins=32, max_rounds=[250,500,900][level],
                                             outer_bags=4, n_jobs=2, random_state=42)
    import torch
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(4)
    if name == 'TabPFN':
        from tabpfn import TabPFNClassifier
        return TabPFNClassifier(n_estimators=2, device=device, model_path=LOCAL/'models/tabpfn-v2-classifier.ckpt', random_state=42)
    if name == 'TabICL':
        from tabicl import TabICLClassifier
        return TabICLClassifier(n_estimators=2, device=device, model_path=LOCAL/'models/tabicl-classifier-v2-20260212.ckpt', random_state=42)
    raise ValueError(name)


def candidates(names, phase):
    for name in names:
        foundation = name in ('TabPFN','TabICL')
        caps = [48,96] if foundation else [32,96] if name=='EBM' else [32,128,None]
        if phase!='P1':
            caps = [48,128]
        for level in range(1 if foundation else 3 if phase=='P1' else 2):
            for cap in caps:
                yield name,level,cap


def predict(matrix, train_y, spec):
    train_x, test_x = matrix
    name, level, cap = spec
    from sklearn.pipeline import make_pipeline
    steps = [SimpleImputer(strategy='median'), VarianceThreshold(), StandardScaler()]
    if cap is not None and cap < train_x.shape[1]:
        steps.append(SelectKBest(f_classif, k=cap))
    if name in ('TabPFN','TabICL'):
        (LOCAL/'models').mkdir(parents=True, exist_ok=True)
    pipe = make_pipeline(*steps, family(name, level))
    pipe.fit(train_x, train_y)
    p = pipe.predict_proba(test_x)[:, 1]
    assert np.isfinite(p).all() and np.all((0<=p)&(p<=1))
    return p


def rank(row):
    return row['inner_f1'], row['inner_auc'], -abs(row['threshold']-.5)


def search(matrix, data, phase, reps, classifiers):
    ids, y, folds = (data[key] for key in ('ids','y','fold'))
    import inspect
    paths = {__file__, inspect.getsourcefile(matrix), ROOT/'data/derived/kinematic.npz', ROOT/'results/cv/fold_assignments.csv'}
    if phase in ('P2','P3','P4'):
        paths.add(ROOT/'scripts/himex_dg/representations.py')
    if phase=='P4':
        paths.add(ROOT/'scripts/himex_dg/residuals.py')
    weights = {path.name: sha(path) for path in (LOCAL/'models').glob('*.ckpt')} if phase=='P1' else {}
    if phase=='P1':
        assert len(weights)==2
    stamp = hashlib.sha256(''.join(sha(path) for path in sorted(paths,key=str)).encode()).hexdigest()
    # A phase's own model config and content-addressed train/validation arrays are recorded per run.
    protocol = dict(seed=42, inner='StratifiedKFold(3, shuffle=True, random_state=420+outer_fold)',
                    thresholds=THRESHOLDS, classifiers=classifiers, representations=reps, code_hash=stamp,
                    weights=weights, candidates=list(candidates(classifiers,phase)))
    out, private = OUT/phase, LOCAL/phase
    out.mkdir(parents=True, exist_ok=True)
    write(out/'CONFIG.json', protocol)
    results, selected, trials = [], [], []
    for fold in range(6):
        train = np.flatnonzero(folds!=fold)
        test = np.flatnonzero(folds==fold)
        inner = [(train[a],train[b]) for a,b in StratifiedKFold(3, shuffle=True, random_state=420+fold).split(train,y[train])]
        assert len(np.unique(np.concatenate([b for _,b in inner])))==len(train)
        winners = {}
        fold_predictions = {}
        for rep in reps:
            matrices = [matrix(rep,a,b) for a,b in inner]
            actual = matrix(rep,train,test)
            for spec in candidates(classifiers,phase):
                key = f'{rep}-{spec[0]}-{spec[1]}-{spec[2]}'
                path = private/'trials'/str(fold)/f'{key}.json'
                if path.is_file():
                    record = json.loads(path.read_text(encoding='utf8'))
                    assert record['code_hash']==stamp, path
                else:
                    inner_score = np.concatenate([predict(x,y[a],spec) for x,(a,_) in zip(matrices,inner)])
                    truth = y[np.concatenate([b for _,b in inner])]
                    threshold, score = max(((t,f1_score(truth,inner_score>t,average='macro')) for t in THRESHOLDS),key=lambda row:row[1])
                    record = dict(rep=rep, classifier=spec[0], level=spec[1], cap=spec[2], threshold=threshold,
                                  inner_f1=score, inner_auc=roc_auc_score(truth,inner_score), fold=fold, code_hash=stamp)
                    write(path,record)
                trials.append(record)
                key = spec[0] if phase=='P1' else rep
                if key not in winners or rank(record)>rank(winners[key]):
                    winners[key] = record
            for key, winner in winners.items():
                if winner['rep']!=rep or key in fold_predictions:
                    continue
                fold_predictions[key] = (winner, actual)
        best = max(winners.values(),key=rank)
        fold_predictions['inner_selected'] = (best,matrix(best['rep'],train,test))
        for key, (winner, actual) in fold_predictions.items():
            assert winner==winners.get(key,best)
            path=private/'oof'/str(fold)/f'{key}.json'
            if path.is_file():
                saved=json.loads(path.read_text(encoding='utf8'))
                assert saved['configuration']==winner and saved['ids']==ids[test].tolist()
                p=np.array(saved['p'])
            else:
                spec = winner['classifier'],winner['level'],winner['cap']
                p = predict(actual,y[train],spec)
                write(path,dict(configuration=winner, ids=ids[test].tolist(), p=p.tolist()))
            results.append(pd.DataFrame(dict(model=key,participant_id=ids[test],fold=fold,label=y[test],p=p,hard=p>winner['threshold'])))
            selected.append(dict(model=key,**winner))
        print(phase, 'finished outer fold', fold, flush=True)
        write(out/'RUN_STATUS.json',dict(status='PARTIAL',folds=fold+1,n=43*(fold+1)))
    summarize(phase,data,pd.concat(results),selected,trials)


def summarize(phase,data,frame,selected,trials):
    out = OUT/phase
    data_source = align(pd.read_csv(ROOT/'results/data_audit_v3/audit_cohort.csv'),data['ids'])
    metrics, fold_metrics, deltas, complement, source = [], [], [], [], []
    base = data['baseline'].probability.to_numpy()
    y, folds = data['y'], data['fold']
    for name, part in frame.groupby('model'):
        part = align(part,data['ids'])
        np.testing.assert_array_equal(part.label,y)
        np.testing.assert_array_equal(part.fold,folds)
        p, hard = part.p.to_numpy(), part.hard.to_numpy()
        metrics.append(dict(model=name,n=len(y),**measures(y,p,hard)))
        for fold in range(6):
            mask=folds==fold
            fold_metrics.append(dict(model=name,fold=fold,**measures(y[mask],p[mask],hard[mask])))
        deltas.extend(dict(model=name,**row) for row in paired(y,folds,p,hard,base,base>.5))
        wrong = (base>.5)!=y
        complement.append(dict(model=name,corrected=int((wrong&(hard==y)).sum()),
                               regressed=int((~wrong&(hard!=y)).sum()),both_wrong=int((wrong&(hard!=y)).sum())))
        for field in ['id_city','id_school_ppp']:
            mixed = data_source.groupby(field).label.transform('nunique').eq(2).to_numpy()
            groups = [x.index.to_numpy() for _,x in data_source.groupby(field) if x.label.nunique()==2]
            weights = [(y[ix]==0).sum()*(y[ix]==1).sum() for ix in groups]
            conditional_auc = np.average([roc_auc_score(y[ix],p[ix]) for ix in groups],weights=weights)
            source.append(dict(model=name,source=field,n=int(mixed.sum()),within_source_auc=conditional_auc,
                               **measures(y[mixed],p[mixed],hard[mixed])))
    csv(LOCAL/phase/'oof_all.csv',frame)
    sheets = {key:pd.DataFrame(values) for key,values in dict(OOF=metrics,Folds=fold_metrics,Paired_CI=deltas,
              Complementarity=complement,Source_audit=source,Selections=selected,Inner_trials=trials).items()}
    if phase=='P4':
        names=['Kinematic','Geometry','Hierarchical','CrossTask']
        full=align(frame[frame.model.eq('+'.join(names))],data['ids'])
        contributions=[]
        for name in names:
            without=align(frame[frame.model.eq('+'.join(item for item in names if item!=name))],data['ids'])
            contributions.extend(dict(component=name,**row) for row in paired(
                y,folds,full.p.to_numpy(),full.hard.to_numpy(),without.p.to_numpy(),without.hard.to_numpy()))
        sheets['Full_minus_ablation']=pd.DataFrame(contributions)
    for key, value in sheets.items():
        csv(out/f'{key}.csv',value)
    workbook(out/f'{phase}.xlsx',sheets)
    from plot_report import report
    report(phase,sheets)
    write(out/'RUN_STATUS.json',dict(status='COMPLETED',folds=6,n=258))
