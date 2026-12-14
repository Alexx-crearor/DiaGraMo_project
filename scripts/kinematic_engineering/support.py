"""Fixed cohort, historical preprocessing and aggregate engineering artifacts."""
from functools import lru_cache
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
RESULT=ROOT/'results/kinematic_engineering'
PRIVATE=ROOT/'data/derived/kinematic_engineering'
sys.path.insert(0,str(ROOT/'scripts/himex_dg'))
sys.path.append(str(PRIVATE/'deps'))

from common import csv, inputs, measures, np, paired, pd, workbook, write
from shortcut_audit.core import align, baseline_modules, sha, signature
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score


@lru_cache(maxsize=1)
def cohort():
    data=inputs()
    src=align(pd.read_csv(ROOT/'results/data_audit_v3/audit_cohort.csv'),data['ids'])
    np.testing.assert_array_equal(src.label,data['y'])
    np.testing.assert_array_equal(src.fold,data['fold'])
    return data,src


@lru_cache(maxsize=1)
def evaluate():
    return baseline_modules()[0]


def estimator(family='LightGBM',params=None,seed=42):
    if family=='CatBoost':
        from catboost import CatBoostClassifier
        model=CatBoostClassifier(iterations=250,depth=4,learning_rate=.05,thread_count=4,random_seed=seed,
                                 verbose=False,allow_writing_files=False)
    else:
        model=evaluate().classifiers(seed)[family]
    return model.set_params(**(params or {}))


def groups(fold):
    data,_=cohort()
    y,folds=data['y'],data['fold']
    train,test=np.flatnonzero(folds!=fold),np.flatnonzero(folds==fold)
    inner=[(train[a],train[b]) for a,b in StratifiedKFold(3,shuffle=True,random_state=420+fold).split(train,y[train])]
    np.testing.assert_array_equal(np.sort(np.concatenate([b for _,b in inner])),train)
    return train,test,inner


def fit(x,y,a,b,family='LightGBM',params=None,seed=42):
    assert not np.intersect1d(a,b).size and np.unique(y[a]).size==2
    model=evaluate().build_pipeline(family,estimator(family,params,seed))
    model.fit(x[a],y[a])
    return model.predict_proba(x[b])[:,1]


def scores(y,p):
    result=measures(y,p,p>.5)
    loss=float(-np.mean(y*np.log(np.clip(p,1e-12,1))+(1-y)*np.log(np.clip(1-p,1e-12,1))))
    return dict(**result,brier=float(np.mean((p-y)**2)),log_loss=loss)


def export(phase,models,extra):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    data,src=cohort(); out=RESULT/phase
    out.mkdir(parents=True,exist_ok=True)
    y,folds,ids,base=data['y'],data['fold'],data['ids'],data['baseline'].probability.to_numpy()
    metrics,ci,errors,source,rows=[],[],[],[],[]
    for key,p in models.items():
        assert p.shape==y.shape and np.isfinite(p).all() and ((0<=p)&(p<=1)).all()
        metrics.append(dict(model=key,n=len(y),**scores(y,p)))
        ci.extend(dict(model=key,**r) for r in paired(y,folds,p,p>.5,base,base>.5))
        wrong=(base>.5)!=y; new=(p>.5)!=y
        errors.append(dict(model=key,corrected=int((wrong&~new).sum()),regressed=int((~wrong&new).sum()),both_wrong=int((wrong&new).sum())))
        for field in ['id_city','id_school_ppp']:
            blocks=[g.index.to_numpy() for _,g in src.groupby(field) if g.label.nunique()==2]
            n=np.concatenate(blocks)
            w=[(y[b]==1).sum()*(y[b]==0).sum() for b in blocks]
            auc=np.average([roc_auc_score(y[b],p[b]) for b in blocks],weights=w)
            source.append(dict(model=key,scope=field,n=len(n),n1=int(y[n].sum()),within_source_auc=auc,**scores(y[n],p[n])))
        rows.append(pd.DataFrame(dict(model=key,participant_id=ids,label=y,fold=folds,probability=p)))
    csv(PRIVATE/phase/'oof.csv',pd.concat(rows))
    sheets={key:pd.DataFrame(values) for key,values in dict(OOF=metrics,Paired_CI=ci,Complementarity=errors,Source_audit=source,**extra).items()}
    for key,values in sheets.items(): csv(out/f'{key}.csv',values)
    workbook(out/f'{phase}.xlsx',sheets)
    plot=sheets['OOF'].sort_values('f1_macro').tail(14)
    fig,ax=plt.subplots(figsize=(8,max(3.4,.32*len(plot)+1.5)),layout='constrained')
    ax.barh(plot.model,100*plot.f1_macro,color='#246681')
    ax.axvline(84.7163,ls='--',color='#843f2a',label='Historical LightGBM')
    ax.set(xlim=(0,100),xlabel='Macro-F1 OOF (%)'); ax.legend()
    fig.savefig(out/'oof.png',dpi=170); plt.close(fig)
    return sheets


def fold_results(phase,calculate):
    data,_=cohort()
    code_files=[Path(__file__),Path(__file__).with_name('diagnostics.py' if phase=='E0' else 'engineering.py')]
    stamp=signature([sha(path) for path in code_files]+[sha(ROOT/'data/derived/kinematic.npz'),
                     sha(ROOT/'results/cv/fold_assignments.csv')])
    predictions,rows={},{}
    for fold in range(6):
        _,test,_=groups(fold)
        path=PRIVATE/phase/'folds'/f'{fold}.json'
        import json
        if path.is_file():
            record=json.loads(path.read_text())
            assert record['stamp']==stamp and record['test']==test.tolist(),path
        else:
            p,extra=calculate(fold)
            record=dict(stamp=stamp,test=test.tolist(),p={key:np.asarray(v).tolist() for key,v in p.items()},extra=extra)
            write(path,record)
        for key,value in record['p'].items():
            predictions.setdefault(key,np.full(len(data['y']),np.nan))[test]=value
        for key,value in record['extra'].items(): rows.setdefault(key,[]).extend(value)
        print(phase,'outer fold',fold,'complete',flush=True)
    return predictions,rows
