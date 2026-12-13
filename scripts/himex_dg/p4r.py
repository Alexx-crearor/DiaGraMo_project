"""Baseline-preserving ablations, inner-only selection and calibrated stacking."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json
from pathlib import Path

from scipy.special import logit
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from common import LOCAL, OUT, ROOT, csv, inputs, measures, np, paired, pd, workbook, write
from representations import read_matrix
from residuals import cross_task, task_pairs
from shortcut_audit.core import align, baseline_modules, sha, signature

PRIVATE = LOCAL/'P4-R'
PUBLIC = OUT/'P4-R'
BLOCKS = ('G','H','R')
SUBSETS = tuple(c for n in range(4) for c in combinations(BLOCKS,n))
CAPS = (16,48,128)
SEED = 42003  # Match the Phase 3 source-null draws for the historical model.
REPS = 39
CTX = None


def load():
    global CTX
    if CTX is not None:
        return CTX
    data=inputs()
    geo,motor=read_matrix(data,'P2'),read_matrix(data,'P3')
    blocks={'G':np.column_stack([geo['GeoTime'],geo['GeoArc']]),'H':motor['Hierarchical']}
    pairs=task_pairs(motor['Adaptation'],data['schema']['tasks'])
    evaluate,_=baseline_modules()
    params=json.loads((ROOT/'results/cv/settings.json').read_text())['classifiers']['LightGBM']
    assert evaluate.classifiers(42)['LightGBM'].get_params()==params
    sources=align(pd.read_csv(ROOT/'results/data_audit_v3/audit_cohort.csv'),data['ids'])
    np.testing.assert_array_equal(sources.label,data['y'])
    np.testing.assert_array_equal(sources.fold,data['fold'])
    paths=[Path(__file__),Path(__file__).with_name('residuals.py'), ROOT/'scripts/evaluate.py',
           ROOT/'data/derived/kinematic.npz', ROOT/'results/cv/fold_assignments.csv',
           ROOT/'results/cv/settings.json', ROOT/'results/data_audit_v3/audit_cohort.csv']
    for phase in ('P2','P3'):
        paths.extend(LOCAL/f'{phase}_cache'/f'{pid}.npz' for pid in data['ids'])
    stamp=signature([sha(p) for p in paths])
    CTX=data,blocks,pairs,evaluate,params,sources,stamp
    return CTX


def name(subset):
    return '+'.join(('K',*subset))


def split_data(train,test,y):
    data,blocks,pairs,*_=load()
    assert not np.intersect1d(train,test).size
    result={key:(block[train],block[test]) for key,block in blocks.items()}
    result['R']=cross_task(pairs,y,train,test)
    result['K']=(data['X'][train],data['X'][test])
    return result


def predict(matrices,subset,y,cap=None,include_k=True):
    _,_,_,evaluate,*_=load()
    keys=(('K',) if include_k else ())+tuple(subset)
    parts=[]
    for key in keys:
        a,b=matrices[key]
        if key!='K' and cap is not None and cap<a.shape[1]:
            selector=SelectKBest(f_classif,k=cap).fit(a,y)
            a,b=selector.transform(a),selector.transform(b)
        parts.append((a,b))
    train,test=(np.column_stack(arrays) for arrays in zip(*parts))
    if include_k:
        np.testing.assert_array_equal(train[:,:1036],matrices['K'][0])
    pipe=evaluate.build_pipeline('LightGBM',evaluate.classifiers(42)['LightGBM'])
    pipe.fit(train,y)
    return pipe.predict_proba(test)[:,1]


def evaluate_fold(fold):
    data,*_,stamp=load()
    y,folds=data['y'],data['fold']
    train,test=np.flatnonzero(folds!=fold),np.flatnonzero(folds==fold)
    path=PRIVATE/'folds'/f'{fold}.json'
    if path.exists():
        saved=json.loads(path.read_text())
        assert saved['stamp']==stamp and saved['ids']==data['ids'][test].tolist()
        return saved
    inner=[(train[a],train[b]) for a,b in StratifiedKFold(3,shuffle=True,random_state=420+fold).split(train,y[train])]
    np.testing.assert_array_equal(np.sort(np.concatenate([b for _,b in inner])),train)
    inner_matrices=[split_data(a,b,y) for a,b in inner]
    outer=split_data(train,test,y)
    outer_experts={key:predict(outer,(key,),y[train],include_k=False) for key in BLOCKS}
    base_outer=predict(outer,(),y[train])
    np.testing.assert_allclose(base_outer,data['baseline'].probability.to_numpy()[test],atol=1e-12,rtol=0)
    base_inner=np.concatenate([predict(m,(),y[a]) for m,(a,_) in zip(inner_matrices,inner)])
    target=y[np.concatenate([b for _,b in inner])]
    predictions={'K':base_outer}
    trials=[]

    def record(subset,cap,p):
        entry=dict(fold=fold,model=name(subset),cap=cap,inner_f1=f1_score(target,p>.5,average='macro'),
                   inner_auc=roc_auc_score(target,p))
        trials.append(entry)
        return entry

    def rank(entry):
        return entry['inner_f1'],entry['inner_auc']

    selections=[record((),None,base_inner)]
    for subset in SUBSETS[1:]:
        key=name(subset)
        predictions[key]=predict(outer,subset,y[train])
        options=[]
        for cap in CAPS:
            p=np.concatenate([predict(m,subset,y[a],cap) for m,(a,_) in zip(inner_matrices,inner)])
            options.append(record(subset,cap,p))
        best=max(options,key=rank)
        selections.append(best)
        predictions['Select:'+key]=predict(outer,subset,y[train],best['cap'])
    choice=max(selections,key=rank)
    predictions['Inner-selected']=predictions['Select:'+choice['model']] if choice['cap'] is not None else base_outer
    inner_experts=[base_inner]
    for key in BLOCKS:
        inner_experts.append(np.concatenate([predict(m,(key,),y[a],include_k=False) for m,(a,_) in zip(inner_matrices,inner)]))
        predictions['Expert:'+key]=outer_experts[key]
    inner_logits=logit(np.clip(np.column_stack(inner_experts),1e-6,1-1e-6))
    outer_logits=logit(np.clip(np.column_stack([base_outer,*outer_experts.values()]),1e-6,1-1e-6))
    stack_rows=[]
    for key,width in [('K-Platt',1),('Calibrated stack',4)]:
        model=LogisticRegression(C=1,solver='lbfgs',max_iter=2000,random_state=42)
        model.fit(inner_logits[:,:width],target)
        predictions[key]=model.predict_proba(outer_logits[:,:width])[:,1]
        stack_rows.extend(dict(fold=fold,model=key,term=label,value=float(value)) for label,value in
                          zip(('intercept','K',*BLOCKS),[model.intercept_[0],*model.coef_[0]]))
    result=dict(stamp=stamp, fold=fold, ids=data['ids'][test].tolist(), trials=trials, selections=selections,
                choice=choice, stack=stack_rows, predictions={key:p.tolist() for key,p in predictions.items()})
    write(path,result)
    print('Main outer fold',fold,'completed',flush=True)
    return result


def permute(job):
    field,number=job
    data,*_,sources,stamp=load()
    path=PRIVATE/'null'/field/f'{number:03}.json'
    if path.exists():
        result=json.loads(path.read_text())
        assert result['stamp']==stamp
        return result['rows']
    y,folds=data['y'],data['fold']
    source=sources[field].fillna('<missing>').to_numpy(str)
    field_index=['id_city','id_school_ppp'].index(field)
    rng=np.random.default_rng(np.random.SeedSequence([SEED,field_index,number]))
    labels=y.copy()
    # Include pure cells in the RNG stream to reproduce the earlier audit.
    for key in np.unique(source):
        for fold in range(6):
            cell=np.flatnonzero((source==key)&(folds==fold))
            if len(cell):
                labels[cell]=rng.permutation(y[cell])
    scores={name(s):np.empty(len(y)) for s in SUBSETS}
    for fold in range(6):
        train,test=np.flatnonzero(folds!=fold),np.flatnonzero(folds==fold)
        matrices=split_data(train,test,labels)
        for subset in SUBSETS:
            scores[name(subset)][test]=predict(matrices,subset,labels[train])
    base=measures(labels,scores['K'],scores['K']>.5)
    rows=[]
    for key,p in scores.items():
        result=measures(labels,p,p>.5)
        rows.extend(dict(source=field,replicate=number,model=key,metric=metric,value=result[metric],
                         delta=result[metric]-base[metric]) for metric in ('f1_macro','auc'))
    write(path,dict(stamp=stamp,rows=rows))
    return rows


def main(workers):
    from p4r_report import report
    data,blocks,pairs,_,params,sources,stamp=load()
    PUBLIC.mkdir(parents=True,exist_ok=True)
    write(PUBLIC/'CONFIG.json',dict(stamp=stamp, model=params, seed=42, threshold=.5,
                                  fixed=[name(s) for s in SUBSETS], caps_per_new_block=CAPS,
                                  inner_seed='420+outer_fold', source_seed=SEED, permutations_per_source=REPS,
                                  kinematic_columns=1036, geometry_columns=blocks['G'].shape[1],
                                  hierarchical_columns=blocks['H'].shape[1],cross_task_pairs=len(pairs),
                                  base_commit='42507b1'))
    results=[evaluate_fold(fold) for fold in range(6)]
    write(PUBLIC/'RUN_STATUS.json',dict(status='PARTIAL',folds=6,n=258,stage='source_null'))
    null=[]
    jobs=[(field,i) for field in ('id_city','id_school_ppp') for i in range(REPS)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,rows in enumerate(pool.map(permute,jobs),1):
            null.extend(rows)
            if i%10==0 or i==len(jobs):
                print('Source null',i,'/',len(jobs),flush=True)
    report(data,sources,results,pd.DataFrame(null),SUBSETS,name,PUBLIC,PRIVATE)
    write(PUBLIC/'RUN_STATUS.json',dict(status='COMPLETED',folds=6,n=258,stage='verified_outputs'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=3)
    main(parser.parse_args().workers)
