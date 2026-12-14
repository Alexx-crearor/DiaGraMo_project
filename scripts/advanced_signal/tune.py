"""100-trial nested tuning for each model and outer fold with durable Optuna journals."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from shared import LOCAL, OUT, ROOT, checkpoint, cohort, estimator, evaluate, groups, np, oof, report, sha, signature, write

FAMILIES=('LightGBM','XGBoost','CatBoost')
BUDGET=100


def parameters(t,family):
    depth=t.suggest_int('depth',2,5 if family!='CatBoost' else 4)
    rounds=t.suggest_int('trees',50,150,step=10)
    rate=t.suggest_float('rate',.02,.16,log=True)
    l2=t.suggest_float('l2',.01,20,log=True)
    col=t.suggest_float('features',.16,.8)
    bag=t.suggest_float('bagging',.55,.98)
    mode=t.suggest_categorical('iteration_policy',['fixed','early_stop'])
    if family=='CatBoost':
        p=dict(iterations=rounds,depth=depth,learning_rate=rate,l2_leaf_reg=l2,rsm=col,
               bootstrap_type='Bernoulli',subsample=bag,random_strength=t.suggest_float('random_strength',.02,2,log=True),
               border_count=64,thread_count=2)
    else:
        p=dict(n_estimators=rounds,max_depth=depth,learning_rate=rate,reg_lambda=l2,colsample_bytree=col,
               subsample=bag,reg_alpha=t.suggest_float('l1',1e-4,8,log=True),n_jobs=2)
        gain=t.suggest_float('split_gain',1e-4,2,log=True)
        if family=='LightGBM':
            p.update(min_split_gain=gain,subsample_freq=1,num_leaves=min(t.suggest_int('leaves',4,20),2**depth),
                     min_child_samples=t.suggest_int('leaf_min',5,32))
        else:
            p.update(gamma=gain,min_child_weight=t.suggest_float('child_weight',.25,10,log=True),tree_method='hist',max_bin=128)
    return p,mode


def arrays(x,train,test,family):
    prep=evaluate().build_pipeline(family,estimator(family))[:-1].fit(x[train])
    return prep.transform(x[train]),prep.transform(x[test])


def stop_iteration(family,p,xy,train_y,valid_y):
    a,b=xy
    model=estimator(family,p)
    if family=='LightGBM':
        from lightgbm import early_stopping
        model.fit(a,train_y,eval_set=[(b,valid_y)],callbacks=[early_stopping(12,verbose=False)])
        return int(model.best_iteration_)
    if family=='XGBoost':
        model.set_params(early_stopping_rounds=12)
        model.fit(a,train_y,eval_set=[(b,valid_y)],verbose=False)
        return int(model.best_iteration)+1
    model.fit(a,train_y,eval_set=(b,valid_y),early_stopping_rounds=12,verbose=False)
    return int(model.get_best_iteration())+1


def fit_predict(family,p,xy,y):
    model=estimator(family,p)
    model.fit(xy[0],y)
    return model.predict_proba(xy[1])[:,1]


def worker(job):
    import optuna
    from optuna.storages import JournalStorage
    from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock

    fold,family=job
    data,_=cohort(); x,y=data['X'],data['y']; train,test,inner=groups(fold)
    files=[Path(__file__),ROOT/'data/derived/kinematic.npz',ROOT/'results/cv/fold_assignments.csv',ROOT/'scripts/evaluate.py']
    stamp=signature([sha(file) for file in files])
    key=f'{fold}-{family}'

    def calculate():
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        state=LOCAL/'A1/journals'; state.mkdir(parents=True,exist_ok=True)
        journal=str(state/f'{key}.log')
        study=optuna.create_study(study_name=f'{stamp[:16]}-{key}',direction='maximize',load_if_exists=True,
                                  storage=JournalStorage(JournalFileBackend(journal,lock_obj=JournalFileOpenLock(journal))))
        cs=optuna.trial.TrialState
        for trial in study.get_trials(states=(cs.RUNNING,)):
            study.tell(trial.number,state=cs.FAIL)
        start=len(study.get_trials(states=(cs.COMPLETE,)))
        partitions=[]
        for i,(a,b) in enumerate(inner):
            u,v=next(StratifiedShuffleSplit(n_splits=1,test_size=.2,random_state=1740+fold*3+i).split(a,y[a]))
            aa,bb=a[u],a[v]
            assert not np.intersect1d(np.r_[aa,bb],b).size
            partitions.append((a,b,arrays(x,a,b,family),aa,bb,arrays(x,aa,bb,family)))
        target=y[np.concatenate([b for _,b in inner])]
        round_key='iterations' if family=='CatBoost' else 'n_estimators'
        for slot in range(start,BUDGET):
            study.sampler=optuna.samplers.TPESampler(seed=17000+fold*1000+FAMILIES.index(family)*100+slot,n_startup_trials=12)
            def objective(t):
                p,mode=({},'historical') if slot==0 else ({round_key:[50,70,90,110,130,150][slot-1]},'fixed_probe') if slot<=6 else parameters(t,family)
                predict=[]; rounds=[]
                for a,b,xy,aa,bb,stopping in partitions:
                    fit_params=p.copy()
                    if mode=='early_stop':
                        count=stop_iteration(family,p,stopping,y[aa],y[bb]); assert count>0
                        fit_params[round_key]=count; rounds.append(count)
                    predict.extend(fit_predict(family,fit_params,xy,y[a]))
                prob=np.asarray(predict)
                for k,v in dict(slot=slot,params=p,rounds=rounds,policy=mode,auc=roc_auc_score(target,prob)).items(): t.set_user_attr(k,v)
                return f1_score(target,prob>.5,average='macro')
            study.optimize(objective,n_trials=1)
            if (slot+1)%10==0: print(key,slot+1,'/',BUDGET,flush=True)
        trials=study.get_trials(states=(cs.COMPLETE,))
        assert sorted(t.user_attrs['slot'] for t in trials)==list(range(BUDGET))
        winner=max(trials,key=lambda t:(t.value,t.user_attrs['auc'],-t.user_attrs['slot']))
        p=winner.user_attrs['params'].copy()
        if winner.user_attrs['rounds']: p[round_key]=int(np.median(winner.user_attrs['rounds']))
        scores=fit_predict(family,p,arrays(x,train,test,family),y[train])
        return dict(fold=fold,family=family,p=scores.tolist(),choice=dict(f1=winner.value,auc=winner.user_attrs['auc'],
                    slot=winner.user_attrs['slot'],parameters=json.dumps(p,sort_keys=True)),
                    trials=[dict(fold=fold,family=family,f1=t.value,auc=t.user_attrs['auc'],slot=t.user_attrs['slot'],
                                 policy=t.user_attrs['policy'],parameters=json.dumps(t.user_attrs['params'],sort_keys=True),
                                 stop_trees=json.dumps(t.user_attrs['rounds'])) for t in trials])
    return checkpoint('A1',f'folds/{key}',stamp,calculate)


def main(workers):
    out=OUT/'A1'; out.mkdir(parents=True,exist_ok=True)
    write(out/'CONFIG.json',dict(budget_per_fold_family=BUDGET,outer=6,inner=3,trees=[50,150],threshold=.5,
                                  early_stop_holdout=.2,patience=12,base_commit='634f6d1'))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs=[pool.submit(worker,(fold,fam)) for fold in range(6) for fam in FAMILIES]
        done=[f.result() for f in as_completed(jobs)]
    rows=[]; selections=[]
    for fold in range(6):
        panel=[r for r in done if r['fold']==fold]
        winner=max(sorted(panel,key=lambda r:FAMILIES.index(r['family'])),key=lambda r:(r['choice']['f1'],r['choice']['auc']))
        rows.append(dict(fold=fold,p={**{r['family']:r['p'] for r in panel},'Inner-selected':winner['p']}))
        selections.extend(dict(fold=fold,family=r['family'],selected=r is winner,**r['choice']) for r in panel)
    report('A1',oof(rows),dict(Trials=[t for r in done for t in r['trials']],Selections=selections),
           '100 trial mỗi họ và mỗi outer fold, tổng 1.800. Slot 0 là cấu hình lịch sử hoặc tham chiếu E1. Sáu slot sau khảo sát trực tiếp 50/70/90/110/130/150 cây. Early stopping dùng 20% bên trong inner Train, refit inner Train đầy đủ rồi mới chấm validation. Outer refit dùng trung vị số cây dừng của trial được chọn. LGBM và XGBoost thử L1/L2, subsampling và min split gain. CatBoost dùng L2, lấy mẫu hàng/cột và random strength; API cây đối xứng của CatBoost không cung cấp cùng tham số L1 hoặc min split gain.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--workers',type=int,default=3)
    main(parser.parse_args().workers)
