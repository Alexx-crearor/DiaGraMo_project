"""E1–E4 classifiers, train-only feature audits and out-of-fold expert fusion."""
import argparse
from functools import lru_cache
from itertools import combinations
import json

from scipy.optimize import minimize
from scipy.special import logit
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score

from support import (PRIVATE, RESULT, ROOT, cohort, csv, export, fit, fold_results, groups,
                     np, pd, scores, sha, signature, write)

TRIALS=12
FAMILIES=('LightGBM','XGBoost','CatBoost')


def search_space(trial,family):
    params=dict(learning_rate=trial.suggest_float('learning_rate',.015,.16,log=True),
                **{('iterations' if family=='CatBoost' else 'n_estimators'):
                   trial.suggest_int('trees',100,450,step=50)})
    depth=trial.suggest_int('depth',2,6)
    if family=='LightGBM':
        params.update(max_depth=depth,num_leaves=min(2**depth,trial.suggest_int('leaves',5,35)),
                      min_child_samples=trial.suggest_int('min_leaf',5,30),
                      colsample_bytree=trial.suggest_float('column_fraction',.5,1),
                      reg_lambda=trial.suggest_float('lambda',1e-3,8,log=True))
    elif family=='XGBoost':
        params.update(max_depth=depth,min_child_weight=trial.suggest_float('min_child_weight',.5,8,log=True),
                      subsample=trial.suggest_float('row_fraction',.55,1),
                      colsample_bytree=trial.suggest_float('column_fraction',.5,1),
                      reg_lambda=trial.suggest_float('lambda',1e-3,8,log=True))
    else:
        params.update(depth=depth,l2_leaf_reg=trial.suggest_float('lambda',.5,15,log=True),
                      random_strength=trial.suggest_float('random_strength',0,2))
    return params


def evaluate_inner(x,y,inner,family='LightGBM',params=None):
    p=np.concatenate([fit(x,y,a,b,family,params) for a,b in inner]); target=y[np.concatenate([b for _,b in inner])]
    return f1_score(target,p>.5,average='macro'),roc_auc_score(target,p)


def tuning(fold):
    import optuna

    data,_=cohort(); x,y=data['X'],data['y']; train,test,inner=groups(fold)
    location=PRIVATE/'E1'; location.mkdir(parents=True,exist_ok=True)
    storage='sqlite:///'+(location/'optuna.sqlite3').as_posix()
    run_key=signature([sha(ROOT/'scripts/kinematic_engineering/engineering.py'),sha(ROOT/'scripts/kinematic_engineering/support.py'),
                       sha(ROOT/'data/derived/kinematic.npz'),sha(ROOT/'results/cv/fold_assignments.csv'),TRIALS])
    out,trial_rows,winners=[],[],[]
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    for family in FAMILIES:
        study=optuna.create_study(study_name=f'{run_key[:16]}-{fold}-{family}',storage=storage,
                                  direction='maximize',load_if_exists=True)
        states=optuna.trial.TrialState
        for trial in study.get_trials(states=(states.RUNNING,)):
            study.tell(trial.number,state=states.FAIL)
        completed=study.get_trials(states=(states.COMPLETE,))
        for i in range(len(completed),TRIALS):
            import hashlib
            family_seed=int.from_bytes(hashlib.sha256(family.encode()).digest()[:2],'little')
            study.sampler=optuna.samplers.TPESampler(seed=40000+100*fold+i+family_seed,n_startup_trials=5)
            def objective(trial):
                params={} if i==0 else search_space(trial,family)
                f1,auc=evaluate_inner(x,y,inner,family,params)
                trial.set_user_attr('params',params); trial.set_user_attr('auc',auc)
                trial.set_user_attr('slot',i)
                return f1
            study.optimize(objective,n_trials=1)
        trials=study.get_trials(states=(states.COMPLETE,))
        assert len(trials)==TRIALS
        for t in trials:
            trial_rows.append(dict(fold=fold,family=family,slot=t.user_attrs['slot'],f1=t.value,auc=t.user_attrs['auc'],
                                   parameters=json.dumps(t.user_attrs['params'],sort_keys=True)))
        winner=max(trials,key=lambda t:(t.value,t.user_attrs['auc'],-t.user_attrs['slot']))
        winners.append((winner.value,winner.user_attrs['auc'],family,winner))
        out.append((family,fit(x,y,train,test,family,winner.user_attrs['params'])))
    winner=max(winners,key=lambda t:t[:2]); _,_,family,trial=winner
    selected=dict(out)
    selected['Inner-selected family']=selected[family]
    return selected,dict(Trials=trial_rows,Selections=[dict(fold=fold,family=t[2],trial=t[3].user_attrs['slot'],
                                                     parameters=json.dumps(t[3].user_attrs['params'],sort_keys=True),
                                                     inner_f1=t[0],is_selected=t[2]==family) for t in winners])


def relevance(z,y):
    # Absolute point-biserial correlation. Constant features receive zero relevance.
    centered=z-z.mean(axis=0)
    target=y-y.mean()
    den=np.linalg.norm(centered,axis=0)*np.linalg.norm(target)
    return abs(np.divide(target@centered,den,out=np.zeros(z.shape[1]),where=den>0))


def rank_features(x,y,train,method):
    z=x[train]; target=y[train]; score=relevance(z,target)
    order=np.argsort(-score,kind='stable')
    if method=='stability':
        rng=np.random.default_rng(142)
        counts=np.zeros(x.shape[1])
        strata=[np.flatnonzero(target==k) for k in (0,1)]
        for _ in range(32):
            sample=np.concatenate([rng.choice(ix,int(.75*len(ix)),replace=False) for ix in strata])
            counts[np.argsort(-relevance(z[sample],target[sample]),kind='stable')[:128]]+=1
        return np.lexsort((np.arange(x.shape[1]),-score,-counts))
    std=z.std(axis=0); centered=(z-z.mean(axis=0))/np.where(std==0,1,std)
    corr=abs(centered.T@centered)/len(z)
    if method=='correlation':
        kept=[]
        for col in order:
            if not np.any(corr[col,kept]>=.90) and std[col]>0:
                kept.append(col)
        return np.array(kept)
    available=np.ones(x.shape[1],bool); cumulative=np.zeros(x.shape[1]); selected=[]
    for i in range(128):
        utility=score-cumulative/max(i,1)
        utility[~available]=-np.inf
        col=int(utility.argmax()); available[col]=False
        selected.append(col); cumulative+=corr[col]
    return np.array(selected)


def feature_audit(fold):
    data,_=cohort(); x,y=data['X'],data['y']; train,test,inner=groups(fold)
    out={}; records=[]; picks=[]
    for group in data['mapping'].group.unique():
        group_cols=data['mapping'].group.eq(group).to_numpy()
        out[f'Without {group}']=fit(x[:,~group_cols],y,train,test)
        out[f'Only {group}']=fit(x[:,group_cols],y,train,test)
    for method in ('correlation','mRMR','stability'):
        ranks=[rank_features(x,y,a,method) for a,_ in inner]
        candidates=(32,64,128) if method!='correlation' else (None,64,128)
        local=[]
        target=y[np.concatenate([b for _,b in inner])]
        for cap in candidates:
            pred=np.concatenate([fit(x[:,rank[:cap]],y,a,b) for rank,(a,b) in zip(ranks,inner)])
            row=dict(fold=fold,method=method,cap=cap,inner_f1=f1_score(target,pred>.5,average='macro'),inner_auc=roc_auc_score(target,pred))
            local.append(row); records.append(row)
        winner=max(local,key=lambda r:(r['inner_f1'],r['inner_auc']))
        ranked=rank_features(x,y,train,method); chosen=ranked[:winner['cap']]
        out[method]=fit(x[:,chosen],y,train,test)
        picks.extend(dict(fold=fold,method=method,column=int(col),group=data['mapping'].iloc[col].group,
                          task=data['mapping'].iloc[col].task) for col in chosen)
    return out,dict(Selector_trials=records,Selected_columns=picks)


def source_features():
    data,src=cohort(); x,y=data['X'],data['y']
    rows=[]
    for field in ('id_city','id_school_ppp'):
        for role in ('all','group0','group1'):
            mask=np.ones(len(y),bool) if role=='all' else y==int(role[-1])
            codes=src.loc[mask,field].fillna('<missing>').to_numpy(str)
            z=x[mask]; center=z.mean(0); denom=np.sum((z-center)**2,axis=0)
            numerator=np.zeros(z.shape[1]); cells=0
            # Auditing one-person categories as means would trivially inflate explained variance.
            for level in np.unique(codes):
                loc=codes==level
                if loc.sum()>=5:
                    numerator+=loc.sum()*(z[loc].mean(0)-center)**2; cells+=1
            if cells<2: continue
            eta=np.divide(numerator,denom,out=np.zeros_like(numerator),where=denom>0)
            for group,block in data['mapping'].groupby('group'):
                subset=eta[block.column.to_numpy()]
                rows.append(dict(source=field,label_scope=role,group=group,n=int(mask.sum()),eligible_sources=cells,
                                 median_explained=float(np.median(subset)),q90_explained=float(np.quantile(subset,.9))))
    return rows


def panels(mapping):
    from collections import OrderedDict
    tasks=mapping.task.drop_duplicates().tolist()
    by_name=OrderedDict((task,mapping.index[mapping.task.eq(task)].to_numpy()) for task in tasks)
    by_name['Writing']=mapping.index[mapping.task.isin(['copy','dictation'])].to_numpy()
    by_name['RCFT']=mapping.index[mapping.task.str.startswith('RCFT')].to_numpy()
    by_name['Graphomotor']=mapping.index[~mapping.task.isin(['copy','dictation']) & ~mapping.task.str.startswith('RCFT')].to_numpy()
    by_name['Fast']=mapping.index[mapping.task.str.endswith('-fast')].to_numpy()
    by_name['Precise']=mapping.index[mapping.task.str.endswith('-precise')].to_numpy()
    assert all(len(indices) for indices in by_name.values())
    return by_name,tasks


def logits(p):
    return logit(np.clip(p,1e-6,1-1e-6))


def stack(inner,outer,target):
    model=LogisticRegression(C=.25,solver='lbfgs',max_iter=2000,random_state=42).fit(logits(inner),target)
    return model.predict_proba(logits(outer))[:,1],model.coef_[0]


def task_fold(fold):
    data,_=cohort(); x,y=data['X'],data['y']; train,test,inner=groups(fold)
    panel,tasks=panels(data['mapping']); target=y[np.concatenate([b for _,b in inner])]
    a,b=[],[]; out={}; choices=[]
    for key,cols in panel.items():
        outer=fit(x[:,cols],y,train,test)
        pred=np.concatenate([fit(x[:,cols],y,tr,va) for tr,va in inner])
        a.append(pred); b.append(outer); out[key]=outer
        choices.append(dict(fold=fold,expert=key,inner_f1=f1_score(target,pred>.5,average='macro'),inner_auc=roc_auc_score(target,pred)))
    selected=max(choices,key=lambda r:(r['inner_f1'],r['inner_auc']))['expert']
    out['Inner-selected expert']=out[selected]
    task_inner,task_outer=np.column_stack(a[:len(tasks)]),np.column_stack(b[:len(tasks)])
    out['Task stacking'],weights=stack(task_inner,task_outer,target)
    npz=PRIVATE/'E3'/'expert_cache'/f'{fold}.npz'
    npz.parent.mkdir(parents=True,exist_ok=True)
    tmp=npz.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,inner=np.column_stack(a),outer=np.column_stack(b),inner_ids=np.concatenate([va for _,va in inner]),
                        test=test,names=np.array(list(panel)))
    tmp.replace(npz)
    return out,dict(Expert_selection=[dict(**row,selected=row['expert']==selected) for row in choices],
                    Stack_weights=[dict(fold=fold,task=t,weight=float(w)) for t,w in zip(tasks,weights)])


def simplex(inner,outer,target,gamma):
    def combine(x,w):
        adjusted=(.1+2*abs(x-.5))**gamma*w
        return (x*adjusted).sum(axis=1)/adjusted.sum(axis=1)
    def objective(w):
        p=np.clip(combine(inner,w),1e-6,1-1e-6)
        return -np.mean(target*np.log(p)+(1-target)*np.log1p(-p))+.01*np.sum(w*w)
    init=np.full(inner.shape[1],1/inner.shape[1])
    opt=minimize(objective,init,method='SLSQP',bounds=[(0,1)]*len(init),
                 constraints=[dict(type='eq',fun=lambda w:w.sum()-1)],options=dict(maxiter=400,ftol=1e-10))
    assert opt.success,opt.message
    return combine(outer,opt.x),opt.x


@lru_cache(maxsize=1)
def extra_matrices():
    from representations import read_matrix
    data,_=cohort()
    geo=read_matrix(data,'P2'); hier=read_matrix(data,'P3')
    return dict(Geometry=np.column_stack([geo['GeoTime'],geo['GeoArc']]),Hierarchical=hier['Hierarchical'])


def ensemble_fold(fold):
    data,_=cohort(); x,y=data['X'],data['y']; train,test,inner=groups(fold)
    inner_ids=np.concatenate([b for _,b in inner]); target=y[inner_ids]
    base=data['baseline'].probability.to_numpy()[test]
    np.testing.assert_allclose(base,fit(x,y,train,test),rtol=0,atol=1e-12)
    kin=np.concatenate([fit(x,y,a,b) for a,b in inner])
    with np.load(PRIVATE/'E3'/'expert_cache'/f'{fold}.npz') as archive:
        np.testing.assert_array_equal(inner_ids,archive['inner_ids']); np.testing.assert_array_equal(test,archive['test'])
        names=archive['names'].tolist(); a=archive['inner']; b=archive['outer']
    # Every task expert's inner OOF prediction was made without its row's label.
    a,b=np.column_stack([kin,a]),np.column_stack([base,b]); names=['Historical',*names]
    for key,matrix in extra_matrices().items():
        a=np.column_stack([a,np.concatenate([fit(matrix,y,tr,va) for tr,va in inner])])
        b=np.column_stack([b,fit(matrix,y,train,test)]); names.append(key)
    out,rows={},[]
    methods=[('Global Platt',stack,a[:,:1],b[:,:1],names[:1]),
             ('Global + tasks ridge',stack,a[:,:-2],b[:,:-2],names[:-2]),
             ('Full regularized stack',stack,a,b,names),
             ('Constrained weighting',lambda x,z,y:simplex(x,z,y,0),a,b,names),
             ('Confidence-aware fusion',lambda x,z,y:simplex(x,z,y,1),a,b,names)]
    for key,method,xa,xb,columns in methods:
        out[key],weight=method(xa,xb,target)
        rows.extend(dict(fold=fold,model=key,expert=expert,weight=float(w)) for expert,w in zip(columns,weight))
    return out,dict(Weights=rows)


DETAIL={
 'E1':'Ngân sách cố định 12 thử nghiệm Optuna cho mỗi họ và outer fold, gồm cấu hình tham chiếu ở lượt đầu. LightGBM và XGBoost dùng cấu hình lịch sử, CatBoost dùng cấu hình tham chiếu P1. Optuna TPE chỉ đọc kết quả inner CV. Chọn bằng inner macro-F1 tại ngưỡng 0,5 rồi phá hòa bằng AUC. Quy trình `Inner-selected family` gồm cả quyết định chọn họ.',
 'E2':'Ablation kiểm tra từng nhóm riêng và tác động khi bỏ từng nhóm khỏi Kinematic. Các selector fit trong từng lượt Train. Correlation pruning giữ một đại diện theo độ liên hệ nhãn khi |r| ≥0,90. mRMR dùng relevance point-biserial và redundancy Pearson trung bình. Stability xếp theo tần suất trong 32 mẫu con phân tầng. Giới hạn được chọn trong inner CV. Bảng nguồn mô tả phần tổng bình phương giải thích bởi các nguồn có ít nhất năm người, trong từng phạm vi nhãn. Source không được dùng để chọn cột hay dự đoán.',
 'E3':'Đánh giá 14 expert theo task, năm expert theo nhóm task, quy trình chọn expert bằng inner CV và logistic L2 fit trên logits inner OOF của 14 task. Early fusion đủ 1.036 chiều là đối chứng lịch sử.',
 'E4':'Expert global giữ pipeline LightGBM lịch sử. Tái dùng các expert task/nhóm E3 và thêm các expert Geometry và Hierarchical từ cache thăm dò P4-R. Meta model chỉ fit trên dự đoán inner OOF. So sánh Platt K-only, logistic L2, simplex trọng số không âm tổng bằng 1 và simplex điều chỉnh từng người theo khoảng cách xác suất tới 0,5. Ngưỡng 0,5 cố định. Tất cả phương pháp fusion được đánh giá riêng theo protocol đã khóa.'}


def run(phase):
    data,_=cohort(); out=RESULT/phase; out.mkdir(parents=True,exist_ok=True)
    routine={'E1':tuning,'E2':feature_audit,'E3':task_fold,'E4':ensemble_fold}[phase]
    models,extra=fold_results(phase,routine)
    models={'Historical':data['baseline'].probability.to_numpy(),**models}
    if phase=='E2': extra['Source_features']=source_features()
    sheets=export(phase,models,extra)
    summary=sheets['OOF'].sort_values('f1_macro',ascending=False)
    table=['| Cấu hình | Macro-F1 | Accuracy | AUC | Sensitivity | Specificity | Balanced accuracy |',
           '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for row in summary.itertuples():
        table.append('| '+' | '.join([row.model,*(f'{getattr(row,k):.2%}' for k in ('f1_macro','accuracy','auc','sensitivity','specificity','balanced_accuracy'))])+' |')
    narrative=f'# {phase} · Kinematic engineering\n\n{DETAIL[phase]}\n\n'+ '\n'.join(table)
    narrative+='\n\nĐiểm từng cấu hình là mô tả trên các outer fold lịch sử. Các dòng `Inner-selected` đánh giá quy trình chọn khóa trong Train. CI 95% ghép cặp dùng 5.000 lần bootstrap theo fold × nhãn, điều kiện trên dự đoán đã fit. Đánh giá nguồn dùng city/site sau khi chấm.\n'
    if phase=='E4':
        narrative+='\n## Tổng hợp E0–E4\n\n'
        for stage in ('E0','E1','E2','E3','E4'):
            ranked=pd.read_csv(RESULT/stage/'OOF.csv').sort_values('f1_macro',ascending=False).iloc[0]
            narrative+=f'- {stage} có điểm cao nhất theo mô tả là {ranked.model}, Macro-F1 {ranked.f1_macro:.2%}. [{stage}](../{stage}/REPORT_VI.md)\n'
        narrative+='\nCác fold đã được nghiên cứu trước. Cần cohort độc lập có cả hai nhóm ở nhiều nguồn để đánh giá khả năng lặp lại của chênh lệch.\n'
    narrative+=f'\n[Excel]({phase}.xlsx) · [CI](Paired_CI.csv) · [Lỗi bổ sung](Complementarity.csv) · [Phân tích nguồn](Source_audit.csv) · [Biểu đồ](oof.png)\n'
    (out/'REPORT_VI.md').write_text(narrative,encoding='utf8')
    write(out/'CONFIG.json',dict(phase=phase,outer_folds=6,inner_folds=3,threshold=.5,base_commit='b73a6e7',
                                 budget=TRIALS if phase=='E1' else None, inner_seed='420 + outer fold',scope=DETAIL[phase]))
    write(out/'RUN_STATUS.json',dict(status='COMPLETED',n=258,folds=6))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['E1','E2','E3','E4'])
    run(parser.parse_args().phase)
