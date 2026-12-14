"""Replay the exact baseline, then isolate train-side learning diagnostics."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedShuffleSplit
from lightgbm import record_evaluation

from support import ROOT, PRIVATE, RESULT, cohort, csv, estimator, evaluate, export, fit, fold_results, groups, np, pd, scores, write


def fold_diagnostics(fold):
    data,_=cohort(); x,y=data['X'],data['y']
    train,test,inner=groups(fold)
    baseline=evaluate().build_pipeline('LightGBM',estimator())
    baseline.fit(x[train],y[train])
    p=baseline.predict_proba(x[test])[:,1]
    np.testing.assert_allclose(p,data['baseline'].probability.to_numpy()[test],rtol=0,atol=1e-12)
    summary=[dict(fold=fold,scope=scope,n=len(index),**scores(y[index],baseline.predict_proba(x[index])[:,1]))
             for index,scope in [(train,'outer_train'),(test,'outer_test')]]
    curves,sizes,features=[],[],[]
    for inner_fold,(a,b) in enumerate(inner):
        pre=evaluate().build_pipeline('LightGBM',estimator())[:-1].fit(x[a])
        xa,xb=pre.transform(x[a]),pre.transform(x[b])
        trained=[]; history={}
        model=estimator()
        model.fit(xa,y[a],eval_set=[(xa,y[a]),(xb,y[b])],eval_names=['train','validation'],callbacks=[record_evaluation(history)])
        for scope,index,z in [('train',a,xa),('validation',b,xb)]:
            for i,loss in enumerate(history[scope]['binary_logloss'],1):
                curves.append(dict(fold=fold,inner_fold=inner_fold,scope=scope,trees=i,log_loss=loss))
        for fraction in (.25,.5,.75,1.):
            if fraction==1.:
                sub=a
            else:
                idx,_=next(StratifiedShuffleSplit(1,train_size=fraction,random_state=200+fold).split(a,y[a]))
                sub=a[idx]
            prob=fit(x,y,sub,b)
            sizes.append(dict(fold=fold,inner_fold=inner_fold,fraction=fraction,n_train=len(sub),**scores(y[b],prob)))
    keep=baseline.steps[1][1].get_support()
    # Original inputs are finite and the median imputer retains every column.
    assert keep.size==x.shape[1]
    norm=baseline.steps[2][1]; sd=x[train].std(axis=0); drift=np.abs(x[test].mean(axis=0)-x[train].mean(axis=0))
    rel=drift/np.where(sd>0,sd,np.nan)
    features.append(dict(fold=fold,input_columns=x.shape[1],nonfinite=int((~np.isfinite(x[train])).sum()),
                         retained=int(keep.sum()),median_train_sd=float(np.nanmedian(sd)),
                         median_abs_standardized_mean_shift=float(np.nanmedian(rel)),
                         q95_abs_standardized_mean_shift=float(np.nanquantile(rel,.95)),
                         max_train_center_error=float(np.max(np.abs(norm.transform(x[train][:,keep]).mean(axis=0))))))
    alternatives={f'Seed-{s}':fit(x,y,train,test,seed=s) for s in (7,17,97)}
    return dict(Historical=p,**alternatives),dict(Train_test=summary,Boosting_curves=curves,Learning_sizes=sizes,Preprocessing=features)


def analyze():
    out=RESULT/'E0'; out.mkdir(parents=True,exist_ok=True)
    data,source=cohort(); x,y,ids,folds=data['X'],data['y'],data['ids'],data['fold']
    params=json.loads((ROOT/'results/cv/settings.json').read_text())['classifiers']['LightGBM']
    assert estimator().get_params()==params
    models,extra=fold_results('E0',fold_diagnostics)
    point=models['Historical']; wrong=(point>.5)!=y
    csv(PRIVATE/'E0/error_cases.csv',pd.DataFrame(dict(participant_id=ids[wrong],fold=folds[wrong],label=y[wrong],probability=point[wrong])))
    extra['Seed_stability']=[dict(seed=key,max_abs_probability_shift=float(abs(p-point).max()),decision_changes=int(((p>.5)!=(point>.5)).sum()))
                             for key,p in models.items() if key!='Historical']
    extra['Feature_distributions']=data['mapping'][['task','feature','group']].assign(
        median=np.median(x,axis=0),iqr=np.diff(np.quantile(x,[.25,.75],axis=0),axis=0)[0],
        constant_full=(x.std(axis=0)==0)).to_dict('records')
    extra['Error_groups']=source.assign(wrong=wrong).groupby('label').wrong.agg(['size','sum','mean']).reset_index().to_dict('records')
    sheets=export('E0',models,extra)
    diagnostics_plot(sheets,out)
    train=sheets['Train_test'].groupby('scope').mean(numeric_only=True)
    curve=sheets['Boosting_curves'].groupby(['scope','trees']).log_loss.mean()
    best=int(curve.loc['validation'].idxmin()); loss=curve.loc[('validation',best)]; end=curve.loc[('validation',200)]
    sizes=sheets['Learning_sizes'].groupby('fraction').mean(numeric_only=True)
    status='Train fit sát. Chênh lệch Train–Test cho thấy rủi ro tổng quát hóa, còn mức dư thông tin đầu vào chưa xác định được từ CV nội bộ.'
    (out/'REPORT_VI.md').write_text(f'''# E0 · Chẩn đoán Kinematic LightGBM\n\nTái lập baseline trên 258 người và sáu fold. Xác suất OOF khớp lịch sử trong dung sai 10⁻¹². Macro-F1 OOF {scores(y,point)['f1_macro']:.2%}. Trung bình qua fold, Macro-F1 Train {train.loc['outer_train','f1_macro']:.2%} và Test {train.loc['outer_test','f1_macro']:.2%}. {status}\n\nQua 18 inner validation split, BCE trung bình thấp nhất ở cây {best} ({loss:.3f}) và tại cây 200 là {end:.3f}. Đây là chẩn đoán theo lịch cố định 200 cây. Đường cỡ mẫu ghi Macro-F1 validation từ {sizes.loc[.25,'f1_macro']:.2%} ở 25% Train lên {sizes.loc[1.,'f1_macro']:.2%} ở 100% Train. Ba seed thay thế giữ nguyên split và cấu hình. [Độ ổn định theo seed](Seed_stability.csv)\n\nBảng phân phối đặc trưng là mô tả toàn cohort. Bảng preprocessing kiểm tra số cột giữ lại và dịch chuyển Train–Test theo từng fold. Có {wrong.sum()} ca sai OOF, trong đó {int((wrong&(y==0)).sum())} false positive và {int((wrong&(y==1)).sum())} false negative. Danh sách theo người lưu local.\n\n[Excel](E0.xlsx) · [Đường học](learning.png) · [Train và Test](Train_test.csv) · [Kiểm tra nguồn](Source_audit.csv)\n''',encoding='utf8')
    write(out/'CONFIG.json',dict(baseline=params,outer_folds=6,inner_folds=3,threshold=.5,seed_sensitivity=[7,17,97]))
    write(out/'RUN_STATUS.json',dict(status='COMPLETED',n=258,folds=6))


def diagnostics_plot(sheets,out):
    curves=sheets['Boosting_curves'].groupby(['scope','trees']).log_loss.agg(['mean','std']).reset_index()
    fig,axes=plt.subplots(1,2,figsize=(9,3.8),layout='constrained')
    for scope,rows in curves.groupby('scope'):
        axes[0].plot(rows.trees,rows['mean'],label=scope)
    axes[0].set(xlabel='Boosting trees',ylabel='Binary log loss'); axes[0].legend()
    sizes=sheets['Learning_sizes'].groupby('fraction').f1_macro.agg(['mean','std']).reset_index()
    axes[1].errorbar(100*sizes.fraction,100*sizes['mean'],yerr=100*sizes['std'],fmt='o-',capsize=4)
    axes[1].set(xlabel='Inner training subset (%)',ylabel='Validation macro-F1 (%)')
    fig.savefig(out/'learning.png',dpi=165); plt.close(fig)


if __name__=='__main__':
    analyze()
