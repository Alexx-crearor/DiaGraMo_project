"""Write baseline-preserving result tables and a Vietnamese research report."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from common import csv, measures, np, paired, pd, workbook
from sklearn.metrics import roc_auc_score


def oracle(y, predictions):
    correct=np.any(np.stack([p>.5 for p in predictions])==y,axis=0)
    hard=np.where(correct,y,1-y)
    scores=measures(y,hard.astype(float),hard)
    del scores['auc']  # A label-informed decision selector cannot yield a valid ranking.
    return dict(never_correct=int((~correct).sum()),**scores)


def same_city_refit(data,same,subsets,name):
    from p4r import predict, split_data

    y,folds=data['y'],data['fold']
    results={name(subset):np.empty(len(same)) for subset in subsets}
    for fold in range(6):
        mask=folds[same]==fold
        train,test=same[~mask],same[mask]
        assert len(np.unique(y[train]))==2 and len(test)>0
        matrices=split_data(train,test,y)
        for subset in subsets:
            results[name(subset)][mask]=predict(matrices,subset,y[train])
    return pd.DataFrame([dict(model=key,n=len(same),n0=int((y[same]==0).sum()),n1=int((y[same]==1).sum()),
                              **measures(y[same],p,p>.5)) for key,p in results.items()]),results


def report(data,sources,results,null,subsets,name,out,private):
    y,folds,ids=data['y'],data['fold'],data['ids']
    predictions={key:np.full(len(y),np.nan) for key in results[0]['predictions']}
    for fold in results:
        test=folds==fold['fold']
        assert fold['ids']==ids[test].tolist() and predictions.keys()==fold['predictions'].keys()
        for key,probs in fold['predictions'].items():
            predictions[key][test]=probs
    base=predictions['K']
    np.testing.assert_allclose(base,data['baseline'].probability,rtol=0,atol=1e-12)
    city='id_city'
    mixed=[group.index.to_numpy() for _,group in sources.groupby(city) if group.label.nunique()==2]
    assert len(mixed)==1
    same=mixed[0]
    prior=out.parent.parent/'motor_representation_confounds/PERMUTATION_NULL.csv'
    old=pd.read_csv(prior).query('scope == "all"').rename(columns={'condition':'source'})
    verify=null.query('model == "K"').merge(old.melt(id_vars=['source','replicate'],value_vars=['f1_macro','auc'],
                                                      var_name='metric',value_name='historical'),
                                              on=['source','replicate','metric'],validate='one_to_one')
    assert len(verify)==len(null.query('model == "K"'))
    np.testing.assert_allclose(verify.value,verify.historical,rtol=0,atol=1e-12)
    metrics,fold_metrics,ci,complement,same_city,same_ci,source_audit=[],[],[],[],[],[],[]
    for key,p in predictions.items():
        assert np.all((p>=0)&(p<=1))
        hard=p>.5
        metrics.append(dict(model=key,n=len(y),brier=float(np.mean((p-y)**2)),**measures(y,p,hard)))
        for f in range(6):
            mask=folds==f
            fold_metrics.append(dict(model=key,fold=f,n=int(mask.sum()),**measures(y[mask],p[mask],hard[mask])))
        ci.extend(dict(model=key,**row) for row in paired(y,folds,p,hard,base,base>.5))
        base_error=(base>.5)!=y
        ours=hard!=y
        complement.append(dict(model=key,both_wrong=int((base_error&ours).sum()),corrected=int((base_error&~ours).sum()),
                               regressed=int((~base_error&ours).sum()),both_correct=int((~base_error&~ours).sum()),
                               **oracle(y,[base,p])))
        same_city.append(dict(model=key,n=len(same),n0=int((y[same]==0).sum()),n1=int((y[same]==1).sum()),
                              **measures(y[same],p[same],hard[same])))
        same_ci.extend(dict(scope='pooled_fit',model=key,**row) for row in
                       paired(y[same],folds[same],p[same],hard[same],base[same],base[same]>.5))
        for field in ('id_city','id_school_ppp'):
            groups=[g.index.to_numpy() for _,g in sources.groupby(field) if g.label.nunique()==2]
            sizes=[(y[g]==0).sum()*(y[g]==1).sum() for g in groups]
            source_audit.append(dict(model=key,source=field,mixed_sources=len(groups),n=sum(map(len,groups)),
                                     within_source_auc=np.average([roc_auc_score(y[g],p[g]) for g in groups],weights=sizes)))
    scores=pd.DataFrame(metrics).set_index('model')
    complementary=pd.DataFrame(complement).rename(columns={k:f'oracle_{k}' for k in ['f1_macro','accuracy','sensitivity','specificity','balanced_accuracy','never_correct']})
    fixed=[name(s) for s in subsets]
    edges=[]
    for full in subsets[1:]:
        for block in full:
            reduced=tuple(key for key in full if key!=block)
            p,q=predictions[name(full)],predictions[name(reduced)]
            edges.extend(dict(added=block,model=name(full),reference_model=name(reduced),**row)
                         for row in paired(y,folds,p,p>.5,q,q>.5))
    stack_p,platt=predictions['Calibrated stack'],predictions['K-Platt']
    stack_ci=pd.DataFrame(paired(y,folds,stack_p,stack_p>.5,platt,platt>.5))
    oracle_sets=[('Eight fixed ablations',fixed),('Four standalone experts',['K','Expert:G','Expert:H','Expert:R']),
                 ('All reported predictions',list(predictions))]
    oracle_rows=[dict(pool=key,models=len(members),**oracle(y,[predictions[m] for m in members])) for key,members in oracle_sets]
    refit_table,refit_predictions=same_city_refit(data,same,subsets,name)
    refit_k=refit_predictions['K']
    for key,p in refit_predictions.items():
        same_ci.extend(dict(scope='city_only_fit',model=key,**row) for row in
                       paired(y[same],folds[same],p,p>.5,refit_k,refit_k>.5))
    control=[]
    for (field,key,metric),part in null.groupby(['source','model','metric'],sort=False):
        values=sources[field].fillna('<missing>')
        cells=sources.assign(source=values).groupby(['source','fold']).label.agg(['size','nunique'])
        support=int(cells.loc[cells['nunique'].eq(2),'size'].sum())
        observed=scores.loc[key,metric]
        delta=observed-scores.loc['K',metric]
        lo,mid,hi=np.quantile(part.value,[.025,.5,.975]); dlo,dmid,dhi=np.quantile(part.delta,[.025,.5,.975])
        control.append(dict(source=field,model=key,metric=metric,exchangeable_n=support,observed=observed,
                            q025=lo,q50=mid,q975=hi,p=(1+(part.value>=observed-1e-12).sum())/(1+len(part)),
                            delta=delta,delta_q025=dlo,delta_q50=dmid,delta_q975=dhi,
                            delta_p=(1+(part.delta>=delta-1e-12).sum())/(1+len(part))))
    sheets=dict(OOF=scores.reset_index(),Folds=pd.DataFrame(fold_metrics),Paired_CI=pd.DataFrame(ci),
                Complementarity=complementary,Oracle=pd.DataFrame(oracle_rows),Same_city=pd.DataFrame(same_city),
                Same_city_CI=pd.DataFrame(same_ci),Same_city_refit=refit_table,Within_source=pd.DataFrame(source_audit),
                Conditional_summary=pd.DataFrame(control),Conditional_null=null,
                Factorial_edges=pd.DataFrame(edges),Stack_vs_Platt=stack_ci,
                Inner_trials=pd.DataFrame([r for f in results for r in f['trials']]),
                Per_arm_selections=pd.DataFrame([r for f in results for r in f['selections']]),
                Inner_choices=pd.DataFrame([f['choice'] for f in results]),
                Stack_weights=pd.DataFrame([r for f in results for r in f['stack']]))
    for key,table in sheets.items():
        csv(out/f'{key}.csv',table)
    workbook(out/'P4-R.xlsx',sheets)
    csv(private/'oof.csv',pd.concat([pd.DataFrame(dict(model=key,participant_id=ids,label=y,fold=folds,
                                                       probability=p,prediction=p>.5)) for key,p in predictions.items()]))
    csv(private/'same_city_refit_oof.csv',pd.concat([pd.DataFrame(dict(model=key,participant_id=ids[same],label=y[same],fold=folds[same],
                                                                     probability=p,prediction=p>.5)) for key,p in refit_predictions.items()]))
    visual(sheets,out,fixed)
    markdown(sheets,out,fixed)


def visual(sheets,out,fixed):
    table=sheets['Paired_CI'].query('metric == "f1_macro"').set_index('model').loc[
        [*fixed,'Inner-selected','K-Platt','Calibrated stack']]
    y=np.arange(len(table))
    fig,ax=plt.subplots(figsize=(8,5.7),layout='constrained')
    ax.errorbar(100*table.delta,y,xerr=100*np.stack([table.delta-table.low95,table.high95-table.delta]),
                fmt='o',color='#165673',ecolor='#5493a6',capsize=3)
    ax.axvline(0,color='#888888',ls='--')
    ax.set(yticks=y,yticklabels=table.index,xlabel='Paired macro-F1 change vs historical LightGBM (pp)')
    ax.invert_yaxis()
    ax.grid(axis='x',alpha=.2)
    fig.savefig(out/'paired.png',dpi=180)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
    pairs=sheets['Complementarity'].set_index('model').loc[[*fixed[1:],'Inner-selected','Calibrated stack']]
    yy=np.arange(len(pairs))
    ax.barh(yy,-pairs.regressed,color='#9b493c',label='New errors')
    ax.barh(yy,pairs.corrected,color='#267759',label='Corrected errors')
    ax.set(yticks=yy,yticklabels=pairs.index,xlabel='Participants relative to K')
    ax.legend(loc='lower right')
    fig.savefig(out/'errors.png',dpi=180)
    plt.close(fig)


def markdown(sheets,out,fixed):
    metrics=sheets['OOF'].set_index('model')
    ci=sheets['Paired_CI'].query('metric == "f1_macro"').set_index('model')
    best=metrics.loc[fixed[1:],'f1_macro'].idxmax()
    chosen=', '.join(f'{k} ({n}/6)' for k,n in sheets['Inner_choices'].model.value_counts().items())
    rows=['| Phương pháp | Macro-F1 | Accuracy | AUC | Sensitivity | Specificity | Balanced accuracy | Δ F1 và CI95% (điểm %) |',
          '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for key,r in metrics.iterrows():
        c=ci.loc[key]
        values=[f'{r[k]:.2%}' for k in ('f1_macro','accuracy','auc','sensitivity','specificity','balanced_accuracy')]
        rows.append('| '+' | '.join([key,*values,f'{100*c.delta:+.2f} [{100*c.low95:+.2f}, {100*c.high95:+.2f}]'])+' |')
    stack=sheets['Complementarity'].set_index('model').loc['Calibrated stack']
    stack_ci=sheets['Stack_vs_Platt'].query('metric == "f1_macro"').iloc[0]
    pool=sheets['Oracle'].iloc[0]
    same=sheets['Same_city'].set_index('model')
    sc=same.loc['K']
    refit=sheets['Same_city_refit'].set_index('model')
    permutation=sheets['Conditional_summary'].query('metric == "f1_macro" and model == @best')
    null_sentence=' '.join(f'{r.source} có p đuôi trên của ΔF1 bằng {r.delta_p:.3f} ({r.exchangeable_n} người trong ô hoán vị được).'
                           for r in permutation.itertuples())
    (out/'REPORT_VI.md').write_text(f'''# P4-R · Ablation giữ nguyên baseline

Tại `42507b1`, Kinematic-only của P2–P4 chỉ được chọn 48 hoặc 128 đặc trưng và có thêm lựa chọn classifier cùng ngưỡng. Macro-F1 78,55% khi đó thuộc về quy trình đã thay đổi nhiều yếu tố. P4-R tái lập baseline 84,72% với xác suất khớp lịch sử trong dung sai 10⁻¹². Tất cả nhánh chứa K dùng đủ 1.036 cột trước pipeline lịch sử gồm median imputation, lọc phương sai bằng 0 và chuẩn hóa fit trong Train. LightGBM và ngưỡng 0,5 được giữ cố định.

K là Kinematic, G là hình học thời gian và độ dài cung, H là motor phân cấp, R là cross-task dùng tham chiếu Group 0. Các hiệu và residual được tính lại trong từng lượt fit. Residual Train dùng cross-fitting, còn validation hay Test dùng tham chiếu của Train tương ứng. City và site chỉ dùng cho audit.

Tám cấu hình cố định và ba expert riêng dùng mọi cột của các block đã định. `Select:` dùng 16, 48 hoặc 128 cột mỗi block mới theo inner CV 3 fold, với đủ K. `Inner-selected` chọn tổ hợp và số cột mỗi block từ các lựa chọn trên, gồm cả K. Chọn theo Macro-F1 inner OOF, hòa thì dùng AUC. Các fold chọn {chosen}. Kết quả từng cấu hình mô tả trên các outer fold đã xem. Kết quả `Inner-selected` đánh giá quy trình lựa chọn khóa trước khi score outer Test.

`Calibrated stack` là logistic L2 trên logits inner OOF của K và ba expert mới. Các expert outer được fit trên outer Train, logistic được fit từ các dự đoán inner OOF của chính outer Train. K giữ nguyên pipeline lịch sử. `K-Platt` chạy logistic chỉ với expert K để đo tác động của calibration. Nhãn và ngưỡng Test đứng ngoài mọi lượt fit.

{chr(10).join(rows)}

Trong tám cấu hình cố định, bổ sung có điểm Macro-F1 cao nhất là {best} ({metrics.loc[best,'f1_macro']:.2%}). Đây là thứ hạng mô tả. Bảng factorial ghép cặp cấu hình chỉ khác một block để đọc ảnh hưởng trong từng tổ hợp. Stacking sửa {int(stack.corrected)} ca K sai và làm sai thêm {int(stack.regressed)} ca K đúng. So với hiệu chuẩn chỉ expert K, stacking đổi {100*stack_ci.delta:+.2f} điểm % Macro-F1, CI95% [{100*stack_ci.low95:+.2f}, {100*stack_ci.high95:+.2f}]. Oracle chọn đúng khi có ít nhất một dự đoán đúng trong tám cấu hình cố định và đạt {pool.f1_macro:.2%} Macro-F1. Oracle dùng nhãn thật, nên số này chỉ đo độ bổ sung sẵn có của các quyết định.

Same-city dùng {int(sc.n)} người ({int(sc.n0)}/{int(sc.n1)} theo nhãn) từ city duy nhất đủ hai lớp. `Same_city` lọc dự đoán OOF gốc. Trong phạm vi này, Macro-F1 của K là {sc.f1_macro:.2%} và của {best} là {same.loc[best,'f1_macro']:.2%}. `Same_city_refit` dùng tám cấu hình cố định và chỉ dùng người trong city này cho cả Train lẫn Test, với fold gốc. Sensitivity của K và {best} trong phép refit lần lượt là {refit.loc['K','sensitivity']:.2%} và {refit.loc[best,'sensitivity']:.2%} ở ngưỡng 0,5. Độ phủ lớp thiểu số hạn chế diễn giải. Bảng within-source thêm AUC ghép cặp trong các nguồn có hai lớp, trọng số theo số cặp khác lớp.

Đối chứng hoán vị có 39 draw mỗi city hoặc site, giữ số người mỗi nhãn trong từng ô nguồn × fold. Fit lại cả tám cấu hình cố định, gồm tham chiếu residual theo nhãn hoán vị, và đối chiếu cả điểm lẫn chênh lệch với K trong cùng draw. Các draw tạo cùng vector nhãn có thể dùng chung kết quả fit và vẫn đóng góp từng lượt vào phân bố. Phân bố K khớp draw tương ứng ở audit lịch sử. {null_sentence} Đối chứng này dành cho cấu hình cố định, và p theo từng phép so sánh chỉ mang tính mô tả. CI bootstrap dùng 5.000 lần lấy mẫu ghép cặp, phân tầng fold × nhãn, điều kiện trên các mô hình đã fit.

[Excel](P4-R.xlsx) · [CI](Paired_CI.csv) · [So sánh factorial](Factorial_edges.csv) · [Stacking và Platt](Stack_vs_Platt.csv) · [Biểu đồ CI](paired.png) · [Lỗi bổ sung](errors.png) · [Oracle](Oracle.csv) · [Same-city](Same_city.csv) · [Fit riêng trong city](Same_city_refit.csv) · [Đối chứng nguồn](Conditional_summary.csv) · [Cấu hình](CONFIG.json)

OOF theo người, log và checkpoint nằm trong `data/derived/himex_dg/P4-R/`. Tái lập bằng `.venv\\Scripts\\python.exe scripts/himex_dg/p4r.py`. Lệnh sử dụng lại cache P2/P3 và tiếp tục từ các fold hoặc draw đã lưu.
''',encoding='utf8')
