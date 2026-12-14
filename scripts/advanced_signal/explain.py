"""Held-out TreeSHAP, block ablation and source-conditioned randomization."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import hashlib
from pathlib import Path
from scipy.special import expit

from benchmark import block_matrix
from signals import BLOCKS, WIDTH
from shared import LOCAL, OUT, ROOT, checkpoint, cohort, csv, estimator, evaluate, fit, groups, np, oof, pd, report, scores, sha, signature, write

REPS=39
FIELDS=('id_city','id_school_ppp')
DESCRIPTORS={
    'Fractional':('D0.5_logrms','D0.5_logp90','D1.5_logrms','D1.5_logp90'),
    'WaveletPacket':tuple(f'energy_band_{i}' for i in range(8)),
    'Modulation':('envelope_entropy','envelope_centroid','envelope_high_band','envelope_cv','envelope_log_energy'),
    'SpectralEntropy':('speed_entropy','pressure_entropy','speed_centroid','pressure_centroid'),
    'Nonlinear':('ordinal_entropy','Hjorth_mobility','Hjorth_complexity','large_turn_fraction','speed_MAD_over_sd'),
    'TrajectoryEnergyFFT':('arc_length','duration','path_efficiency','avg_turn','speed_log_energy','pressure_log_energy',
                           'speed_high_band','pressure_high_band','speed_p90','speed_p25'),
}


@lru_cache(maxsize=1)
def design():
    data,src=cohort(); addition=block_matrix('grid',BLOCKS); x=np.column_stack([data['X'],addition])
    mapping=data['mapping'][['full_name','group']].copy()
    mapping['group']='K:'+mapping.group
    names=[]
    for block,width in zip(BLOCKS,WIDTH):
        assert len(DESCRIPTORS[block])==width
        statistics=['stroke_count',*(f'median_{key}' for key in DESCRIPTORS[block]),*(f'iqr_{key}' for key in DESCRIPTORS[block])]
        for task in data['schema']['tasks']:
            names.extend(dict(full_name=f'{task}::{block}::{key}',group='New:'+block) for key in statistics)
    mapping=pd.concat([mapping,pd.DataFrame(names)],ignore_index=True)
    assert len(mapping)==x.shape[1]
    null=pd.read_csv(ROOT/'results/motor_representation_confounds/PERMUTATION_NULL.csv').query('scope == "all"')
    null=null.set_index(['condition','replicate'])
    stamp=signature([sha(Path(__file__)),sha(ROOT/'results/cv/fold_assignments.csv'),hashlib.sha256(x.tobytes()).hexdigest()])
    return x,mapping,data,src,null,stamp


def explain_fold(fold):
    x,mapping,d,src,_,stamp=design(); y=d['y']; train,test,_=groups(fold)
    def compute():
        pipe=evaluate().build_pipeline('LightGBM',estimator())
        pipe.fit(x[train],y[train]); transformed=pipe[:-1].transform(x[test]); tree=pipe[-1]
        parts=tree.booster_.predict(transformed,pred_contrib=True)
        p=pipe.predict_proba(x[test])[:,1]
        np.testing.assert_allclose(expit(parts.sum(axis=1)),p,rtol=0,atol=1e-10)
        keep=pipe.steps[1][1].get_support(); assert len(keep)==len(mapping)
        shap=np.zeros((len(test),x.shape[1])); shap[:,keep]=parts[:,:-1]
        csv(LOCAL/'A4'/f'shap-fold{fold}.csv',pd.DataFrame(shap,columns=mapping.full_name).assign(participant_id=d['ids'][test]))
        permutations=[]
        block_indices={g:np.flatnonzero(mask[keep]) for g in mapping.group.unique()
                       for mask in [mapping.group.eq(g).to_numpy()]}
        for field_index,field in enumerate(FIELDS):
            codes=src[field].fillna('<missing>').to_numpy(str)[test]
            cells=[np.flatnonzero(codes==code) for code in np.unique(codes)]
            for draw in range(20):
                rng=np.random.default_rng(np.random.SeedSequence([491,field_index,fold,draw]))
                donors=np.arange(len(test))
                for cell in cells: donors[cell]=rng.permutation(cell)
                for key,columns in block_indices.items():
                    perturbed=transformed.copy()
                    perturbed[:,columns]=transformed[donors][:,columns]
                    perm=tree.predict_proba(perturbed)[:,1]
                    permutations.append(dict(source=field,draw=draw,group=key,p=perm.tolist(),n_moved=int((donors!=np.arange(len(test))).sum())))
        return dict(fold=fold,p={'K+all:grid':p.tolist()},shap=shap.tolist(),permutations=permutations)
    return checkpoint('A4',f'folds/{fold}',stamp,compute)


def permute(job):
    field,i=job
    x,mapping,d,src,old,stamp=design(); y,folds=d['y'],d['fold']
    def compute():
        source=src[field].fillna('<missing>').to_numpy(str)
        rng=np.random.default_rng(np.random.SeedSequence([42003,FIELDS.index(field),i]))
        labels=y.copy()
        for level in np.unique(source):
            for fold in range(6):
                cell=np.flatnonzero((source==level)&(folds==fold))
                if cell.size: labels[cell]=rng.permutation(y[cell])
        p=np.zeros(len(y))
        for fold in range(6):
            train,test=np.flatnonzero(folds!=fold),np.flatnonzero(folds==fold)
            p[test]=fit(x,labels,train,test)
        s=scores(labels,p)
        return [dict(source=field,draw=i,metric=k,value=s[k],delta=s[k]-old.loc[(field,i),k]) for k in ('f1_macro','auc')]
    return checkpoint('A4',f'null/{field}/{i:02}',stamp,compute)


def eta(z,codes):
    levels,n=np.unique(codes,return_counts=True); levels=levels[(n>=5)&(levels!='<missing>')]
    mask=np.isin(codes,levels)
    if len(levels)<2: return None,int(mask.sum()),len(levels)
    center=z[mask].mean(axis=0); total=((z[mask]-center)**2).sum(axis=0)
    between=sum(int((codes==key).sum())*(z[codes==key].mean(axis=0)-center)**2 for key in levels)
    return np.divide(between,total,out=np.zeros(z.shape[1]),where=total>0),int(mask.sum()),len(levels)


def main(workers):
    x,mapping,d,src,_,_=design(); out=OUT/'A4'; out.mkdir(parents=True,exist_ok=True)
    fits=[explain_fold(fold) for fold in range(6)]
    shap=np.zeros_like(x)
    for rec in fits: shap[d['fold']==rec['fold']]=rec['shap']
    model=oof(fits)['K+all:grid']
    # Require independently-exported A2 probabilities before reusing its grouped ablation.
    from shortcut_audit.core import align
    archive=pd.read_csv(LOCAL/'A2/oof.csv')
    matched=align(archive[archive.model.eq('K+all:grid')],d['ids'])
    np.testing.assert_array_equal(matched.label,d['y']); np.testing.assert_array_equal(matched.fold,d['fold'])
    np.testing.assert_allclose(matched.probability,model,atol=1e-12,rtol=0)
    models={'K+all:grid':model}
    for block in BLOCKS:
        key=f'K+all minus {block}'; models[key]=align(archive[archive.model.eq(key)],d['ids']).probability.to_numpy()
    from shared import paired
    contrast=[dict(removed=block,**row) for block in BLOCKS for row in paired(d['y'],d['fold'],model,model>.5,
               models[f'K+all minus {block}'],models[f'K+all minus {block}']>.5)]
    detail=mapping.assign(mean_abs_shap=abs(shap).mean(0))
    grouped=[]; source=[]
    for group,features in mapping.groupby('group'):
        j=features.index.to_numpy(); contrib=shap[:,j]
        grouped.append(dict(group=group,columns=len(j),mean_abs_per_column=abs(contrib).mean(),
                            mean_abs_sum=abs(contrib).sum(axis=1).mean(),mean_abs_signed_sum=abs(contrib.sum(axis=1)).mean()))
    for field in FIELDS:
        for label in (0,1):
            a=d['y']==label; codes=src.loc[a,field].fillna('<missing>').to_numpy(str)
            e,n,count=eta(np.column_stack([x[a],shap[a]]),codes)
            if e is None:
                source.append(dict(source=field,label=label,n=n,levels=count,supported=False)); continue
            raw,sval=np.split(e,2)
            for name,features in mapping.groupby('group'):
                j=features.index.to_numpy()
                source.append(dict(source=field,label=label,n=n,levels=count,supported=True,group=name,
                                   raw_eta2_q90=np.quantile(raw[j],.9),shap_eta2_q90=np.quantile(sval[j],.9)))
    jobs=[(field,i) for field in FIELDS for i in range(REPS)]
    rows=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,future in enumerate(as_completed([pool.submit(permute,job) for job in jobs]),1):
            rows.extend(future.result())
            if i%10==0 or i==len(jobs): print('A4 null',i,'/',len(jobs),flush=True)
    ref=scores(d['y'],d['baseline'].probability.to_numpy()); obs=scores(d['y'],model); summary=[]
    for (field,k),p in pd.DataFrame(rows).groupby(['source','metric']):
        delta=obs[k]-ref[k]; lo,mid,hi=np.quantile(p.delta,[.025,.5,.975])
        summary.append(dict(source=field,metric=k,observed=obs[k],reference=ref[k],delta=delta,
                            delta_q025=lo,delta_q50=mid,delta_q975=hi,p=(1+(p.delta>=delta-1e-12).sum())/(REPS+1),
                            exchangeable_n=int(sum(len(g) for _,g in src.groupby([field,'fold']) if g.label.nunique()==2))))
    group_draws={}
    for saved in fits:
        test=d['fold']==saved['fold']
        for rec in saved['permutations']:
            key=(rec['source'],rec['group'],rec['draw'])
            values=group_draws.setdefault(key,dict(p=np.full(len(model),np.nan),n_moved=0))
            values['p'][test]=rec['p']; values['n_moved']+=rec['n_moved']
    drops=[]
    for (field,group,draw),rec in group_draws.items():
        s=scores(d['y'],rec['p'])
        drops.extend(dict(source=field,group=group,draw=draw,metric=k,drop=obs[k]-s[k],n_moved=rec['n_moved']) for k in ('f1_macro','auc'))
    grouped_drop=[]
    for (field,group,k),part in pd.DataFrame(drops).groupby(['source','group','metric']):
        lo,med,hi=np.quantile(part['drop'],[.025,.5,.975])
        grouped_drop.append(dict(source=field,group=group,metric=k,mean=float(part['drop'].mean()),q025=lo,median=med,q975=hi,
                                 mean_moved=part.n_moved.mean()))
    write(out/'CONFIG.json',dict(replicates=REPS,seed=42003,scope='fixed full grid signal model',threshold=.5))
    report('A4',models,dict(SHAP_columns=detail,SHAP_groups=grouped,Within_label_source=source,
                            Conditional_summary=summary,Conditional_null=rows,Group_drop_paired=contrast,
                            Group_source_permutation=grouped_drop),
           'TreeSHAP chính xác của LightGBM, chỉ giải thích outer Test và kiểm tra cộng tính trên logit. Kết quả theo nhóm ghi cả tổng dấu và tổng trị tuyệt đối để phân biệt triệt tiêu và độ rộng nhóm. Eta² mô tả liên hệ source của tín hiệu và SHAP trong từng nhãn, chỉ dùng nguồn có ít nhất năm người. Grouped ablation sử dụng đối chiếu drop-one đã khóa ở A2. Với 39 lượt draw theo city hoặc site, xáo nhãn trong ô nguồn × fold rồi fit lại mô hình đủ block. Δ so với K dùng draw lịch sử cùng seed và fold, báo p danh nghĩa đuôi trên. Chỉ 11 người thuộc các ô site có thể hoán vị nhãn. Bảng hoán vị nhóm dùng 20 lượt đổi cả block giữa người trong cùng nguồn và outer Test fold, với mô hình đóng băng, nên đo độ nhạy dự đoán khi cấu trúc tương quan có thể thay đổi. Khoảng phân vị trong bảng này mô tả biến thiên do phép xáo, và các thao tác không dùng nhãn Test để chọn hay fit. [Hoán vị nhóm trong nguồn](Group_source_permutation.csv)')


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--workers',type=int,default=2)
    main(parser.parse_args().workers)
