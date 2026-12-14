"""Standalone, additional and drop-block signal and convolutional comparisons."""
import argparse
from functools import lru_cache
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, roc_auc_score
from shared import LOCAL, OUT, ROOT, checkpoint, cohort, fit, groups, np, oof, report, sha, signature, write
from signals import BLOCKS, MODES, data


@lru_cache(maxsize=1)
def signal_cache():
    return data()


def block_matrix(mode,blocks):
    cached=signal_cache()
    return np.column_stack([cached[f'{mode}_{block}'] for block in blocks])


def ranking(y,p):
    return f1_score(y,p>.5,average='macro'),roc_auc_score(y,p)


def signal_fold(fold):
    data,_=cohort(); x,y=data['X'],data['y']; train,test,inner=groups(fold)
    p={}; trials=[]; pool=[]
    for block in BLOCKS:
        z=block_matrix('grid',(block,))
        p[block]=fit(z,y,train,test)
        matrix=np.column_stack([x,z])
        name=f'K+{block}'
        p[name]=fit(matrix,y,train,test)
        pool.append((name,matrix))
        minus=block_matrix('grid',tuple(b for b in BLOCKS if b!=block))
        p[f'K+all minus {block}']=fit(np.column_stack([x,minus]),y,train,test)
    for mode in MODES:
        z=block_matrix(mode,BLOCKS)
        name=f'K+all:{mode}'; matrix=np.column_stack([x,z]); p[name]=fit(matrix,y,train,test)
        pool.append((name,matrix))
    pool.insert(0,('K',x))
    target=y[np.concatenate([b for _,b in inner])]
    for name,matrix in pool:
        prob=np.concatenate([fit(matrix,y,a,b) for a,b in inner]); f1,auc=ranking(target,prob)
        trials.append(dict(fold=fold,model=name,inner_f1=f1,inner_auc=auc))
    best=max(trials,key=lambda r:(r['inner_f1'],r['inner_auc']))['model']
    b=data['baseline'].probability.to_numpy()[test]
    p['Inner-selected']=b if best=='K' else p[best]
    return dict(fold=fold,p={k:v.tolist() for k,v in p.items()},trials=[dict(**r,chosen=r['model']==best) for r in trials])


def convolution(name,x,a,b):
    from aeon.transformations.collection.convolution_based import HydraTransformer, MultiRocket

    trans=(MultiRocket(n_kernels=420,max_dilations_per_kernel=8,random_state=42,n_jobs=2)
           if name=='MultiRocket' else HydraTransformer(n_kernels=8,n_groups=16,random_state=42,n_jobs=2))
    aa,bb=trans.fit_transform(x[a]),trans.transform(x[b])
    if name=='HYDRA':
        aa=np.sqrt(np.maximum(np.asarray(aa),0)); bb=np.sqrt(np.maximum(np.asarray(bb),0))
    else:
        aa=np.asarray(aa); bb=np.asarray(bb)
    assert np.isfinite(aa).all() and np.isfinite(bb).all()
    return aa,bb


def linear(xy,y,c):
    model=make_pipeline(StandardScaler(),LogisticRegression(C=c,solver='liblinear',max_iter=3000,random_state=42))
    model.fit(xy[0],y)
    return model.predict_proba(xy[1])[:,1]


def series_fold(fold):
    data,_=cohort(); k,y=data['X'],data['y']; x=signal_cache()['series']; train,test,inner=groups(fold)
    mats={}; results={}; trials=[]
    base=data['baseline'].probability.to_numpy()[test]
    for family in ('MultiRocket','HYDRA'):
        mats[family]=[convolution(family,x,a,b) for a,b in [*inner,(train,test)]]
    kinds=['K-linear','MultiRocket','HYDRA','K+MultiRocket','K+HYDRA','K+MultiRocket+HYDRA']
    target=y[np.concatenate([b for _,b in inner])]
    for kind in kinds:
        paired=[]
        for i,(a,b) in enumerate([*inner,(train,test)]):
            matrices=[]
            if kind.startswith('K'): matrices.append((k[a],k[b]))
            for name in mats:
                if name in kind: matrices.append(mats[name][i])
            paired.append(tuple(np.column_stack(v) for v in zip(*matrices)))
        local=[]
        for c in (.001,.01,.1,1.):
            p=np.concatenate([linear(z,y[a],c) for z,(a,b) in zip(paired,inner)])
            f1,auc=ranking(target,p)
            local.append(dict(fold=fold,model=kind,c=c,inner_f1=f1,inner_auc=auc))
        best=max(local,key=lambda r:(r['inner_f1'],r['inner_auc']))
        results[kind]=linear(paired[-1],y[train],best['c'])
        trials.extend(dict(**r,chosen=r==best) for r in local)
    for name in mats: results[f'Fixed50 K+{name}']=(results[name]+base)/2
    return dict(fold=fold,p={k:v.tolist() for k,v in results.items()},trials=trials)


def run(phase):
    from importlib.metadata import version
    data,_=cohort(); cache=signal_cache(); out=OUT/phase; out.mkdir(parents=True,exist_ok=True)
    stamp=signature([sha(Path(__file__)),sha(Path(__file__).with_name('signals.py')),
                     sha(ROOT/'data/derived/kinematic.npz'),sha(ROOT/'results/cv/fold_assignments.csv'),
                     *[sha(LOCAL/'raw_cache'/f'{pid}.npz') for pid in data['ids']]])
    write(out/'CONFIG.json',dict(folds=6,inner_folds=3,threshold=.5,representations=list(BLOCKS),modes=list(MODES),
                                 aeon=version('aeon') if phase=='A3' else None,signature=stamp))
    process=signal_fold if phase=='A2' else series_fold
    rows=[]
    for fold in range(6):
        rows.append(checkpoint(phase,f'folds/{fold}',stamp,lambda:process(fold)))
        print(phase,'fold',fold,'completed',flush=True)
    tables={'Inner_trials':[line for r in rows for line in r['trials']]}
    if phase=='A2':
        tables['Raw_coverage']=[dict(task=task,valid_strokes=int(count[0]),nonpositive_steps=int(count[1]),large_gaps=int(count[2]))
                                for task,count in zip(data['schema']['tasks'],cache['qc'].sum(axis=0))]
        from fidelity import diagnostics
        tables['Signal_fidelity']=checkpoint(phase,'fidelity',signature([stamp,sha(Path(__file__).with_name('fidelity.py'))]),
                                             lambda:diagnostics(data))
    detail=(
        'SVC thô được tách ở đổi trạng thái bút hoặc sai cadence; chỉ stroke contact có ít nhất chín mẫu vào mô tả. Grid dùng khoảng 5 ms; smooth áp Savitzky–Golay bậc 2 cửa sổ 7 sau grid; clock làm tròn thời gian tương đối 1 µs rồi dùng grid. Native dùng timestamp thật cho đạo hàm vận tốc và cadence trung vị làm xấp xỉ khi tính FFT hoặc fractional. Fractional Grünwald–Letnikov bậc 0,5 và 1,5 dùng tối đa 32 hệ số; DWT packet db2 tầng 3; modulation dùng phổ envelope Hilbert; spectral và ordinal entropy, Hjorth và động học cung bổ sung statistics, trajectory, energy và FFT. Gộp median/IQR theo stroke từng task. Chấm từng block riêng, cộng độc lập vào K, bỏ từng block và so sánh các biến thể preprocessing. Inner-selected giữ ngưỡng 0,5 và chọn trên pooled inner OOF.' if phase=='A2' else
        'MultiRocket và HYDRA là transformer aeon, fit lại ở từng Train, với logistic L2 chọn C trong 3 inner fold. Tensor có 128 vị trí theo tiến trình của mỗi recording và năm kênh mỗi task: x/y đã chuẩn hóa hình dạng, log tốc độ, log áp lực và pen. Các task là kênh song song theo tiến trình, không hàm ý thời gian đồng bộ. So sánh biến đổi riêng, ghép đủ 1.036 Kinematic với embedding và fusion 50:50 với Kinematic LightGBM lịch sử. K-linear là đối chứng cùng đầu logistic của early fusion. Các cấu hình kernel giữ cố định trong nghiên cứu.')
    if phase=='A2':
        detail+=' Phân tích signal fidelity dùng 24 người chọn ngẫu nhiên bằng seed 871, không dùng nhãn. Bảng báo tỷ số theo recording so với native cho thời lượng, quãng đường, RMS tốc độ, gia tốc, jerk và pressure. [Signal fidelity](Signal_fidelity.csv)'
    report(phase,oof(rows),tables,detail)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('phase',choices=['A2','A3']); run(parser.parse_args().phase)
