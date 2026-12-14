"""Nested convolution benchmarks on fixed-duration physical windows."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import time

from study import ROOT, LOCAL, cohort, collect, fold_checkpoint, groups, np, pd, publish, scores, sha, signature, write
from benchmark import linear
from raw_temporal_common import recording_map

CACHE=LOCAL/'physical_windows'
CADENCE=.005
LENGTH=64
COUNT=4
BUDGETS={'MultiRocket':(336,840),'HYDRA':(8,16)}


def windows(record):
    t=record['time']
    pen=record['pen_status']
    dt=np.diff(t)
    cuts=np.flatnonzero(np.r_[True,(pen[1:]!=pen[:-1])|(dt<.0001)|(dt>.04000001),True])
    frames=[]
    for begin,end in zip(cuts[:-1],cuts[1:]):
        relative=t[begin:end]-t[begin]
        opportunities=int((relative[-1]+1e-9)/(LENGTH*CADENCE))
        for w in range(opportunities):
            at=(np.arange(LENGTH)+w*LENGTH)*CADENCE
            xy=np.stack([np.interp(at,relative,record[name][begin:end]) for name in ('x','y')])
            xy-=xy[:,:1]
            speed=np.r_[0,np.linalg.norm(np.diff(xy,axis=1),axis=0)/CADENCE]
            pressure=np.interp(at,relative,record['pressure'][begin:end])
            frames.append(np.vstack((np.sign(xy)*np.log1p(abs(xy)), np.log1p(speed),
                                      np.log1p(np.maximum(pressure,0)), np.full(LENGTH,pen[begin]))))
    if not frames:
        return np.empty((0,5,LENGTH),dtype='float32'),0
    chosen=np.linspace(0,len(frames)-1,min(COUNT,len(frames))).round().astype(int)
    return np.array(frames,dtype='float32')[chosen],len(frames)


def pack(job):
    pid,tasks=job
    path=CACHE/f'{pid}.npz'
    stamp=sha(__file__)
    if path.exists():
        with np.load(path) as saved:
            assert saved['stamp'].item()==stamp
        return
    records,_,_=recording_map(pid,tasks)
    x=np.zeros((14,COUNT,5,LENGTH),dtype='float32')
    present=np.zeros((14,COUNT),dtype=bool)
    counts=[]
    for ti,task in enumerate(tasks):
        chosen,total=windows(records[task][1])
        x[ti,:len(chosen)]=chosen
        present[ti,:len(chosen)]=True
        counts.append(total)
    assert np.isfinite(x).all() and present.any()
    tmp=path.with_suffix('.tmp.npz')
    np.savez(tmp,x=x,present=present,counts=counts,stamp=stamp)
    tmp.replace(path)


@lru_cache(maxsize=1)
def tensors():
    data,_=cohort()
    cache=[]
    for pid in data['ids']:
        with np.load(CACHE/f'{pid}.npz') as saved:
            cache.append(tuple(saved[key] for key in ('x','present','counts')))
    return tuple(np.stack(a) for a in zip(*cache))


def prepare():
    CACHE.mkdir(parents=True,exist_ok=True)
    data,_=cohort()
    with ThreadPoolExecutor(3) as pool:
        for i,_ in enumerate(pool.map(pack,[(p,data['schema']['tasks']) for p in data['ids']]),1):
            if i%40==0 or i==258:
                print('Physical windows',i,'/ 258',flush=True)


def convolution(name,budget,train,test):
    from aeon.transformations.collection.convolution_based import MultiRocket,HydraTransformer

    start=time.perf_counter()
    x,m,_=tensors()
    transform=(MultiRocket(n_kernels=budget,max_dilations_per_kernel=8,random_state=42,n_jobs=2)
               if name=='MultiRocket' else HydraTransformer(n_kernels=8,n_groups=budget,random_state=42,n_jobs=2))
    reference=x[train][m[train]]
    transform.fit(reference)
    def matrix(indices):
        present=m[indices]
        raw=np.asarray(transform.transform(x[indices][present]))
        if name=='HYDRA':
            raw=np.sqrt(np.maximum(raw,0))
        index=np.nonzero(present)
        summed=np.zeros((len(indices),14,raw.shape[1]),dtype='float32')
        np.add.at(summed,index[:2],raw)
        averages=summed/present.sum(2).clip(1)[:,:,None]
        # Keep global shape and separate portions of the fixed task registry.
        grouped=np.column_stack([part.mean(1) for part in np.array_split(averages,3,axis=1)])
        return np.column_stack((averages.mean(1),grouped,present.sum(2)))
    train_x,test_x=matrix(train),matrix(test)
    assert np.isfinite(train_x).all() and np.isfinite(test_x).all()
    return (train_x,test_x),time.perf_counter()-start


def fold(foldnum):
    data,_=cohort()
    train,test,inner=groups(foldnum)
    trials, results, costs = [],{},[]
    y=data['y']
    truth=y[np.concatenate([v for _,v in inner])]
    for family,budgets in BUDGETS.items():
        candidates=[]
        for budget in budgets:
            feats=[]
            for i,(a,b) in enumerate(inner):
                pair,elapsed=convolution(family,budget,a,b)
                feats.append(pair)
                costs.append(dict(fold=foldnum,inner=i,model=family,budget=budget,seconds=elapsed,features=pair[0].shape[1]))
            for c in (.001,.01,.1):
                pred=np.concatenate([linear(z,y[a],c) for z,(a,_) in zip(feats,inner)])
                measured=scores(truth,pred)
                candidates.append(dict(fold=foldnum,model=family,budget=budget,c=c,
                                       inner_f1=measured['f1_macro'],inner_auc=measured['auc']))
        choice=max(candidates,key=lambda row:(row['inner_f1'],row['inner_auc']))
        trials.extend(dict(**r,selected=r is choice) for r in candidates)
        panel,elapsed=convolution(family,choice['budget'],train,test)
        costs.append(dict(fold=foldnum,inner=-1,model=family,budget=choice['budget'],seconds=elapsed,features=panel[0].shape[1]))
        results[family]=linear(panel,y[train],choice['c']).tolist()
    return dict(p=results, trials=trials, costs=costs)


def run():
    stamp=signature([sha(__file__),sha(ROOT/'results/cv/fold_assignments.csv')])
    data,_=cohort()
    _,present,counts=tensors()
    prior=pd.read_csv(ROOT/'data/derived/advanced_signal/A3/oof.csv')
    baseline={f'{name} A3 progress':prior[prior.model.eq(name)].set_index('participant_id').loc[data['ids']].probability.to_numpy()
              for name in BUDGETS}
    rows=[]
    for i in range(6):
        rows.append(fold_checkpoint('D3_Convolution',str(i),stamp,lambda:fold(i)))
        print('Physical convolution',i,'complete',flush=True)
    coverage=[dict(task=t,eligible_windows=int(total),sampled=int(sampled),participants_with_window=int(n))
              for t,total,sampled,n in zip(data['schema']['tasks'],counts.sum(0),present.sum((0,2)),present.any(2).sum(0))]
    publish('D3_Convolution',{**baseline,**collect([r['p'] for r in rows])},
            dict(Inner_trials=[r for row in rows for r in row['trials']],
                 Compute=[r for row in rows for r in row['costs']],Window_coverage=coverage),
            'Cửa sổ rời dài 320 ms theo lưới 5 ms, lấy tối đa bốn cửa sổ theo tiến trình của mỗi task. '
            'Cửa sổ không đi qua đổi pen, khoảng sai clock hay gap >40 ms. Không nội suy cho đủ chiều dài khi đoạn quá ngắn. '
            'Transform aeon 1.1.0 fit trên những cửa sổ của Train. Chọn budget kernel và C logistic L2 theo pooled inner OOF. '
            'Gộp trung bình cửa sổ theo task và ba phần trong registry. A3 dùng 128 điểm cho toàn recording và được giữ làm đối chứng lịch sử.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['cache','pilot','cv'])
    args=p.parse_args()
    if args.stage=='cache':
        prepare()
    elif args.stage=='pilot':
        a,b=groups(0)[2][0]
        _,seconds=convolution('MultiRocket',336,a,b)
        write(LOCAL/'convolution_pilot.json',dict(seconds=seconds,n_train=len(a),n_valid=len(b)))
    else:
        run()
