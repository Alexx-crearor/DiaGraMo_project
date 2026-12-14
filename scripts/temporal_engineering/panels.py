"""Extract deterministic T2 window panels without importing source metadata."""
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
import json

from study import ROOT, LOCAL, cohort, np, sha
from diagramo.temporal.preprocessing import CONTINUOUS

CAPACITY = 12
WIDTH = 256
T2 = ROOT / 'data/derived/temporal_preprocessing_source_audit/cache/T2'
BANK = LOCAL / 'window_panels'


@lru_cache(maxsize=1)
def cache_stamp():
    return sha(__file__)


def choose(indices, count):
    if len(indices) <= count:
        return indices
    return indices[np.linspace(0,len(indices)-1,count).round().astype(int)]


def pack(pid):
    src = T2 / pid
    out = BANK / f'{pid}.npz'
    stamp = cache_stamp()
    original = json.loads(src.with_suffix('.json').read_text())
    assert [src.with_suffix(s).stat().st_size for s in ('.npy','.npz')] == original['size']
    if out.exists():
        with np.load(out) as state:
            assert state['stamp'].item()==stamp and state['source'].item()==original['signature']
        return
    values=np.load(src.with_suffix('.npy'),mmap_mode='r')
    with np.load(src.with_suffix('.npz')) as meta:
        n,task,seg = (meta[key] for key in ('length','patch_task','patch_segment'))
        relation=meta['segment_relation']
        stats=meta['statistics']
    panel=np.zeros((14,CAPACITY,WIDTH,21),dtype=np.float16)
    lengths=np.zeros((14,CAPACITY),dtype=np.int16)
    timing=np.zeros((14,CAPACITY,4),dtype=np.float32)
    total=np.zeros(14,dtype=int)
    for t in range(14):
        indices=np.flatnonzero(task==t)
        total[t]=n[indices].sum()
        for w,i in enumerate(choose(indices,CAPACITY)):
            length=int(n[i])
            panel[t,w,:length]=values[i,:length]
            if i+1<len(n) and n[i]==128 and seg[i+1]==seg[i]:
                panel[t,w,128:128+n[i+1]]=values[i+1,:n[i+1]]
                length+=int(n[i+1])
            lengths[t,w]=length
            timing[t,w]=[relation[seg[i],0], relation[seg[i],2], relation[seg[i],5], total[t]*.005]
    assert np.isfinite(panel).all() and (lengths[:,0]>0).all()
    BANK.mkdir(parents=True,exist_ok=True)
    tmp=out.with_suffix('.tmp.npz')
    np.savez(tmp,x=panel,length=lengths,timing=timing,total=total,statistics=stats,stamp=stamp,source=original['signature'])
    tmp.replace(out)


def prepare():
    data,_=cohort()
    with ThreadPoolExecutor(3) as workers:
        for i,_ in enumerate(workers.map(pack,data['ids']),1):
            if i%40==0 or i==258:
                print('Panels',i,'/ 258',flush=True)


@lru_cache(maxsize=1)
def arrays():
    data,_=cohort()
    values, lengths, timing, stats, total = [],[],[],[],[]
    for pid in data['ids']:
        pack(pid)
        with np.load(BANK/f'{pid}.npz') as f:
            for target,key in zip((values,lengths,timing,stats,total),('x','length','timing','statistics','total')):
                target.append(f[key])
    return tuple(np.stack(a) for a in (values,lengths,timing,stats,total))


def normalizer(stats,train):
    mean, second = stats[train].mean(0)
    scale = np.maximum(np.sqrt(np.maximum(second-mean*mean,0.)),.1)
    flags=np.setdiff1d(np.arange(len(mean)),CONTINUOUS)
    mean[flags]=0.
    scale[flags]=1.
    return mean.astype('float32'),scale.astype('float32')


if __name__=='__main__':
    prepare()
