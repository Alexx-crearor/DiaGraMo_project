"""Stroke-local, lossless repacking of the fixed T2 samples."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from protocol import LOCAL, DEVICE, metadata, samples, np, torch, sha, write

CACHE=LOCAL/'capacity_cache'
WIDTHS=(256,512,1024)

def window_plan(length,segments,width):
    boundaries=np.flatnonzero(np.r_[True,np.diff(segments)!=0,True])
    offsets=np.r_[0,np.cumsum(length,dtype=np.int64)]
    starts, sizes, owners, phases=[],[],[],[]
    for stroke,(a,b) in enumerate(zip(boundaries[:-1],boundaries[1:])):
        begin,end=offsets[[a,b]]
        indices=np.arange(begin,end,width)
        count=np.minimum(width,end-indices)
        starts.extend(indices)
        sizes.extend(count)
        owners.extend([stroke]*len(indices))
        phases.extend(((indices-begin+.5*count)/(end-begin)).tolist())
    arrays=tuple(np.asarray(a,dtype=d) for a,d in zip((starts,sizes,owners,phases),('int64','int64','int64','float32')))
    assert arrays[1].sum()==length.sum()
    assert np.array_equal(arrays[0]+arrays[1],np.r_[arrays[0][1:],length.sum()])
    return arrays

@lru_cache(maxsize=258)
def pack(index):
    source,(length,task,segment,relation,_)=metadata(index)
    blob=CACHE/(source.name+'.npy')
    marker=blob.with_suffix('.json')
    stat=source.with_suffix('.npy').stat()
    fingerprint=dict(size=stat.st_size,mtime=stat.st_mtime_ns,metadata_sha=sha(source.with_suffix('.npz')))
    if not marker.is_file():
        failure=blob.with_suffix('.tmp')
        raw=samples(source)
        valid=np.arange(raw.shape[1])[None,:]<length[:,None]
        packed=raw[valid]
        assert len(packed)==length.sum() and np.isfinite(packed).all()
        CACHE.mkdir(parents=True,exist_ok=True)
        with failure.open('wb') as f:
            np.save(f,packed,allow_pickle=False)
        failure.replace(blob)
        write(marker,fingerprint)
    else:
        import json
        assert json.loads(marker.read_text())==fingerprint,marker
    return blob

@lru_cache(maxsize=774)
def get_plan(index,width):
    _, (length,task,segment,relation,_)=metadata(index)
    starts,sizes,strokes,phases=window_plan(length,segment,width)
    stroke_tasks=task[np.r_[True,np.diff(segment)!=0]]
    assert len(stroke_tasks)==len(relation)
    return starts,sizes,strokes,phases,stroke_tasks,relation

@lru_cache(maxsize=64)
def mmap(index):
    return np.load(pack(index),mmap_mode='r',allow_pickle=False)

def participant(index,width,norm,profile=None):
    started=time.perf_counter()
    starts,sizes,strokes,phase,tasks,relation=get_plan(index,width)
    source=mmap(index)
    ix=starts[:,None]+np.arange(width)
    valid=np.arange(width)[None,:]<sizes[:,None]
    ix=np.where(valid,ix,0)
    x=source[ix]
    if profile is not None:
        profile['load_and_pad_s']=time.perf_counter()-started
    def transfer(a):
        tensor=torch.from_numpy(np.ascontiguousarray(a))
        if DEVICE=='cuda':
            tensor=tensor.pin_memory()
        return tensor.to(DEVICE,non_blocking=DEVICE=='cuda')
    start=time.perf_counter()
    x,mask=transfer(x),transfer(valid)
    source_types=dict(stroke=strokes,phase=phase,task=tasks,relation=relation)
    record={key:transfer(val) for key,val in source_types.items()}
    if profile is not None:
        if DEVICE=='cuda':
            torch.cuda.synchronize()
        profile['transfer_and_pin_s']=time.perf_counter()-start
    start=time.perf_counter()
    normalized=((x.float()-norm[0])/norm[1]).clamp(-10,10).masked_fill(~mask[:,:,None],0)
    if profile is not None:
        if DEVICE=='cuda':
            torch.cuda.synchronize()
        profile['normalize_s']=time.perf_counter()-start
    return dict(record,x=normalized.transpose(1,2).contiguous(),valid=mask,
                stroke_cpu=strokes,task_cpu=tasks,points=int(sizes.sum()),windows=len(sizes))

def batch(indices,width,norm,trace=None):
    items=[participant(int(i),width,norm,trace) for i in indices]
    offsets=np.r_[0,np.cumsum([len(i['task']) for i in items])]
    return dict(x=torch.cat([i['x'] for i in items]),valid=torch.cat([i['valid'] for i in items]),
                stroke=torch.cat([item['stroke']+offset for item,offset in zip(items,offsets)]),
                stroke_cpu=np.concatenate([item['stroke_cpu']+offset for item,offset in zip(items,offsets)]),
                task=torch.cat([item['task']+14*j for j,item in enumerate(items)]),
                task_cpu=np.concatenate([item['task_cpu']+14*j for j,item in enumerate(items)]),
                phase=torch.cat([i['phase'] for i in items]),relation=torch.cat([i['relation'] for i in items]),n=len(items),
                points=sum(i['points'] for i in items),windows=sum(i['windows'] for i in items))

def prepare():
    with ThreadPoolExecutor(max_workers=2) as workers:
        for n,_ in enumerate(workers.map(pack,range(258)),1):
            if n%25==0 or n==258:
                print('Capacity cache',n,'/ 258',flush=True)

if __name__=='__main__':
    prepare()
