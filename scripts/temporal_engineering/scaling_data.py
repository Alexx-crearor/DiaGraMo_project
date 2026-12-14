"""Ragged T2 input for matched sampling and all-window scaling."""
from functools import lru_cache

import torch
from panels import T2, choose, normalizer
from study import cohort, np


@lru_cache(maxsize=258)
def metadata(index):
    ids=cohort()[0]['ids']
    base=T2/ids[index]
    with np.load(base.with_suffix('.npz')) as data:
        keys=('length','patch_task','patch_segment','segment_relation','statistics')
        return base,tuple(data[key] for key in keys)


@lru_cache(maxsize=32)
def samples(base):
    return np.load(base.with_suffix('.npy'),mmap_mode='c')


@lru_cache(maxsize=516)
def plan(index,coverage):
    base,(length,task,segment,relation,_)=metadata(index)
    used=np.arange(len(length))
    if coverage!='all':
        per_task=[np.flatnonzero(task==t) for t in range(14)]
        sliced=[choose(indices,12) for indices in per_task]
        selected=sliced if coverage=='12' else [indices[::2] for indices in sliced]
        used=np.concatenate(selected)
    selected_segment=segment[used]
    change=np.r_[True,np.diff(selected_segment)!=0]
    stroke=np.cumsum(change)-1
    stroke_task=task[used][change]
    timing=relation[selected_segment[change]][:,[0,2,5]]
    full_starts=np.flatnonzero(np.r_[True,np.diff(segment)!=0])
    full_counts=np.diff(np.r_[full_starts,len(segment)])
    stroke_rank=used-full_starts[selected_segment]
    return base,used,length[used],stroke,stroke_task,timing,stroke_rank,full_counts[selected_segment],int(length.sum()),len(length)


def batch(items,coverage,device,norm):
    raws,lengths,stroke,tasks,meta,ranks,spans=[],[],[],[],[],[],[]
    total_points,all_points,total_windows,all_windows=0,0,0,0
    offset=0
    for n,i in enumerate(items):
        path,used,size,ids,task,timing,rank,span,full_points,full_windows=plan(int(i),coverage)
        raw=samples(path)
        raw=raw if coverage=='all' else raw[used]
        raws.append(torch.as_tensor(raw,device=device))
        lengths.append(size)
        stroke.append(ids+offset)
        tasks.append(task+14*n)
        meta.append(timing)
        ranks.append(rank)
        spans.append(span)
        offset+=len(task)
        total_points+=int(size.sum())
        all_points+=full_points
        total_windows+=len(used)
        all_windows+=full_windows
    x=torch.cat(raws).float()
    length=torch.as_tensor(np.concatenate(lengths),device=device)
    valid=torch.arange(x.shape[1],device=device)<length[:,None]
    normalized=((x-norm[0])/norm[1]).clamp(-10,10).masked_fill(~valid[:,:,None],0.)
    return dict(x=normalized.transpose(1,2).contiguous(),raw=x,valid=valid,
                stroke=torch.as_tensor(np.concatenate(stroke),device=device,dtype=torch.long),
                task=torch.as_tensor(np.concatenate(tasks),device=device,dtype=torch.long),
                meta=torch.as_tensor(np.concatenate(meta),device=device).log1p()/4,
                rank=torch.as_tensor(np.concatenate(ranks),device=device),
                span=torch.as_tensor(np.concatenate(spans),device=device),
                task_np=np.concatenate(tasks),n=len(items),points=total_points,all_points=all_points,
                windows=total_windows,all_windows=all_windows)


def train_normalizer(indices,device):
    moments=np.stack([metadata(int(i))[1][-1] for i in indices])
    values=normalizer(moments,np.arange(len(indices)))
    return tuple(torch.as_tensor(part,device=device) for part in values)
