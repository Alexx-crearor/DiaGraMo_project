"""Stroke-local motor channels on the locked T2 timeline and 21-channel backbone."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from p3_common import LOCAL, PRIOR_LOCAL, cohort, sha, write
from raw_temporal_common import raw_svc_path, recording_map
from shortcut_audit.core import signature
from temporal_preprocessing_source_audit.cache import atomic_numpy, cache_signature, manifest
from temporal_preprocessing_source_audit.signals import PATCH, motion_summary, transform
from diagramo.temporal.segmentation import groups, windows

CHANGED = (8,9,11,12)


@lru_cache(maxsize=1)
def motor_signature():
    return signature([cache_signature(),sha(Path(__file__))])


def motor_channels(raw, pre):
    """Replace isolated derivative spikes while retaining raw positions, speed, and masks."""
    velocity = pre['physical'][:,8:10].copy()
    valid = pre['velocity_valid']
    eligible = np.flatnonzero(valid[2:] & valid[1:-1] & valid[:-2])+1
    left,center,right = [velocity[eligible+s] for s in (-1,0,1)]
    local_disagreement = np.linalg.norm(right-left,axis=1)
    deviation = np.linalg.norm(center-(left+right)/2,axis=1)
    expected_speed = (np.linalg.norm(left,axis=1)+np.linalg.norm(right,axis=1))/2
    spike = deviation > np.maximum(4*local_disagreement,.25*expected_speed+1e-8)
    at = eligible[spike]
    velocity[at] = np.median(np.stack([left[spike],center[spike],right[spike]]),axis=0)
    acceleration = np.zeros_like(velocity)
    spacing=(pre['dt'][1:]+pre['dt'][:-1])/2
    np.divide(np.diff(velocity,axis=0),spacing[:,None],out=acceleration[1:],
              where=pre['acceleration_valid'][1:,None])
    xy=np.column_stack([raw['x'],raw['y']])
    delta=np.diff(xy,axis=0)
    u,v=delta[:-1],delta[1:]
    denominator=np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1)*np.linalg.norm(u+v,axis=1)
    curvature=np.zeros(len(velocity))
    np.divide(2*(u[:,0]*v[:,1]-u[:,1]*v[:,0]),denominator,out=curvature[2:],
              where=pre['acceleration_valid'][2:] & (denominator>1e-12))
    channels=np.column_stack([velocity,np.linalg.norm(acceleration,axis=1),curvature])
    values=pre['values'].copy()
    values[:,CHANGED]=np.sign(channels)*np.log1p(np.abs(channels))
    assert np.isfinite(values).all()
    ref=np.linalg.norm(pre['physical'][:,11:13],axis=1)
    original_energy = float(np.sum(ref**2))
    motor_energy = float(np.sum(np.linalg.norm(acceleration,axis=1)**2))
    return values, dict(spikes=len(at),valid_velocity=int(valid.sum()),
                       original_acc_energy=original_energy,motor_acc_energy=motor_energy)


def pack_one(raw, pre, values, t0):
    inventory=windows(pre,PATCH)
    length=(inventory[:,1]-inventory[:,0]).astype('int32')
    width=np.arange(PATCH)[None,:]
    at=inventory[:,0,None].astype(int)+width
    valid=width<length[:,None]
    half=values.astype('float16')
    x=np.zeros((len(length),PATCH,21),dtype='float16')
    x[valid]=half[at[valid]]
    local=inventory[:,2].astype('int64')
    starts=np.flatnonzero(pre['boundary'])
    ends=np.r_[starts[1:],len(values)]-1
    if t0:
        # T0 historically sums within each padded window at float32 before segment pooling.
        xy=x[:,:,:2].astype('float32')
        xy=np.sign(xy)*np.expm1(np.abs(xy))
        centers=np.zeros((len(starts),2),dtype='float64')
        np.add.at(centers,local,xy.sum(1))
    else:
        xy=half[:,:2].astype('float32')
        xy=np.sign(xy)*np.expm1(np.abs(xy))
        centers=np.add.reduceat(xy.astype('float64'),starts,axis=0)
    centers/= (ends-starts+1)[:,None]
    clock=pre['time']-pre['time'][0]
    relation=np.column_stack([clock[starts],clock[ends],clock[ends]-clock[starts],centers,
                             pre['pen'][starts],np.arange(len(starts))]).astype('float32')
    return x,length,local,relation


def assemble(tasks, records, name):
    model_representation='T0' if name=='T0' else 'T2'
    x_parts, length_parts, segments, relation_parts, patch_tasks, segment_tasks = ([] for _ in range(6))
    diagnostics=[]
    total=np.zeros((2,21),dtype='float64')
    offset=0
    for task_i,task in enumerate(tasks):
        raw,pre=transform(records[task][1],model_representation)
        values,motor = motor_channels(raw,pre) if name=='motor_raw' else (pre['values'],{})
        x,length,local,relation=pack_one(raw,pre,values,name=='T0')
        full=values.astype('float64')
        total+=np.stack([full.sum(0),np.square(full).sum(0)])
        x_parts.append(x)
        length_parts.append(length)
        segments.append(local+offset)
        relation_parts.append(relation)
        patch_tasks.append(np.full(len(x),task_i,dtype='int64'))
        segment_tasks.append(np.full(len(relation),task_i,dtype='int64'))
        offset+=len(relation)
        diagnostics.append(dict(task=task,**motion_summary(raw,pre),**motor))
    segment_task=np.concatenate(segment_tasks)
    task_groups=groups(segment_task,32)
    result=dict(x=np.concatenate(x_parts),length=np.concatenate(length_parts),patch_task=np.concatenate(patch_tasks),
                patch_segment=np.concatenate(segments),segment_relation=np.concatenate(relation_parts),
                segment_task=segment_task,task_groups=task_groups,task_group_task=segment_task[task_groups[:,0]])
    return result,total/result['length'].sum(),diagnostics


def raw_records(pid,tasks):
    records,_,merged=recording_map(pid,tasks)
    protected=manifest()[pid]
    assert sha(merged)==protected['source_sha256']
    for task in tasks:
        assert sha(raw_svc_path(pid,records[task][0]))==protected['raw_source_sha256'][task]
    return records


def cache_person(job):
    pid,tasks=job
    folder=LOCAL/'motor_cache'
    marker=folder/f'{pid}.json'
    if marker.is_file():
        saved=json.loads(marker.read_text())
        assert saved['signature']==motor_signature() and all((folder/f'{pid}.{ext}').is_file() for ext in ('npy','npz'))
        return saved['diagnostics']
    data,stats,diagnostics=assemble(tasks,raw_records(pid,tasks),'motor_raw')
    x=data.pop('x')
    old=np.load(PRIOR_LOCAL/'cache/T2'/f'{pid}.npy',mmap_mode='r')
    keep=tuple(i for i in range(21) if i not in CHANGED)
    np.testing.assert_array_equal(x[:,:,keep],old[:,:,keep])
    with np.load(PRIOR_LOCAL/'cache/T2'/f'{pid}.npz') as ref:
        for key,value in data.items():
            np.testing.assert_array_equal(value,ref[key])
    atomic_numpy(folder/f'{pid}.npy',np.save,x)
    atomic_numpy(folder/f'{pid}.npz',np.savez_compressed,**data,statistics=stats)
    write(marker,dict(signature=motor_signature(),diagnostics=diagnostics))
    return diagnostics


@lru_cache(maxsize=258)
def load_person(pid):
    folder=LOCAL/'motor_cache'
    assert json.loads((folder/f'{pid}.json').read_text())['signature']==motor_signature()
    with np.load(folder/f'{pid}.npz') as archive:
        data={name:archive[name] for name in archive.files if name!='statistics'}
    return dict(x=np.load(folder/f'{pid}.npy',mmap_mode='c'),**data)


def moments(ids):
    out=[]
    for pid in ids:
        root=LOCAL/'motor_cache'
        assert json.loads((root/f'{pid}.json').read_text())['signature']==motor_signature()
        with np.load(root/f'{pid}.npz') as data:
            out.append(data['statistics'])
    return np.stack(out)


def prepare(workers):
    from p3_common import OUT,csv
    ids,_,schema,_,_=cohort()
    rows=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,records in enumerate(pool.map(cache_person,[(pid,schema['tasks']) for pid in ids]),1):
            rows.extend(records)
            if i%25==0 or i==258:
                print('MOTOR CACHE',i,'/ 258',flush=True)
    by_task=[]
    for name in schema['tasks']:
        part=[row for row in rows if row['task']==name]
        by_task.append(dict(task=name,recordings=len(part),**{k:sum(row[k] for row in part) for k in
            ['spikes','valid_velocity','original_acc_energy','motor_acc_energy']}))
    csv(OUT/'MOTOR_INPUT_FIDELITY.csv',by_task)
    write(LOCAL/'C_cache.json',dict(status='COMPLETED',participants=len(ids),recordings=len(rows),signature=motor_signature()))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=3)
    prepare(parser.parse_args().workers)
