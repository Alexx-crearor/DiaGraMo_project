"""Task-aware geometry and compact point-to-participant motor summaries."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from common import LOCAL, ROOT, inputs, np, write
from raw_temporal_common import recording_map, sha
from sklearn.metrics import mean_squared_error
from scipy.signal import find_peaks

EPS = 1e-10
NODES = 65


def spread(values):
    v = np.asarray(values,dtype=float)
    v = v[np.isfinite(v)]
    if not len(v):
        return [0.,0.,0.]
    lo,mid,hi = np.quantile(v,[.25,.5,.75])
    return [mid, hi-lo, np.mean(v)]


def strokes(record):
    channel = np.column_stack([record[key] for key in ('x','y','time','pressure')])
    assert np.isfinite(channel).all()
    contact = np.asarray(record['pen_status']) > 0
    step = np.diff(channel[:,2])
    split = np.flatnonzero(np.r_[True,(contact[1:]!=contact[:-1])|(step<.0001)|(step>.04000001),True])
    for start,end in zip(split[:-1],split[1:]):
        if contact[start] and end-start>=5:
            yield channel[start:end]


def grid(stroke, arc):
    xy=stroke[:,:2]
    offset = np.r_[0,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))] if arc else stroke[:,2]-stroke[0,2]
    t=np.linspace(0, offset[-1], NODES)
    _, idx=np.unique(offset,return_index=True)
    return np.column_stack([np.interp(t,offset[idx],stroke[idx,i]) for i in (0,1,3)])


def geometry(task, stroke, arc):
    xy=grid(stroke,arc)[:,:2]
    q=xy-xy.mean(axis=0)
    scale=np.sqrt(np.mean(np.sum(q*q,axis=1)))+EPS
    q=q/scale
    _, eig, basis=np.linalg.svd(q,full_matrices=False)
    z=q@basis.T
    if z[-1,0]<z[0,0]: z[:,0]*=-1
    delta=np.diff(q,axis=0)
    lengths=np.linalg.norm(delta,axis=1)
    turns=np.diff(np.unwrap(np.arctan2(delta[:,1],delta[:,0])))
    curvature=np.abs(turns)/np.maximum((lengths[1:]+lengths[:-1])/2,EPS)
    curve=spread(np.log1p(curvature))
    result=[eig[1]/max(eig[0],EPS), sum(lengths), np.linalg.norm(q[-1]-q[0]), *curve]
    if 'spiral' in task:
        # Fit a circle center using the trace, then measure linear radial drift versus polar angle.
        center=np.linalg.lstsq(np.column_stack([2*q,np.ones(len(q))]),np.sum(q*q,axis=1),rcond=None)[0][:2]
        centered=q-center
        radius=np.linalg.norm(centered,axis=1)
        theta=np.unwrap(np.arctan2(centered[:,1],centered[:,0])); theta-=theta[0]
        coef=np.linalg.lstsq(np.column_stack([theta,np.ones(len(theta))]),radius,rcond=None)[0]
        target=coef[0]*theta+coef[1]
        detail=[abs(coef[0]),np.sqrt(mean_squared_error(radius,target)),abs(theta[-1]),*spread(radius)]
    elif any(word in task for word in ('loops','saw','rainbow')):
        u,v=z.T
        v=v-np.polyval(np.polyfit(np.linspace(0,1,len(v)),v,1),np.linspace(0,1,len(v)))
        peaks,_=find_peaks(v,prominence=.10)
        dips,_=find_peaks(-v,prominence=.10)
        events=np.sort(np.r_[peaks,dips])
        spans=np.abs(np.diff(u[events]))
        # Template shape normalized in principal coordinates. The template never uses another participant.
        clock=np.linspace(0,1,len(v)); frequency=max(1,round(len(events)/2))
        distance=np.inf
        for phase in np.linspace(0,2*np.pi,12,endpoint=False):
            wave=np.sin(2*np.pi*frequency*clock+phase)
            raw_wave=(2/np.pi)*np.arcsin(wave) if 'saw' in task else abs(wave) if 'rainbow' in task else wave
            design=np.column_stack([raw_wave,np.ones(len(v))])
            target=design@np.linalg.lstsq(design,v,rcond=None)[0]
            distance=min(distance,np.sqrt(mean_squared_error(v,target)))
        detail=[len(peaks),len(dips),abs(np.max(v)+np.min(v)),*spread(spans),distance]
    else:
        # Generic drawing/writing envelope; no glyph template inferred from labels.
        detail=[*spread(z[:,1]),float(np.mean(abs(turns)>np.pi/3)),float(np.mean(np.diff(z[:,0])<0))]
    return [*result,*detail]


def motor(stroke):
    xy=stroke[:,:2]
    raw_dist=np.linalg.norm(np.diff(xy,axis=0),axis=1)
    duration=stroke[-1,2]-stroke[0,2]
    path=raw_dist.sum()
    sampled=grid(stroke,False)
    dt=duration/(NODES-1)
    velocity=np.gradient(sampled[:,:2],dt,axis=0)
    speed=np.linalg.norm(velocity,axis=1)
    acceleration=np.gradient(speed,dt)
    jerk=np.gradient(np.gradient(velocity,dt,axis=0),dt,axis=0)
    log_jerk=np.log1p(np.sum(jerk[2:-2]**2)*dt*duration**5/max(path**2,EPS))
    peaks,_=find_peaks(speed,prominence=.1*max(speed.max(),EPS))
    # Runs of like-signed acceleration are motor phases within this stroke.
    sign=acceleration>=0
    ends=np.flatnonzero(np.r_[True,sign[1:]!=sign[:-1],True])
    phases=np.array([(b-a,sign[a],np.mean(np.abs(acceleration[a:b]))) for a,b in zip(ends[:-1],ends[1:])])
    pressure=sampled[:,2]
    coordination = np.corrcoef(pressure,speed)[0,1] if pressure.std()>EPS and speed.std()>EPS else 0.
    return [duration,path,path/duration,np.median(speed),np.max(speed),len(peaks),log_jerk,
            np.mean(sign),len(phases),np.mean(phases[:,0])/NODES,
            *spread(phases[phases[:,1]==1,2]),*spread(phases[phases[:,1]==0,2]),
            np.mean(pressure),coordination]


def pack(pid_tasks):
    pid,tasks,phase,stamp=pid_tasks
    folder=LOCAL/f'{phase}_cache'
    cache=folder/f'{pid}.npz'
    if cache.exists():
        with np.load(cache) as old:
            assert old['stamp'].item()==stamp, cache
            return
    records,_,_=recording_map(pid,tasks)
    geometry_rows={'GeoTime': [],'GeoArc': []}
    motor_rows, adaptation = [], []
    for task in tasks:
        recording=records[task][1]
        segments=list(strokes(recording))
        if phase=='P2':
            for i,name in enumerate(geometry_rows):
                if segments:
                    values=np.array([geometry(task,stroke,bool(i)) for stroke in segments])
                    summary=[*np.median(values,axis=0),*np.subtract(*np.quantile(values,[.75,.25],axis=0))]
                else:
                    width=12 if 'spiral' in task else 13 if any(word in task for word in ('loops','saw','rainbow')) else 11
                    summary=[0.]* (2*width)
                geometry_rows[name].extend([len(segments),*summary])
        else:
            values=np.array([motor(stroke) for stroke in segments]) if segments else np.zeros((1,18))
            # Median phase/stroke descriptors, dispersion across strokes, and progression over the task.
            count=max(1,len(values)//3)
            progression=(np.median(values[-count:],axis=0)-np.median(values[:count],axis=0))[[0,1,2,5,6,17]]
            elapsed=recording['time'][-1]-recording['time'][0]
            pen_up=np.mean(recording['pen_status']<=0)
            median=np.median(values,axis=0)
            motor_rows.extend([len(segments),elapsed,pen_up,*median,
                               *np.subtract(*np.quantile(values,[.75,.25],axis=0)),*progression])
            adaptation.append([median[0],median[1],median[2],median[5],median[6],median[17]])
    rows=geometry_rows if phase=='P2' else {'Hierarchical': motor_rows,'Adaptation':adaptation}
    assert all(np.isfinite(v).all() for v in rows.values())
    folder.mkdir(parents=True,exist_ok=True)
    temporary=cache.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, stamp=stamp, **rows)
    temporary.replace(cache)


def cache_matrix(data, phase):
    ids, tasks=data['ids'],data['schema']['tasks']
    stamp=sha(Path(__file__))
    with ProcessPoolExecutor(max_workers=3) as pool:
        for i,_ in enumerate(pool.map(pack,[(pid,tasks,phase,stamp) for pid in ids]),1):
            if i%20==0 or i==258:
                print(phase,'cache',i,'/ 258',flush=True)


def read_matrix(data, phase):
    rows={}
    for pid in data['ids']:
        with np.load(LOCAL/f'{phase}_cache'/f'{pid}.npz') as archive:
            assert archive['stamp'].item()==sha(Path(__file__))
            for key in archive.files:
                if key!='stamp': rows.setdefault(key,[]).append(archive[key])
    return {key:np.stack(values) for key,values in rows.items()}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['P2','P3'])
    cache_matrix(inputs(),parser.parse_args().phase)
