"""Per-recording physical signal checks for preprocessing, independent of classifier fitting."""
from raw_temporal_common import recording_map
from shared import np, pd
from signals import MODES, strokes, views


def diagnostics(d):
    ids,tasks=d['ids'],d['schema']['tasks']
    selected=np.sort(np.random.default_rng(871).choice(len(ids),24,replace=False))
    columns=('duration','arc_length','velocity_rms','acceleration_rms','jerk_rms','pressure_rms')
    rows=[]
    for i in selected:
        recording,_,_=recording_map(ids[i],tasks)
        for task in tasks:
            chunks=strokes(recording[task][1])
            if not chunks: continue
            def measure(mode):
                values=[]
                for chunk in chunks:
                    t,z=views(chunk,mode)
                    velocity=np.gradient(z[:,:2],t,axis=0)
                    acc=np.gradient(velocity,t,axis=0)
                    jerk=np.gradient(acc,t,axis=0)
                    values.append([t[-1],np.linalg.norm(np.diff(z[:,:2],axis=0),axis=1).sum(),
                                   np.sqrt(np.mean(velocity**2)),np.sqrt(np.mean(acc**2)),np.sqrt(np.mean(jerk**2)),
                                   np.sqrt(np.mean(z[:,2]**2))])
                return np.median(values,axis=0)
            base=measure('native')
            for mode in MODES[1:]:
                current=measure(mode)
                rows.extend(dict(mode=mode,metric=key,ratio=new/old) for key,new,old in zip(columns,current,base) if old>1e-9)
    aggregate=[]
    for (mode,key),part in pd.DataFrame(rows).groupby(['mode','metric']):
        lo,mid,hi=np.quantile(part.ratio,[.1,.5,.9])
        aggregate.append(dict(mode=mode,metric=key,n_recordings=len(part),q10=lo,median=mid,q90=hi))
    return aggregate
