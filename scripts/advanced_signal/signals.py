"""Stroke-local fractional, wavelet, modulation, entropy and trajectory features."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scipy import signal as sp
from shared import LOCAL, cohort, np, sha
from raw_temporal_common import recording_map

EPS=1e-12
MODES=('native','grid','smooth','clock')
BLOCKS=('Fractional','WaveletPacket','Modulation','SpectralEntropy','Nonlinear','TrajectoryEnergyFFT')
WIDTH=(4,8,5,4,5,10)


def strokes(r):
    t=r['time']; pen=r['pen_status']>0; dt=np.diff(t)
    cuts=np.flatnonzero(np.r_[True,(pen[1:]!=pen[:-1])|(dt<.0001)|(dt>.04000001),True])
    z=np.column_stack([t,r['x'],r['y'],r['pressure']])
    return [z[a:b] for a,b in zip(cuts[:-1],cuts[1:]) if pen[a] and b-a>=9]


def views(stroke,mode):
    t=stroke[:,0]-stroke[0,0]; z=stroke[:,1:]
    if mode=='clock':
        t=np.round(t,6)
        assert np.all(np.diff(t)>0)
    if mode!='native':
        grid=np.linspace(0,t[-1],min(4096,max(9,int(round(t[-1]/.005))+1)))
        z=np.column_stack([np.interp(grid,t,v) for v in z.T]); t=grid
    if mode=='smooth':
        z=sp.savgol_filter(z,7,2,axis=0)
    return t,z


def distribution(a):
    q=np.asarray(a,dtype=float)
    return q/max(q.sum(),EPS)


def spectral(v):
    centered=v-v.mean()
    power=np.abs(np.fft.rfft(centered*np.hanning(len(v))))**2
    q=distribution(power[1:]); f=np.linspace(0,1,len(q))
    h=-np.sum(q*np.log(np.maximum(q,EPS)))/np.log(max(2,len(q)))
    centroid=float(q@f)
    hi=float(q[f>=.3].sum())
    return q,h,centroid,hi


def fractional(v,dt):
    rows=[]
    for alpha in (.5,1.5):
        w=[1.]
        for k in range(1,min(32,len(v))): w.append(w[-1]*(k-1-alpha)/k)
        transformed=sp.lfilter(w,[1.],v-v[0])[len(w)//2:]/dt**alpha
        rows.extend(np.log1p([np.sqrt(np.mean(transformed**2)),np.quantile(abs(transformed),.9)]))
    return rows


def describe(stroke,mode):
    import pywt
    t,z=views(stroke,mode); dt=float(np.median(np.diff(t))); xy=z[:,:2]; pressure=z[:,2]
    velocity=np.gradient(xy,t,axis=0); speed=np.linalg.norm(velocity,axis=1)
    movement=np.diff(xy,axis=0); length=np.linalg.norm(movement,axis=1).sum()
    phase=np.unwrap(np.arctan2(movement[:,1],movement[:,0])); turns=np.diff(phase)
    q,h,centroid,hi=spectral(speed)
    wp=pywt.WaveletPacket(data=speed-speed.mean(),wavelet='db2',mode='symmetric',maxlevel=3)
    band=distribution([float(np.dot(n.data,n.data)) for n in wp.get_level(3,'freq')])
    env=np.abs(sp.hilbert(speed-speed.mean())); _,mh,mc,mhi=spectral(env)
    _,ph,pc,phi=spectral(pressure)
    ordinal=np.argsort(np.lib.stride_tricks.sliding_window_view(speed,3),axis=1,kind='stable')
    _,counts=np.unique(ordinal,axis=0,return_counts=True); prob=distribution(counts)
    entropy=-np.sum(prob*np.log(np.maximum(prob,EPS)))/np.log(6)
    s0=max(speed.std(),EPS); s1=np.diff(speed).std(); s2=np.diff(speed,n=2).std()
    nonlinear=[entropy,s1/s0,(s2/max(s1,EPS))/(max(s1,EPS)/s0),float(np.mean(np.abs(turns)>.5)),
               np.median(abs(speed-np.median(speed)))/s0]
    spectral_entropy=[h,ph,centroid,pc]
    trajectory=[length,t[-1],np.linalg.norm(xy[-1]-xy[0])/max(length,EPS),np.mean(abs(turns)),
                np.log1p(np.mean(speed**2)),np.log1p(np.mean(pressure**2)),hi,phi,
                np.quantile(speed,.9),np.quantile(speed,.25)]
    return (fractional(speed,dt),band,[mh,mc,mhi,np.std(env)/max(np.mean(env),EPS),np.log1p(np.mean(env**2))],
            spectral_entropy,nonlinear,trajectory)


def sequence(r):
    # Normalized recording progress, without joining convolution across task boundaries.
    at=np.linspace(0,len(r['x'])-1,128); index=np.arange(len(r['x']))
    xy=np.column_stack([r['x'],r['y']]); xy=xy-xy[0]
    scale=max(np.sqrt(np.mean(np.sum(xy**2,axis=1))),EPS)
    step=np.diff(r['time']); good=(step>=.0001)&(step<=.04000001)
    speed=np.r_[0,np.divide(np.linalg.norm(np.diff(xy,axis=0),axis=1),step,out=np.zeros(len(step)),where=good)]
    z=np.column_stack([xy/scale,np.log1p(speed),np.log1p(np.maximum(r['pressure'],0)),r['pen_status']>0])
    return np.stack([np.interp(at,index,c) for c in z.T]).astype('float32')


def pack(job):
    pid,tasks=job; path=LOCAL/'raw_cache'/f'{pid}.npz'; stamp=sha(Path(__file__))
    if path.exists():
        with np.load(path) as f: assert f['stamp'].item()==stamp
        return
    records,_,_=recording_map(pid,tasks)
    values={f'{mode}_{block}':[] for mode in MODES for block in BLOCKS}
    series=[]; qc=[]
    for task in tasks:
        r=records[task][1]; seq=strokes(r); series.append(sequence(r)); dt=np.diff(r['time'])
        qc.append([len(seq),int((dt<=0).sum()),int((dt>.04000001).sum())])
        for mode in MODES:
            features=[describe(s,mode) for s in seq]
            for i,(block,width) in enumerate(zip(BLOCKS,WIDTH)):
                a=np.array([s[i] for s in features],dtype='float64').reshape((-1,width)) if features else np.zeros((1,width))
                q=np.quantile(a,[.25,.5,.75],axis=0)
                values[f'{mode}_{block}'].extend([len(seq),*q[1],*(q[2]-q[0])])
    assert all(np.isfinite(v).all() for v in values.values())
    path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,stamp=stamp,series=np.concatenate(series,axis=0),qc=qc,**values)
    tmp.replace(path)


def data():
    cohort_data,_=cohort(); result={}; stamp=sha(Path(__file__))
    for pid in cohort_data['ids']:
        with np.load(LOCAL/'raw_cache'/f'{pid}.npz') as archive:
            assert archive['stamp'].item()==stamp
            for key in archive.files:
                if key!='stamp': result.setdefault(key,[]).append(archive[key])
    return {key:np.stack(value) for key,value in result.items()}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args(); cohort_data,_=cohort()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,_ in enumerate(pool.map(pack,[(pid,cohort_data['schema']['tasks']) for pid in cohort_data['ids']]),1):
            if i%20==0 or i==258: print('Raw features',i,'/ 258',flush=True)
