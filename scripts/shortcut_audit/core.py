"""Reuse baseline contracts; isolate new artifacts and participant-level outputs."""
from __future__ import annotations
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/shortcut_audit_overnight'
LOCAL=ROOT/'data/shortcut_audit_overnight'
QUALITY=['median_dt_positive','duplicate_dt_fraction','invalid_dt_fraction','large_gap_fraction',
         'x_min_observed_step','y_min_observed_step','time_min_observed_step','pressure_min_observed_step']
MOTOR=['velocity','acceleration','jerk','peaks','lifts','curvature']
CRITICAL=['data/derived/kinematic.npz','data/derived/schema.json','results/kinematic_xai/feature_mapping.csv',
          'results/cv/fold_assignments.csv','results/cv/kinematic__LightGBM.oof.csv',
          'results/cv/kinematic__LightGBM.json','results/cv/settings.json',
          'results/data_audit_v3/sensor_quality_by_participant.csv','scripts/evaluate.py','scripts/prepare.py',
          'src/diagramo/features.py','src/diagramo/branches/kinematic.py','scripts/data_audit_v3/phase_d.py']


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def array_sha(array):
    a=np.ascontiguousarray(array)
    return hashlib.sha256(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes()).hexdigest()


def signature(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,allow_nan=False).encode()).hexdigest()


def write(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    os.replace(temp,path)


def table(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.tmp')
    pd.DataFrame(rows).to_csv(temp,index=False);os.replace(temp,path)


def load_module(name,path):
    spec=importlib.util.spec_from_file_location('shortcut_baseline_'+name,ROOT/path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def baseline_modules():
    return load_module('evaluate','scripts/evaluate.py'),load_module('prepare','scripts/prepare.py')


def align(frame,ids):
    if not frame.participant_id.is_unique:raise ValueError('Duplicate participant rows; no arbitrary deduplication')
    frame=frame.set_index('participant_id')
    if not set(ids)<=set(frame.index):raise ValueError('Missing protected cohort rows')
    return frame.loc[ids].reset_index()


def inputs():
    z=np.load(ROOT/'data/derived/kinematic.npz');ids=z['ids'].astype(str);y=z['y'].astype(int);X=z['X']
    assert X.shape==(258,1036) and len(set(ids))==258 and np.array_equal(np.bincount(y),[115,143])
    fold=align(pd.read_csv(ROOT/'results/cv/fold_assignments.csv',dtype={'participant_id':str}),ids)
    assert np.array_equal(fold.label,y) and set(fold.fold)==set(range(6)) and fold.groupby('fold').size().eq(43).all()
    baseline=align(pd.read_csv(ROOT/'results/cv/kinematic__LightGBM.oof.csv',dtype={'participant_id':str}),ids)
    assert np.array_equal(baseline.label,y) and np.array_equal(baseline.fold,fold.fold)
    assert np.array_equal(baseline.prediction,(baseline.probability>.5).astype(int))
    mapping=pd.read_csv(ROOT/'results/kinematic_xai/feature_mapping.csv').sort_values('column').reset_index(drop=True)
    schema=json.loads((ROOT/'data/derived/schema.json').read_text(encoding='utf8'))
    assert np.array_equal(mapping.column,np.arange(1036)) and len(schema['tasks'])==14
    assert mapping.groupby('task_index').size().eq(74).all()
    for i,task in enumerate(schema['tasks']):
        part=mapping.iloc[i*74:(i+1)*74]
        assert part.task.eq(task).all() and part.feature.tolist()==schema['features_per_task']
    quality=align(pd.read_csv(ROOT/'results/data_audit_v3/sensor_quality_by_participant.csv',dtype={'participant_id':str}),ids)
    assert np.array_equal(quality.group,y) and quality.included.eq(True).all() and quality.recordings.eq(14).all()
    missing=set(QUALITY)-set(quality)
    if missing:raise ValueError('Required prespecified M1 columns absent: '+','.join(sorted(missing)))
    q=quality[QUALITY].apply(pd.to_numeric,errors='raise').to_numpy(float)
    assert not np.isinf(q).any()
    columns=mapping.loc[mapping.group.isin(MOTOR),'column'].to_numpy(int)
    assert len(columns)==350 and mapping.loc[columns].groupby('task').size().eq(25).all()
    return dict(ids=ids,y=y,X=X,fold=fold.fold.to_numpy(int),baseline=baseline,mapping=mapping,schema=schema,M1=q,M2=X[:,columns],motor_columns=columns)


def metrics(y,pred,prob):
    y=np.asarray(y);pred=np.asarray(pred);prob=np.asarray(prob)
    assert len(y)>0 and len(y)==len(pred)==len(prob) and np.isfinite(prob).all() and ((prob>=0)&(prob<=1)).all()
    return dict(accuracy=float(accuracy_score(y,pred)),f1_macro=float(f1_score(y,pred,labels=[0,1],average='macro',zero_division=0)),
                auc=float(roc_auc_score(y,prob)),balanced_accuracy=float(balanced_accuracy_score(y,pred)))


def normalize_record(record,epsilon=1e-12):
    """Label-free per-record transform BEFORE the unchanged Kinematic extractor.

    r=sqrt(mean((x-x[0])**2+(y-y[0])**2)); denominator=max(r,epsilon).
    All original samples enter r, including points later filtered by extractor.
    """
    x=np.asarray(record['x'],dtype=np.float64);y=np.asarray(record['y'],dtype=np.float64)
    if x.shape!=y.shape or len(x)==0 or not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('Invalid trajectory')
    a=x-x[0];b=y-y[0];radius=float(np.sqrt(np.mean(a*a+b*b)))
    normalized=dict(record)
    normalized['x']=a/max(radius,epsilon);normalized['y']=b/max(radius,epsilon)
    return normalized,radius


def bootstrap_f1(y,pred,indices):
    yy=np.asarray(y)[indices];pp=np.asarray(pred)[indices]
    tp=((yy==1)&(pp==1)).sum(1);tn=((yy==0)&(pp==0)).sum(1)
    fp=((yy==0)&(pp==1)).sum(1);fn=((yy==1)&(pp==0)).sum(1)
    def div(a,b):return np.divide(a,b,out=np.zeros_like(a,dtype=float),where=b!=0)
    return (div(2*tp,2*tp+fp+fn)+div(2*tn,2*tn+fp+fn))/2


class Budget:
    def __init__(self,hours):
        if not 0<hours<=5:raise ValueError('Session budget must be >0 and <=5hours')
        self.start=time.monotonic();self.limit=hours*3600
    def remaining(self):return self.limit-(time.monotonic()-self.start)
    def admit(self,seconds=30):
        if self.remaining()<seconds+60:raise TimeoutError('Stop before budget boundary; reserve60s for reports')
