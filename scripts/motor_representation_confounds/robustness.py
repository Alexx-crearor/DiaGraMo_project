"""Frozen-checkpoint acquisition sensitivity from physically consistent raw transforms."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd

from diagnostics import authenticated_checkpoint, score
from development import data_split, recipe_signature
from motor import assemble, motor_signature, raw_records
from p3_common import LOCAL, OUT, cohort, csv, sha, sources, write
from raw_temporal_v2_common import DEVICE, gpu_worker, resource_check, seed_all, torch
from raw_temporal_v2_lite_common import awake_during_session
from shortcut_audit.core import signature
from temporal_preprocessing_source_audit.temporal import build_model, collate_people

SCENARIOS=('identity','translation','scale','clock','pressure')
PHYSICAL=('samples','segments','pen_transitions','duration','contact_path','velocity_rms','acceleration_rms','jerk_rms')
MOTION=(*PHYSICAL,'pressure_rms','motor_acceleration_rms','motor_spike_fraction')


def perturb(record,scenario):
    if scenario=='identity':
        return record
    if scenario=='translation':
        return dict(record,x=record['x']+10.,y=record['y']-10.)
    if scenario=='scale':
        return dict(record,**{key:record[key][0]+.98*(record[key]-record[key][0]) for key in ('x','y')})
    if scenario=='clock':
        t=record['time']
        return dict(record,time=t[0]+1.005*(t-t[0]))
    if scenario=='pressure':
        return dict(record,pressure=.98*record['pressure'])
    raise ValueError(scenario)


def features(tas,records,name,scenario):
    updated={task:(key,perturb(r,scenario)) for task,(key,r) in records.items()}
    data,_,motion=assemble(tas,updated,name)
    for row,task in zip(motion,tas):
        raw=updated[task][1]
        orig=records[task][1]
        np.testing.assert_array_equal(raw['pen_status'],orig['pen_status'])
        row['pressure_rms']=float(np.sqrt(np.mean(raw['pressure']**2)))
        if 'motor_acc_energy' in row:
            row['motor_acceleration_rms']=float(np.sqrt(row['motor_acc_energy']/max(row['acceleration_valid'],1)))
            row['motor_spike_fraction']=float(row['spikes']/max(row['valid_velocity'],1))
    return data,motion


def pack_records(pid,tasks,needed):
    records=raw_records(pid,tasks)
    result={}
    packed = {}
    for name in needed:
        input_name = 'T2' if name == 'T2_reference' else name
        if input_name not in packed:
            packed[input_name] = {scenario:features(tasks,records,input_name,scenario) for scenario in SCENARIOS}
        result[name] = packed[input_name]
    return result


def items(needed_by_id,tasks):
    with ThreadPoolExecutor(max_workers=1) as worker:
        pending=None
        for pid,models in needed_by_id.items():
            next_future=worker.submit(pack_records,pid,tasks,models)
            if pending is not None:
                key,future = pending
                yield key,future.result()
            pending=pid,next_future
        if pending is not None:
            key,future=pending
            yield key,future.result()


def motion_error(reference,updated):
    differences={}
    for column in MOTION:
        old=np.asarray([r.get(column) for r in reference],dtype='float64')
        new=np.asarray([r.get(column) for r in updated],dtype='float64')
        valid=np.isfinite(old)&np.isfinite(new)
        baseline=valid&(np.abs(old)>1e-12)
        differences[f'{column}_changed']=int(np.count_nonzero(~np.isclose(old[valid],new[valid],rtol=1e-9,atol=1e-9)))
        differences[f'{column}_delta']=float(np.median(new[valid]-old[valid])) if valid.any() else None
        differences[f'{column}_ratio']=float(np.median(new[baseline]/old[baseline])) if baseline.any() else None
    return differences


@torch.inference_mode()
def probability(model,norm,person):
    item=norm.transform(person,DEVICE,'cnn')
    return float(model(collate_people([item])).double().sigmoid().detach().cpu()[0])


def inspect_models(planned):
    ids,y,schema,assignment,splits=cohort()
    stage=LOCAL/'robustness'
    stage.mkdir(parents=True,exist_ok=True)
    scope={'T0':'six_fold_oof','T2':'six_fold_oof','motor_raw':'one_locked_outer_fold',
           'T2_reference':'one_locked_outer_fold'}
    for fold,(train,test) in enumerate(splits):
        predictions={}
        for name in planned:
            if name in ('motor_raw','T2_reference'):
                _,_,_,dev,val,outer=data_split()
                if not np.array_equal(test,outer):
                    continue
                folder=LOCAL/'development'/name
                m=json.loads((folder/'result.json').read_text())
                path=folder/'best.pt'
                assert m['signature']==recipe_signature(name) and m['best_sha256']==sha(path)
                checkpoint=torch.load(path,map_location='cpu',weights_only=False)
                assert checkpoint['fit_ids']==checkpoint['normalizer'].fit_ids==ids[dev].tolist()
                assert checkpoint['validation_ids']==ids[val].tolist()
                ref=pd.read_csv(LOCAL/'DEVELOPMENT_OUTER_PREDICTIONS.csv').set_index('participant_id')[name]
            else:
                path,checkpoint,m=authenticated_checkpoint(name,fold,ids,train,test)
                ref=m.set_index('participant_id').probability
            sig=signature([sha(path),sha(Path(__file__)),motor_signature()])
            network=build_model(checkpoint['architecture']).to(DEVICE)
            network.load_state_dict(checkpoint['state'])
            network.eval().requires_grad_(False)
            predictions[name]=(network,checkpoint['normalizer'],ref,sig)
        needed_by_id={}
        for pid in ids[test]:
            todo=[]
            for name,(_,_,_,sig) in predictions.items():
                marker=stage/name/f'{pid}.json'
                if marker.is_file():
                    assert json.loads(marker.read_text())['signature']==sig
                else:
                    todo.append(name)
            if todo:
                needed_by_id[pid]=todo
        for i,(pid, data) in enumerate(items(needed_by_id,schema['tasks']),1):
            for name,scenarios in data.items():
                model,norm,stored,sig=predictions[name]
                base,ref_motion=scenarios['identity']
                ref=probability(model,norm,base)
                original = stored.loc[pid]
                np.testing.assert_allclose(ref,original,rtol=0,atol=3e-5)
                records=[]
                for scenario,(packed,motion) in scenarios.items():
                    if scenario=='identity':
                        continue
                    p=probability(model,norm,packed)
                    records.append(dict(scenario=scenario,p=p,p_reference=ref,
                                        **motion_error(ref_motion,motion)))
                write(stage/name/f'{pid}.json',dict(signature=sig,scope=scope[name],
                      identity_abs_error=abs(ref-original),rows=records))
            if i%10==0 or i==len(needed_by_id):
                print('ROBUSTNESS fold',fold,i,'/',len(needed_by_id),flush=True)
                resource_check()
    summarize()


def summarize():
    ids,y,_,assignment,_=cohort()
    frame=sources(ids,y,assignment.fold).assign(participant_id=ids,label=y,fold=assignment.fold).set_index('participant_id')
    rows=[]
    names = ['T0','T2','T2_reference','motor_raw']
    for name in names:
        for path in sorted((LOCAL/'robustness'/name).glob('*.json')):
            saved=json.loads(path.read_text())
            rows.extend(dict(participant_id=path.stem,model=name,scope=saved['scope'],
                             identity_abs_error=saved['identity_abs_error'],**r) for r in saved['rows'])
    if not rows:
        return
    individual=pd.DataFrame(rows).join(frame,on='participant_id',validate='many_to_one')
    scores, motion = [], []
    for (name,scenario,scope),part in individual.groupby(['model','scenario','scope']):
        target_n=43 if scope=='one_locked_outer_fold' else 258
        for field,label,group in [('all','all',part), *((key,str(value),group) for key in ['id_city','id_school_ppp']
                                                      for value,group in part.groupby(key) if len(group)>=10)]:
            y=group.label.to_numpy()
            p,ref=group.p.to_numpy(),group.p_reference.to_numpy()
            n0,n1=np.bincount(y,minlength=2)
            result=dict(model=name,scenario=scenario,scope=scope,source_field=field,source=label,n=len(group),n0=n0,n1=n1,
                        completed_model_coverage=len(part),expected_model_coverage=target_n,
                        prediction_agreement=float(np.mean((p>.5)==(ref>.5))),mean_abs_delta=float(np.abs(p-ref).mean()),
                        signed_mean_delta=float((p-ref).mean()))
            if min(n0,n1)>=5:
                original, variant = score(y,ref),score(y,p)
                for key in ('f1_macro','auc','brier','accuracy'):
                    result[key]=variant[key]
                    result[f'ref_{key}']=original[key]
                    result[f'delta_{key}']=variant[key]-original[key]
            else:
                acc=float(((p>.5)==y).mean())
                base=float(((ref>.5)==y).mean())
                result.update(accuracy=acc,ref_accuracy=base,delta_accuracy=acc-base)
            scores.append(result)
        for key in MOTION:
            if key.startswith('motor_') and name!='motor_raw':
                continue
            motion.append(dict(model=name,scenario=scenario,scope=scope,n=len(part),metric=key,
                changed_recordings=int(part[f'{key}_changed'].sum()),median_delta=part[f'{key}_delta'].median(),
                median_ratio=part[f'{key}_ratio'].median()))
    csv(OUT/'ACQUISITION_ROBUSTNESS.csv',scores)
    csv(OUT/'ACQUISITION_MOTION_FIDELITY.csv',motion)
    counts={name:int(individual[individual.model.eq(name)].participant_id.nunique()) for name in names}
    done=counts=={'T0':258,'T2':258,'T2_reference':43,'motor_raw':43}
    write(LOCAL/'D.json',dict(status='COMPLETED' if done else 'PARTIAL',n_by_model=counts,
          identity_max_abs_error=individual.groupby('model').identity_abs_error.max().to_dict(),
          protocol='translation +10/-10, scale 0.98, clock 1.005, pressure 0.98; one-at-a-time signals'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    names=['T0','T2','T2_reference','motor_raw']
    parser.add_argument('--models',nargs='+',choices=names,default=names)
    parser.add_argument('--summarize',action='store_true')
    args=parser.parse_args()
    if args.summarize:
        summarize()
    else:
        seed_all(42)
        assert DEVICE=='cuda'
        with gpu_worker(),awake_during_session():
            inspect_models(args.models)
