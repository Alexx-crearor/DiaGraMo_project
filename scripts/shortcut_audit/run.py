"""CPU-only M1–M3; immutable protocol, resumable folds and read-only source inputs."""
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('MKL_NUM_THREADS','4')
import argparse
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import time
import warnings
if __package__ in {None,''}:
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]));__package__='scripts.shortcut_audit'
from .core import *
import joblib
from threadpoolctl import threadpool_limits


def protected_snapshot():
    target=LOCAL/'protected_before.json'
    if not target.exists():
        paths=set(subprocess.check_output(['git','ls-files'],cwd=ROOT,text=True).splitlines())|set(CRITICAL)
        # Hash persisted model weights too; raw identity sources are checked during extraction.
        for base in [ROOT/'data',ROOT/'results',ROOT/'.cache']:
            for p in base.rglob('*'):
                if p.is_file() and p.suffix.lower() in {'.pt','.pth','.joblib','.safetensors'} and not p.is_relative_to(LOCAL):
                    paths.add(p.relative_to(ROOT).as_posix())
        rows=[dict(path=p,sha256=sha(ROOT/p)) for p in sorted(paths) if not p.startswith(('scripts/shortcut_audit/','results/shortcut_audit_overnight/','tests/shortcut_audit/'))]
        write(target,rows)
        write(OUT/'PRESERVATION_BEFORE.json',dict(files=len(rows),exact_paths='Ignored local manifest only',manifest_sha256=sha(target),reference_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()))


def lock(data):
    evaluate,prepare=baseline_modules()
    settings=json.loads((ROOT/'results/cv/settings.json').read_text())
    estimator=evaluate.classifiers(42)['LightGBM']
    assert estimator.get_params()==settings['classifiers']['LightGBM']
    assert prepare.TASKS==data['schema']['tasks']
    value=dict(seed=42,cohort=258,target='group',folds=6,fold_source='results/cv/fold_assignments.csv',
        models=['M0','M1','M2','M3'],M0='Reuse saved protected Kinematic LightGBM OOF; no refit',
        M1_whitelist=QUALITY,M1_input='Existing original-SVC quality audit; arithmetic mean per recording within participant',
        M2_groups=MOTOR,M2_features=350,M3_features=1036,
        M3_input='Original unresampled per-record signal arrays in clean_data merged JSON, exactly as scripts/prepare.py baseline; do not substitute original SVC exporter path',
        M3_normalization='For every original recording: subtract first x/y, divide both by max(sqrt(mean((x-x0)^2+(y-y0)^2)),1e-12); before extractor timestamp filtering; all other channels unchanged',
        M3_identity_required='All258 participants and3612recordings; same extractor,task order,74feature names; rtol1e-6 atol1e-6; report exact equality separately',
        estimator=estimator.get_params(),pipeline=['SimpleImputer median','VarianceThreshold threshold0','StandardScaler','Original LightGBM'],
        preprocessing_fit_scope='Outer Train only; same immutable baseline factory for M1/M2/M3',
        threshold='Original estimator.predict; assert equals probability>0.5; no threshold tuning',
        bootstrap=dict(replicates=2000,seed=42,sampling='Unstratified IID participant resampling; identical indices for all model contrasts; fitted models fixed',primary='Delta pooled Macro-F1 versus M0'),
        no_feature_search=True,no_test_model_selection=True,cpu_threads=4,gpu_used=False,
        source_checksums={p:sha(ROOT/p) for p in CRITICAL},
        code_checksums={p.relative_to(ROOT).as_posix():sha(p) for p in (ROOT/'scripts/shortcut_audit').rglob('*.py')},
        dependencies={k:importlib.metadata.version(k) for k in ['numpy','pandas','scikit-learn','lightgbm','scipy']})
    path=OUT/'LOCKED_CONFIG.json'
    if path.exists():
        old=json.loads(path.read_text(encoding='utf8'))
        if old!=value:raise ValueError('Locked config/source/code changed; do not resume under a different recipe')
    else:
        write(path,value)
        write(OUT/'LOCK_VALIDATION.json',dict(locked_before_M1_M2_M3_scores=True,config_sha256=sha(path),created_epoch=time.time()))
    return evaluate,prepare,value


def feature_rows(data):
    rows=[]
    for model in ['M0','M2','M3']:
        frame=data['mapping'] if model!='M2' else data['mapping'].iloc[data['motor_columns']]
        for r in frame.itertuples():
            rows.append(dict(model=model,column_in_model=sum(1 for x in rows if x['model']==model),baseline_column=int(r.column),task=r.task,
                feature=r.feature,group=r.group,full_name=r.full_name,
                source='Baseline cache' if model in ['M0','M2'] else 'Per-record spatial normalization + unchanged baseline extractor'))
    for i,name in enumerate(QUALITY):rows.append(dict(model='M1',column_in_model=i,baseline_column=None,task='participant aggregate over14recordings',feature=name,group='acquisition_quality_proxy',full_name=name,source='Existing sensor_quality_by_participant.csv; whitelist only'))
    table(OUT/'FEATURE_GROUPS.csv',rows)


def oof_frame(data,predictions,model):
    rows=[]
    for fold,r in predictions.items():
        te=np.flatnonzero(data['fold']==int(fold))
        for i,pred,prob in zip(te,r['prediction'],r['probability']):
            rows.append(dict(participant_id=data['ids'][i],label=int(data['y'][i]),fold=int(fold),prediction=int(pred),probability=float(prob)))
    frame=pd.DataFrame(rows)
    if len(frame):
        assert frame.participant_id.is_unique
        frame=align(frame,data['ids']) if len(frame)==258 else frame
        table(LOCAL/f'{model}_oof.csv',frame)
    return frame


def fit_model(model,X,data,evaluate,cfg,budget,status):
    assert X.shape[0]==258 and not np.isinf(X).any()
    recipe=signature(dict(config_sha256=sha(OUT/'LOCKED_CONFIG.json'),X=array_sha(X),labels=array_sha(data['y']),ids=array_sha(data['ids']),folds=array_sha(data['fold'])))
    predictions={};fold_evidence=[]
    status['models'][model]=dict(status='RUNNING',features=X.shape[1],completed_folds=0)
    for fold in range(6):
        budget.admit();tr=np.flatnonzero(data['fold']!=fold);te=np.flatnonzero(data['fold']==fold)
        assert len(tr)==215 and len(te)==43 and not set(data['ids'][tr])&set(data['ids'][te])
        pointer=LOCAL/f'fits/{model}/fold{fold}.json';t=time.perf_counter()
        if pointer.exists():
            r=json.loads(pointer.read_text(encoding='utf8'))
            assert r['recipe']==recipe and r['train_indices']==tr.tolist() and r['test_indices']==te.tolist()
            checkpoint=LOCAL/r['checkpoint']
            if sha(checkpoint)!=r['checkpoint_sha256']:raise ValueError('New checkpoint integrity check failed')
            pipe=joblib.load(checkpoint)
            np.testing.assert_allclose(pipe.predict_proba(X[te])[:,1],r['probability'],rtol=0,atol=1e-12)
            assert np.array_equal(pipe.predict(X[te]),r['prediction'])
            action='REPLAY_NO_REFIT'
        else:
            pipe=evaluate.build_pipeline('LightGBM',evaluate.classifiers(42)['LightGBM'])
            with warnings.catch_warnings(record=True) as caught,threadpool_limits(limits=4):
                pipe.fit(X[tr],data['y'][tr])
            pred=pipe.predict(X[te]);prob=pipe.predict_proba(X[te])[:,1]
            assert np.array_equal(pred,prob>.5)
            temp=LOCAL/f'fits/{model}/fold{fold}.joblib.tmp';temp.parent.mkdir(parents=True,exist_ok=True)
            joblib.dump(pipe,temp);checksum=sha(temp);checkpoint=temp.parent/f'fold{fold}_{checksum}.joblib'
            if not checkpoint.exists():os.replace(temp,checkpoint)
            # Content-addressed checkpoint is committed only by this atomic metadata pointer.
            r=dict(recipe=recipe,fold=fold,train_indices=tr.tolist(),test_indices=te.tolist(),
                prediction=pred.tolist(),probability=prob.tolist(),checkpoint=checkpoint.relative_to(LOCAL).as_posix(),checkpoint_sha256=checksum,
                wall_seconds=time.perf_counter()-t,features_before=int(X.shape[1]),features_after=int(pipe[:-1].transform(X[tr]).shape[1]),
                fitted_only_on_train=True,warnings=[str(x.message) for x in caught])
            write(pointer,r);action='FIT_COMPLETE'
        predictions[fold]=r
        fold_evidence.append(dict(model=model,fold=fold,train_participants=215,test_participants=43,
            features_before=r['features_before'],features_after=r['features_after'],wall_seconds=r['wall_seconds'],checkpoint_sha256=r['checkpoint_sha256'],
            preprocessing_fit='Train indices only;215participants',train_test_overlap=0,action=action))
        frame=oof_frame(data,predictions,model)
        status['models'][model]=dict(status='COMPLETE' if len(predictions)==6 else 'PARTIAL',features=X.shape[1],completed_folds=len(predictions),participants_oof=len(frame),
            training_seconds=sum(x['wall_seconds'] for x in predictions.values()),last_action=action)
        table(OUT/f'{model}_FOLD_VALIDATION.csv',fold_evidence);write(OUT/'RUN_STATUS.json',status)
        from .report import numeric_tables
        numeric_tables(data,status)
        print(f'{model}: fold{fold+1}/6 complete ({action}), {r["wall_seconds"]:.2f}s',flush=True)


def identity_first_pass(data,prepare,budget):
    """Complete and verify ALL raw identity extraction before any spatial transform."""
    from diagramo.branches.kinematic import extract
    all_rows=[];raw_checks=[]
    for i,pid in enumerate(data['ids']):
        budget.admit(10);source=ROOT/'data/clean_data'/f'{pid}_merged.json';source_sha=sha(source)
        pointer=LOCAL/f'identity/row_{i:04d}.json'
        if pointer.exists():
            evidence=json.loads(pointer.read_text(encoding='utf8'));cache=LOCAL/evidence['cache']
            assert evidence['source_sha256']==source_sha and evidence['config_sha256']==sha(OUT/'LOCKED_CONFIG.json') and sha(cache)==evidence['cache_sha256']
            a=np.load(cache)['X']
        else:
            t=time.perf_counter();raw=prepare.loads(source.read_bytes());records={}
            for name,obj in raw.items():
                task=prepare.canonical(name)
                if task in prepare.TASKS:
                    if task in records:raise ValueError('Duplicate identity task')
                    records[task]=obj['data']
            assert set(records)==set(prepare.TASKS)
            rows=[]
            for task in prepare.TASKS:
                f,names=extract(records[task]);assert names==data['schema']['features_per_task'];rows.extend(f)
            a=np.asarray(rows,np.float32)
            evidence=dict(row_index=i,source_sha256=source_sha,config_sha256=sha(OUT/'LOCKED_CONFIG.json'),
                identity_exact=bool(np.array_equal(a,data['X'][i])),max_absolute_difference=float(np.abs(a-data['X'][i]).max()),wall_seconds=time.perf_counter()-t)
            if not np.allclose(a,data['X'][i],rtol=1e-6,atol=1e-6):
                write(LOCAL/f'identity/failed_row_{i:04d}.json',evidence)
                raise ValueError('Raw identity extraction differs from cache; M3 blocked before spatial normalization')
            cache=LOCAL/f'identity/row_{i:04d}.npz';cache.parent.mkdir(parents=True,exist_ok=True)
            temp=cache.with_suffix('.tmp')
            with temp.open('wb') as f:np.savez_compressed(f,X=a)
            os.replace(temp,cache);evidence.update(cache=cache.relative_to(LOCAL).as_posix(),cache_sha256=sha(cache));write(pointer,evidence)
        np.testing.assert_allclose(a,data['X'][i],rtol=1e-6,atol=1e-6)
        all_rows.append(evidence);raw_checks.append(dict(path=source.relative_to(ROOT).as_posix(),sha256=source_sha))
        if (i+1)%20==0 or i==257:
            write(OUT/'M3_IDENTITY_PROGRESS.json',dict(participants=i+1,total=258,identity_matches_so_far=True))
            print(f'M3 identity-only: {i+1}/258 participants',flush=True)
    write(LOCAL/'raw_source_checksums.json',raw_checks)
    write(OUT/'IDENTITY_EXTRACTION_VALIDATION.json',dict(participants=258,recordings=3612,allclose=True,rtol=1e-6,atol=1e-6,
        bitwise_equal=all(r['identity_exact'] for r in all_rows),max_absolute_difference=max(r['max_absolute_difference'] for r in all_rows),
        identity_extraction_seconds=sum(r['wall_seconds'] for r in all_rows),spatial_transform_started_after_full_identity=True,
        input='Original unresampled merged-JSON recording arrays, identical to prepare.py'))


def extract_m3(data,prepare,cfg,budget,status):
    from diagramo.branches.kinematic import extract
    original=[];normalized=[];raw_checks=[];rows=[]
    for i,pid in enumerate(data['ids']):
        budget.admit(10)
        source=ROOT/'data/clean_data'/f'{pid}_merged.json';source_sha=sha(source)
        pointer=LOCAL/f'extraction/row_{i:04d}.json'
        if pointer.exists():
            evidence=json.loads(pointer.read_text(encoding='utf8'));cache=LOCAL/evidence['cache']
            assert evidence['source_sha256']==source_sha and evidence['config_sha256']==sha(OUT/'LOCKED_CONFIG.json') and sha(cache)==evidence['cache_sha256']
            saved=np.load(cache);a=saved['original'];b=saved['normalized']
        else:
            t=time.perf_counter();raw=prepare.loads(source.read_bytes());records={}
            for name,obj in raw.items():
                task=prepare.canonical(name)
                if task in prepare.TASKS:
                    if task in records:raise ValueError('Duplicate raw task; no arbitrary selection')
                    records[task]=obj['data']
            assert set(records)==set(prepare.TASKS)
            a=[];b=[];radii=[]
            for task in prepare.TASKS:
                record=records[task];task_index=prepare.TASKS.index(task)
                f=data['X'][i,task_index*74:(task_index+1)*74];names=data['schema']['features_per_task']
                assert names==data['schema']['features_per_task'] and len(f)==74
                changed,radius=normalize_record(record)
                for name in ['time','pen_status','pressure','azimuth','tilt']:
                    assert np.array_equal(changed[name],record[name])
                nf,nn=extract(changed);assert nn==names
                a.extend(f);b.extend(nf);radii.append(radius)
            a=np.asarray(a,np.float32);b=np.asarray(b,np.float32)
            error=np.abs(a-data['X'][i]);matches=bool(np.allclose(a,data['X'][i],rtol=1e-6,atol=1e-6))
            evidence=dict(row_index=i,source_sha256=source_sha,config_sha256=sha(OUT/'LOCKED_CONFIG.json'),
                identity_allclose=matches,identity_exact=bool(np.array_equal(a,data['X'][i])),max_absolute_difference=float(error.max()),
                normalized_finite=bool(np.isfinite(b).all()),recordings=14,spatial_zero_radius_recordings=sum(r<=1e-12 for r in radii),
                wall_seconds=time.perf_counter()-t)
            if not matches:
                write(LOCAL/f'extraction/identity_failure_row{i:04d}.json',evidence)
                raise ValueError('Identity extraction differs from baseline cache; M3 blocked, no extractor/data edits')
            cache=LOCAL/f'extraction/row_{i:04d}.npz';cache.parent.mkdir(parents=True,exist_ok=True)
            temp=cache.with_suffix('.tmp')
            with temp.open('wb') as f:np.savez_compressed(f,original=a,normalized=b)
            os.replace(temp,cache);evidence.update(cache=cache.relative_to(LOCAL).as_posix(),cache_sha256=sha(cache));write(pointer,evidence)
        np.testing.assert_allclose(a,data['X'][i],rtol=1e-6,atol=1e-6)
        original.append(a);normalized.append(b);raw_checks.append(dict(path=source.relative_to(ROOT).as_posix(),sha256=source_sha));rows.append(evidence)
        if (i+1)%20==0 or i==257:
            write(OUT/'M3_EXTRACTION_PROGRESS.json',dict(completed_participants=i+1,total_participants=258,recordings=(i+1)*14,identity_matches_so_far=True))
            print(f'M3 identity + spatial extraction: {i+1}/258 participants',flush=True)
    old=np.stack(original);X=np.stack(normalized)
    assert np.allclose(old,data['X'],rtol=1e-6,atol=1e-6) and X.shape==(258,1036) and np.isfinite(X).all()
    write(LOCAL/'raw_source_checksums.json',raw_checks)
    identity=dict(participants=258,recordings=3612,features_per_recording=74,allclose=True,rtol=1e-6,atol=1e-6,
        bitwise_equal=bool(np.array_equal(old,data['X'])),max_absolute_difference=float(np.abs(old-data['X']).max()),
        extraction_seconds=sum(x['wall_seconds'] for x in rows),zero_radius_recordings=sum(x['spatial_zero_radius_recordings'] for x in rows),
        other_channels_unchanged=True,extractor_modified=False,raw_source='Unresampled raw signal arrays inside merged JSON, as original prepare.py; not SVC substitution')
    write(OUT/'SPATIAL_EXTRACTION_VALIDATION.json',identity)
    return X


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--max-hours',type=float,default=5)
    args=parser.parse_args(argv);budget=Budget(args.max_hours);OUT.mkdir(parents=True,exist_ok=True);LOCAL.mkdir(parents=True,exist_ok=True)
    assert subprocess.run(['git','check-ignore','data/shortcut_audit_overnight/private.csv'],cwd=ROOT,capture_output=True).returncode==0
    data=inputs();protected_snapshot();evaluate,prepare,cfg=lock(data);feature_rows(data)
    status=dict(seed=42,participants=258,target='group',folds=6,config_sha256=sha(OUT/'LOCKED_CONFIG.json'),config=cfg,
        cpu_only=True,gpu_workers=0,session_budget_hours=args.max_hours,models={'M0':dict(status='REUSED',features=1036,completed_folds=6,participants_oof=258),
            **{m:dict(status='NOT_RUN',features=8 if m=='M1' else 350 if m=='M2' else 1036,completed_folds=0) for m in ['M1','M2','M3']}})
    write(OUT/'RUN_STATUS.json',status)
    from .report import numeric_tables,finish
    numeric_tables(data,status)
    try:
        fit_model('M1',data['M1'],data,evaluate,cfg,budget,status)
        fit_model('M2',data['M2'],data,evaluate,cfg,budget,status)
        try:
            identity_first_pass(data,prepare,budget)
            X=extract_m3(data,prepare,cfg,budget,status)
        except (ValueError,AssertionError,FileNotFoundError) as e:
            status['models']['M3']=dict(status='BLOCKED',features=1036,completed_folds=0,reason=str(e))
            write(OUT/'RUN_STATUS.json',status)
        else:fit_model('M3',X,data,evaluate,cfg,budget,status)
    except TimeoutError as e:
        status['budget_stop']=str(e)
    except Exception as e:
        status['failure']=dict(type=type(e).__name__,message=str(e))
        write(OUT/'RUN_STATUS.json',status)
        finish(data,status,budget)
        raise
    finish(data,status,budget)


if __name__=='__main__':main()
