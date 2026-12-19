"""Independent full-coverage capacity execution using the recovery checkpoint engine."""
import argparse
from dataclasses import asdict
from functools import lru_cache
import gc
import json
from pathlib import Path
import time

from capacity_data import batch,get_plan
from capacity_model import CapacityModel,DESIGNS
from protocol import ROOT,LOCAL,DEVICE,OUT,groups,cohort,train_normalizer,metadata,signature,np,torch,sha,write
import protocol
import recovery_train as engine
from raw_temporal_v2_common import gpu_worker,seed_all
from raw_temporal_v2_lite_common import awake_during_session

HERE=Path(__file__).resolve().parent
OUT=OUT/'combined'
PRIVATE=LOCAL/'combined'
PROFILE=OUT/'PROFILE.json'
BACKBONE='E5-Duration-CrossTask'
EXTENSION=50
SCREEN_EPOCHS=8
RATES={'V3-Small':(.0003,.001), 'V3-Base':(.0002,.0006), 'V3-Large':(.0001,.0003)}
MIN_FREE_GIB=20
TEMPERATURE_LIMIT=85
HEADROOM=512

def input_batch(name,indices,norm):
    payload=batch(indices,DESIGNS[name].window,norm)
    return payload,payload['points'],payload['windows']

@lru_cache(maxsize=774)
def expected(name,index):
    width=DESIGNS[name].window
    _,sizes,_,_,_,_=get_plan(index,width)
    count=int(metadata(index)[1][0].sum())
    assert sizes.sum()==count
    return count,len(sizes)

@lru_cache(maxsize=1)
def capacity_stamp():
    files=[HERE/'combined_train.py',HERE/'capacity_data.py',HERE/'capacity_model.py',
           HERE.parent/'recovery_train.py',HERE.parent/'protocol.py',HERE.parent/'repair.py',
           ROOT/'results/cv/fold_assignments.csv']
    return signature([torch.__version__,*[sha(p) for p in sorted(files)]])

def model(name,checkpointing,chunk):
    return CapacityModel(DESIGNS[name],BACKBONE,chunk,checkpointing)

def configure(lr):
    # This process alone adapts the legacy fitter. Existing phase files and hashes stay untouched.
    engine.input_batch=input_batch
    engine.input_normalizer=lambda name,train:train_normalizer(train,DEVICE)
    engine.make_model=model
    engine.code_stamp=lambda name:capacity_stamp()
    engine.recipe=lambda name,fold:(lr,0.005,True)
    protocol.expected=expected

def compute_profile():
    a,_=groups(0)[2][0]
    longest=int(max(a,key=lambda p:int(metadata(int(p))[1][0].sum())))
    mid=sorted(a,key=lambda p:int(metadata(int(p))[1][0].sum()))[len(a)//2]
    norm=train_normalizer(a,DEVICE)
    y=torch.tensor(cohort()[0]['y'],device=DEVICE,dtype=torch.float32)
    profile=[]
    for name in DESIGNS:
        tries=[]
        optimum=None
        options=[(DEVICE=='cuda',c) for c in (64,32,16,8)]
        if DEVICE=='cuda':
            options.extend((False,c) for c in (64,32,16,8))
        mixed_failed=False
        for mixed,chunk in options:
            if mixed and mixed_failed:
                continue
            policy=dict(amp=mixed,checkpoint=True,micro=1,chunk=chunk)
            details={}
            configure(RATES[name][0])
            if DEVICE=='cuda':
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            try:
                seed_all(42)
                net=model(name,True,chunk).to(DEVICE)
                net.train()
                optimizer=torch.optim.AdamW(net.parameters(),lr=RATES[name][0])
                scaler=torch.amp.GradScaler('cuda',enabled=policy['amp'],init_scale=128.)
                probe=batch(np.array([mid]),DESIGNS[name].window,norm,details)
                net.eval()
                with torch.no_grad():
                    logits=net(probe)
                    if not bool(torch.isfinite(logits).all()):
                        raise FloatingPointError('Nonfinite FP32 forward')
                    if mixed:
                        with engine.amp(True):
                            amp=net(probe)
                        delta=(logits.float().sigmoid()-amp.float().sigmoid()).abs().max()
                        if not bool(torch.isfinite(delta)) or float(delta)>.015:
                            raise FloatingPointError('AMP parity on full participant failed')
                del probe
                net.train()
                start=time.perf_counter()
                measured=engine.attempt(net,name,np.array([longest]),norm,y,optimizer,scaler,1,policy['amp'])
                if DEVICE=='cuda':
                    torch.cuda.synchronize()
                cost=time.perf_counter()-start
                assert measured[4:]==list(expected(name,longest))
                if measured[3]:
                    raise FloatingPointError('AMP update skipped in admission probe')
                allocated=torch.cuda.max_memory_allocated()/2**20 if DEVICE=='cuda' else 0
                reserved=torch.cuda.max_memory_reserved()/2**20 if DEVICE=='cuda' else 0
                observed=engine.gpu_status()
                limit=observed['gpu_total_mib']-HEADROOM if DEVICE=='cuda' else float('inf')
                within=max(reserved,observed['gpu_used_mib'])<=limit
                rec=dict(**policy,**details,allocated_mib=allocated,reserved_mib=reserved,**observed,
                         points=measured[4],windows=measured[5],seconds=cost,
                         parameters=sum(p.numel() for p in net.parameters()),safe=bool(within))
                del net,optimizer,scaler
                tries.append(rec)
                if within:
                    optimum=policy
                    break
            except torch.cuda.OutOfMemoryError:
                tries.append(dict(**policy,failed='CUDA OOM'))
            except FloatingPointError as failure:
                tries.append(dict(**policy,failed=str(failure)))
                if mixed:
                    mixed_failed=True
            finally:
                net=optimizer=scaler=probe=None
                gc.collect()
                if DEVICE=='cuda':
                    torch.cuda.empty_cache()
        profile.append(dict(model=name,policy=optimum,attempts=tries))
        print('PROFILE',name,profile[-1],flush=True)
    write(PROFILE,dict(device=torch.cuda.get_device_name() if DEVICE=='cuda' else DEVICE,
                       reserved_os_mib=HEADROOM,measurements=profile,decision='measured full participant FP32 inference + AMP update'))
    return profile

def recorded_fit(name,fold,inner_id,rate,a,b,limit,policy,deadline,outer=False):
    configure(rate)
    kind=f'lr{rate:g}-inner{inner_id}' if not outer else f'lr{rate:g}-outer-{limit}'
    return engine.train_fit(name,fold,kind,a,b,limit,not outer,deadline,policy)

def stable_learning(record,limit):
    # If early stopping did not trigger and the best epoch is recent, extend in 50-epoch increments.
    epochs=len(record['history'])
    return epochs>limit or (epochs==limit and limit-record['selected_epoch']<engine.PATIENCE)

def run_fold(name,fold,policy,deadline):
    a,b,parts=groups(fold)
    y=cohort()[0]['y']
    target=y[np.concatenate([val for _,val in parts])]
    choice=PRIVATE/f'{name}-{fold}-choice.json'
    if choice.is_file():
        saved=json.loads(choice.read_text())
        assert saved['signature']==capacity_stamp()
        selected,screen=saved['rate'],saved['screen']
    else:
        screen={}
        for lr in RATES[name]:
            results=[recorded_fit(name,fold,i,lr,tr,val,SCREEN_EPOCHS,policy,deadline)
                     for i,(tr,val) in enumerate(parts)]
            probabilities=np.concatenate([item['p'] for item in results])
            screen[str(lr)]=engine.measures(target,probabilities)
        selected=float(min(screen,key=lambda lr:screen[lr]['bce']))
        write(choice,dict(rate=selected,screen=screen,signature=capacity_stamp()))
    inner=[]
    for i,(tr,val) in enumerate(parts):
        maximum=DESIGNS[name].epochs
        while True:
            fit=recorded_fit(name,fold,i,selected,tr,val,maximum,policy,deadline)
            if not stable_learning(fit,maximum):
                break
            print('EXTEND',name,fold,i,maximum,maximum+EXTENSION,flush=True)
            maximum+=EXTENSION
        inner.append(fit)
    chosen=int(np.median([record['selected_epoch'] for record in inner]))
    final=recorded_fit(name,fold,-1,selected,a,b,chosen,policy,deadline,outer=True)
    return dict(test=b.tolist(),inner=inner,outer=final,lr=selected,screen=screen)

def safe_attempt(*args,**kwargs):
    import shutil
    global checked_at
    now=time.monotonic()
    if now-checked_at>=30:
        checked_at=now
        if shutil.disk_usage(ROOT).free<MIN_FREE_GIB*2**30:
            # Once activated, the queue returns to this checkpoint only after headroom recovers.
            thermal_pause('disk below 20 GiB')
        thermal=next_thermal()
        if thermal>=TEMPERATURE_LIMIT:
            thermal_pause(f'GPU at {thermal} C')
    return base_attempt(*args,**kwargs)

def next_thermal():
    import subprocess
    if DEVICE!='cuda':
        return 0
    sample=subprocess.check_output(['nvidia-smi','--query-gpu=temperature.gpu','--format=csv,noheader,nounits'],text=True)
    return int(sample.splitlines()[0].strip())

def thermal_pause(reason):
    import shutil
    print('RESOURCE HOLD',reason,flush=True)
    while next_thermal()>=80 or shutil.disk_usage(ROOT).free<MIN_FREE_GIB*2**30:
        time.sleep(30)
    print('RESOURCE RESUMED',flush=True)

base_attempt=engine.attempt
checked_at=0.

def run(minutes,profile_only):
    if not PROFILE.is_file():
        profile=compute_profile()
    else:
        profile=json.loads(PROFILE.read_text())['measurements']
    if profile_only:
        return
    accepted={item['model']:item['policy'] for item in profile if item['policy'] is not None}
    assert accepted, 'No configuration passed profiling'
    write(OUT/'CONFIG.json',dict(coverage=1.,cohort=258,tasks=14,outer=6,inner=3,backbone=BACKBONE,
         designs={k:asdict(v) for k,v in DESIGNS.items()},minimum_epochs=engine.MIN_EPOCHS,
         patience=engine.PATIENCE,screen_epochs=SCREEN_EPOCHS,rates=RATES,profiling=profile))
    deadline=time.monotonic()+minutes*60
    engine.attempt=safe_attempt
    try:
        for name,policy in accepted.items():
            for fold in range(6):
                file=PRIVATE/f'{name}-{fold}.json'
                if file.is_file():
                    continue
                write(file,run_fold(name,fold,policy,deadline))
                print('OUTER FOLD COMPLETE',name,fold,flush=True)
    except engine.Paused as pause:
        print('PAUSED',pause,flush=True)
    finally:
        engine.attempt=base_attempt

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--minutes',type=float,default=105)
    parser.add_argument('--profile-only',action='store_true')
    args=parser.parse_args()
    with gpu_worker(),awake_during_session():
        run(args.minutes,args.profile_only)
