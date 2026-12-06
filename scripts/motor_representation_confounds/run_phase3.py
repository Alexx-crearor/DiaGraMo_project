"""Reproduce or resume A–E without touching the prior results or checkpoints."""
import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil

from development import summarize as development_outputs
from p3_common import LOCAL, OUT, ROOT, write
from raw_temporal_v2_common import LOCAL as GPU_LOCAL
from robustness import summarize as robustness_outputs

HERE=Path(__file__).resolve().parent


def read(path,default):
    try:
        return json.loads(path.read_text(encoding='utf8'))
    except FileNotFoundError:
        return default


def owner(lock):
    state=read(lock,{})
    if state:
        try:
            process=psutil.Process(state['pid'])
            if abs(process.create_time()-state['created'])<.01:
                return process.pid
        except psutil.NoSuchProcess:
            pass
    return None


def run(script,*args):
    subprocess.run([sys.executable,str(HERE/f'{script}.py'),*map(str,args)],cwd=ROOT,check=True)


def outputs():
    development_outputs()
    if (LOCAL/'robustness').is_dir():
        robustness_outputs()
    a=read(LOCAL/'A.json',{'status':'PARTIAL' if (OUT/'PERMUTATION_NULL.csv').is_file() else 'NOT RUN'})
    a['site_exact']=read(LOCAL/'A_exact.json',{'status':'NOT RUN'})
    historical=read(LOCAL/'B_historical.json',{})
    dev=read(LOCAL/'development/T2_reference/run.json',{'status':'NOT RUN'})
    motor=read(LOCAL/'development/motor_raw/run.json',{'status':'NOT RUN'})
    cache=read(LOCAL/'C_cache.json',{})
    b=dict(status='COMPLETED' if historical and dev['status']=='COMPLETED' else 'PARTIAL' if historical else 'NOT RUN',
           historical=historical,development_reference=dev)
    c_done=motor['status']=='COMPLETED' and (OUT/'MOTOR_OUTER_DIAGNOSTIC.csv').is_file()
    c=dict(status='COMPLETED' if c_done else 'PARTIAL' if cache or motor['status']!='NOT RUN' else 'NOT RUN',
           motor_cache=cache,motor_development=motor)
    d=read(LOCAL/'D.json',{'status':'NOT RUN'})
    e=dict(status='COMPLETED' if all(value['status']=='COMPLETED' for value in (a,b,c,d)) else 'PARTIAL')
    status=dict(A=a,B=b,C=c,D=d,E=e,phase_scope='exploratory',historical_base='5340c6a',
                updated_at_bangkok=datetime.now(timezone(timedelta(hours=7))).isoformat(timespec='seconds'),
                gpu_pid=owner(GPU_LOCAL/'gpu_worker.lock'),queue=read(LOCAL/'QUEUE.json',{}),
                reproduce=r'.venv\Scripts\python.exe scripts/motor_representation_confounds/run_phase3.py full',
                refresh=r'.venv\Scripts\python.exe scripts/motor_representation_confounds/run_phase3.py outputs')
    write(OUT/'RUN_STATUS.json',status)
    run('report_phase3')


def execute(mode):
    LOCAL.mkdir(parents=True,exist_ok=True)
    lock=LOCAL/'supervisor.lock'
    if owner(lock):
        raise RuntimeError('Phase 3 supervisor already active')
    lock.unlink(missing_ok=True)
    with lock.open('x') as f:
        json.dump(dict(pid=os.getpid(),created=psutil.Process().create_time()),f)
    queue=LOCAL/'QUEUE.json'
    stage='waiting_for_gpu'
    try:
        if mode=='full':
            stage='A_B_historical'
            if not (LOCAL/'A.json').is_file():
                run('permutation')
            if not (LOCAL/'B_historical.json').is_file():
                run('diagnostics')
        else:
            # The current continued run has A, B historical, and motor preparation as separate jobs.
            # Refresh the aggregate snapshot on entry and after remaining milestones.
            write(queue,dict(status='RUNNING',stage=stage,pid=os.getpid()))
            outputs()
        stage='waiting_for_gpu'
        write(queue,dict(status='RUNNING',stage=stage,pid=os.getpid()))
        while owner(GPU_LOCAL/'gpu_worker.lock'):
            time.sleep(30)
        if not (LOCAL/'A.json').is_file():
            run('permutation')
        if not (LOCAL/'A_exact.json').is_file():
            run('site_exact')
        if not (LOCAL/'B_historical.json').is_file():
            run('diagnostics')
        stage='B_development_reference'
        write(queue,dict(status='RUNNING',stage=stage,pid=os.getpid()))
        run('development','fit','--models','T2_reference')
        if not (LOCAL/'development/T2_reference/result.json').is_file():
            write(queue,dict(status='PARTIAL',stage=stage))
            return
        outputs()
        stage='C_motor_cache'
        write(queue,dict(status='RUNNING',stage=stage,pid=os.getpid()))
        if not (LOCAL/'C_cache.json').is_file():
            run('motor','--workers',2)
        stage='C_development'
        write(queue,dict(status='RUNNING',stage=stage,pid=os.getpid()))
        run('development','fit','--models','motor_raw')
        if not (LOCAL/'development/motor_raw/result.json').is_file():
            write(queue,dict(status='PARTIAL',stage=stage))
            return
        if not (OUT/'MOTOR_OUTER_DIAGNOSTIC.csv').is_file():
            run('development','outer')
        outputs()
        stage='D_acquisition'
        write(queue,dict(status='RUNNING',stage=stage,pid=os.getpid()))
        if read(LOCAL/'D.json',{}).get('status')!='COMPLETED':
            run('robustness')
        write(queue,dict(status='COMPLETED',stage='E_report'))
    except Exception as error:
        write(queue,dict(status='FAILED',stage=stage,error=str(error)))
        raise
    finally:
        try:
            outputs()
        finally:
            lock.unlink(missing_ok=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['full','continue','outputs'])
    args=parser.parse_args()
    outputs() if args.mode=='outputs' else execute(args.mode)
