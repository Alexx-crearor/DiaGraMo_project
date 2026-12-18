"""Participant-isolated recovery training with exact within-epoch pause/resume."""
import argparse
from functools import lru_cache
import json
import math
import subprocess
import time

from protocol import (ROOT,HERE,OUT,LOCAL,PHASES,MIN_EPOCHS,PATIENCE,MAX_INITIAL,MILESTONES,
                      cohort,groups,input_batch,input_normalizer,make_model,recipe,sha,signature,
                      np,pd,torch,DEVICE,write)
from raw_temporal_v2_common import gpu_worker, seed_all, sync
from raw_temporal_v2_lite_common import atomic_checkpoint, rng_state, restore_rng, awake_during_session
from sklearn.metrics import average_precision_score, accuracy_score, f1_score, log_loss, recall_score, roc_auc_score
from torch.nn import functional as F

BATCH=8

class Paused(Exception):
    pass

def measures(y,p):
    pred=p>.5
    return dict(bce=float(log_loss(y,p,labels=[0,1])), f1_macro=float(f1_score(y,pred,average='macro')),
                auc=float(roc_auc_score(y,p)),pr_auc=float(average_precision_score(y,p)),
                accuracy=float(accuracy_score(y,pred)),sensitivity=float(recall_score(y,pred,pos_label=1)),
                specificity=float(recall_score(y,pred,pos_label=0)))

@lru_cache(None)
def code_stamp(architecture):
    files=[HERE/'protocol.py',HERE/'recovery_train.py',ROOT/'results/cv/fold_assignments.csv']
    if architecture.startswith(('E3','E4','E5')):
        files.append(HERE/'repair.py')
    else:
        base=ROOT/'scripts/temporal_engineering'
        files.extend(base/f for f in ('scaling_data.py','scaling_model.py','model.py'))
        files.extend((ROOT/'src/diagramo/temporal_v2').glob('*.py'))
    files.extend([ROOT/'results/raw_temporal/cache/manifest.json',ROOT/'data/derived/schema.json',
                  ROOT/'configs/raw_temporal_v2/phase4_lite.json'])
    return signature([torch.__version__,*[sha(p) for p in files]])

def gpu_status():
    if DEVICE!='cuda':
        return dict(gpu_used_mib=0,gpu_total_mib=0,gpu_utilization_pct=0)
    fields='memory.used,memory.total,utilization.gpu'
    line=subprocess.check_output(['nvidia-smi',f'--query-gpu={fields}','--format=csv,noheader,nounits'],text=True)
    return dict(zip(('gpu_used_mib','gpu_total_mib','gpu_utilization_pct'),[int(i) for i in line.splitlines()[0].split(',')]))

def amp(enabled):
    return torch.autocast(DEVICE,dtype=torch.float16,enabled=enabled and DEVICE=='cuda')

@torch.inference_mode()
def predict(model,name,indices,norm,micro,mixed):
    model.eval()
    p=[]
    for i in range(0,len(indices),micro):
        data,_,_=input_batch(name,indices[i:i+micro],norm)
        with amp(mixed):
            out=model(data).float().sigmoid()
        assert bool(torch.isfinite(out).all())
        p.extend(out.cpu().tolist())
    return np.asarray(p,dtype='float64')

def attempt(model,name,at,norm,y,optimizer,scaler,micro,mixed):
    optimizer.zero_grad(set_to_none=True)
    loss_sum,points,windows=0.,0,0
    for start in range(0,len(at),micro):
        part=at[start:start+micro]
        data,npnt,nwin=input_batch(name,part,norm)
        with amp(mixed):
            logit=model(data)
            loss=F.binary_cross_entropy_with_logits(logit.float(),y[part],reduction='sum')
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError('Nonfinite training loss')
        scaler.scale(loss/len(at)).backward()
        loss_sum+=float(loss.detach())
        points+=npnt
        windows+=nwin
    scaler.unscale_(optimizer)
    norm_before=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    before=scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    skip=scaler.get_scale()<before
    if not skip and not bool(torch.isfinite(norm_before)):
        raise FloatingPointError('Nonfinite unscaled gradient')
    return [loss_sum,0. if skip else float(norm_before),int(not skip and norm_before>1),int(skip),points,windows]

def train_fit(name,fold,tag,train,held,limit,validate,deadline,settings, step_limit=None, snapshots=()):
    train,held=np.asarray(train),np.asarray(held)
    assert not np.intersect1d(train,held).size
    target=cohort()[0]['y']
    labels=torch.tensor(target,device=DEVICE,dtype=torch.float32)
    lr,decay,warm=recipe(name,fold)
    stamp=signature([code_stamp(name),name,fold,tag,train.tolist(),held.tolist(),validate,settings,lr,decay,warm,snapshots])
    path=LOCAL/'fits'/f'{name}-f{fold}-{tag}-{stamp[:14]}.pt'
    seed_all(42)
    rng=np.random.default_rng(42)
    norm=input_normalizer(name,train)
    model=make_model(name,settings['checkpoint'],settings['chunk']).to(DEVICE)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=decay)
    schedule=torch.optim.lr_scheduler.LambdaLR(opt,lambda epoch:.5 if warm and epoch==0 else 1.)
    mixed=settings['amp'] and DEVICE=='cuda'
    scaler=torch.amp.GradScaler('cuda',enabled=mixed,init_scale=256.)
    state=dict(history=[],order=None,cursor=0,sums=[0.,0.,0,0,0,0],epoch_seconds=0.,best=None,
               minimum_bce=float('inf'),best_epoch=0,stale=0,micro=settings['micro'],step=0,expected=None,snapshots={})
    if path.exists():
        saved=torch.load(path,map_location=DEVICE,weights_only=False)
        assert saved['signature']==stamp and saved['fit_indices']==train.tolist()
        model.load_state_dict(saved['model'])
        opt.load_state_dict(saved['optimizer'])
        schedule.load_state_dict(saved['scheduler'])
        scaler.load_state_dict(saved['amp_scaler'])
        restore_rng(saved['rng'],rng)
        state=saved['progress']
    def persist():
        atomic_checkpoint(dict(signature=stamp,fit_indices=train.tolist(),model=model.state_dict(),
                               optimizer=opt.state_dict(),scheduler=schedule.state_dict(),amp_scaler=scaler.state_dict(),
                               rng=rng_state(rng),progress=state),path)
    while len(state['history'])<limit and not (validate and len(state['history'])>=MIN_EPOCHS and state['stale']>=PATIENCE):
        order=state['order']
        if order is None:
            order=rng.permutation(train)
            state['order']=order
        model.train()
        if DEVICE=='cuda':
            torch.cuda.reset_peak_memory_stats()
        start=time.monotonic()
        while state['cursor']<len(order):
            if time.monotonic()>=deadline or (step_limit is not None and state['step']>=step_limit):
                state['epoch_seconds']+=time.monotonic()-start
                persist()
                raise Paused(f'{name} fold {fold} {tag} epoch {len(state["history"])+1} offset {state["cursor"]}')
            at=order[state['cursor']:state['cursor']+BATCH]
            snapshot=rng_state(rng)
            failed=False
            try:
                result=attempt(model,name,at,norm,labels,opt,scaler,state['micro'],mixed)
            except torch.cuda.OutOfMemoryError:
                if state['micro']<=1:
                    raise
                failed=True
            if failed:
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                restore_rng(snapshot,rng)
                state['micro']=max(1,state['micro']//2)
                continue
            state['sums']=[a+b for a,b in zip(state['sums'],result)]
            state['cursor']+=len(at)
            state['step']+=1
        sync()
        seconds=state['epoch_seconds']+time.monotonic()-start
        epoch=len(state['history'])+1
        loss,grad,clipped,skipped,points,windows=state['sums']
        coverage=(int(points),int(windows))
        if state['expected'] is None:
            from protocol import expected
            state['expected']=tuple(map(sum,zip(*(expected(name,int(i)) for i in train))))
        assert coverage==state['expected'], (coverage,state['expected'])
        steps=math.ceil(len(train)/BATCH)
        row=dict(epoch=epoch,train_loss=loss/len(train),grad_norm=grad/max(1,steps-skipped),
                 clip_fraction=clipped/max(1,steps-skipped),skipped_amp=int(skipped),optimizer_updates=steps-int(skipped),
                 seconds=seconds,windows=int(windows),points=int(points),windows_per_second=windows/seconds,
                 participants_per_second=len(train)/seconds,micro=state['micro'],lr=opt.param_groups[0]['lr'],
                 peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20 if DEVICE=='cuda' else 0.,
                 peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20 if DEVICE=='cuda' else 0.,**gpu_status())
        if row['gpu_total_mib'] and max(row['peak_reserved_mib'],row['gpu_used_mib'])>row['gpu_total_mib']-384:
            state['micro']=max(1,state['micro']//2)
        if validate:
            score=measures(target[held],predict(model,name,held,norm,state['micro'],mixed))
            row.update({f'validation_{k}':v for k,v in score.items()})
            if score['bce'] < state['minimum_bce']-1e-5:
                state.update(minimum_bce=score['bce'],best_epoch=epoch,stale=0,
                             best={k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
            else:
                state['stale']+=1
        state['history'].append(row)
        if epoch in snapshots:
            state['snapshots'][epoch]={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        state.update(order=None,cursor=0,sums=[0.,0.,0,0,0,0],epoch_seconds=0.)
        schedule.step()
        persist()
        print(name,fold,tag,epoch,round(seconds,2),round(row['train_loss'],4),row.get('validation_bce'),flush=True)
    if validate:
        assert state['best'] is not None
        model.load_state_dict(state['best'])
    p=predict(model,name,held,norm,state['micro'],mixed)
    comparisons={}
    for epoch in snapshots:
        model.load_state_dict(state['snapshots'][epoch])
        comparisons[str(epoch)]=predict(model,name,held,norm,state['micro'],mixed).tolist()
    return dict(p=p.tolist(),history=state['history'],selected_epoch=state['best_epoch'] if validate else limit,
                parameters=sum(v.numel() for v in model.parameters()),checkpoint=path.relative_to(ROOT).as_posix(),
                comparisons=comparisons)

def execution(name):
    if name.startswith(('B0','B1')):
        return dict(amp=False,micro=2,checkpoint=True,chunk=256)
    return dict(amp=True,micro=1,checkpoint=name.startswith(('E3','E4','E5')),chunk=256)

def do_fold(name,fold,limit,deadline):
    train,test,inner=groups(fold)
    settings=execution(name)
    results=[train_fit(name,fold,f'inner{i}',a,b,limit,True,deadline,settings) for i,(a,b) in enumerate(inner)]
    best=int(np.median([r['selected_epoch'] for r in results]))
    matched=MIN_EPOCHS if name.startswith('E') else 0
    budgets=tuple(sorted({best,matched}-{0})) if matched else ()
    outer=train_fit(name,fold,f'outer-{best}',train,test,max(best,matched),False,deadline,settings,snapshots=budgets)
    outer['selected_epoch']=best
    if matched:
        outer['p']=outer['comparisons'][str(best)]
    return dict(inner=results, outer=outer,test=test.tolist(), limit=limit)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=PHASES)
    p.add_argument('--epochs',type=int,default=MAX_INITIAL)
    p.add_argument('--minutes',type=float)
    p.add_argument('--model',choices=sum(PHASES.values(),()))
    p.add_argument('--fold',type=int,choices=range(6))
    p.add_argument('--development',action='store_true')
    args=p.parse_args()
    assert args.epochs>=MIN_EPOCHS, 'Production recovery requires at least 50 planned epochs'
    assert (OUT/'QA/RUN_STATUS.json').is_file(), 'Run the QA and profiling gate first'
    if args.phase=='phase2':
        assert (OUT/'phase1/RUN_STATUS.json').is_file(), 'Complete the baseline recovery first'
    deadline=time.monotonic()+args.minutes*60 if args.minutes else float('inf')
    models=(args.model,) if args.model else PHASES[args.phase]
    assert set(models)<=set(PHASES[args.phase])
    folds=(args.fold,) if args.fold is not None else range(6)
    try:
        with gpu_worker(),awake_during_session():
            if args.development:
                a,b=groups(0)[2][0]
                for name in models:
                    result=train_fit(name,0,'development',a,b,args.epochs,True,deadline,execution(name))
                    write(LOCAL/'development'/f'{name}.json',result)
                return
            for name in models:
                for fold in folds:
                    path=LOCAL/args.phase/f'{name}-{fold}.json'
                    if path.is_file() and json.loads(path.read_text())['limit']==args.epochs:
                        continue
                    write(path,do_fold(name,fold,args.epochs,deadline))
    except Paused as pause:
        print('PAUSED',pause,flush=True)
        return
    from report import publish
    publish(args.phase,args.epochs)

if __name__=='__main__':
    main()
