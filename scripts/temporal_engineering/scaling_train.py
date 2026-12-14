"""Fixed-budget scaling trials with AMP, SDPA and resumable epoch checkpoints."""
from dataclasses import asdict
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from study import LOCAL, ROOT, cohort, np, scores, sha, signature
from raw_temporal_v2_common import DEVICE, seed_all, sync
from raw_temporal_v2_lite_common import atomic_checkpoint, restore_rng, rng_state
from scaling_data import batch, train_normalizer
from scaling_model import ScalingModel

FILES=('scaling_model.py','scaling_data.py','scaling_train.py')
MAX_GPU_MIB=3500


def torch_stamp():
    return signature([torch.__version__,*[sha(Path(__file__).with_name(f)) for f in FILES],
                      sha(ROOT/'results/cv/fold_assignments.csv')])


def autocast(enabled):
    return torch.autocast(device_type=DEVICE,dtype=torch.float16,enabled=enabled and DEVICE=='cuda')


def scaler(amp):
    return torch.amp.GradScaler('cuda',enabled=amp and DEVICE=='cuda',init_scale=256.)


def sync_memory():
    sync()
    return ((torch.cuda.max_memory_allocated()/2**20,torch.cuda.max_memory_reserved()/2**20)
            if DEVICE=='cuda' else (0.,0.))


def backend(model,data,amp):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profiler:
        with torch.no_grad(),autocast(amp):
            model(data)
    return '; '.join(sorted({event.key for event in profiler.key_averages()
                             if '_scaled_dot_product' in event.key}))


def update(model,optimizer,scale,target,indices,norm,policy):
    optimizer.zero_grad(set_to_none=True)
    micro=policy['micro']
    losses=[]
    points,windows,all_points,all_windows=0,0,0,0
    for i in range(0,len(indices),micro):
        at=indices[i:i+micro]
        data=batch(at,model.cfg.coverage,DEVICE,norm)
        with autocast(policy['amp']):
            logit=model(data)
            loss=F.binary_cross_entropy_with_logits(logit,target[at],reduction='sum')
        scale.scale(loss/len(indices)).backward()
        losses.append(loss.detach())
        points+=data['points']
        windows+=data['windows']
        all_points+=data['all_points']
        all_windows+=data['all_windows']
    scale.unscale_(optimizer)
    norm_before=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    old_scale=scale.get_scale()
    scale.step(optimizer)
    scale.update()
    skip=scale.get_scale()<old_scale
    if not skip and not bool(torch.isfinite(norm_before)):
        raise RuntimeError('Non-finite gradient outside an AMP skipped step')
    return dict(loss=float(torch.stack(losses).sum()),gradient=float(norm_before) if not skip else 0.,
                skipped=int(skip),points=points,windows=windows,all_points=all_points,all_windows=all_windows)


@torch.inference_mode()
def prediction(model,indices,norm,policy):
    model.eval()
    proba=[]
    micro=policy['micro']
    for i in range(0,len(indices),micro):
        data=batch(indices[i:i+micro],model.cfg.coverage,DEVICE,norm)
        with autocast(policy['amp']):
            pr=model(data).float().sigmoid().cpu().numpy()
        assert np.isfinite(pr).all()
        proba.extend(pr)
    return np.asarray(proba,dtype='float64')


def design_training(name,config,train,held,policy,epochs,recipe,validate,seed=42,snapshots=()):
    train,held=np.asarray(train),np.asarray(held)
    assert not np.intersect1d(train,held).size
    population=cohort()[0]['y']
    target=torch.as_tensor(population,device=DEVICE,dtype=torch.float32)
    stamp=signature([torch_stamp(),asdict(config),train.tolist(),held.tolist(),policy,epochs,recipe,validate,seed,snapshots])
    path=LOCAL/'scaling_fits'/f'{name}-{stamp[:20]}.pt'
    seed_all(seed)
    generator=np.random.default_rng(seed)
    norm=train_normalizer(train,DEVICE)
    model=ScalingModel(config,policy['checkpoint']).to(DEVICE)
    model.local.force_gemm=policy.get('gemm',False)
    optimizer=torch.optim.AdamW(model.parameters(),lr=recipe['lr'],weight_decay=recipe['decay'])
    scale=scaler(policy['amp'])
    history=[]
    at_epoch={}
    if path.exists():
        saved=torch.load(path,map_location=DEVICE,weights_only=False)
        assert saved['stamp']==stamp and saved['fitted_indices']==train.tolist()
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        scale.load_state_dict(saved['scaler'])
        restore_rng(saved['rng'],generator)
        history=saved['history']
        at_epoch=saved['at_epoch']
    for epoch in range(len(history)+1,epochs+1):
        if DEVICE=='cuda':
            torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        order=generator.permutation(train)
        model.train()
        met=[]
        effective=8
        for i in range(0,len(order),effective):
            optimizer.param_groups[0]['lr']=recipe['lr']*(.5 if epoch==1 else 1.)
            met.append(update(model,optimizer,scale,target,order[i:i+effective],norm,policy))
        allocated,reserved=sync_memory()
        seconds=time.perf_counter()-start
        assert allocated<MAX_GPU_MIB, ('scaling allocated GPU budget',allocated)
        if config.coverage=='all':
            assert all(r['points']==r['all_points'] and r['windows']==r['all_windows'] for r in met)
        row=dict(epoch=epoch,train_loss=sum(r['loss'] for r in met)/len(train),
                 grad_norm=float(np.mean([r['gradient'] for r in met])),
                 optimizer_steps=len(met),skipped_amp_steps=sum(r['skipped'] for r in met),seconds=seconds,
                 gpu_peak_mib=allocated,gpu_reserved_mib=reserved,participants_per_second=len(train)/seconds,
                 sampled_points=sum(r['points'] for r in met),available_points=sum(r['all_points'] for r in met),
                 sampled_windows=sum(r['windows'] for r in met),available_windows=sum(r['all_windows'] for r in met),
                 lr=float(optimizer.param_groups[0]['lr']))
        row['windows_per_second']=row['sampled_windows']/seconds
        if validate:
            m=scores(population[held],prediction(model,held,norm,policy))
            row.update(validation_loss=m['log_loss'],validation_f1=m['f1_macro'],validation_auc=m['auc'])
        history.append(row)
        if epoch in snapshots:
            at_epoch[epoch]={name:value.detach().cpu().clone() for name,value in model.state_dict().items()}
        atomic_checkpoint(dict(stamp=stamp,fitted_indices=train.tolist(),history=history,model=model.state_dict(),
                               optimizer=optimizer.state_dict(),scaler=scale.state_dict(),rng=rng_state(generator),
                               at_epoch=at_epoch),path)
        print(name,epoch,round(row['seconds'],2),row.get('validation_loss'),flush=True)
    return prediction(model,held,norm,policy),history,path


def at_budget(path,epoch,config,train,evaluation,policy):
    saved=torch.load(path,map_location=DEVICE,weights_only=False)
    assert saved['fitted_indices']==train.tolist()
    model=ScalingModel(config,policy['checkpoint']).to(DEVICE)
    model.local.force_gemm=policy.get('gemm',False)
    model.load_state_dict(saved['at_epoch'][epoch])
    return prediction(model,evaluation,train_normalizer(train,DEVICE),policy)


def speed(config,indices,policy):
    seed_all(410)
    model=ScalingModel(config,policy['checkpoint']).to(DEVICE)
    model.local.force_gemm=policy.get('gemm',False)
    norm=train_normalizer(indices,DEVICE)
    batches=[indices[i:i+8] for i in range(0,len(indices),8)][:3]
    labels=torch.as_tensor(cohort()[0]['y'],device=DEVICE,dtype=torch.float32)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001)
    scale=scaler(policy['amp'])
    update(model,optimizer,scale,labels,batches[0],norm,policy)
    sync()
    if DEVICE=='cuda':
        torch.cuda.reset_peak_memory_stats()
    results=[]
    start=time.perf_counter()
    for b in batches:
        results.append(update(model,optimizer,scale,labels,b,norm,policy))
    allocated,reserved=sync_memory()
    elapsed=time.perf_counter()-start
    used=sum(row['windows'] for row in results)
    inspected=batch(batches[0][:policy['micro']],config.coverage,DEVICE,norm)
    model.eval()
    with torch.no_grad(),autocast(policy['amp']):
        predicted,shapes=model(inspected,trace=True)
    with torch.no_grad():
        fp32=model(inspected).float().sigmoid()
    mixed=predicted.float().sigmoid()
    return dict(**policy,seconds=elapsed,parameters=sum(p.numel() for p in model.parameters()),
                allocated_mib=allocated,reserved_mib=reserved,windows_per_second=used/elapsed,
                participants_per_second=sum(map(len,batches))/elapsed,windows=used,
                available_windows=sum(row['all_windows'] for row in results),active_attention=shapes['active_attention'],
                attention_slots=shapes['attention_slots'],backend=backend(model,inspected,policy['amp']),
                skipped_amp_steps=sum(row['skipped'] for row in results),
                max_abs_probability_delta_amp=float((mixed-fp32).abs().max()))
