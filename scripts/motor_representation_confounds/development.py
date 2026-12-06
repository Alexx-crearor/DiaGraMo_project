"""Matched development fits on the historical 143/72 split, excluding its outer 43."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from p3_common import LOCAL, OUT, ROOT, csv, sha, write
from raw_temporal_v2_common import DEVICE, development, gpu_worker, resource_check, seed_all, torch
from raw_temporal_v2_lite_common import atomic_checkpoint, awake_during_session, restore_rng, rng_state
from shortcut_audit.core import signature
from temporal_preprocessing_source_audit.temporal import build_model, collate_people, contract, statistics, tensor, TrainNormalizer
from diagnostics import score

MODELS = ('T2_reference','motor_raw')
EPOCHS = 28


def data_split():
    ids,y,schema,train,val,test = development()
    role = pd.read_csv(ROOT/'results/raw_temporal_v2/development_assignments.csv').set_index('participant_id').loc[ids]
    for label,ix in [('development_fit',train),('development_validation',val),('outer_test_excluded',test)]:
        np.testing.assert_array_equal(np.flatnonzero(role.role.eq(label)),ix)
    assert (len(train),len(val),len(test))==(143,72,43)
    return ids,y,schema,train,val,test


def make_tensor(name,pid,normalizer):
    if name == 'motor_raw':
        from motor import load_person
        return normalizer.transform(load_person(pid),DEVICE,'cnn')
    return tensor('T2',pid,normalizer)


def make_normalizer(name,ids,train):
    if name == 'motor_raw':
        from motor import moments
        stats = moments(ids[train])
    else:
        stats = statistics('T2',tuple(ids[train]))
    return TrainNormalizer().fit(stats,np.arange(len(train)),ids[train])


def recipe_signature(name):
    deps=[ROOT/'configs/raw_temporal_v2/phase4_lite.json',ROOT/'results/raw_temporal_v2/development_assignments.csv',
          ROOT/'results/cv/fold_assignments.csv',ROOT/'src/diagramo/temporal/dataset.py',
          ROOT/'src/diagramo/temporal_v2/multiscale.py',Path(__file__)]
    if name=='motor_raw':
        deps.append(Path(__file__).with_name('motor.py'))
    return signature([name,*[sha(path) for path in deps]])


@torch.inference_mode()
def predictions(model,name,ids,norm):
    model.eval()
    p=[]
    for i in range(0,len(ids),2):
        batch=collate_people([make_tensor(name,id_,norm) for id_ in ids[i:i+2]])
        p.extend(model(batch).double().sigmoid().cpu().numpy())
    return np.asarray(p)


def fit(name, deadline):
    ids,y,_,train,val,_ = data_split()
    folder=LOCAL/'development'/name
    result=folder/'result.json'
    sig=recipe_signature(name)
    if result.is_file():
        meta=json.loads(result.read_text())
        assert meta['signature']==sig and sha(folder/'best.pt')==meta['best_sha256']
        return True
    cfg=contract()
    candidate=cfg['candidates']['stroke_transformer']
    policy=cfg['training']
    assert candidate['fixed_epochs']==EPOCHS
    seed_all(cfg['seed'])
    generator=np.random.default_rng(cfg['seed'])
    model=build_model(candidate['architecture']).to(DEVICE)
    opt=torch.optim.AdamW(model.parameters(),lr=policy['learning_rate'],weight_decay=policy['weight_decay'])
    norm=make_normalizer(name,ids,train)
    assert norm.fit_ids==ids[train].tolist()
    resume=folder/'resume.pt'
    epoch,cursor,order=0,0,None
    history,step_loss,step_grad=[],[],[]
    best=float('inf')
    best_epoch=None
    if resume.is_file():
        saved=torch.load(resume,map_location=DEVICE,weights_only=False)
        assert saved['signature']==sig and saved['fit_ids']==norm.fit_ids
        model.load_state_dict(saved['state'])
        opt.load_state_dict(saved['optimizer'])
        restore_rng(saved['rng'],generator)
        epoch,cursor,order,history,step_loss,step_grad,best,best_epoch = [saved[k] for k in
            ['epoch','cursor','order','history','step_loss','step_grad','best','best_epoch']]
    def checkpoint():
        atomic_checkpoint(dict(signature=sig,fit_ids=norm.fit_ids,state=model.state_dict(),optimizer=opt.state_dict(),
            rng=rng_state(generator),epoch=epoch,cursor=cursor,order=order,history=history,step_loss=step_loss,
            step_grad=step_grad,best=best,best_epoch=best_epoch),resume)
    while epoch<EPOCHS:
        if time.monotonic()>=deadline:
            checkpoint()
            write(folder/'run.json',dict(status='PARTIAL',epoch=epoch,cursor=cursor,signature=sig))
            return False
        model.train()
        if order is None:
            order=generator.permutation(train)
        group=order[cursor:cursor+policy['effective_batch']]
        opt.zero_grad(set_to_none=True)
        for i in range(0,len(group),policy['micro_batch']):
            at=group[i:i+policy['micro_batch']]
            batch=collate_people([make_tensor(name,id_,norm) for id_ in ids[at]])
            p=model(batch)
            loss=torch.nn.functional.binary_cross_entropy_with_logits(p,torch.as_tensor(y[at],device=DEVICE,dtype=p.dtype))
            assert torch.isfinite(loss)
            step_loss.extend([float(loss.detach())]*len(at))
            (loss*(len(at)/len(group))).backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),policy['gradient_clip'])
        assert torch.isfinite(grad)
        step_grad.append(float(grad))
        opt.step()
        cursor+=len(group)
        if cursor==len(order):
            epoch+=1
            p_val=predictions(model,name,ids[val],norm)
            val_score=score(y[val],p_val)
            history.append(dict(model=name,epoch=epoch,online_train_bce=float(np.mean(step_loss)),
                grad_preclip_mean=float(np.mean(step_grad)),grad_preclip_max=max(step_grad),
                clipped_fraction=float(np.mean(np.array(step_grad)>policy['gradient_clip'])),
                **{f'val_{k}':v for k,v in val_score.items()}))
            if val_score['bce']<best:
                best,best_epoch=val_score['bce'],epoch
                atomic_checkpoint(dict(signature=sig, state=model.state_dict(),normalizer=norm,model=name,
                    architecture=candidate['architecture'],fit_ids=ids[train].tolist(),validation_ids=ids[val].tolist(),
                    epoch=epoch),folder/'best.pt')
            cursor,order,step_loss,step_grad=0,None,[],[]
            csv(folder/'learning.csv',history)
            print('DEVELOPMENT',name,epoch,'VAL_BCE',round(val_score['bce'],4),flush=True)
            resource_check()
        checkpoint()
        write(folder/'run.json',dict(status='RUNNING',epoch=epoch,cursor=cursor,best_epoch=best_epoch,signature=sig))
    write(result,dict(status='COMPLETED',signature=sig,best_epoch=best_epoch,best_sha256=sha(folder/'best.pt'),
                      validation_n=len(val),train_n=len(train),epochs=EPOCHS))
    write(folder/'run.json',dict(status='COMPLETED',epoch=epoch,best_epoch=best_epoch,signature=sig))
    return True


def summarize():
    curves, selected = [], []
    for name in MODELS:
        folder=LOCAL/'development'/name
        path=folder/'learning.csv'
        if not path.is_file():
            continue
        frame=pd.read_csv(path)
        curves.append(frame)
        if (folder/'result.json').is_file():
            meta=json.loads((folder/'result.json').read_text())
            selected.append(dict(selection='best_inner_BCE',**frame.loc[frame.epoch.eq(meta['best_epoch'])].iloc[0].to_dict()))
            selected.append(dict(selection='fixed_28',**frame.iloc[-1].to_dict()))
    if curves:
        csv(OUT/'DEVELOPMENT_CURVES.csv',pd.concat(curves,ignore_index=True))
    if selected:
        csv(OUT/'DEVELOPMENT_SELECTION.csv',selected)


def held_out():
    ids,y,_,train,val,test=data_split()
    predictions_by_model={}
    for name in MODELS:
        folder=LOCAL/'development'/name
        meta=json.loads((folder/'result.json').read_text())
        assert meta['signature']==recipe_signature(name) and meta['best_sha256']==sha(folder/'best.pt')
        checkpoint=torch.load(folder/'best.pt',map_location=DEVICE,weights_only=False)
        assert checkpoint['fit_ids']==checkpoint['normalizer'].fit_ids==ids[train].tolist()
        assert checkpoint['validation_ids']==ids[val].tolist() and checkpoint['epoch']==meta['best_epoch']
        model=build_model(checkpoint['architecture']).to(DEVICE)
        model.load_state_dict(checkpoint['state'])
        predictions_by_model[name]=predictions(model,name,ids[test],checkpoint['normalizer'])
    csv(LOCAL/'DEVELOPMENT_OUTER_PREDICTIONS.csv',dict(participant_id=ids[test],label=y[test],**predictions_by_model))
    csv(OUT/'MOTOR_OUTER_DIAGNOSTIC.csv',[dict(model=name,scope='one_locked_outer_fold_exploratory',n=len(test),**score(y[test],p))
         for name,p in predictions_by_model.items()])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['fit','outer','summarize'])
    parser.add_argument('--models',nargs='+',choices=MODELS,default=list(MODELS))
    parser.add_argument('--minutes',type=float,default=90)
    args=parser.parse_args()
    if args.mode=='summarize':
        summarize()
    else:
        assert DEVICE=='cuda'
        with gpu_worker(),awake_during_session():
            if args.mode=='outer':
                held_out()
            else:
                deadline=time.monotonic()+args.minutes*60
                try:
                    for name in args.models:
                        if not fit(name,deadline):
                            break
                finally:
                    summarize()
