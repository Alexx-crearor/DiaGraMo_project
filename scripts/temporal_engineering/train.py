"""Participant-level training with deterministic epoch resume."""
import json
from dataclasses import asdict
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from raw_temporal_v2_common import DEVICE, seed_all
from raw_temporal_v2_lite_common import atomic_checkpoint, restore_rng, rng_state
from model import Batches, TemporalModel
from panels import arrays
from study import LOCAL, ROOT, cohort, np, scores, sha, signature

SPEED = LOCAL/'micro_batch.json'
MICRO = json.loads(SPEED.read_text())['selected'] if SPEED.is_file() else 2


def training_stamp():
    from model import CONVOLUTION_OVERRIDE
    return signature([MICRO, CONVOLUTION_OVERRIDE, *[sha(p) for p in [Path(__file__), Path(__file__).with_name('model.py'),
                                              Path(__file__).with_name('panels.py'),ROOT/'results/cv/fold_assignments.csv']]])


def lossfn(logit,y,kind,reduction='mean'):
    loss=F.binary_cross_entropy_with_logits(logit,y,reduction='none')
    if kind=='smooth':
        loss=F.binary_cross_entropy_with_logits(logit,y*.9+.05,reduction='none')
    elif kind=='focal':
        loss=loss*(-torch.expm1(-loss)).square()
    return loss.mean() if reduction=='mean' else loss.sum()


@torch.inference_mode()
def infer(model,batches,indices):
    model.eval()
    return np.concatenate([model(*batches(indices[i:i+MICRO])).sigmoid().cpu().numpy()
                           for i in range(0,len(indices),MICRO)]).astype('float64')


def normalized_weights(n,micro):
    return [min(micro,n-i)/n for i in range(0,n,micro)]


def fit(name, recipe, train, evaluation=None, *, validation=None, epochs=16, seed=42, epoch_callback=None,
        pretrained=None, frozen=False, patience=5):
    y=cohort()[0]['y']
    train=np.asarray(train)
    valid=validation is not None
    assert valid != (evaluation is not None)
    held=np.asarray(validation if valid else evaluation)
    assert len(held) and len(train) and not np.intersect1d(train,held).size
    weights=Path(pretrained) if pretrained else None
    stamp=signature([training_stamp(),asdict(recipe),train.tolist(),held.tolist(),seed,epochs,valid,
                     sha(weights) if weights else '',frozen,patience])
    path=LOCAL/'fits'/f'{name}-{stamp[:16]}.pt'
    target=torch.as_tensor(y,device=DEVICE,dtype=torch.float32)
    generator=np.random.default_rng(seed)
    seed_all(seed)
    model=TemporalModel(recipe).to(DEVICE)
    if weights:
        state=torch.load(weights,map_location='cpu',weights_only=False)
        assert state['train']==train.tolist(), 'Pretraining participants must equal downstream Train'
        model.local.load_state_dict(state['encoder'])
    if frozen:
        model.local.first.requires_grad_(False)
        model.local.second.requires_grad_(False)
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=recipe.lr,weight_decay=recipe.decay)
    batches=Batches(arrays(),train,recipe,DEVICE)
    history=[]
    best=None
    best_loss=float('inf')
    start_epoch=1
    best_epoch=0
    stale=0
    finished=False
    if path.is_file():
        saved=torch.load(path,map_location=DEVICE,weights_only=False)
        assert saved['signature']==stamp
        model.load_state_dict(saved['last'])
        optimizer.load_state_dict(saved['optimizer'])
        restore_rng(saved['rng'],generator)
        history,best,best_loss,best_epoch,stale,finished=(saved[k] for k in
            ('history','best','best_loss','best_epoch','stale','finished'))
        start_epoch=len(history)+1
        if epoch_callback:
            for prior in history:
                epoch_callback(prior)
    if DEVICE=='cuda':
        torch.cuda.reset_peak_memory_stats()
    for epoch in range(start_epoch,epochs+1) if not finished else ():
        start=time.perf_counter()
        steps=math.ceil(len(train)/recipe.batch)
        order=generator.permutation(train)
        losses, gradients = [], []
        model.train()
        for step in range(steps):
            at=order[step*recipe.batch:(step+1)*recipe.batch]
            position=(epoch-1)+(step+1)/steps
            lr=recipe.lr
            if recipe.warmup and position<recipe.warmup:
                lr*=position/recipe.warmup
            elif recipe.schedule=='cosine':
                lr*=.1+.9*(1+math.cos(math.pi*min(1,(position-recipe.warmup)/max(1,epochs-recipe.warmup))))/2
            optimizer.param_groups[0]['lr']=lr
            optimizer.zero_grad(set_to_none=True)
            for micro,w in enumerate(normalized_weights(len(at),MICRO)):
                batch=at[micro*MICRO:(micro+1)*MICRO]
                logit=model(*batches(batch,True))
                loss=lossfn(logit,target[batch],recipe.loss)
                (loss*w).backward()
                losses.append(F.binary_cross_entropy_with_logits(logit.detach(),target[batch],reduction='sum'))
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),recipe.clip,error_if_nonfinite=True)
            gradients.append(norm)
            optimizer.step()
        row=dict(epoch=epoch, train_loss=float(torch.stack(losses).sum()/len(train)),
                 grad_norm=float(torch.stack(gradients).mean()), clip_fraction=float((torch.stack(gradients)>recipe.clip).float().mean()),
                 lr=lr)
        if valid:
            computed=scores(y[held],infer(model,batches,held))
            row.update(validation_loss=computed['log_loss'],validation_f1=computed['f1_macro'],validation_auc=computed['auc'])
            if row['validation_loss']<best_loss-1e-5:
                best_loss=row['validation_loss']
                best_epoch=epoch
                best={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                stale=0
            else:
                stale+=1
        else:
            best_epoch=epoch
        row['seconds']=time.perf_counter()-start
        row['peak_mib']=torch.cuda.max_memory_allocated()/1024**2 if DEVICE=='cuda' else 0.
        history.append(row)
        finished=epoch==epochs or (valid and stale>=patience)
        atomic_checkpoint(dict(signature=stamp,last=model.state_dict(),optimizer=optimizer.state_dict(),
                               history=history,best=best,best_loss=best_loss,best_epoch=best_epoch,stale=stale,
                               finished=finished,rng=rng_state(generator)),path)
        print(name,epoch,round(row['seconds'],2),round(row['train_loss'],4),row.get('validation_loss'),flush=True)
        if epoch_callback:
            epoch_callback(row)
        if finished:
            break
    if valid:
        model.load_state_dict(best)
    return infer(model,batches,held), best_epoch, history


def checks(train, validation):
    from model import Recipe, physical_view
    data=arrays()
    seed_all(420)
    recipe=Recipe()
    batches=Batches(data,train,recipe,DEVICE)
    x,mask,time_meta=batches(validation[:2])
    model=TemporalModel(recipe).to(DEVICE).eval()
    with torch.no_grad():
        original=model(x,mask,time_meta)
        altered=model(torch.where(mask[:,:,:,None],x,torch.randn_like(x)),mask,time_meta)
        np.testing.assert_allclose(original.cpu(),altered.cpu(),atol=2e-6,rtol=0)
        only=model(x[:1],mask[:1],time_meta[:1])
        np.testing.assert_allclose(original[:1].cpu(),only.cpu(),atol=2e-6,rtol=0)
        same_stats=batches.mean.cpu().numpy()
        from panels import normalizer
        np.testing.assert_array_equal(same_stats,normalizer(data[3],train)[0])
        poisoned=data[3].copy()
        poisoned[validation]=1e8
        np.testing.assert_array_equal(same_stats,normalizer(poisoned,train)[0])
        with torch.enable_grad():
            v=torch.randn((5,4),device=DEVICE)
            labels=torch.tensor([0.,1.,1.,0.,1.],device=DEVICE)
            linear=torch.nn.Linear(4,1).to(DEVICE)
            lossfn(linear(v).flatten(),labels,'bce').backward()
            gradient=linear.weight.grad.detach().clone()
            linear.zero_grad()
            for i,w in enumerate(normalized_weights(5,2)):
                indices=slice(i*2,(i+1)*2)
                (w*lossfn(linear(v[indices]).flatten(),labels[indices],'bce')).backward()
            torch.testing.assert_close(linear.weight.grad,gradient)
        raw=torch.as_tensor(data[0][validation[:2],:2,:2,:32],device=DEVICE,dtype=torch.float32)
        augmented=physical_view(raw,.06)
        for i in (0,8,11):
            def squared_radius(a):
                return a[...,i:i+2].abs().expm1().square().sum(-1)
            torch.testing.assert_close(squared_radius(raw),squared_radius(augmented),rtol=5e-5,atol=.01)
        torch.testing.assert_close(raw[...,5:8],augmented[...,5:8])
        torch.testing.assert_close(raw[...,10],augmented[...,10])
    return [dict(check=key,pass_check=True) for key in ('sample_padding_invariance','person_boundary_invariance',
            'train_only_normalization_poisoned_validation','tail_microbatch_gradient_equivalence',
            'rotation_radius_timing_velocity_invariance')]
