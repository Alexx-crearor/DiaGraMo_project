"""Train-only masked motor and contrastive window pretraining."""
from dataclasses import asdict,replace
import json
from pathlib import Path
import time

from study import LOCAL, OUT, cohort, collect, fold_checkpoint, groups, np, paired, pd, publish, scores, sha, signature, write
from model import Batches, Recipe, WindowEncoder
from panels import arrays
from train import fit, training_stamp
from raw_temporal_v2_common import DEVICE, gpu_worker, seed_all
from raw_temporal_v2_lite_common import atomic_checkpoint, awake_during_session, restore_rng, rng_state
from diagramo.temporal_v2.masked_motor import TARGET_CHANNELS, corrupt, window_loss
import torch
from torch import nn
from torch.nn import functional as F

PRETRAIN=4
DOWNSTREAM=8
STRATEGIES={'Scratch':('',False),'Masked frozen':('masked',True),
            'Masked fine-tune':('masked',False),'Contrastive frozen':('contrastive',True),
            'Contrastive fine-tune':('contrastive',False)}
SOURCES=(Path(__file__),Path(__file__).resolve().parents[2]/'src/diagramo/temporal_v2/masked_motor.py')


def interpolate(z,length,stride):
    src=torch.arange(z.shape[-1],device=z.device)*stride
    pos=torch.arange(length,device=z.device)
    weights=(1.-(src[:,None]-pos[None,:]).abs()/stride).clamp_min(0.)
    return z@(weights/weights.sum(0).clamp_min(1e-8))


def flatten(x,present,selection):
    a,b=x.shape[-2:]
    return x.reshape(-1,a,b)[selection],present.reshape(-1,b)[selection]


def contrastive(encoder,head,encoded,masks,augmented,aug_mask,owners):
    h1=F.normalize(head(encoder(encoded,masks)),dim=-1)
    h2=F.normalize(head(encoder(augmented,aug_mask)),dim=-1)
    same=owners[:,None]==owners[None,:]
    identity=torch.eye(len(owners),device=owners.device,dtype=torch.bool)
    score=(h1@h2.T/.15).masked_fill(same&~identity,-1e4)
    ids=torch.arange(len(h1),device=owners.device)
    return (F.cross_entropy(score,ids)+F.cross_entropy(score.T,ids))/2


def pretrain(mode, recipe, train):
    seed=42189 if mode=='masked' else 42191
    stamp=signature([training_stamp(),*[sha(p) for p in SOURCES],mode,asdict(recipe),train.tolist(),PRETRAIN,seed])
    path=LOCAL/'ssl'/f'{mode}-{stamp[:20]}.pt'
    resume=path.with_suffix('.resume.pt')
    if path.exists():
        state=torch.load(path,map_location='cpu',weights_only=False)
        assert state['train']==train.tolist() and state['stamp']==stamp
        return path,state['history']
    rng=np.random.default_rng(seed)
    seed_all(seed)
    batches=Batches(arrays(),train,replace(recipe,augmentation=True),DEVICE)
    core=WindowEncoder(recipe).to(DEVICE)
    head=(nn.Conv1d(recipe.dim,len(TARGET_CHANNELS),3,padding=1) if mode=='masked' else
          nn.Sequential(nn.Linear(recipe.dim,recipe.dim),nn.GELU(),nn.Linear(recipe.dim,24))).to(DEVICE)
    optimizer=torch.optim.AdamW(list(core.parameters())+list(head.parameters()),lr=.001,weight_decay=.001)
    span=max(8,recipe.window//4)
    history=[]
    if resume.exists():
        state=torch.load(resume,map_location=DEVICE,weights_only=False)
        assert state['stamp']==stamp
        core.load_state_dict(state['encoder'])
        head.load_state_dict(state['head'])
        optimizer.load_state_dict(state['optimizer'])
        restore_rng(state['rng'],rng)
        history=state['history']
    for epoch in range(len(history)+1,PRETRAIN+1):
        start=time.perf_counter()
        losses,grads,zeros,eligible=[],[],[],0
        order=rng.permutation(train)
        for i in range(0,len(order),6):
            at=order[i:i+6]
            if len(at)<2 and mode=='contrastive':
                continue
            x,valid,_=batches(at,training=mode=='contrastive')
            width=x.shape[-1]
            usable=valid.sum(-1)>=8
            if mode=='masked':
                usable&=((x[...,7,:]>.5)&valid).any(-1)
            # Sample up to 12 windows per person, across all tasks.
            picked=[]
            for owner,mask in enumerate(usable.reshape(len(at),-1).cpu().numpy()):
                valid_window=np.flatnonzero(mask)
                if valid_window.size:
                    picked.extend((rng.choice(valid_window,min(12,len(valid_window)),replace=False)+owner*len(mask)).tolist())
            if not picked:
                continue
            take=torch.as_tensor(picked,device=DEVICE)
            z,m=flatten(x,valid,take)
            if mode=='masked':
                random=torch.Generator(device=DEVICE).manual_seed(seed+epoch*100000+i)
                masked,where,_=corrupt(z,m.sum(-1),random,span=span,halo=2)
                features,mask=core.feature_map(masked,m)
                prediction=interpolate(head(features).masked_fill(~mask[:,None],0.),width,recipe.stride)
                truth=z[:,TARGET_CHANNELS]
                errors,defined=window_loss(prediction,truth,where)
                if not bool(defined.any()):
                    continue
                loss=errors[defined].mean()
                reference,_=window_loss(torch.zeros_like(prediction),truth,where)
                zeros.append(reference[defined].mean().detach())
            else:
                x2,v2,_=batches(at,training=True)
                z2,m2=flatten(x2,v2,take)
                owner=take//(x.shape[1]*x.shape[2])
                if owner.unique().numel()<2:
                    continue
                loss=contrastive(core,head,z,m,z2,m2,owner)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(list(core.parameters())+list(head.parameters()),1.,error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.detach())
            grads.append(grad)
            eligible+=len(picked)
        assert losses
        row=dict(epoch=epoch,objective=mode,loss=float(torch.stack(losses).mean()),sampled_windows=eligible,
                 gradient=float(torch.stack(grads).mean()),seconds=time.perf_counter()-start,
                 normalized_zero_baseline=float(torch.stack(zeros).mean()) if zeros else None)
        history.append(row)
        atomic_checkpoint(dict(stamp=stamp,encoder=core.state_dict(),head=head.state_dict(),optimizer=optimizer.state_dict(),
                               history=history,rng=rng_state(rng)),resume)
        print('SSL',mode,epoch,round(row['loss'],4),round(row['seconds'],2),flush=True)
    atomic_checkpoint(dict(stamp=stamp,encoder=core.state_dict(),train=train.tolist(),history=history),path)
    return path,history


def fold(number):
    train,test,inner=groups(number)
    recipe=Recipe(**json.loads(pd.read_csv(OUT/'D2/Selections.csv').set_index('fold').loc[number,'parameters']))
    y=cohort()[0]['y']
    probabilities={key:[] for key in STRATEGIES}
    epochs={key:[] for key in STRATEGIES}
    train_curves=[]
    ssl_curves=[]
    for inner_id,(a,b) in enumerate(inner):
        pretrained={}
        for method in ('masked','contrastive'):
            pretrained[method],curve=pretrain(method,recipe,a)
            ssl_curves.extend(dict(fold=number,inner=inner_id,**row) for row in curve)
        for i,(key,(method,freeze)) in enumerate(STRATEGIES.items()):
            p,selected,curve=fit(f'SSL-{number}-{inner_id}-{i}',recipe,a,validation=b,epochs=DOWNSTREAM,
                                 pretrained=pretrained.get(method),frozen=freeze)
            probabilities[key].extend(p)
            epochs[key].append(selected)
            train_curves.extend(dict(fold=number,inner=inner_id,model=key,kind='ssl_inner',**row) for row in curve)
    label=y[np.concatenate([b for _,b in inner])]
    rows=[]
    for key,p in probabilities.items():
        score=scores(label,np.asarray(p))
        rows.append(dict(model=key,fold=number,inner_bce=score['log_loss'],inner_f1=score['f1_macro'],
                         inner_auc=score['auc'],epochs=int(np.median(epochs[key]))))
    selected=min(rows,key=lambda r:r['inner_bce'])['model']
    pretrained={}
    for method in ('masked','contrastive'):
        pretrained[method],curve=pretrain(method,recipe,train)
        ssl_curves.extend(dict(fold=number,inner=-1,**row) for row in curve)
    outputs={}
    for i,row in enumerate(rows):
        name=row['model']
        mode,freeze=STRATEGIES[name]
        p,_,curve=fit(f'SSL-outer-{number}-{i}',recipe,train,evaluation=test,epochs=row['epochs'],
                      pretrained=pretrained.get(mode),frozen=freeze)
        outputs[name]=p.tolist()
        train_curves.extend(dict(fold=number,inner=-1,model=name,kind='outer_train',**r) for r in curve)
    outputs['SSL inner-selected']=outputs[selected]
    return dict(p=outputs,rows=[dict(**r,selected=r['model']==selected) for r in rows],
                curves=train_curves,ssl_curves=ssl_curves)


def run():
    stamp=signature([training_stamp(),*[sha(p) for p in SOURCES],(OUT/'D2/Selections.csv').read_text(),PRETRAIN,DOWNSTREAM])
    write(OUT/'D4/CONFIG.json',dict(pretraining_epochs=PRETRAIN,downstream_epochs=DOWNSTREAM,inner=3,outer=6,threshold=.5))
    rows=[]
    for i in range(6):
        rows.append(fold_checkpoint('D4',str(i),stamp,lambda:fold(i)))
        print('Self-supervision outer fold',i,'complete',flush=True)
    output=collect([r['p'] for r in rows])
    data,_=cohort()
    base=output['Scratch']
    contrasts=[dict(model=name,**row) for name,p in output.items() if name!='Scratch'
               for row in paired(data['y'],data['fold'],p,p>.5,base,base>.5)]
    publish('D4',output,
            dict(Selections=[x for r in rows for x in r['rows']],Learning_curves=[x for r in rows for x in r['curves']],
                 Pretraining_curves=[x for r in rows for x in r['ssl_curves']],vs_Scratch=contrasts),
            'Masked Signal Modeling dự đoán tọa độ, pressure và speed trên span contact bị che, với halo hai mẫu cho kênh dẫn xuất. '
            'Contrastive Learning dùng hai view của cùng cửa sổ tạo bằng xoay cứng và gain áp lực, loại các cửa sổ cùng người khỏi tập âm. '
            'Mỗi tập inner Train có checkpoint SSL riêng, và outer Train được pretrain lại sau khi chốt. Không dùng nhãn bệnh trong loss SSL. '
            'Frozen giữ hai CNN convolution cố định, còn readout và head được fit. Fine-tuning mở toàn backbone. '
            'So sánh cả năm lựa chọn đã khóa và quy trình chọn bằng BCE inner. Ngân sách SSL nhỏ và chỉ trên các cửa sổ được lấy mẫu.')


if __name__=='__main__':
    with gpu_worker(), awake_during_session():
        run()
