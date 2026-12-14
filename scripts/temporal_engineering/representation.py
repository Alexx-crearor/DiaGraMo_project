"""One-factor Temporal ablation with a nested, compute-bounded finalist stage."""
from dataclasses import replace
import json
from pathlib import Path

from study import LOCAL, OUT, cohort, collect, fold_checkpoint, groups, np, pd, publish, scores, signature, write
from model import Batches, Recipe, TemporalModel
from panels import arrays
from train import fit, training_stamp
from raw_temporal_v2_common import DEVICE, gpu_worker
from raw_temporal_v2_lite_common import awake_during_session
import torch

ABLATIONS={
    'reference':{}, 'window64':{'window':64}, 'window256':{'window':256},
    'windows per task 12':{'window_count':12},
    'tokens2':{'tokens':2}, 'tokens8':{'tokens':8}, 'tokens16':{'tokens':16},
    'stride2':{'stride':2}, 'stride8':{'stride':8},
    'mean pool':{'pool':'mean'}, 'max pool':{'pool':'max'},
    'without pressure':{'channels':'no_pressure'}, 'without derivatives':{'channels':'no_derivatives'},
    'without explicit clock':{'channels':'no_explicit_clock'}, 'rigid rotation and pressure gain':{'augmentation':True},
}
SCREEN=5
FINAL=10
FINALISTS=3


def base(fold):
    return Recipe(**json.loads(pd.read_csv(OUT/'D2/Selections.csv').set_index('fold').loc[fold,'parameters']))


def fold(number):
    train,test,inner=groups(number)
    a,b=inner[0]
    y=cohort()[0]['y']
    configurations={name:replace(base(number),**change) for name,change in ABLATIONS.items()}
    curves=[]
    screened=[]
    for name,recipe in configurations.items():
        key=list(configurations).index(name)
        p,epoch,h=fit(f'Screen-{number}-{key}',recipe,a,validation=b,epochs=SCREEN)
        score=scores(y[b],p)
        screened.append(dict(fold=number,model=name,epoch=epoch,f1=score['f1_macro'],auc=score['auc'],bce=score['log_loss']))
        curves.extend(dict(fold=number,model=name,kind='screen',inner=0,**row) for row in h)
    passing=['reference']
    passing.extend(x['model'] for x in sorted(screened,key=lambda r:r['bce'])
                   if x['model']!='reference')
    finalists=passing[:FINALISTS]
    results=[]
    for name in finalists:
        recipe=configurations[name]
        key=list(configurations).index(name)
        prediction=[]
        chosen=[]
        for i,(a,b) in enumerate(inner):
            p,epoch,h=fit(f'Representation-{number}-{key}-{i}',recipe,a,validation=b,epochs=FINAL)
            prediction.extend(p)
            chosen.append(epoch)
            curves.extend(dict(fold=number,model=name,kind='finalists',inner=i,**row) for row in h)
        score=scores(y[np.concatenate([b for _,b in inner])],np.asarray(prediction))
        results.append(dict(fold=number,model=name,epochs=int(np.median(chosen)),f1=score['f1_macro'],
                            auc=score['auc'],bce=score['log_loss']))
    winner=min(results,key=lambda r:r['bce'])
    key=list(configurations).index(winner['model'])
    p,_,h=fit(f'Representation-outer-{number}-{key}',configurations[winner['model']],train,
              evaluation=test,epochs=winner['epochs'])
    curves.extend(dict(fold=number,model=winner['model'],kind='outer_train',inner=-1,**row) for row in h)
    return dict(p={'Representation selected':p.tolist()}, screened=screened,finalists=results,winner=winner,curves=curves)


@torch.inference_mode()
def probe_features(model,batches,indices):
    representations=[[] for _ in range(4)]
    targets=[]
    for i in range(0,len(indices),2):
        x,v,_=batches(indices[i:i+2])
        x=x.reshape(-1,21,x.shape[-1])
        v=v.reshape(-1,v.shape[-1])
        use=v.sum(1)>=16
        x,v=x[use],v[use]
        h,valid=model.local.feature_map(x,v)
        position=(torch.arange(h.shape[-1],device=h.device)*model.recipe.tokens//h.shape[-1])
        tmask=(position[None,:]==torch.arange(model.recipe.tokens,device=h.device)[:,None])[None]&valid[:,None]
        count=tmask.sum(-1).clamp_min(1)
        token=(tmask.to(h.dtype)@h.transpose(1,2))/count[:,:,None]
        channel=x[:,[2,10,11,12]]
        average=(channel*v[:,None]).sum(-1)/v.sum(-1)[:,None]
        target=torch.column_stack((average, v.sum(-1).float().log1p()))
        subsampled=(x[:,:,::model.recipe.stride]*valid[:,None]).sum(-1)/valid.sum(-1)[:,None]
        map_mean=h.sum(-1)/valid.sum(-1)[:,None]
        pooled=model.local(x,v)
        for target_rows,item in zip(representations,(subsampled,map_mean,token.flatten(1),pooled)):
            target_rows.append(item.cpu().numpy())
        targets.append(target.cpu().numpy())
    return [np.concatenate(z) for z in representations],np.concatenate(targets)


@torch.inference_mode()
def aggregate_probe_features(model,batches,indices):
    tasks,people,task_targets,person_targets=[],[],[],[]
    for i in range(0,len(indices),2):
        x,valid,time=batches(indices[i:i+2])
        n,t,w,c,l=x.shape
        present=valid.any(-1).reshape(n*t,w)
        safe=present.clone()
        safe[:,0]|=~safe.any(1)
        local=model.local(x.reshape(-1,c,l),valid.reshape(-1,l)).reshape(n*t,w,-1)
        window=local+model.time(time.reshape(n*t,w,4))+model.order[:w]
        clean=window.masked_fill(~present[:,:,None],0.)
        context=model.attention(clean,clean,clean,key_padding_mask=~safe,need_weights=False)[0]
        task=model.pool(model.norm(clean+context),present,model.window_score).reshape(n,t,-1)+model.task_id
        task_present=present.any(-1).reshape(n,t)
        person=model.pool(task,task_present,model.task_score)
        _,reported=model(x,valid,time,details=True)
        torch.testing.assert_close(reported,person)
        sums=(x[:,:,:,[2,10,11,12],:]*valid[:,:,:,None,:]).sum((2,4))
        counts=valid.sum((2,3))
        task_value=torch.cat((sums/counts.clamp_min(1)[:,:,None],counts.float().log1p()[:,:,None]),-1)
        pcount=counts.sum(1,keepdim=True)
        person_value=torch.cat((sums.sum(1)/pcount.clamp_min(1),pcount.float().log1p()),-1)
        tasks.append(task[task_present].cpu().numpy())
        task_targets.append(task_value[task_present].cpu().numpy())
        people.append(person.cpu().numpy())
        person_targets.append(person_value.cpu().numpy())
    return [(np.concatenate(z),np.concatenate(y)) for z,y in ((tasks,task_targets),(people,person_targets))]


def layer_probe():
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import r2_score
    recipe=base(0)
    train,validation=groups(0)[2][0]
    before=set((LOCAL/'fits').glob('Layer-probe-*.pt'))
    fit('Layer-probe',recipe,train,validation=validation,epochs=FINAL)
    candidates=set((LOCAL/'fits').glob('Layer-probe-*.pt'))-before
    checkpoint=next(iter(candidates or before))
    state=torch.load(checkpoint,map_location=DEVICE,weights_only=False)
    model=TemporalModel(recipe).to(DEVICE).eval()
    model.load_state_dict(state['best'])
    batches=Batches(arrays(),train,recipe,DEVICE)
    tx,ty=probe_features(model,batches,train)
    vx,vy=probe_features(model,batches,validation)
    names=('Strided input','CNN temporal mean','Token map','Window pooled','Task pooled','Participant pooled')
    train_panels=[(panel,ty) for panel in tx]+aggregate_probe_features(model,batches,train)
    valid_panels=[(panel,vy) for panel in vx]+aggregate_probe_features(model,batches,validation)
    rows=[]
    for name,(a,ta),(b,tb) in zip(names,train_panels,valid_panels):
        for j,target in enumerate(('Pressure mean','Speed mean','Ax mean','Ay mean','Log sample count')):
            probe=make_pipeline(StandardScaler(),Ridge(alpha=10.))
            probe.fit(a,ta[:,j])
            rows.append(dict(stage=name,target=target,train_items=len(a),validation_items=len(b),
                             r2=float(r2_score(tb[:,j],probe.predict(b)))))
    return rows


def run():
    stamp=signature([training_stamp(),Path(__file__).read_text(encoding='utf-8-sig'),(OUT/'D2/Selections.csv').read_text(encoding='utf8')])
    write(OUT/'D3_Representation/CONFIG.json',dict(screen_epochs=SCREEN,finalist_epochs=FINAL,
                                                   finalists=FINALISTS,candidates=ABLATIONS,outer=6,inner=3))
    rows=[]
    for i in range(6):
        rows.append(fold_checkpoint('D3_Representation',str(i),stamp,lambda:fold(i)))
        print('Representation',i,'complete',flush=True)
    probes=fold_checkpoint('D3_Representation','probe',stamp,layer_probe)
    _,lengths,_,_,total=arrays()
    sample_ratio=(np.minimum(lengths[:,:,::2],128).sum(2)/total.clip(1)).ravel()
    timer=json.loads((LOCAL/'long_window_pilot.json').read_text())
    compute=[dict(backend='Native Conv1d',epoch=i+1,seconds=sec) for i,sec in enumerate(timer['native_epoch_seconds'])]
    compute.extend(dict(backend='Unfold/GEMM',**r) for r in timer['gemm_epochs'])
    publish('D3_Representation',collect([r['p'] for r in rows]),
            dict(Screen=[j for r in rows for j in r['screened']],Finalists=[j for r in rows for j in r['finalists']],
                 Selections=[r['winner'] for r in rows],Learning_curves=[j for r in rows for j in r['curves']],
                 Layer_probes=probes,Long_window_runtime=compute,Coverage=[dict(median_sample_fraction=float(np.median(sample_ratio)),
                                                    q10=float(np.quantile(sample_ratio,.1)),q90=float(np.quantile(sample_ratio,.9)))]),
            'Thay từng yếu tố trên cấu hình D2 của từng outer Train. So sánh window 64/128/256, tokens 2/4/8/16, stride 2/4/8, '
            'learned/mean/max pooling, sáu hoặc 12 cửa sổ mỗi task, bỏ từng nhóm kênh và augmentation. Screen 5 epoch trên inner split đầu, giữ cấu hình '
            'tham chiếu và hai cấu hình có BCE thấp nhất. Ba finalist được chấm đủ ba inner fold trước khi chọn. '
            'Layer probes dùng ridge cố định và đo mức giải mã target trên người validation, với bốn biểu diễn cùng cửa sổ. '
            'Bỏ clock tường minh vẫn giữ thứ tự và cadence cửa sổ. Augmentation xoay đồng thời tọa độ, vận tốc, gia tốc và đổi gain áp lực. '
            'Mẫu không phủ toàn recording, nên phạm vi kết luận là bộ cửa sổ GPU đã khóa. '
            'Các convolution lớn dùng unfold/GEMM tương đương đã đối chiếu forward và gradient. '
            '[Thời gian window 256](Long_window_runtime.csv)')


if __name__=='__main__':
    with gpu_worker(), awake_during_session():
        run()
