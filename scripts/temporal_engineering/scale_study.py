"""Nested Information Bottleneck and GPU Scaling experiment."""
import argparse
from dataclasses import asdict, replace
import gc
import json

import torch
from study import LOCAL,OUT,collect,cohort,csv,fold_checkpoint,groups,np,paired,pd,publish,scores,sha,signature,write
from raw_temporal_v2_common import DEVICE,gpu_worker,seed_all
from raw_temporal_v2_lite_common import awake_during_session
from scaling_data import batch,plan,train_normalizer
from scaling_model import Scale,ScalingModel
from scaling_train import at_budget,design_training,speed,torch_stamp
from scaling_probes import run_probes

BASE=Scale()
CONFIGS={
    'Pooled32':BASE,
    'CNN stride 2':replace(BASE,stride=2),
    'Window tokens 8':replace(BASE,window_tokens=8),
    'Window tokens 16':replace(BASE,window_tokens=16),
    'Stroke tokens 4':replace(BASE,stroke_tokens=4),
    'Stroke tokens 8':replace(BASE,window_tokens=8,stroke_tokens=8),
    'Context 12 strokes':replace(BASE,context=12),
    'Hidden 64 heads 2':replace(BASE,dim=64),
    'Hidden 128 heads 2':replace(BASE,dim=128),
    'Hidden 32 heads 4':replace(BASE,heads=4),
    'Hidden 64 heads 4':replace(BASE,dim=64,heads=4),
    'Hidden 128 heads 8':replace(BASE,dim=128,heads=8),
    'Flat14x32':replace(BASE,readout='flat'),
    'Cross-task + Flat14x32':replace(BASE,readout='cross_flat'),
}
FULL=replace(BASE,coverage='all')
PANEL12=replace(BASE,coverage='12')
SCREEN=4
FINAL=8
COVERAGE_EPOCHS=4
COVERAGE_EXTENSION=8
PILOT=LOCAL/'bottleneck_pilot.json'


def training_recipe(number):
    selected=pd.read_csv(OUT/'D2/Selections.csv').set_index('fold').loc[number]
    recipe=json.loads(selected.parameters)
    return dict(lr=recipe['lr'],decay=recipe['decay'])


def pilot():
    inner,_=groups(0)[2][0]
    ids=np.array(sorted(inner,key=lambda p:plan(int(p),'all')[-1]))
    quantiles=ids[np.linspace(0,len(ids)-1,24).round().astype(int)]
    complete=[]
    attempts=[
        ('Panel engineering',BASE,p) for p in
        (dict(amp=False,checkpoint=False,micro=4),dict(amp=True,checkpoint=False,micro=4),
         dict(amp=True,checkpoint=False,micro=8),dict(amp=True,checkpoint=True,micro=8))]
    attempts.extend(('Full engineering',FULL,p) for p in
                    (dict(amp=False,checkpoint=True,micro=1),dict(amp=True,checkpoint=True,micro=1),
                     dict(amp=True,checkpoint=False,micro=1),dict(amp=True,checkpoint=True,micro=2),
                     dict(amp=True,checkpoint=True,micro=1,gemm=True)))
    for name,config,policy in attempts:
        try:
            row=speed(config,quantiles,policy)
        except torch.cuda.OutOfMemoryError:
            row=dict(**policy,error='GPU OOM')
        complete.append(dict(model=name,**row))
        gc.collect()
        if DEVICE=='cuda':
            torch.cuda.empty_cache()
    panel=min((r for r in complete if r['model']=='Panel engineering' and r.get('allocated_mib',9999)<1500
                                     and r.get('reserved_mib',9999)<3500
                                     and r.get('skipped_amp_steps',1)==0),
              key=lambda r:r['seconds'])
    # Micro-batch 1 sets a conservative peak for atypically long recordings.
    full=min((r for r in complete if r['model']=='Full engineering' and r['micro']==1 and r.get('allocated_mib',9999)<3000
                                    and r.get('reserved_mib',9999)<3500
                                    and r.get('skipped_amp_steps',1)==0),
             key=lambda r:r['seconds'])
    pick=lambda row:dict(amp=row['amp'],checkpoint=row['checkpoint'],micro=row['micro'],gemm=row.get('gemm',False))
    for name,config in {**CONFIGS,'Panel12':PANEL12,'All windows':FULL,
                        'All windows long context (pilot)':replace(FULL,context=64)}.items():
        policy=pick(full if config.coverage=='all' else panel)
        complete.append(dict(model=name,**speed(config,quantiles,policy)))
        print('Scaling pilot',name,'participants/s',round(complete[-1]['participants_per_second'],1),flush=True)
    record=dict(training_stamp=torch_stamp(),panel=pick(panel),full=pick(full),measurements=complete,
                device=torch.cuda.get_device_name() if DEVICE=='cuda' else DEVICE,
                estimated_full_epoch_seconds=215/full['participants_per_second'],cloud='No configured GPU cloud')
    write(PILOT,record)
    return record


@torch.inference_mode()
def shapes():
    train,_=groups(0)[2][0]
    seed_all(420)
    normal=train_normalizer(train,DEVICE)
    people=sorted(train,key=lambda i:plan(int(i),'all')[-1])
    samples=[people[0],people[len(people)//2],people[-1]]
    table=[]
    for name,config in {**CONFIGS,'Panel12':PANEL12,'All windows':FULL}.items():
        model=ScalingModel(config).to(DEVICE).eval()
        for rank,person in zip(('small','median','large'),samples):
            b=batch(np.array([person]),config.coverage,DEVICE,normal)
            _,q=model(b,trace=True)
            entries=[
                ('Points',tuple(b['x'].shape),int(b['valid'].sum())),
                ('CNN', (b['windows'],config.dim,(b['x'].shape[-1]+config.stride-1)//config.stride),
                 int(b['valid'][:,::config.stride].sum())),
                ('Window tokens',tuple(q['window'].shape),int(q['window_present'].sum())),
                ('Stroke tokens',tuple(q['stroke'].shape),int(q['stroke_present'].sum())),
                ('Within-task attention',q['attention_tensor'],q['active_attention']),
                ('Task embeddings',tuple(q['task'].shape),int(q['task_present'].sum())),
                ('Participant readout',tuple(q['readout'].shape),q['readout'].shape[1]),
            ]
            table.extend(dict(model=name,recording_size=rank,layer=layer,shape=str(tensor_shape),active=count,
                              points=b['points'],all_points=b['all_points'],windows=b['windows'],all_windows=b['all_windows'],
                              parameters=sum(p.numel() for p in model.parameters()))
                         for layer,tensor_shape,count in entries)
    return table


def cohort_coverage():
    output=[]
    for coverage in ('6','12','all'):
        items=[plan(i,coverage) for i in range(258)]
        windows=np.array([len(item[1]) for item in items])
        points=np.array([int(item[2].sum()) for item in items])
        all_points=np.array([item[-2] for item in items])
        strokes=np.array([len(item[4]) for item in items])
        if coverage=='all':
            np.testing.assert_array_equal(points,all_points)
        for name,arr in (('windows',windows),('points',points),('strokes',strokes),('point_fraction',points/all_points)):
            q=np.quantile(arr,[0,.25,.5,.75,1])
            output.append(dict(coverage=coverage,statistic=name,minimum=float(q[0]),q25=float(q[1]),
                               median=float(q[2]),q75=float(q[3]),maximum=float(q[4])))
    return output


@torch.inference_mode()
def integrity_checks():
    a,_=groups(0)[2][0]
    normal=train_normalizer(a,DEVICE)
    base=ScalingModel(BASE).to(DEVICE).eval()
    same_width=('CNN stride 2','Window tokens 8','Window tokens 16','Stroke tokens 4',
                'Stroke tokens 8','Context 12 strokes','Hidden 32 heads 4')
    n_params=sum(p.numel() for p in base.parameters())
    for name in same_width:
        assert sum(p.numel() for p in ScalingModel(CONFIGS[name]).parameters())==n_params
    batched=batch(a[:2],'6',DEVICE,normal)
    x=batched['x'].masked_fill(~batched['valid'][:,None],100.)
    expected=base(batched)
    torch.testing.assert_close(expected,base(dict(batched,x=x)),rtol=0,atol=1e-6)
    first=base(batch(a[:1],'6',DEVICE,normal))
    torch.testing.assert_close(expected[:1],first,rtol=0,atol=3e-6)
    flat=ScalingModel(CONFIGS['Cross-task + Flat14x32']).to(DEVICE).eval()
    _,shape=flat(batched,trace=True)
    assert tuple(shape['readout'].shape)==(2,14*32)
    return [dict(check=description,passed=True) for description in (
        'Parameter count unchanged in seven matched-width ablations',
        'Filling invalid samples leaves logits unchanged',
        'Combining independent participants leaves logits unchanged',
        'Flat readout retains 14 task embeddings per participant')]


def fit_suite(fold,settings):
    train,test,inner=groups(fold)
    y=cohort()[0]['y']
    truth=y[np.concatenate([b for _,b in inner])]
    recipe=training_recipe(fold)
    curves=[]
    def assess(name,config,epochs,policy,tag):
        probabilities=[]
        for i,(a,b) in enumerate(inner):
            p,h,_=design_training(f'B{fold}-{tag}-{name}-{i}',config,a,b,policy,epochs,recipe,True)
            probabilities.extend(p)
            curves.extend(dict(fold=fold,inner=i,kind=tag,model=name,**row) for row in h)
        stats=scores(truth,np.asarray(probabilities))
        return dict(fold=fold,model=name,epochs=epochs,bce=stats['log_loss'],f1=stats['f1_macro'],auc=stats['auc'],
                    parameters=sum(p.numel() for p in ScalingModel(config).parameters()))
    screen=[]
    for name,config in CONFIGS.items():
        screen.append(assess(name,config,SCREEN,settings['panel'],'screen'))
    chosen=sorted(screen,key=lambda row:row['bce'])
    names=['Pooled32']+[r['model'] for r in chosen if r['model']!='Pooled32'][:2]
    selections=[assess(name,CONFIGS[name],FINAL,settings['panel'],'finalist') for name in names]
    winner=min(selections,key=lambda row:row['bce'])['model']
    results={}
    fixed=[('Pooled32',BASE,FINAL,settings['panel']),('Scaling inner-selected',CONFIGS[winner],FINAL,settings['panel'])]
    coverage_records=[]
    for name,conf in (('Panel6 matched',BASE),('Panel12 matched',PANEL12),('All windows matched',FULL)):
        coverage_records.append(assess(name,conf,COVERAGE_EPOCHS,settings['full'],'coverage'))
        fixed.append((name,conf,COVERAGE_EPOCHS,settings['full']))
    for name,config,epochs,policy in fixed:
        if name=='Scaling inner-selected' and winner=='Pooled32':
            results[name]=results['Pooled32']
            continue
        extend=name in ('Panel6 matched','All windows matched')
        maximum=COVERAGE_EXTENSION if extend else epochs
        p,h,checkpoint=design_training(f'B{fold}-outer-{name}',config,train,test,policy,maximum,recipe,False,
                                        snapshots=(epochs,) if extend else ())
        if extend:
            results[f'{name} ({maximum} epochs)']=p.tolist()
            p=at_budget(checkpoint,epochs,config,train,test,policy)
        results[name]=p.tolist()
        curves.extend(dict(fold=fold,inner=-1,model=name,kind='outer_train',**row) for row in h)
    return dict(p=results,screen=screen,finalists=selections,chosen=winner,curves=curves,coverage=coverage_records)


def probes(settings):
    a,b=groups(0)[2][0]
    rows=[]
    for name,config,policy,epochs in (
        ('Pooled32',BASE,settings['panel'],FINAL),
        ('Cross-task + Flat14x32',CONFIGS['Cross-task + Flat14x32'],settings['panel'],FINAL),
        ('All windows matched',FULL,settings['full'],COVERAGE_EPOCHS)):
        _,_,path=design_training(f'B-probe-{name}',config,a,b,policy,epochs,training_recipe(0),True)
        rows.extend(dict(model=name,**row) for row in run_probes(config,path,policy,a,b))
    return rows


def scaling_figure(measurements):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    keys=('Pooled32','CNN stride 2','Stroke tokens 4','Context 12 strokes',
          'Hidden 64 heads 4','Hidden 128 heads 8','Cross-task + Flat14x32','Panel12','All windows')
    p=pd.DataFrame(measurements).set_index('model').loc[list(keys)]
    fig,axes=plt.subplots(1,2,figsize=(11,5),layout='constrained',sharey=True)
    axes[0].barh(keys,p.participants_per_second,color='#246681')
    axes[1].barh(keys,p.allocated_mib,color='#a45931')
    axes[0].set_xlabel('Training throughput (participants/s)')
    axes[1].set_xlabel('Peak tensor memory (MiB)')
    axes[0].invert_yaxis()
    fig.savefig(OUT/'D5/gpu_scaling.png',dpi=170)
    plt.close(fig)


def run(pilot_only):
    if PILOT.is_file():
        settings=json.loads(PILOT.read_text())
        assert settings['training_stamp']==torch_stamp(), 'Re-run pilot for a new implementation'
    else:
        settings=pilot()
    if pilot_only:
        from support import workbook
        out=OUT/'D5_Pilot'
        measured=pd.DataFrame(settings['measurements'])
        shape_data=pd.DataFrame(shapes())
        integrity=pd.DataFrame(integrity_checks())
        csv(out/'GPU_pilot.csv',measured)
        csv(out/'Tensor_shapes.csv',shape_data)
        coverage=pd.DataFrame(cohort_coverage())
        csv(out/'Cohort_coverage.csv',coverage)
        csv(out/'Integrity_checks.csv',integrity)
        workbook(out/'D5_Pilot.xlsx',{'GPU_pilot':measured,'Tensor_shapes':shape_data,'Cohort_coverage':coverage,
                                      'Integrity_checks':integrity})
        (out/'REPORT_VI.md').write_text(
            '# DiaGraMo · Pilot Information Bottleneck và GPU Scaling\n\n'
            f"Thiết bị {settings['device']}. Cấu hình thực thi panel {settings['panel']}, full {settings['full']}. "
            f"Thời gian ước lượng một epoch full trên 215 người là {settings['estimated_full_epoch_seconds']:.1f} giây. "
            'Ước lượng dựa trên throughput của 24 người inner Train trải theo độ dài recording, gồm cả người dài nhất. '
            'Đo đỉnh bộ nhớ cấp phát và dự trữ cùng backend SDPA thực chạy. '
            'Pilot chỉ dùng để chọn cách thực thi. Các tensor shape lấy trên ba kích cỡ recording inner Train.\n\n'
            '[Excel](D5_Pilot.xlsx) · [GPU](GPU_pilot.csv) · [Tensor shapes](Tensor_shapes.csv)\n',encoding='utf8')
        write(out/'RUN_STATUS.json',dict(status='COMPLETED',scope='inner_train_throughput_and_shapes'))
        return
    stamp=signature([torch_stamp(),sha(__file__),sha(OUT/'D2/Selections.csv'),settings,SCREEN,FINAL,
                     COVERAGE_EPOCHS,COVERAGE_EXTENSION])
    write(OUT/'D5/CONFIG.json',dict(screen_epochs=SCREEN,finalist_epochs=FINAL,coverage_epochs=COVERAGE_EPOCHS,
                                   coverage_extended_epochs=COVERAGE_EXTENSION,
                                   configs={name:asdict(conf) for name,conf in CONFIGS.items()},
                                   chosen_panel=settings['panel'],chosen_full=settings['full'],device=settings['device'],
                                   cloud=settings['cloud'],outer_folds=6,inner_folds=3))
    trace=fold_checkpoint('D5','shapes',stamp,shapes)
    records=[]
    for i in range(6):
        records.append(fold_checkpoint('D5',str(i),stamp,lambda:fit_suite(i,settings)))
        print('Bottleneck outer fold',i,'complete',flush=True)
    layer_probes=fold_checkpoint('D5','probes',stamp,lambda:probes(settings))
    predictions=collect([r['p'] for r in records])
    data,_=cohort()
    comparisons=[]
    for new,ref in (('Panel12 matched','Panel6 matched'),('All windows matched','Panel6 matched'),
                    ('Panel6 matched (8 epochs)','Panel6 matched'),('All windows matched (8 epochs)','All windows matched'),
                    ('All windows matched (8 epochs)','Panel6 matched (8 epochs)'),
                    ('Scaling inner-selected','Pooled32')):
        p,q=predictions[new],predictions[ref]
        comparisons.extend(dict(model=new,reference_model=ref,**row) for row in
                           paired(data['y'],data['fold'],p,p>.5,q,q>.5))
    scaling_figure(settings['measurements'])
    publish('D5',predictions,
        dict(Screen=[r for row in records for r in row['screen']],Finalists=[r for row in records for r in row['finalists']],
             Coverage_inner=[r for row in records for r in row['coverage']],
             Selections=[dict(fold=i,model=r['chosen']) for i,r in enumerate(records)],
             Learning_curves=[r for row in records for r in row['curves']],Tensor_shapes=trace,
             Layer_probes=layer_probes,GPU_pilot=settings['measurements'],Cohort_coverage=cohort_coverage(),
             Matched_comparisons=comparisons),
        'Ablation D5 giữ cố định active batch, optimizer, số epoch và participant splits cho từng so sánh. '
        'Tất cả cấu hình screen trên ba inner folds. Giữ Pooled32 và hai ứng viên BCE thấp nhất cho lượt chạy đủ ngân sách trên cả ba inner folds. '
        'Tăng window/stroke token và context giữ nguyên số trọng số học được ở cùng chiều ẩn. Các đối chiếu head/dim báo số tham số. '
        'Flat giữ đủ 14 task embeddings. Cross-task mới chỉ thêm attention giữa 14 embedding trước flat. '
        'Đối chiếu coverage dùng 6, 12 hoặc toàn bộ cửa sổ T2, cùng kiến trúc và chấm ở mốc 4 epoch. '
        'Nhánh 6 và full còn có mốc 8 epoch từ cùng trajectory. Hai checkpoint chỉ được đọc để chấm Test sau toàn bộ fit. '
        'Mọi epoch full kiểm tra số mẫu và cửa sổ khớp cache. '
        'GPU pilot đo FP32, AMP, gradient checkpoint và ghi backend SDPA thực chạy, không dựa trên metric Test. '
        'Layer probes dự đoán các đại lượng vật lý trong đơn vị nguồn suy từ cache T2. Probe dùng người Train và validation tách rời. '
        '[GPU scaling](gpu_scaling.png) · [So sánh ghép cặp](Matched_comparisons.csv) · '
        '[PyTorch SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html) · [AMP](https://docs.pytorch.org/docs/stable/notes/amp_examples.html)')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--pilot',action='store_true')
    with gpu_worker(),awake_during_session():
        run(parser.parse_args().pilot)
