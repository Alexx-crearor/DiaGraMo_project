"""Publish aggregate reports only after six held-out folds exist for every model."""
import json

from protocol import ROOT,LOCAL,OUT,PHASES,MILESTONES,MIN_EPOCHS,PATIENCE,MAX_INITIAL,cohort,groups,np,pd,sha,write
from recovery_train import execution,measures
from study import historical, publish as temporal_publish
import study
from support import csv, paired

def publish(phase,limit):
    out=OUT/phase
    out.mkdir(parents=True,exist_ok=True)
    data,_=cohort()
    models=PHASES[phase]
    rows,curves,milestones,selection=[],[],[],[]
    predictions={name:np.full(258,np.nan) for name in models}
    if phase=='phase2':
        predictions.update({f'{name} (50 epochs)':np.full(258,np.nan) for name in models})
    completed=[]
    for name in models:
        for fold in range(6):
            path=LOCAL/phase/f'{name}-{fold}.json'
            if not path.is_file():
                continue
            state=json.loads(path.read_text())
            if state['limit']!=limit:
                continue
            _,held,inner=groups(fold)
            np.testing.assert_array_equal(held,state['test'])
            outer=state['outer']
            predictions[name][held]=outer['p']
            if phase=='phase2':
                predictions[f'{name} (50 epochs)'][held]=outer['comparisons']['50']
            for tag,fit in [*enumerate(state['inner']),('outer',outer)]:
                result=fit['history']
                curves.extend(dict(model=name,fold=fold,split=tag,**row) for row in result)
                selection.append(dict(model=name,fold=fold,split=tag,selected_epoch=fit['selected_epoch'],
                                      epochs_run=len(result),parameters=fit['parameters']))
                if tag!='outer':
                    by_epoch={r['epoch']:r for r in result}
                    for epoch in MILESTONES:
                        row=by_epoch.get(epoch)
                        milestones.append(dict(model=name,fold=fold,inner=tag,epoch=epoch,
                                               reached=row is not None,**({k:v for k,v in row.items() if k!='epoch'} if row else {})))
            completed.append((name,fold))
    write(out/'CONFIG.json',dict(cohort=258,tasks=14,outer_folds=6,inner_folds=3,seed=42,threshold=.5,
          epochs=limit,minimum_epochs=MIN_EPOCHS,patience=PATIENCE,milestones=MILESTONES,
          models={name:execution(name) for name in models},fold_sha256=sha(ROOT/'results/cv/fold_assignments.csv')))
    if len(completed)!=6*len(models):
        write(out/'RUN_STATUS.json',dict(status='PARTIAL',completed_model_folds=len(completed),expected_model_folds=6*len(models)))
        return
    refs=historical()
    prior=pd.read_csv(ROOT/'data/derived/temporal_engineering/D5/oof.csv')
    old=prior[prior.model.eq('All windows matched (8 epochs)')].set_index('participant_id').loc[data['ids']]
    np.testing.assert_array_equal(old.label,data['y'])
    np.testing.assert_array_equal(old.fold,data['fold'])
    refs['E0-D5 historical 8 epochs']=old.probability.to_numpy()
    compare=[]
    pairs=( [('B2-D5-T2','E0-D5 historical 8 epochs'),('B0-Duration-T0','Duration-aware'),
              ('B1-Stroke-T0','T0'),('B1-Stroke-T2','T2')] if phase=='phase1' else
            [(f'{name} (50 epochs)','E1-D5-Matched (50 epochs)') for name in models if not name.startswith('E1')])
    all_p={**refs,**predictions}
    for name,base in pairs:
        p,q=all_p[name],all_p[base]
        compare.extend(dict(model=name,reference_model=base,**r) for r in
                       paired(data['y'],data['fold'],p,p>.5,q,q>.5))
    for name,p in all_p.items():
        assert np.isfinite(p).all()
        for fold in range(6):
            _,held,_=groups(fold)
            rows.append(dict(model=name,fold=fold,n=len(held),**measures(data['y'][held],p[held])))
    narrative=('Khôi phục công thức lịch sử cho Duration-aware và Stroke Transformer. B2 giữ topology D5 và recipe từng fold. '
               'So sánh ghép cặp B0 với Duration-aware, B1 theo đúng T0/T2, và B2 với D5 full tám epoch.'
               if phase=='phase1' else
               'Thử tuần tự token interaction, CNN đa thang với Transformer đầy đủ, và duration-aware cross-task readout. '
               'So sánh cùng recipe, cùng dữ liệu T2 và tại đúng 50 epoch. Các kết quả inner-selected dùng median epoch từ ba inner folds.')
    summary=[]
    for row in compare:
        if row['metric']=='f1_macro':
            summary.append(f"- {row['model']} so với {row['reference_model']} đạt Δ {100*row['delta']:+.2f} điểm phần trăm "
                           f"(CI95% [{100*row['low95']:+.2f}, {100*row['high95']:+.2f}]).")
    narrative+='\n\n'+'\n'.join(summary)+'\n\n[Protocol và lệnh tái lập](../PROTOCOL_VI.md) · [Mốc inner](Milestones.csv) · [GPU](GPU_profile.csv)'
    gpu_keys=('model','fold','split','epoch','seconds','windows','points','windows_per_second','optimizer_updates',
              'peak_allocated_mib','peak_reserved_mib','gpu_used_mib','gpu_total_mib','gpu_utilization_pct')
    study.OUT,study.LOCAL=OUT,LOCAL
    temporal_publish(phase,all_p,dict(Fold_metrics=rows,Milestones=milestones,Epoch_selection=selection,
                        Matched_CI=compare,Learning_curves=curves,
                        GPU_profile=[{k:r[k] for k in gpu_keys} for r in curves]),narrative,False)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=PHASES)
    p.add_argument('--epochs',type=int,default=MAX_INITIAL)
    args=p.parse_args()
    publish(args.phase,args.epochs)
