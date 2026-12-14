"""Budgeted nested Optuna search with successive halving on an inner split."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

from study import LOCAL, OUT, collect, cohort, fold_checkpoint, groups, np, publish, scores, signature, write
from model import Recipe
from train import fit, training_stamp
from raw_temporal_v2_common import gpu_worker
from raw_temporal_v2_lite_common import awake_during_session

BUDGET=8
EPOCHS=12
FAMILIES=('bce','smooth','focal')


def suggest(trial):
    return replace(Recipe(),lr=trial.suggest_float('lr',1e-4,.003,log=True),
                   decay=trial.suggest_float('decay',1e-5,.05,log=True),
                   dropout=trial.suggest_float('dropout',.05,.45),
                   batch=trial.suggest_categorical('batch',[4,8,16]),
                   dim=trial.suggest_categorical('dim',[24,32,48]),
                   heads=trial.suggest_categorical('heads',[2,4]),
                   loss=trial.suggest_categorical('loss',list(FAMILIES)),
                   warmup=trial.suggest_categorical('warmup',[0,1,2]),
                   schedule=trial.suggest_categorical('schedule',['constant','cosine']),
                   clip=trial.suggest_categorical('clip',[.5,1.,2.]))


def fold(number):
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study=optuna.create_study(direction='minimize',sampler=optuna.samplers.TPESampler(seed=2410+number,n_startup_trials=4),
                              pruner=optuna.pruners.SuccessiveHalvingPruner(min_resource=3,reduction_factor=2))
    train,test,inner=groups(number)
    y=cohort()[0]['y']
    rows,curves=[],[]
    reference=replace(Recipe(),schedule='constant',warmup=0)
    study.enqueue_trial(asdict(reference),skip_if_exists=True)
    study.enqueue_trial(asdict(Recipe()),skip_if_exists=True)

    def objective(trial):
        recipe=suggest(trial)
        if trial.number < 2:
            recipe=(reference,Recipe())[trial.number]
        name=f'Tune{number}-{trial.number}'
        epoch_counts=[]
        prediction=[]
        def prune(row):
            trial.report(row['validation_loss'],row['epoch'])
            if trial.number>=2 and trial.should_prune():
                rows.append(dict(fold=number,trial=trial.number,state='PRUNED',parameters=json.dumps(asdict(recipe)),
                                 rung_epoch=row['epoch'],rung_validation_loss=row['validation_loss']))
                raise optuna.TrialPruned()
        for i,(a,b) in enumerate(inner):
            p,epoch,history=fit(f'{name}-{i}',recipe,a,validation=b,epochs=EPOCHS,
                                epoch_callback=prune if i==0 else None)
            curves.extend(dict(fold=number,trial=trial.number,inner=i,model='Optuna',kind='tuning',**row) for row in history)
            epoch_counts.append(epoch)
            prediction.extend(p)
        measured=scores(y[np.concatenate([b for _,b in inner])],np.asarray(prediction))
        row=dict(fold=number,trial=trial.number,state='COMPLETE',parameters=json.dumps(asdict(recipe)),
                 outer_epochs=int(np.median(epoch_counts)),inner_f1=measured['f1_macro'],
                 inner_auc=measured['auc'],inner_bce=measured['log_loss'])
        rows.append(row)
        return row['inner_bce']

    study.optimize(objective,n_trials=BUDGET)
    choice=next(r for r in rows if r['trial']==study.best_trial.number)
    tab=json.loads(choice['parameters'])
    tuned,_,curve=fit(f'Tuned-{number}',Recipe(**tab),train,evaluation=test,epochs=choice['outer_epochs'])
    curves.extend(dict(fold=number,trial=choice['trial'],inner=-1,model='Outer Train refit',kind='outer_train',**r) for r in curve)
    reference_epochs=next(r['outer_epochs'] for r in rows if r['trial']==0)
    reference_predictions,_,_=fit(f'Tuned-reference-{number}',reference,train,evaluation=test,epochs=reference_epochs)
    return dict(p={'Temporal tuned':tuned.tolist(),'Compact reference':reference_predictions.tolist()}, rows=rows,
                chosen=choice,curves=curves)


def run():
    pilot=json.loads((LOCAL/'pilot.json').read_text())
    stamp=signature([training_stamp(),Path(__file__).read_text(encoding='utf-8-sig'),BUDGET,EPOCHS])
    write(OUT/'D2/CONFIG.json',dict(budget=BUDGET,epochs=EPOCHS,folds=6,inner=3,pruning='successive halving',
                                  pilot_seconds=pilot['median_epoch_seconds'],pruner_min_resource=3,pruner_reduction_factor=2,
                                  throughput=json.loads((LOCAL/'micro_batch.json').read_text()),
                                  estimate_neural_epochs_upper_bound=6*(BUDGET*3*EPOCHS+2*EPOCHS)))
    records=[]
    for i in range(6):
        records.append(fold_checkpoint('D2',str(i),stamp,lambda:fold(i)))
        print('D2',i,'completed',flush=True)
    publish('D2',collect([r['p'] for r in records]),
            dict(Trials=[row for r in records for row in r['rows']],Selections=[r['chosen'] for r in records],
                 Learning_curves=[row for r in records for row in r['curves']]),
            'Optuna dùng TPE seed cố định và successive halving với rung đầu ở epoch 3 rồi 6. '
            'Pruning chỉ dùng split inner đầu đã cố định. Hai ứng viên tham chiếu hoàn tất đủ ba split. '
            'Ứng viên còn lại được chọn theo BCE pooled inner OOF. Early stopping đánh giá BCE trên inner validation. '
            'Outer refit dùng trung vị epoch tốt nhất của ba split và không đọc Test trước khi chấm. '
            'Các trial hỗ trợ weight decay, dropout, kích thước batch và hidden, attention heads, BCE, label smoothing, focal loss, '
            'warmup, cosine và clipping. Checkpoint lưu optimizer/RNG mỗi epoch.')


if __name__=='__main__':
    with gpu_worker(), awake_during_session():
        run()
