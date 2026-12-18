"""Export completed inner validation milestones without loading outer predictions."""
import argparse
from protocol import LOCAL, OUT, MILESTONES, PHASES, pd, torch
from support import csv


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--export',action='store_true')
    update(parser.parse_args().export)


def update(export=False):
    states=[]
    trajectories=[]
    for model in sum(PHASES.values(),()):
        for fold in range(6):
            for split in range(3):
                files=sorted((LOCAL/'fits').glob(f'{model}-f{fold}-inner{split}-*.pt'),
                             key=lambda p:p.stat().st_mtime_ns,reverse=True)
                if not files:
                    continue
                state=torch.load(files[0],map_location='cpu',weights_only=False)['progress']
                h=state['history']
                completed={row['epoch']:row for row in h}
                base=dict(model=model,outer_fold=fold,inner_fold=split)
                states.extend(dict(**base,**completed[e]) for e in MILESTONES if e in completed)
                trajectories.extend(dict(**base,**row) for row in h)
    frame=pd.DataFrame(states)
    if frame.empty:
        print('No validation milestone has completed yet.')
        return
    if export:
        csv(OUT/'Interim_inner_milestones.csv',frame)
        plot(pd.DataFrame(trajectories))
    columns=['model','outer_fold','inner_fold','epoch','train_loss','validation_bce','validation_f1_macro']
    print(frame[columns].to_string(index=False))


def plot(curve):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    curves=curve.loc[curve.outer_fold.eq(0)&curve.inner_fold.eq(0)]
    fig,axes=plt.subplots(2,1,figsize=(8,6),layout='constrained',sharex=True)
    for name,rows in curves.groupby('model'):
        axes[0].plot(rows.epoch,rows.train_loss,linestyle='--',label=f'{name} Train')
        axes[0].plot(rows.epoch,rows.validation_bce,label=f'{name} validation')
        axes[1].plot(rows.epoch,rows.validation_f1_macro,label=name)
    axes[0].set(ylabel='BCE',title='Outer fold 0 · Inner split 0')
    axes[1].set(xlabel='Epoch',ylabel='Validation Macro-F1',ylim=(0,1))
    for ax in axes:
        ax.legend(loc='best',fontsize=8)
    fig.savefig(OUT/'Interim_inner_curves.png',dpi=170)
    plt.close(fig)

if __name__=='__main__':
    main()
