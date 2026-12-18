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
    frame=pd.DataFrame(states)
    if frame.empty:
        print('No validation milestone has completed yet.')
        return
    if export:
        csv(OUT/'Interim_inner_milestones.csv',frame)
    columns=['model','outer_fold','inner_fold','epoch','train_loss','validation_bce','validation_f1_macro']
    print(frame[columns].to_string(index=False))

if __name__=='__main__':
    main()
