"""Audit locked OOF and frozen checkpoint heads without fitting on outer Test."""
import json

import numpy as np
import pandas as pd

from p3_common import LITE, LOCAL, OUT, PRIOR_LOCAL, ROOT, cohort, csv, sha, sources, write
from raw_temporal_v2_common import metrics, torch
from temporal_preprocessing_source_audit.temporal import build_model, fit_signature, historic


def score(y, probability):
    p = np.clip(probability,1e-12,1-1e-12)
    return dict(**metrics(y,p), bce=float(-np.mean(y*np.log(p) + (1-y)*np.log1p(-p))))


def authenticated_checkpoint(name, fold, ids, train, test):
    if name == 'T0':
        path,state,oof = historic(fold,ids[train],ids[test])
    else:
        folder = PRIOR_LOCAL/'fits'/name/f'fold{fold}'
        path = folder/'final.pt'
        outcome = json.loads((folder/'result.json').read_text())
        assert outcome['status']=='completed' and outcome['sha256']==sha(path) and outcome['signature']==fit_signature()
        state = torch.load(path,map_location='cpu',weights_only=False)
        oof = pd.read_csv(folder/'oof.csv')
    assert state['normalizer'].fit_ids == state['fit_ids'] == ids[train].tolist()
    assert state['evaluation_ids'] == ids[test].tolist() and state['fixed_epochs'] == 28
    return path,state,oof


def calibration(y,p,name):
    bins = np.minimum(np.floor(p*10).astype(int),9)
    rows = []
    for bin in range(10):
        mask = bins==bin
        if mask.any():
            rows.append(dict(model=name,bin=bin,n=int(mask.sum()),predicted=p[mask].mean(),observed=y[mask].mean()))
    return rows, sum(abs(row['predicted']-row['observed'])*row['n']/len(y) for row in rows)


def main():
    ids,y,_,assignment,splits = cohort()
    torch.set_num_threads(2)
    folded, aggregate, curves, decisions, bins, distribution = [], [], [], [], [], []
    scores = {}
    for name in ['T0','T1','T2']:
        probabilities = np.empty(len(y))
        for fold,(train,test) in enumerate(splits):
            path,state,oof = authenticated_checkpoint(name,fold,ids,train,test)
            folder = PRIOR_LOCAL/'fits'/name/f'fold{fold}'
            marker = json.loads((folder/'embeddings.json').read_text())
            assert marker['checkpoint_sha256']==sha(path) and marker['embedding_sha256']==sha(folder/'embeddings.npz')
            model = build_model(state['architecture'])
            model.load_state_dict(state['state'])
            head = model.head.eval()
            with np.load(folder/'embeddings.npz') as z:
                np.testing.assert_array_equal(z['train_ids'],ids[train])
                np.testing.assert_array_equal(z['test_ids'],ids[test])
                logits = head(torch.from_numpy(z['train'])).flatten()
                target = torch.as_tensor(y[train],dtype=logits.dtype)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits,target)
                grad = torch.autograd.grad(loss,list(head.parameters()))
                norm = float(torch.linalg.vector_norm(torch.cat([a.flatten() for a in grad])))
                train_p = logits.detach().double().sigmoid().numpy()
                with torch.no_grad():
                    p = head(torch.from_numpy(z['test'])).flatten().double().sigmoid().numpy()
            np.testing.assert_array_equal(oof.participant_id,ids[test])
            np.testing.assert_array_equal(oof.label,y[test])
            np.testing.assert_allclose(p,oof.probability,rtol=0,atol=3e-6)
            probabilities[test] = oof.probability
            for role, at, p_role in [('train',train,train_p),('outer_test',test,oof.probability.to_numpy())]:
                folded.append(dict(model=name,fold=fold,role=role,n=len(at),
                                   head_train_gradient_norm=norm if role=='train' else None, **score(y[at],p_role)))
            if name=='T0':
                curve=pd.read_csv(LITE/'fits'/f'stroke_transformer_fold{fold}'/'learning_curve.csv')
                assert curve.epoch.tolist()==list(range(1,29))
                curves.extend(curve.assign(model=name,scope='outer_fixed_train',fold=fold,seed=42).to_dict('records'))
        scores[name]=probabilities
        b,ece=calibration(y,probabilities,name)
        bins.extend(b)
        aggregate.append(dict(model=name,n=len(y),ece_10=ece,**score(y,probabilities)))
        for label in [0,1]:
            p=probabilities[y==label]
            lo,mid,hi=np.quantile(p,[.05,.5,.95])
            distribution.append(dict(model=name,label=label,n=len(p),p05=lo,median=mid,p95=hi,
                                     extreme_fraction=((p<.05)|(p>.95)).mean()))
    for seed in [42,43]:
        path=ROOT/'results/raw_temporal_v2/phase2_temporal'/f'p2_stroke_transformer_seed{seed}'/'learning_curve.csv'
        curve=pd.read_csv(path)
        curves.extend(curve.assign(model='T0',scope='historical_development',seed=seed).to_dict('records'))
    private = sources(ids,y,assignment.fold).assign(participant_id=ids,label=y,fold=assignment.fold)
    for name,p in scores.items():
        private[f'{name}_p']=p
    csv(LOCAL/'OOF_DECISION_COMPARISON.csv',private)
    for name, ref in [('T1','T0'),('T2','T0'),('T2','T1')]:
        p,q=scores[name],scores[ref]
        for scope,mask in [('all',np.ones(len(y),bool)),('group_0',y==0),('group_1',y==1)]:
            old=(q[mask]>.5)==y[mask]
            new=(p[mask]>.5)==y[mask]
            decisions.append(dict(model=name,reference=ref,scope=scope,n=int(mask.sum()),
                                  flips=int(np.count_nonzero(old!=new)),corrected=int(np.count_nonzero(~old&new)),
                                  regressed=int(np.count_nonzero(old&~new)),mean_abs_delta=float(np.abs(p[mask]-q[mask]).mean())))
    frame=pd.DataFrame(folded)
    variability=frame.groupby(['model','role'])[['f1_macro','auc','brier','bce']].agg(['mean','std'])
    variability.columns=['_'.join(column) for column in variability.columns]
    csv(OUT/'TEMPORAL_FOLD_VARIABILITY.csv',variability.reset_index())
    for file, rows in [('TEMPORAL_FOLD_DIAGNOSTICS',folded),('TEMPORAL_OOF_METRICS',aggregate),
                       ('HISTORICAL_LEARNING_CURVES',curves),('CALIBRATION',bins),
                       ('PREDICTION_DISTRIBUTION',distribution),('OOF_DECISION_CHANGES',decisions)]:
        csv(OUT/f'{file}.csv',rows)
    write(LOCAL/'B_historical.json',dict(status='COMPLETED',oof_replayed=True,folds=18,
          limitation='T1/T2 outer checkpoints have final metrics only; gradients reconstructed on the head, not historical updates'))


if __name__=='__main__':
    main()
