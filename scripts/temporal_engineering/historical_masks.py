"""Verify historical padding invariance and pooling masks on trained checkpoints."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT / path) for path in ('scripts/temporal_preprocessing_source_audit','scripts','src')]
import torch
import temporal
from common import csv
from raw_temporal_common import cohort, sha
import raw_temporal_v2_training as legacy

LOCAL=ROOT/'data/derived/temporal_engineering'


def main():
    torch.set_num_threads(2)
    legacy.DEVICE=temporal.DEVICE='cpu'
    ids,_,_,_,splits=cohort()
    rows,shapes=[],[]
    with torch.inference_mode():
        for name in ('T0','T2','Duration-aware'):
            for fold,(train,test) in enumerate(splits):
                if name=='T0':
                    path,state,_=temporal.historic(fold,ids[train],ids[test])
                elif name=='T2':
                    path=ROOT/f'data/derived/temporal_preprocessing_source_audit/fits/T2/fold{fold}/final.pt'
                    state=torch.load(path,map_location='cpu',weights_only=False)
                else:
                    old=ROOT/f'results/raw_temporal_v2/phase4_lite/fits/duration_fold{fold}/result.json'
                    old=json.loads(old.read_text())
                    path=ROOT/old['checkpoint']
                    assert old['checkpoint_sha256']==sha(path)
                    state=torch.load(path,map_location='cpu',weights_only=False)
                model=legacy.build_model(state['architecture']).eval()
                model.load_state_dict(state['state'])
                pid=ids[test[0]]
                norm=state['normalizer']
                assert norm.fit_ids==ids[train].tolist()
                batch=legacy.tensor(pid,norm) if name=='Duration-aware' else temporal.tensor(name,pid,norm)
                raw=batch['x']
                assert torch.any(~batch['sample_mask'])
                clean=model(batch,return_details=True)
                replacement=raw.masked_fill(~batch['sample_mask'][:,None],9999.)
                test_output=model(dict(batch,x=replacement),return_details=True)
                torch.testing.assert_close(clean[0],test_output[0],rtol=0,atol=1e-7)
                torch.testing.assert_close(clean[1]['person'],test_output[1]['person'],rtol=0,atol=1e-7)
                weights=clean[1]['participant_pool'] if 'participant_pool' in clean[1] else clean[1]['task_to_person_pool']
                assert torch.isfinite(weights).all()
                rows.append(dict(model=name,fold=fold,padded_samples=int((~batch['sample_mask']).sum()),
                                 probability_difference=float((clean[0].sigmoid()-test_output[0].sigmoid()).abs().max()),
                                 pooling_mass=float(weights.sum())))
                details=clean[1]
                _,valid_cnn=model.local.feature_map(batch['x'],batch['length'])
                local_sizes={
                    'Points':(tuple(batch['x'].shape),int(batch['sample_mask'].sum())),
                    'CNN':((len(valid_cnn),32,valid_cnn.shape[-1]),int(valid_cnn.sum())),
                    'Window tokens':(tuple(details['window_tokens'].shape),int(details['window_token_valid'].sum())),
                    'Stroke':(tuple(details['segment'].shape),int(details['segment_present'].sum())),
                    'Task':(tuple(details['task'].shape),int(details['task_valid'].sum())),
                    'Participant':(tuple(details['person'].shape),details['person'].shape[-1]),
                }
                attention=details.get('relative_attention')
                if attention is not None:
                    local_sizes['Stroke attention']=(tuple(attention.shape),int((attention>0).sum()))
                shapes.extend(dict(model=name,fold=fold,layer=k,shape=str(shape),active=count)
                              for k,(shape,count) in local_sizes.items())
    csv(ROOT/'results/temporal_engineering/D1/Historical_mask_audit.csv',rows)
    csv(ROOT/'results/temporal_engineering/D1/Historical_shapes.csv',shapes)


if __name__=='__main__':
    main()
