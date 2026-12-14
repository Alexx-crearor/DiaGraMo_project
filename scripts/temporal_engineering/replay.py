"""Replay immutable fitted comparators and verify all outer logits."""
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'scripts/temporal_preprocessing_source_audit'), str(ROOT / 'scripts'), str(ROOT / 'src')]
from temporal import historic, predict, fit_signature
from raw_temporal_common import cohort, sha
from raw_temporal_v2_common import DEVICE, gpu_worker, np, pd, torch, write, seed_all
from raw_temporal_v2_lite_common import awake_during_session
from raw_temporal_v2_training import build_model, predict as duration_predict


def main():
    ids, y, _, _, splits = cohort()
    root = ROOT / 'data/derived/temporal_engineering/replay'
    lite = ROOT / 'results/raw_temporal_v2/phase4_lite/fits'
    t2 = ROOT / 'data/derived/temporal_preprocessing_source_audit/fits/T2'
    seed_all(42)
    for name in ('T0','T2','Duration-aware'):
        for fold,(train,test) in enumerate(splits):
            out = root / f'{name}-{fold}.json'
            if out.is_file():
                continue
            start = time.perf_counter()
            if name == 'T0':
                path,state,reference = historic(fold,ids[train],ids[test])
                fit = state['fit_ids']
                evaluation = state['evaluation_ids']
            elif name == 'T2':
                folder = t2 / f'fold{fold}'
                path = folder / 'final.pt'
                status = json.loads((folder/'result.json').read_text())
                assert status['signature'] == fit_signature() and status['sha256'] == sha(path)
                state = torch.load(path,map_location='cpu',weights_only=False)
                reference = pd.read_csv(folder/'oof.csv')
                fit,evaluation = state['fit_ids'],state['evaluation_ids']
            else:
                folder = lite / f'duration_fold{fold}'
                status = json.loads((folder/'result.json').read_text())
                path = ROOT / status['checkpoint']
                assert status['complete'] and status['checkpoint_sha256'] == sha(path)
                state = torch.load(path,map_location='cpu',weights_only=False)
                reference = pd.read_csv(folder/'oof_predictions.csv')
                fit,evaluation = state['fit_ids'],state['evaluation_ids']
            assert fit == state['normalizer'].fit_ids == ids[train].tolist() and evaluation == ids[test].tolist()
            np.testing.assert_array_equal(reference.participant_id,ids[test])
            np.testing.assert_array_equal(reference.label,y[test])
            model = build_model(state['architecture']).to(DEVICE).eval()
            model.load_state_dict(state['state'])
            logits,_ = (duration_predict(model,state['normalizer'],ids[test]) if name in ('T0','Duration-aware')
                        else predict(model,state['normalizer'],name,ids[test]))
            p = 1/(1+np.exp(-logits))
            np.testing.assert_allclose(p,reference.probability,rtol=0,atol=3e-5)
            write(out,dict(model=name,fold=fold,n_train=len(train),n_test=len(test),seconds=time.perf_counter()-start,
                           checkpoint_sha256=sha(path),max_abs_probability_error=float(abs(p-reference.probability).max())))
            print(name,fold,'replayed',flush=True)


if __name__=='__main__':
    with gpu_worker(), awake_during_session():
        main()
