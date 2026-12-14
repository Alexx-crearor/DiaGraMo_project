"""Development-only GPU cost and training diagnostics, with historical replay evidence."""
import argparse
import json
from dataclasses import replace

from study import LOCAL, OUT, ROOT, groups, pd, publish, write
from raw_temporal_v2_lite_common import awake_during_session
from raw_temporal_v2_common import gpu_worker
from model import Recipe
from train import checks, fit


def diagnostics(pilot):
    train, validation = groups(0)[2][0]
    tested = checks(train, validation)
    curves=[]
    runs=[('Pilot reference',Recipe(),42,2)] if pilot else [
        ('Fixed LR',replace(Recipe(),warmup=0,schedule='constant'),seed,18) for seed in (42,43,44)]
    if not pilot:
        runs.extend(('Warmup and cosine',Recipe(),seed,18) for seed in (42,43,44))
    for name, recipe, seed, epochs in runs:
        _,best,history=fit(f'diagnostics-{name}-{seed}',recipe,train,validation=validation,seed=seed,epochs=epochs)
        curves.extend(dict(model=name,kind='diagnostics',seed=seed,best_epoch=best,**row) for row in history)
    if pilot:
        write(LOCAL/'pilot.json',dict(device='Quadro T1000',checks=tested,curves=curves,
                                     median_epoch_seconds=float(pd.DataFrame(curves).seconds.median())))
        return
    replay=[json.loads(p.read_text()) for p in sorted((LOCAL/'replay').glob('*.json'))]
    assert len(replay)==18
    historical=pd.read_csv(ROOT/'results/motor_representation_confounds/TEMPORAL_FOLD_DIAGNOSTICS.csv')
    pilot_record=json.loads((LOCAL/'pilot.json').read_text())
    publish('D1',{},dict(Learning_curves=curves,Pipeline_checks=tested,Replay=replay,
                         Historical_diagnostics=historical,Cost_pilot=pilot_record['curves']),
            'Giữ các đối chứng lịch sử trên đúng 258 người và phát lại checkpoint. Thí nghiệm learning curve và ba seed dùng một inner split của outer fold 0. Chấm validation theo epoch, đồng thời lưu BCE online, gradient trước clip, tỷ lệ clip, tốc độ học và thời gian. Các checkpoint D1 dùng bộ CNN + attention gọn với sáu cửa sổ chọn đều mỗi task. Bộ chọn cửa sổ giữ cadence T2 và không dùng nhãn. T0/T2/Duration-aware lịch sử vẫn dùng đầy đủ patch. [Learning curves](learning_curves.png)')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--pilot',action='store_true')
    with gpu_worker(), awake_during_session():
        diagnostics(parser.parse_args().pilot)
