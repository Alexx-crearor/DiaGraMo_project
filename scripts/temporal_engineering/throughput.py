"""Select a micro-batch by timed development throughput only."""
from study import LOCAL, groups, np, write
import train
from model import Recipe
from raw_temporal_v2_common import DEVICE, gpu_worker, torch
from raw_temporal_v2_lite_common import awake_during_session


def run():
    a,b=groups(0)[2][0]
    measurements=[]
    for batch in (2,4,8):
        train.MICRO=batch
        _,_,history=train.fit(f'Throughput-{batch}',Recipe(batch=8),a,validation=b,epochs=3)
        values=history[1:]
        measurements.append(dict(micro_batch=batch,median_seconds=float(np.median([r['seconds'] for r in values])),
                                 peak_mib=max(r['peak_mib'] for r in values)))
    eligible=[r for r in measurements if r['peak_mib']<700]
    chosen=min(eligible,key=lambda r:r['median_seconds'])
    write(LOCAL/'micro_batch.json',dict(selected=chosen['micro_batch'],measurements=measurements,
                                       device=torch.cuda.get_device_name() if DEVICE=='cuda' else DEVICE))


if __name__=='__main__':
    with gpu_worker(), awake_during_session():
        run()
