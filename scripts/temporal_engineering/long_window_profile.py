"""Reproduce the native-vs-GEMM wide-window execution benchmark."""
from dataclasses import replace

from study import LOCAL,groups,write
from raw_temporal_v2_common import DEVICE,gpu_worker,seed_all,torch
from raw_temporal_v2_lite_common import awake_during_session
from representation import base
from train import fit
import model


def run():
    seed_all(71)
    layer=torch.nn.Conv1d(21,32,7,stride=2,padding=3).to(DEVICE)
    x=torch.randn(9,21,256,device=DEVICE,requires_grad=True)
    y1=model.convolution(layer,x,False)
    y2=model.convolution(layer,x,True)
    torch.testing.assert_close(y1,y2,rtol=3e-5,atol=5e-6)
    g1=torch.autograd.grad(y1.square().mean(),(x,layer.weight),retain_graph=True)
    g2=torch.autograd.grad(y2.square().mean(),(x,layer.weight))
    for a,b in zip(g1,g2):
        torch.testing.assert_close(a,b,rtol=1e-4,atol=3e-7)
    a,b=groups(0)[2][0]
    runs=[]
    try:
        for mode in ('native','gemm'):
            model.CONVOLUTION_OVERRIDE=mode
            _,_,curve=fit(f'LongWindowPilot-{mode}',replace(base(0),window=256),a,validation=b,epochs=2)
            runs.append(curve)
    finally:
        model.CONVOLUTION_OVERRIDE=None
    write(LOCAL/'long_window_pilot.json',dict(native_epoch_seconds=[r['seconds'] for r in runs[0]],
                                            gemm_epochs=runs[1],forward_gradient_match=True))


if __name__=='__main__':
    with gpu_worker(),awake_during_session():
        run()
