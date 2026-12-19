"""Independent checks for complete samples and capacity encoder invariants."""
import unittest

from capacity_data import window_plan, np, torch
from capacity_model import CapacityModel, DESIGNS


class CapacityChecks(unittest.TestCase):
    def test_coverage_and_stroke_boundaries(self):
        lengths=np.array([128,128,4,128,17,1])
        stroke=np.array([0,0,0,1,1,2])
        for width in (256,512,1024):
            start,size,slot,_=window_plan(lengths,stroke,width)
            samples=np.concatenate([np.arange(a,a+b) for a,b in zip(start,size)])
            np.testing.assert_array_equal(samples,np.arange(lengths.sum()))
            physical=np.repeat(stroke,lengths)
            for a,b,s in zip(start,size,slot):
                assert np.all(physical[a:a+b]==s)

    def test_gradient_mask_and_window_order(self):
        torch.manual_seed(42)
        torch.set_num_threads(2)
        design=DESIGNS['V3-Small']
        model=CapacityModel(design,'E5-Duration-CrossTask',2,False)
        x=torch.randn(5,21,64)
        lengths=torch.tensor([30,60,50,24,1])
        valid=torch.arange(64)[None]<lengths[:,None]
        stroke=torch.tensor([0,0,1,2,3])
        task=torch.tensor([0,0,1,2])
        relation=torch.tensor([[0.,1.,1.,0.,0.,1.,0.],[1.,2.,1.,.5,.2,1.,1.],
                               [0.,1.,1.,1.,1.,1.,0.],[0.,0.,0.,2.,2.,0.,0.]])
        data=dict(x=x,valid=valid,stroke=stroke,task=task,task_cpu=task.numpy(),
                  relation=relation,phase=torch.tensor([.167,.667,.5,.5,.5]),n=1)
        model.eval()
        with torch.no_grad():
            before=model(data)
            padded=dict(data,x=x.masked_fill(~valid[:,None],999.))
            torch.testing.assert_close(before,model(padded),atol=1e-6,rtol=0)
            model.window_chunk=3
            torch.testing.assert_close(before,model(data),atol=5e-6,rtol=0)
            reverse=(lengths[:,None]-1-torch.arange(64)[None]).clamp_min(0)
            other=dict(data,x=x.gather(2,reverse[:,None].expand_as(x)))
            self.assertGreater(float((model(other)-before).abs().max()),1e-6)
        model.train()
        model(data).square().mean().backward()
        for stage in ('cnn','local','strokes','exchange','head','cross','statistics'):
            gradients=[p.grad for name,p in model.named_parameters() if name.startswith(stage) and p.grad is not None]
            self.assertTrue(gradients,stage)
            self.assertTrue(all(torch.isfinite(v).all() for v in gradients),stage)
            self.assertTrue(any(v.abs().max()>0 for v in gradients),stage)


if __name__=='__main__':
    unittest.main()
