import unittest
import torch
from models.twin_state import Twin,order_loss
from models.forward_temporal_mae import ForwardTemporalMAE


class TwinTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def test_order(self):
        s = dict(targets=[0,4],mask=torch.tensor([[[True,True]],[[True,False]]]))
        a,b = torch.randn(2,requires_grad=True)
        scores = {(0,0):a,(0,1):b}
        ga,gb = torch.autograd.grad(order_loss([s],scores),(a,b))
        self.assertLess(ga,0)
        self.assertGreater(gb,0)
        s['targets'] = [0,1]
        self.assertEqual(order_loss([s],scores),0)
        s['targets'] = [0,5]
        s['mask'][0] = s['mask'][1]
        self.assertEqual(order_loss([s],scores),0)

    @torch.no_grad()
    def test_symmetric_and_packed(self):
        base = ForwardTemporalMAE(forward_variant='mid_read',patch_size=8,in_chans=3,depth=7).eval()
        model = Twin(base).eval()
        a,b = torch.rand(2,2,16,3,112,112)
        old = state = None
        for x in (a,b):
            ref = base.stream_clip(x,old)
            y = model.stream_clip(x,state)
            state,old = y['final_state'],ref['final_state']
            torch.testing.assert_close(y['features'],ref['features'],atol=1e-4,rtol=1e-4)
            torch.testing.assert_close(y['frame_outputs'].mean(2),ref['frame_outputs'].mean(2),atol=1e-4,rtol=1e-4)
            torch.testing.assert_close(state,old.expand_as(state),atol=1e-4,rtol=1e-4)
        torch.nn.init.normal_(model.rank[-1].weight,std=.1)
        prev = model.stream_clip(a)['final_state']
        self.assertGreater((prev[:,0]-prev[:,1]).norm(),0)
        y = model.stream_clip(b,prev,remaining=[7,16])
        one = model.stream_clip(b[:1],prev[:1],remaining=[7])
        torch.testing.assert_close(one['final_state'],y['final_state'][:1],atol=1e-4,rtol=1e-4)
        z = torch.rand(2,8,196,384)
        r = torch.randn(2,8)
        ref = model.update(z,r,prev,[7,16])
        z[0,4:] += 5
        r[0,4:] -= 10
        torch.testing.assert_close(model.update(z,r,prev,[7,16]),ref)
        torch.testing.assert_close(model.update(z,-r,prev.flip(1),[7,16]),ref.flip(1),rtol=1e-4,atol=1e-4)
