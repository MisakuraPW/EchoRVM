import unittest
import torch
from research_pipeline.camus_transfer_xcov import Covariance,paired,step
from models.forward_temporal_mae import ForwardTemporalMAE


class XCov(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(2)
        self.head = Covariance()

    def test_temporal_mask(self):
        h = self.head
        x = torch.randn(2,28,384,requires_grad=True)
        lengths = torch.tensor([28,10])
        g = h.summarize(x,lengths)
        self.assertEqual(g.numel()*4,2*1536)
        changed = x.detach().clone()
        changed[1,:10] = changed[1,:10].flip(0)
        changed[1,10:] = -50
        torch.testing.assert_close(h.summarize(changed,lengths),g)
        static = h.summarize(x[:,:1].expand_as(x),lengths)
        self.assertLess(static.abs().max(),1e-7)
        q = torch.randn(2,16,384)
        self.assertTrue(torch.equal(h(q,g),q))
        torch.nn.init.normal_(h.out.weight,std=.01)
        h(q,g)[1].sum().backward()
        self.assertGreater(x.grad[1,:10].norm(),0)
        self.assertEqual(x.grad[0].norm()+x.grad[1,10:].norm(),0)

    def test_pairs(self):
        def forward(net,x,ll,return_planes,bank=None,context=None):
            if bank is not None:
                bank.append(x)
            y = x if context is None else x+context
            return y,y.repeat_interleave(2)[:,None],y.repeat_interleave(2)[:,None]
        x = torch.arange(6.).requires_grad_()
        y,z,_ = paired(None,x,[38,33,30,19,18,14],[4,1,5,3,0,2],forward)
        torch.testing.assert_close(y,torch.tensor([0.,5.,2.,8.,4.,5.]))
        torch.testing.assert_close(z.flatten(),y.repeat_interleave(2))
        y[1].backward()
        torch.testing.assert_close(x.grad,torch.tensor([0.,1.,0.,0.,1.,0.]))
        with self.assertRaises(ValueError):
            paired(None,x,[38,33,30,19,18,14],[4,1,7,3,0,2],forward)

    @torch.no_grad()
    def test_replay(self):
        enc = ForwardTemporalMAE(forward_variant='mid_read',patch_size=8,in_chans=3,depth=7).eval()
        enc.xcov = self.head.eval()
        state = None
        for _ in range(2):
            x = torch.rand(1,16,3,112,112)
            base = enc.stream_clip(x,state)
            out = step(enc,x,state,torch.randn(1,12,32))
            for k in out:
                torch.testing.assert_close(out[k],base[k])
            state = out['final_state']
