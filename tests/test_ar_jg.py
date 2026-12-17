import unittest
import torch
from torch import nn
from models.ef_readout import TemporalEFReadout
from research_pipeline import ar_jg as jg


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.ef = TemporalEFReadout(1)
        self.backbone = type('Backbone', (), {'stream_clip': self.stream_clip})()

    def stream_clip(self, x, prev):
        z = x[:,::2,None,None]
        return dict(final_state=x[:,-1:],features=z,frame_outputs=z.repeat_interleave(2,1))

    def seg(self, x, grid):
        z = x.reshape(-1,1,1,1)
        return torch.cat([z*0,z],1)


class TestJG(unittest.TestCase):
    def test_replay_is_callable_in_main(self):
        from tools import run_ar_jg
        self.assertNotIn('replay',run_ar_jg.main.__code__.co_varnames)
        self.assertTrue(callable(run_ar_jg.replay))

    def test_population(self):
        g = torch.tensor([[.2,0,0],[.4,.7,.1]])
        valid = g > 0
        head = jg.Readout(g,valid)
        self.assertAlmostEqual(float(head.mu),.3,6)
        self.assertAlmostEqual(float(head.sigma)**2,.04,6)
        self.assertEqual(sum(p.numel() for p in head.parameters()),64)
        self.assertTrue(jg.Readout(g*0,valid).sigma>0)

    def test_readout(self):
        torch.manual_seed(23)
        net = Tiny()
        net.ef.eval().requires_grad_(False)
        x = torch.randn(2,128)
        h,g,y = jg.stream(net,x,route='cache')
        head = jg.Readout(g,torch.ones_like(g,dtype=torch.bool))
        torch.testing.assert_close(y,jg.stream(net,x,route=head))
        self.assertEqual(list(g.shape),[2,5])
        for i in range(5):
            t = 64+16*i
            torch.testing.assert_close(g[:,i],jg.amplitude(x[:,t-64:t:2].sigmoid()))
        head(net.ef.regress,h,g).square().mean().backward()
        self.assertTrue(head.v.grad.norm()>0)
        self.assertTrue(all(p.grad is None for p in net.ef.parameters()))
        with torch.no_grad():
            head.v.normal_()
        z = jg.stream(net,x,route=head)
        torch.testing.assert_close(z[:,:2],jg.stream(net,x[:,:80],route=head))
        with self.assertRaises(ValueError):
            jg.stream(net,x[:,:63],route=head)

    def test_amplitude(self):
        a = torch.zeros(2,32)
        a[0,:4] = 1
        self.assertEqual(jg.amplitude(a).tolist(),[1.,0.])
        with self.assertRaises(ValueError):
            jg.amplitude(a.repeat_interleave(2,1))

    def test_gate(self):
        import numpy as np
        d = dict(all=dict(instant=dict(delta=-.04),mean5=dict(delta=.04)),
                 under50=dict(instant=dict(delta=.1)),**{'50plus':dict(instant=dict(delta=.05))})
        d['all']['instant']['delta'] = np.float64(-.029)
        self.assertIs(jg.gate(d),False)
        d['all']['instant']['delta'] = -.04
        self.assertIs(jg.gate(d),True)
        d['under50']['instant']['delta'] = .101
        self.assertFalse(jg.gate(d))
