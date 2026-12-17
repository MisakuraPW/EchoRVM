import unittest
from types import SimpleNamespace

import torch

from models.ef_readout import TemporalEFReadout
from research_pipeline import ar_jx as jx


class FakeBackbone:
    def stream_clip(self,x,state):
        z = x[:,::2]
        if state is not None:
            z = z+state[:,None]
        return dict(features=z,frame_outputs=z.repeat_interleave(2,1).unsqueeze(2),final_state=z.mean(1))


class JXTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)

    def test_covariance(self):
        a = torch.randint(1,100,(2,32)).float()
        v = torch.randn(2,32,64)
        r = jx.covariance(a,v)
        expected = (a[...,None]*v).sum(1)/a.sum(1,keepdim=True)-v.mean(1)
        torch.testing.assert_close(r,expected)
        for val in (0.,.27):
            self.assertEqual(jx.covariance(torch.full_like(a,val),v).count_nonzero(),0)
        self.assertEqual(jx.covariance(a,v[:,0:1].expand_as(v)).count_nonzero(),0)
        ix = torch.randperm(32)
        torch.testing.assert_close(r,jx.covariance(a[:,ix],v[:,ix]))
        self.assertFalse(torch.allclose(r,jx.covariance(a,v[:,ix])))

    def test_patient_scale_and_gradient(self):
        r = torch.tensor([[1.,2.],[5.,99.]])[...,None].expand(2,2,64)
        ok = torch.tensor([[True,True],[True,False]])
        m = jx.Readout(r,ok)
        torch.testing.assert_close(m.rms,torch.full((64,),13.75**.5))
        reg = torch.nn.Linear(64,1).requires_grad_(False)
        h = torch.randn_like(r)
        out = m(reg,h,r)
        self.assertTrue(torch.equal(out,reg(h).squeeze(-1)*100))
        out[ok].mean().backward()
        self.assertGreater(m.gamma.grad.norm().item(),0)
        self.assertIsNone(reg.weight.grad)
        self.assertIs(m.v,m.gamma)
        self.assertEqual(set(m.state_dict()),{'gamma','rms'})

    def test_incremental(self):
        head = TemporalEFReadout(384).eval().requires_grad_(False)
        head.regress[-1].weight.normal_()
        net = SimpleNamespace(backbone=FakeBackbone(),ef=head,
                seg=lambda z,grid:z[:,:2,None,None].expand(-1,-1,112,112))
        x = torch.randn(2,192,384)
        h,r,base = jx.stream(net,x,extract=True)
        m = jx.Readout(r,torch.ones_like(base,dtype=torch.bool))
        self.assertTrue(torch.equal(base,jx.stream(net,x,m)))
        with torch.no_grad():
            m.gamma.fill_(.01)
        y = jx.stream(net,x,m)
        self.assertFalse(torch.equal(y,base))
        torch.testing.assert_close(y,m(head.regress,h,r),atol=.001,rtol=1e-5)
        for i in (0,3,8):
            torch.testing.assert_close(jx.stream(net,x[:,:64+16*i],m),y[:,:i+1])
        torch.testing.assert_close(jx.stream(net,x[:1],m),y[:1],atol=.001,rtol=1e-5)
        with self.assertRaises(ValueError):
            jx.stream(net,x[:,:113],m)
