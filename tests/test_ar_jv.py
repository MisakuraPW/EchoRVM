import unittest
import torch
from torch import nn

from models.vit_blocks import CrossBlock
from models.ef_readout import TemporalEFReadout
from research_pipeline import ar_jv as jv, ar_je


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = jv.SpatialRead(CrossBlock(384,6,mlp_ratio=1.).requires_grad_(False))

    def stream_clip(self,x,state):
        z = x.reshape(len(x),8,2,384).mean(2)
        if state is not None:
            z = self.block(z,state)
        return dict(final_state=z.mean(1,keepdim=True),features=z[:,:,None],
                    frame_outputs=z[:,:,None].repeat_interleave(2,1))


class Seg(nn.Module):
    def forward(self,x,grid):
        y = x[:,:,:4].reshape(-1,2,2)
        return torch.stack((y,-y),1)


def sample(n,ef,ts):
    return dict(video=torch.randn((n+15)//16*16,384),ef=ef,nframes=n,
                targets=ts,mask=torch.randint(2,(len(ts),2,2)))


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(42)
        self.net = nn.Module()
        self.net.ef = TemporalEFReadout(384).requires_grad_(False)
        self.net.seg = Seg()
        self.net.backbone = Backbone()
        self.net.eval()
        self.gate = self.net.backbone.block
        self.batch = [sample(111,48.,()),sample(128,55.,(48,87)),sample(31,None,(0,30)),
                      sample(107,51.,(26,106))]

    def test_zero_and_variance(self):
        x,h = torch.randn(3,8,384),torch.randn(3,1,384)
        self.assertTrue(torch.equal(self.gate(x,h),self.gate.block(x,h)))
        with self.assertRaises(ValueError):
            self.gate(x,h.expand(-1,2,-1))
        with torch.no_grad():
            self.gate.z.normal_()
            w = self.gate.weights(torch.randn(3,1568,384),h)
            self.assertTrue(((w>=0)&(w<=2)).all())
            stats = jv.gate_stats(w)
            torch.testing.assert_close(stats[:,0],torch.ones(3))
            torch.testing.assert_close(stats[:,1]**2,stats[:,3:].sum(1))
            self.assertTrue((stats[:,3:]>=0).all())

    def test_gradients(self):
        e,d = jv.js.parts(self.batch,*jv.stream(self.net,self.batch,recompute=True))
        for loss in (e,d):
            g, = torch.autograd.grad(loss,self.gate.z,retain_graph=True)
            self.assertTrue(g.isfinite().all() and g.norm()>0)
        a = jv.accumulate(self.net,self.batch,4)
        ga = self.gate.z.grad
        self.gate.z.grad = None
        b = jv.accumulate(self.net,self.batch,1)
        torch.testing.assert_close(a,b)
        torch.testing.assert_close(ga,self.gate.z.grad,atol=2e-6,rtol=1e-4)
        self.assertTrue(all(p.grad is None for p in self.net.parameters() if p is not self.gate.z))

    def test_real_lengths_and_future(self):
        with torch.no_grad():
            self.gate.z.normal_()
            p,m = jv.stream(self.net,self.batch,dense=True)
            self.assertEqual([len(v) if v is not None else 0 for v in p],[3,5,0,3])
            for i,s in enumerate(self.batch):
                y,_ = jv.stream(self.net,[s])
                if p[i] is not None:
                    torch.testing.assert_close(p[i],y[0],atol=2e-5,rtol=1e-5)
            self.batch[1]['video'][64:] += 200
            q,r = jv.stream(self.net,self.batch,dense=True)
            self.assertTrue(torch.equal(p[1][0],q[1][0]))
            self.assertTrue(torch.equal(p[0],q[0]))
            self.assertTrue(torch.equal(m[0],r[0]))

    def test_retired_gradient(self):
        v = torch.randn(3,96,384,requires_grad=True)
        step = jv.RetiredReader()
        for t,ids in zip((64,80,96),([0,1,2],[0,2],[2])):
            out = step(self.net.ef,v[ids,t-64:t],ids)
        stream = ar_je.Online(self.net.ef,True)
        for x in v[2:3].split(16,1):
            ref = stream.push(x)
        torch.testing.assert_close(out,ref)
        a,b = [torch.autograd.grad(y.sum(),v)[0] for y in (out,ref)]
        torch.testing.assert_close(a,b)
        self.assertGreater(float(a[2,:16].norm()),0)
        self.assertEqual(float(a[:2].norm()),0)

    def test_criterion(self):
        self.assertAlmostEqual(jv.criterion(dict(instant=3.64,dice_mean=.9197),
                                              dict(instant=3.67,dice_mean=.92)),1.)
