import unittest
import torch

from models.ef_readout import TemporalEFReadout
from research_pipeline import ar_qef as q
from research_pipeline.ar_jc import Stream, positions


class TestQEF(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(2)
        self.head = TemporalEFReadout(384).eval()
        q.install(self.head)

    def test_uniform_and_integral(self):
        p = torch.full((3,100), .01, dtype=torch.double)
        y = torch.tensor([0.,50.,100.], dtype=torch.double)
        torch.testing.assert_close(q.median(p.log()), y.new_full((3,),50.))
        torch.testing.assert_close(q.crps(p,y), y.new_tensor([100/3,100/12,100/3]))
        p = torch.randn_like(p).softmax(-1)
        y[1] = 43.125
        t = (torch.arange(1000,dtype=p.dtype)+.5)/1000
        cdf = (p.cumsum(1)-p)[...,None]+p[...,None]*t
        truth = torch.arange(100)[:,None]+t >= y[:,None,None]
        numerical = (cdf-truth.double()).square().sum(1).mean(1)
        torch.testing.assert_close(q.crps(p,y), numerical)

    def test_stop_only_overlap(self):
        z = torch.randn(2,100,requires_grad=True)
        w = torch.randn_like(z,requires_grad=True)
        o = w.detach().clone().requires_grad_()
        before = q.update(None,z,o)
        after = q.update(before,w,o)
        torch.testing.assert_close(before,after)
        q.median(after).sum().backward()
        self.assertIsNone(o.grad)
        self.assertGreater(z.grad.norm(),0)
        self.assertGreater(w.grad.norm(),0)

    def test_mixed_and_deployment(self):
        h = self.head
        with torch.no_grad():
            h.regress[-1].weight.normal_(std=.1)
        reader = q.Reader(trace=True)
        streams = [Stream(h,'projected',positions(h)) for _ in range(2)]
        x = torch.randn(2,8,8,384,requires_grad=True)
        for j in range(8):
            ids = [0,1] if j<5 else [1]
            online = [streams[i].push(x[i:i+1,j]) for i in ids]
            if j<3:
                self.assertEqual(online,[None,None])
                continue
            d = x[ids,j-3:j+1].flatten(1,2).repeat_interleave(2,1)
            y = reader(h,d,ids)
            torch.testing.assert_close(y,torch.cat(online),atol=1e-4,rtol=0)
        g, = torch.autograd.grad(y.sum(),x,retain_graph=True)
        self.assertGreater(g[1,0].norm(),0)
        self.assertEqual(g[0].norm(),0)
        self.assertEqual(streams[1].storage(torch.zeros(1,384)),8080)
        loss = reader.loss([dict(ef=36.),dict(ef=71.)])
        parts = []
        for i,label in enumerate([36.,71.]):
            one = q.Reader()
            one.rows[0] = reader.rows[i]
            parts.append(one.loss([dict(ef=label)]))
        torch.testing.assert_close(loss,sum(parts)/2)
        loss.backward()
        self.assertGreater(h.project.weight.grad.norm(),0)
        streams[1].reset()
        self.assertIsNone(streams[1].h)

    def test_zero_initialization(self):
        h = self.head
        d = torch.randn(2,64,384,requires_grad=True)
        opt = torch.optim.AdamW(h.parameters(),lr=1e-4)
        for j in range(2):
            r = q.Reader()
            y = r(h,d,[0,1])
            if not j:
                torch.testing.assert_close(y,torch.full_like(y,50))
            loss = r.loss([dict(ef=45),dict(ef=55)])
            opt.zero_grad()
            loss.backward()
            self.assertTrue(torch.isfinite(d.grad).all())
            self.assertEqual(bool(d.grad.norm()>0),bool(j))
            self.assertGreater(h.regress[-1].weight.grad.norm(),0)
            opt.step()
