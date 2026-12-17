import unittest

import torch
from models.ef_readout import TemporalEFReadout
from research_pipeline import ar_jc as jc,ar_je as je,ar_jq as jq


class Tests(unittest.TestCase):
    def setUp(self):
        old = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads,old)
        torch.set_num_threads(2)
        torch.manual_seed(42)
        self.base = TemporalEFReadout(384).eval()
        self.head = jq.Readout.from_parent(self.base).eval()
        self.x = torch.rand(3,2,12,8,384).repeat_interleave(2,3)
        self.cache = dict(tokens=self.x,lengths=[4,12,6])

    def test_calibration(self):
        u = torch.rand(4,1,64).expand(-1,32,-1)
        torch.testing.assert_close(jq.spread(u),torch.zeros(4,64))
        rng = torch.get_rng_state()
        jq.calibrate(self.head,self.cache)
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        r = []
        for i,n in enumerate(self.cache['lengths']):
            r.append(torch.stack([jq.spread(self.base.project(self.x[i,0,j:j+4,::2].reshape(32,384)))
                                  for j in range(n-3)]))
        mean = sum(v.mean(0) for v in r)/3
        std = (sum((v-mean).square().mean(0) for v in r)/3).clamp_min(1e-6).sqrt()
        torch.testing.assert_close(self.head.mu,mean)
        torch.testing.assert_close(self.head.scale,std)
        self.x[:,1] = float('nan')
        self.x[0,0,4:] = float('nan')
        jq.calibrate(self.head,self.cache)
        torch.testing.assert_close(self.head.mu,mean)
        torch.testing.assert_close(self.head.scale,std)

    def test_zero_gradient_and_stream(self):
        jq.calibrate(self.head,self.cache)
        x,n = self.x[:,0],self.cache['lengths']
        a,order = je.packed(self.base,x,n,True)
        b,order2 = je.packed(self.head,x,n,True)
        self.assertEqual(order,order2)
        self.assertTrue(all(torch.equal(v,w) for v,w in zip(a,b)))
        loss = je.patient_loss(self.head,x,n,torch.tensor([40.,50.,60.]),True)
        loss.backward()
        self.assertGreater(float(self.head.detail.grad.norm()),0)
        with torch.no_grad():
            self.head.detail.normal_(std=.01)
        y,order = je.packed(self.head,x,n,True)
        s = jc.Stream(self.head,'projected',jc.positions(self.head))
        for j,i in enumerate(order):
            s.reset()
            for t in range(n[i]):
                pred = s.push(x[i:i+1,t,::2])
                if t<3:
                    self.assertIsNone(pred)
                else:
                    torch.testing.assert_close(pred[0],y[t-3][j],atol=.0001,rtol=0)
                    self.assertEqual(s.storage(torch.zeros(1,1,384)),7940)
        x[1,5:] = 3
        z,_ = je.packed(self.head,x,n,True)
        self.assertTrue(torch.equal(z[1],y[1]))
