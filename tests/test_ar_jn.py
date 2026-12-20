import copy
import unittest

import torch
from models.ef_readout import TemporalEFReadout
from research_pipeline import ar_je as je, ar_jc as jc
from tools.run_ar_jn import attach,decision


class Redundancy(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.head = TemporalEFReadout(384).eval()
        self.x = torch.randn(3,17,8,384).repeat_interleave(2,2)

    def test_limits_and_unmodified_accumulator(self):
        for logit,mode in [(-1000.,'all'),(1000.,True)]:
            h = attach(copy.deepcopy(self.head))
            h.rho_logit.data.fill_(logit)
            a,b = je.Online(self.head,mode),je.Online(h,True)
            for x in self.x.unbind(1):
                y,z = a.push(x),b.push(x)
                if y is not None:
                    torch.testing.assert_close(y,z)
                    for u,v in zip(a.history,b.history):
                        torch.testing.assert_close(u,v,rtol=0,atol=0)

    def test_explicit_history_and_gradient(self):
        h = attach(self.head)
        x = self.x[0:1]
        outputs,_ = je.packed(h,x,[17],True)
        old,weights = [],[]
        for i,y in enumerate(outputs):
            z,a = je.scores(h,x[:,i:i+4].flatten(1,2))
            data = torch.cat([*old,z],1)
            offset = torch.log1p(h.rho_logit.sigmoid()*(i-1)) if i else 0.
            scores = torch.cat([w-offset for w in weights]+[a],1)
            value = h.regress((data*scores.softmax(1)).sum(1)).flatten()*100
            torch.testing.assert_close(y,value,atol=3e-5,rtol=1e-5)
            old.append(z[:,:16])
            weights.append(a[:,:16])
        ga,gb = [torch.autograd.grad(v,h.rho_logit)[0] for v in (y,value)]
        self.assertGreater(float(ga.abs()),0)
        torch.testing.assert_close(ga,gb)

    def test_batch_prefix_and_projected_stream(self):
        h = attach(self.head)
        lengths = [7,17,4]
        batch,order = je.packed(h,self.x,lengths,True)
        s = jc.Stream(h,'projected',jc.positions(h))
        for i,n in enumerate(lengths):
            s.reset()
            for t,x in enumerate(self.x[i,:n]):
                y = s.push(x[None,::2])
                if t<3:
                    self.assertIsNone(y)
                else:
                    torch.testing.assert_close(y[0],batch[t-3][order.index(i)],atol=3e-5,rtol=1e-5)
                    self.assertEqual(s.storage(torch.zeros(1,384)),7940)

    def test_safety(self):
        full = {k:{m:{'mae':4.} for m in ('instant','last_real','mean_all')} for k in ('JN','JR')}
        g = {'all':{'M':{'JR':4.,'JN':3.96}},'under50':{'M':{'JN':5.,'JR':5.}}}
        self.assertTrue(decision(full,g)['candidate'])
        g['under50']['M']['JN'] += .11
        self.assertFalse(decision(full,g)['candidate'])
