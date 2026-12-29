import unittest
import numpy as np
import torch
from tools.cardiac_roll import Reader,weights,fit,evaluate


class TestRoll(unittest.TestCase):
    def test_explicit(self):
        a = np.random.default_rng(3).uniform(.001,.1,(97,4))
        r = Reader()
        for n,row in enumerate(a,1):
            r.update(row)
            if n not in (48,64,80,96,97):
                continue
            x = np.log([a[max(t-2,0):t+1].mean(0)+1e-4 for t in range(n)])
            d = np.diff(x,axis=0)
            i,j = np.triu_indices(4,1)
            u = x[1:]-x.mean(0)
            s = (u[:,i]*d[:,j]-u[:,j]*d[:,i]).sum(0)
            norm = np.linalg.norm(u[:,[i,j]],axis=(0,1))*np.linalg.norm(d[:,[i,j]],axis=(0,1))
            expected = np.r_[(a[:n]/a[:n].sum(1,keepdims=True)).mean(0),
                             x.std(0),np.corrcoef(x.T)[i,j],s/norm]
            np.testing.assert_allclose(r.features(),expected,atol=1e-10)
        self.assertEqual(len(r.tail),3)

    def test_short_tail(self):
        net = {k:torch.nn.Linear(1,1) for k in ['PAH','ASD']}
        samples = []
        for m in [17,48,49,96,98]:
            reader = Reader()
            for t in range(0,m,16):
                n = min(16,m-t)
                reader.push(net,torch.ones(1,n,1),torch.zeros(n,4),t+n==m)
            times = [r[0] for r in reader.reports]
            self.assertEqual(times,list(range(48,m,16))+[m])
            self.assertAlmostEqual(sum(weights(len(times))),1.)
            self.assertTrue(np.isfinite(reader.features()).all())
            samples.append((reader.reports,dict(PAH=m%2),True))
        self.assertEqual(evaluate(samples,fit(samples))['fixed96']['48']['parent']['n'],2)
