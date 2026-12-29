import unittest
import torch
import numpy as np
from tools.mi_window import window,objective,batches


class WindowTest(unittest.TestCase):
    def test_evidence(self):
        z = torch.tensor([1.,-1.,2.],requires_grad=True)
        terms = torch.stack([z[[0,1]].mean(),z[[0,2]].mean(),z[[1,2]].mean()])
        val = objective(z,1)
        torch.testing.assert_close(val,.75*torch.nn.functional.softplus(-z.mean())+.25*torch.nn.functional.softplus(-terms).mean())
        val.backward()
        self.assertTrue((z.grad<0).all())
        self.assertTrue(objective(z[:1],0).isfinite())

    def test_window(self):
        for n in [7,64,100]:
            x = np.arange(n,dtype=np.uint8)
            r = dict(key='sample',pixels=x)
            a = window(r,1)['pixels']
            self.assertEqual(len(a),min(n,64))
            np.testing.assert_array_equal(a,window(r,1)['pixels'])
            self.assertTrue((np.diff(a)>0).all())
            np.testing.assert_array_equal(r['pixels'],np.arange(n))
        groups = list(batches(list(range(579)),1))
        self.assertEqual(sorted(sum(groups,[])),list(range(579)))
        self.assertEqual({len(g) for g in groups},{15,16})
