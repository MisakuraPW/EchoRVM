import unittest

import torch
from torch import nn
from research_pipeline.ar_t2 import TwoTimes,grid,folded,mask_loss,choose,accepted


class TestExit(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        torch.set_num_threads(2)
        self.head = nn.Linear(192,128)
        self.z = torch.randn(2,196,192)
        self.split = TwoTimes(self.head)

    def test_zero_and_interleaving(self):
        old = grid(self.head(self.z))
        t = self.split.margins(self.z)
        torch.testing.assert_close(old.softmax(1)[:,1],t[:,0].sigmoid(),atol=2e-6,rtol=0)
        self.assertTrue(torch.equal(t[:,0],t[:,1]))
        self.assertEqual(sum(p.numel() for p in self.split.parameters()),12352)
        with torch.no_grad():
            self.split.delta.bias.fill_(.5)
        v = self.split.margins(self.z)
        torch.testing.assert_close(v[:,1]-v[:,0],torch.ones_like(v[:,0]))
        torch.testing.assert_close(folded(self.z,self.split.fold()),v)
        torch.testing.assert_close(self.split.labeled(self.z,torch.tensor([1,0])),torch.stack([v[0,1],v[1,0]]))
        with self.assertRaises(ValueError):
            folded(self.z,self.head.state_dict())

    def test_gradient(self):
        y = torch.rand(2,112,112)>.7
        def derivative(k):
            v = self.split.labeled(self.z,torch.full((2,),k))
            return torch.autograd.grad(mask_loss(v,y).mean(),self.split.delta.weight)[0]
        a,b = derivative(0),derivative(1)
        self.assertGreater(float(a.norm()),0)
        torch.testing.assert_close(a,-b)
        self.assertIsNone(self.head.weight.grad)
        self.assertFalse(self.split.center.requires_grad)
        with torch.no_grad():
            self.split.delta.weight.normal_(0,.01)
        torch.testing.assert_close(folded(self.z,self.split.fold()),self.split.margins(self.z),atol=3e-6,rtol=0)

    def test_gate(self):
        timing = {'shared':{'all_ms':[9,11]},'two':{'all_ms':[11,12]}}
        self.assertEqual(choose(1,True,timing),'JS1')
        self.assertEqual(choose(1.1,True,timing),'S0')
        self.assertEqual(choose(.5,False,timing),'S0')
        stats = {k:dict(delta_pp=.03,global_delta_pp=-.03) for k in ['ED','ES','offset0','offset1','all']}
        self.assertTrue(accepted(stats))
        stats['offset0']['delta_pp'] = -.101
        self.assertFalse(accepted(stats))


if __name__=='__main__':
    unittest.main()
