import unittest
import torch
from research_pipeline import ar_p3 as p3


class SingleStage(unittest.TestCase):
    def test_unclipped_identity_and_base_gradient(self):
        head = p3.Refiner()
        x = torch.rand(2,16,16)
        m = torch.linspace(-6,6,512).reshape_as(x).requires_grad_()
        refined,_ = head(x,m)
        self.assertTrue(torch.equal(refined,m))
        refined.sum().backward()
        self.assertTrue(torch.equal(m.grad,torch.ones_like(m)))
        self.assertGreater(float(head.layers[-1].bias.grad.norm()),0)

    def test_retirement(self):
        head = p3.live.TemporalEFReadout(384)
        reader = p3.FullMass()
        x = torch.randn(2,8,16,384,requires_grad=True)
        for end in range(4,9):
            k = 2 if end<7 else 1
            y = reader(head,x[:k,end-4:end].flatten(1,2),list(range(k)))
        y.sum().backward()
        self.assertTrue(x.grad[0,0].norm()>0)
        self.assertEqual(float(x.grad[1].norm()),0)
        self.assertEqual(reader.history.count,5)
