import unittest
import torch
from torch import nn
from tools.cohort_classification import regional,Motion,view_index,region_loss


class Fake(nn.Module):
    in_chans=1

    def stream_clip(self,x,state):
        z = x.reshape(1,8,-1).mean(-1)[:,:,None,None]*torch.arange(384.)
        z = z.expand(-1,-1,196,-1)
        return {'features':z,'final_state':z.mean((1,2))}


class TestHeads(unittest.TestCase):
    def test_views(self):
        torch.set_num_threads(1)
        net = Motion(Fake()).eval()
        xs = [torch.randn(n,1,3,3) for n in (1,19,32)]
        y,v = net(xs,[2,0,1])
        torch.testing.assert_close(y,v.mean())
        torch.testing.assert_close(y,net(xs[::-1],[1,0,2])[0])
        self.assertTrue(net(xs[:1],[0])[0].isfinite())
        with self.assertRaises(ValueError):
            view_index('NSTEMI')
        net.train()
        net(xs,[2,0,1])[0].backward()
        self.assertTrue(net.output.weight.grad.isfinite().all())

    def test_no_labels(self):
        x = torch.randn(3,2,requires_grad=True)
        region_loss(x,torch.tensor([[0,1],[1,-1],[1,0]])).backward()
        self.assertEqual(float(x.grad[1,1]),0)
        _,l,a = regional(torch.ones(8,196,384),torch.zeros(8,5,112,112),(14,0,84,112))
        self.assertEqual(float(l.abs().max()),0)
        torch.testing.assert_close(a,torch.full_like(a,.2))
