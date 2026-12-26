import unittest
import torch
from research_pipeline import ar_u4,ar_p3,ar_jf
from tools.run_ar_u4 import candidate


class WarpTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        torch.set_num_threads(2)
        self.base = ar_p3.Refiner().requires_grad_(False)
        self.warp = ar_u4.Warp()
        self.gray = torch.rand(1,16,3,112,112)
        self.gray[:,15] = self.gray[:,14]
        self.z = torch.randn(8,2,112,112)
        self.net = ar_u4.Refined(self.base,self.warp)

    def test_identity_and_training(self):
        before = self.base.dense(self.gray,self.z)
        self.assertTrue(torch.equal(before,self.net.dense(self.gray,self.z)))
        x = torch.randn(4,3,112,112)
        loss = ar_jf.objective(self.warp,x,before[:4],before[:4]<0)
        loss.backward()
        self.assertGreater(self.warp.layers[-1].weight.grad.norm(),0)
        self.assertFalse(any(p.grad is not None for p in self.base.parameters()))

    def test_bounded_and_paired(self):
        torch.nn.init.normal_(self.warp.layers[-1].weight,std=3)
        a = self.net.dense(self.gray,self.z)
        torch.testing.assert_close(a[14],a[15],atol=0,rtol=0)
        img = self.gray[0,:,0]
        pair = torch.stack([img,(img-img[torch.arange(16)^1])/2],1)
        m = (self.z[:,1]-self.z[:,0]).repeat_interleave(2,0)
        ix = [3,14]
        shape = (1,1,2,112,112)
        x,r,_ = ar_u4.prepare((pair[ix].view(1,1,2,2,112,112),m[ix].view(shape),torch.zeros(shape)),self.base)
        inputs = x.flatten(0,2)
        torch.testing.assert_close(self.warp(inputs,r.flatten(0,2))[0],a[ix],atol=1e-4,rtol=0)
        delta,_ = self.warp.displacement(inputs)
        self.assertLessEqual(delta.abs().max(),2)
        inputs[:,2].fill_(1)
        self.assertEqual(self.warp.displacement(inputs)[0].count_nonzero(),0)
        self.assertEqual(inputs[1,1].count_nonzero(),0)

    def test_selection(self):
        s = dict(all=dict(delta_pp=.05,global_delta_pp=0),ED=dict(delta_pp=.04),ES=dict(delta_pp=-.02))
        self.assertTrue(candidate(s))
        s['ES']['delta_pp'] = -.021
        self.assertFalse(candidate(s))
