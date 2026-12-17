import copy
import unittest

import torch
from torch import nn

from research_pipeline import ar_jf as jf, ar_joint_stream as js, ar_jd as jd


class Backbone(nn.Module):
    def stream_clip(self,x,state):
        y = x[:,::2,0].clone()
        return dict(final_state=x[:,-1,0,0,:],features=y,frame_outputs=x[:,:,:1])


class Seg(nn.Module):
    def forward(self,x,side):
        return torch.stack([torch.zeros_like(x),x],1)


class Dummy(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = Backbone()
        self.seg = Seg()
        self.w = nn.Parameter(torch.ones(1))


class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        self.m = jf.Refiner()

    def test_initial_and_edges(self):
        self.assertEqual(sum(p.numel() for p in self.m.parameters()),817)
        i = torch.rand(3,20,20)
        m = torch.randn_like(i)*8
        m[1] = 0
        z,u = self.m(i,m)
        self.assertTrue(torch.equal(z>0,m>0))
        self.assertTrue(torch.equal(z,m.clamp(-2,2)))
        self.assertFalse(u[1].any())
        self.assertFalse(jf.edge(torch.ones(1,1,16,16)*.7).any())
        self.assertEqual(jf.objective(self.m,i,m*0,i).item(),0)

    def test_true_frames(self):
        with torch.no_grad():
            for layer in self.m.layers[::2]:
                layer.weight.zero_()
                layer.bias.zero_()
                layer.weight[0,0,layer.kernel_size[0]//2,layer.kernel_size[0]//2] = 1
        x = torch.rand(16,3,112,112)
        x[1] = 1
        net = Dummy()
        batch = [dict(video=x,targets=(0,1),pad=1,nframes=15,ef=None),
                 dict(video=torch.cat([x,x]),targets=(15,16),pad=15,nframes=17,ef=None)]
        _,z = js.forward(net,batch,dense=True,frame_refiner=self.m)
        self.assertTrue(torch.equal(z[0,:2],z[1,:2]))
        self.assertFalse(torch.equal(z[0,2],z[1,2]))
        images = jf.targets(batch,'cpu')
        self.assertTrue(torch.equal(images,torch.stack([x[i,0] for i in (0,1,15,0)])))
        torch.testing.assert_close(z[:,2],self.m(images,z[:,1]-z[:,0])[0])
        with self.assertRaises(ValueError):
            jf.targets([dict(batch[1],targets=(15,17))],'cpu')

    def test_gradients_and_weighting(self):
        m = self.m
        b = copy.deepcopy(m)
        cache = tuple(torch.rand(7,1,2,30,30) for _ in range(3))
        ids = jd.schedule(7,1,1)
        def step(mod,sub):
            return jf.update(mod,torch.optim.SGD(mod.parameters(),lr=.1),cache,ids,sub)
        torch.testing.assert_close(step(m,7),step(b,3))
        for p,q in zip(m.parameters(),b.parameters()):
            torch.testing.assert_close(p,q)
        step(m,3)
        self.assertTrue(all(p.grad.norm()>0 for p in m.parameters()))

    def test_gate(self):
        self.assertTrue(jf.gate(.03,-.02,0,.01,80,72,130))
        self.assertFalse(jf.gate(.08,-.01,0,.01,84,72,130))
        self.assertFalse(jf.gate(.08,-.01,-.03,.01,76,72,130))
