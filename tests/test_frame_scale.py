import unittest
import torch
import numpy as np
from torch import nn
from tests.test_ar_jm import Backbone,Segment
from research_pipeline import ar_p3 as p3, ar_jm as live, ar_u4, frame_scale as fs
from research_pipeline.camus_transfer_metrics import native_masks
from tools import run_frame_echo, run_frame_camus


class FrameTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(2)

    def test_arm_labels(self):
        raw = dict(all=dict(S0=1,S1=2,global_S0=3,global_S1=4),empty_JR=0)
        for key in ('U4','FScale'):
            named = run_frame_echo.names(raw,key)
            self.assertEqual(named['all'],{'P3':1,key:2,'global_P3':3,'global_'+key:4})
            self.assertEqual(named['empty_P3'],0)

    def test_echo(self):
        gray = torch.rand(6,3,112,112)
        margin = torch.randn(6,112,112)*5
        margin[0,0] = 0
        head = fs.EchoScale()
        self.assertEqual(run_frame_echo.jf.optimizer(head).param_groups[0]['lr'],.0003)
        pred,u = head(gray,margin)
        self.assertTrue(torch.equal(pred>0,margin>0))
        self.assertEqual(pred[0,0].count_nonzero(),0)
        head.loss(pred,u,torch.rand_like(margin)>.5).backward()
        self.assertGreater(head.finish[1].weight.grad.norm(),0)

    def test_paired_outputs(self):
        net = nn.Module()
        net.backbone,net.seg,net.refiner = Backbone(),Segment(),p3.Refiner()
        net.ef = live.TemporalEFReadout(384)
        net.ef.full_mass = True
        net.eval()
        arms = tuple(ar_u4.Refined(net.refiner,ctor()).eval() for ctor in run_frame_echo.ARMS.values())
        cases = [dict(video=torch.rand(80,3,112,112),targets=(0,n-1),nframes=n) for n in [67,80]]
        with torch.no_grad():
            arms[1].warp.finish[1].bias.fill_(2.)
        y,pair = live.packed(net,cases,arms)
        self.assertEqual(pair.shape,(4,3,2,112,112))
        self.assertTrue(torch.equal(pair[:,0],pair[:,1]))
        self.assertFalse(torch.equal(pair[:,1],pair[:,2]))
        for i,arm in enumerate(arms):
            pred,dual = live.packed(net,cases,arm)
            self.assertTrue(torch.equal(pair[:,i+1],dual[:,1]))
            torch.testing.assert_close(y,pred,atol=0,rtol=0)
        self.assertEqual([len(r) for r in y],[1,2])

    def test_camus(self):
        layer = fs.CamusScale()
        x = torch.rand(4,224,224)
        z = torch.randn(4,4,224,224)
        y = torch.randint(4,x.shape)
        out = layer(x,z).detach()
        self.assertTrue(torch.equal(out,z))
        np.testing.assert_array_equal(native_masks(out,(390,412),2),native_masks(z,(390,412),2))
        opt = run_frame_camus.optimizer(layer)
        for _ in range(2):
            opt.zero_grad()
            layer.loss(x,z,y).backward()
            opt.step()
        self.assertTrue(all(p.grad.norm()>0 for p in layer.parameters()))
        self.assertTrue(torch.equal(out,z))
