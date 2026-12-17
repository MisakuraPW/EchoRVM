import copy
import unittest

import torch

from research_pipeline import ar_jd as jd, ar_jp as jp


class Decoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Conv2d(2,2,1)

    def forward(self,tokens,grid):
        return self.fc(tokens)


class JPTests(unittest.TestCase):
    def test_mixed_population(self):
        from tools.run_ar_jp import population
        rows = [dict(view='ef',patient=k,readings=[1]*5) for k in ('A','B')]
        rows += [dict(view='seg',patient=k,source_frame=f) for k in ('A','C') for f in (5,20)]
        self.assertEqual(population(rows)[1],dict(ef128=2,seg=2,both=1,union=3,ef128_only=1,seg_without_ef128=1))
        with self.assertRaises(ValueError):
            population(rows[:-1])

    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def test_order_and_scale(self):
        a = torch.tensor([[100.,50.],[80.,160.],[40.,95.]],requires_grad=True)
        gt = torch.tensor([[300,150],[150,300],[300,150]])
        v = jp.penalty(a,gt)
        torch.testing.assert_close(v,jp.penalty(a.flip(1),gt.flip(1)))
        self.assertEqual(v[:2].tolist(),[0.,0.])
        self.assertGreater(v[2].item(),1.)
        v.sum().backward()
        self.assertLess(a.grad[2,0],0)
        self.assertGreater(a.grad[2,1],0)

    def test_invalid_targets(self):
        y = torch.zeros(6,16,16,dtype=torch.long)
        y[0,:5] = 1
        y[2:4,:4] = 1
        logits = torch.randn(6,2,16,16,requires_grad=True)
        torch.testing.assert_close(jp.loss(logits,y),jd.dice_loss(logits,y))
        self.assertEqual(jp.counts(y.reshape(3,2,16,16)),
                         dict(pairs=3,zero=2,tie=2,both_zero=1))
        with self.assertRaises(ValueError):
            jp.loss(logits[:1],y[:1])

    def test_gradients(self):
        y = torch.zeros(2,16,16,dtype=torch.long)
        y[0,:10] = 1
        y[1,:5] = 1
        logits = torch.zeros(2,2,16,16,requires_grad=True)
        (jp.loss(logits,y)-jd.dice_loss(logits,y)).backward()
        self.assertLess(logits.grad[0,1].sum(),0.)
        self.assertGreater(logits.grad[1,1].sum(),0.)
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_micro_and_frozen(self):
        model = torch.nn.Module()
        model.backbone = torch.nn.Linear(5,2)
        model.ef = torch.nn.Linear(2,1)
        model.requires_grad_(False)
        sig = jd.signature(model)
        tokens = model.backbone(torch.randn(7,1,2,12,12,5)).movedim(-1,3)
        masks = torch.randint(0,2,(7,1,2,12,12))
        masks[0] = 0
        a = Decoder()
        b = copy.deepcopy(a)
        def step(d,micro):
            return jd.update(d,torch.optim.SGD(d.parameters(),lr=.1),(tokens,masks),
                             jd.schedule(7,1,1),micro,objective=jp.loss)
        torch.testing.assert_close(step(a,7),step(b,3))
        for p,q in zip(a.parameters(),b.parameters()):
            torch.testing.assert_close(p,q)
        self.assertEqual(sig,jd.signature(model))
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_geometry_and_gates(self):
        import json
        import numpy as np
        json.dumps(jp.gates(.05,np.float64(.03),.9,True))
        from tools.run_ar_jp import paired
        frames = [dict(case='a',nframes=130,t=gt,f=f,base_p=b,JP_p=gt,base_dice=.9,JP_dice=1.)
                  for gt,f,b in [(80,0,160),(160,19,80)]]
        result = jp.summary(jp.patients(frames),paired)
        self.assertEqual(result['metrics']['reverse']['base'],1)
        self.assertEqual(result['metrics']['g_mae_pp']['base'],150.)
        self.assertEqual(result['metrics']['g_mae_pp']['JP'],0.)
        self.assertEqual(jp.gates(-.1,-.02,1.1,True),dict(geometry=True,segmentation=False,shared=False))
        self.assertTrue(jp.gates(.05,.03,.9,True)['segmentation'])
