import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

from models.ef_readout import TemporalEFReadout
from research_pipeline import ar_jf, ar_jm, ar_tseg as ts
from tests.test_ar_jm import Backbone, Segment
from tools import run_ar_tseg as runner


class TSegTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(42)
        self.base = ar_jf.Refiner()
        self.heads = {k: ts.Refiner(k, self.base) for k in ts.ARMS}

    def test_contrast_formula_and_borders(self):
        x = torch.rand(2,1,13,13)
        for p in (torch.zeros_like(x), torch.ones_like(x)):
            self.assertTrue(torch.equal(ts.contrast(x,p), torch.zeros_like(x)))
        p = torch.rand_like(x)
        actual = ts.contrast(x,p)
        self.assertTrue(torch.isfinite(actual).all() and actual.abs().max() <= 1)
        for t in (0,6,12):
            w = slice(max(0,t-4),t+5)
            u = slice(max(0,t-1),t+2)
            z, a = x[0,0,w,w].double(), p[0,0,w,w].double()
            s = a.mean()
            inside = (a*z).sum()/a.sum()
            outside = ((1-a)*z).sum()/(1-a).sum()
            v = z.var(unbiased=False)
            ref = 4*s*(1-s)*(inside-outside)*(x[0,0,u,u].double().mean()-(inside+outside)/2)
            ref = ref/(v+(inside-outside).square()+.0004)
            self.assertAlmostEqual(actual[0,0,t,t].item(), ref.clamp(-1,1).item(), places=5)

    def test_shared_initialization_width_and_gradient(self):
        x = torch.rand(3,16,16)
        m = torch.full_like(x,-1.)
        m[:, :, 8:] = 1
        y = (x > .5).float()
        self.assertEqual([sum(p.numel() for p in h.parameters()) for h in self.heads.values()], [889,817])
        for k, h in self.heads.items():
            self.assertTrue(torch.equal(h.layers[0].weight[:,:3], self.base.layers[0].weight))
            for key, val in self.base.state_dict().items():
                if key != 'layers.0.weight':
                    self.assertTrue(torch.equal(val, h.state_dict()[key]))
            out, u = h(x,m)
            self.assertTrue(torch.equal(out>0, m>0))
            self.assertFalse(u[...,0].any())
            self.assertEqual(int((u[0,0]>0).sum()), 4 if k=='SContrast' else 8)
            expected = nn.functional.binary_cross_entropy_with_logits(out,y,reduction='none')
            ref = ((expected*u).sum((1,2))/u.sum((1,2))).mean()
            torch.testing.assert_close(ar_jf.objective(h,x,m,y), ref)
            opt = runner.jf.optimizer(h)
            if k == 'SContrast':
                self.assertFalse(h.layers[0].weight[:,3].count_nonzero())
            for _ in range(2):
                opt.zero_grad()
                ar_jf.objective(h,x,m,y).backward()
                opt.step()
            self.assertTrue(torch.isfinite(h.layers[0].weight.grad).all())
            self.assertGreater(h.layers[0].weight.grad[:,-1].abs().sum(), 0)
        self.assertEqual(self.base.layers[-1].weight.count_nonzero(), 0)

    def test_packed_matches_independent_dense_and_same_ef(self):
        net = nn.Module()
        net.backbone, net.seg, net.refiner = Backbone(), Segment(), self.base
        net.ef = TemporalEFReadout(384)
        net.ef.full_mass = True
        net.eval().requires_grad_(False)
        for i, h in enumerate(self.heads.values()):
            nn.init.constant_(h.layers[-1].bias, 5. if i else -5.)
            h.eval().requires_grad_(False)
        samples = []
        for n in (21,79,80,128):
            video = torch.rand(n,3,112,112)
            video = torch.cat((video,video[-1:].expand((-n)%16,-1,-1,-1)))
            samples.append(dict(video=video,nframes=n,targets=(1,n-1)))
        with patch.object(net.backbone, 'stream_clip', wraps=net.backbone.stream_clip) as spy:
            y, masks = ts.packed(net,self.heads,samples)
            self.assertEqual(spy.call_count, 8)
        self.assertFalse(torch.equal(masks['SContrast'], masks['SWide']))
        for name, h in dict(JR=net.refiner, **self.heads).items():
            single = copy.deepcopy(net)
            single.refiner = h
            ref, target = ar_jm.packed(single,samples)
            self.assertTrue(torch.equal(target,masks[name]))
            for v, w in zip(ref,y,strict=True):
                self.assertTrue(w is None if v is None else torch.equal(v,w))
        report,_ = runner.check_and_time(net,self.heads,samples[-1]['video'][None],True)
        self.assertTrue(report['ef_bitwise'])
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                runner.evaluate(net,self.heads,None,None,Path(d),'test',{},None,True)

    def test_geometry_and_thresholds(self):
        self.assertEqual(ts.decompose(0,0,0), (0.,0.))
        for pred, target, tp in [(120,100,70),(22,70,21),(0,3,0)]:
            self.assertAlmostEqual(sum(ts.decompose(pred,target,tp)), 1-2*tp/(pred+target))
        cases = [dict(case='toy',f=i,nframes=64,t=t,S0_tp=t,S0_p=t,S0_dice=1.,
                      S1_tp=t,S1_p=t+10,S1_dice=2*t/(2*t+10)) for i,t in enumerate([200,100])]
        result = runner.geometry(cases,'SWide')
        self.assertEqual(result['valid'],1)
        self.assertAlmostEqual(result['metrics']['g_mae_pp']['SWide'],100*(110/210-.5))
        values = {k:dict(ef_identical=True,metrics=dict(dice_mean=d),
                        seg={s:dict(delta_pp=.04,global_delta_pp=-.01) for s in ('all','ED','ES')})
                  for k,d in zip(ts.ARMS,[.921,.922])}
        timing = {k:dict(all_ms=[100]) for k in runner.SYSTEMS}
        self.assertEqual(ts.decision(values,timing)['selected'],'SWide')
        timing['SWide']['all_ms'] = [116]
        self.assertEqual(ts.decision(values,timing)['selected'],'SContrast')
        values['SContrast']['seg']['ES']['delta_pp'] = -.021
        self.assertIsNone(ts.decision(values,timing)['selected'])
