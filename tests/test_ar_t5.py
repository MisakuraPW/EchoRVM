import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from models.downstream import ViTPatchSegDecoder
from models.ef_readout import TemporalEFReadout
from research_pipeline import ar_jf, ar_jm, ar_jd, ar_t5 as t
from tests.test_ar_jm import Backbone, Segment
from tools import run_ar_t5 as runner


class T5Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(42)
        self.decoder = ViTPatchSegDecoder(8, 2, 14, 8, 16, 1, 2)
        self.model = t.Output(self.decoder, ar_jf.Refiner())
        self.batch = [torch.randn(6, 196, 8), torch.rand(6,112,112),
                      (torch.rand(6,112,112)>.7).byte()]
        self.batch.append(torch.from_numpy(np.stack([t.signed_distance(y) for y in self.batch[2]])))

    def test_signed_and_degenerate(self):
        y = np.zeros((19,19),bool)
        y[4:12,4:12] = True
        phi = t.signed_distance(y)
        self.assertEqual((phi[7,7],phi[4,5],phi[3,5],phi[-1,-1]), (-1,-.25,.25,1))
        np.testing.assert_equal(-phi,t.signed_distance(~y))
        self.assertTrue((t.signed_distance(y*0)==1).all())
        self.assertTrue((t.signed_distance(y*0+1)==-1).all())

    def test_only_final_and_loss_terms(self):
        self.assertGreater(min(t.check_grad(self.model,self.batch).values()),0)
        tokens, gray, y, phi = self.batch
        z,r = self.model(tokens,gray)
        self.assertTrue(torch.equal(z.argmax(1).bool(), r>0))
        terms = t.terms(self.model,*self.batch)
        q = torch.sigmoid(3*r)
        expected = ((phi*(q-y)).sum((1,2))/y.sum((1,2))).mean()
        torch.testing.assert_close(terms[2],expected)
        self.assertTrue(expected>0)
        torch.testing.assert_close(terms[1],1-(2*(q*y).sum((1,2))/(q+y).sum((1,2))).mean())
        torch.testing.assert_close(terms[0],ar_jd.dice_loss(z,y))
        self.assertEqual(t.terms(self.model,*self.batch[:3])[2],0)
        with self.assertRaises(ValueError):
            t.terms(self.model,*(v[:3] for v in self.batch))

    def test_micro_weighting_and_restore(self):
        cache = [v.reshape(3,1,2,*v.shape[1:]) for v in self.batch]
        for arm in t.ARMS:
            a,b = copy.deepcopy(self.model), copy.deepcopy(self.model)
            opt_a, opt_b = t.optimizer(a), t.optimizer(b)
            ix = ar_jd.schedule(3,1,1)
            left,_ = t.update(a,opt_a,cache,ix,2,arm)
            right,_ = t.update(b,opt_b,cache,ix,3,arm)
            torch.testing.assert_close(left,right)
            for x,y in zip(a.parameters(),b.parameters()):
                torch.testing.assert_close(x.grad,y.grad,rtol=.001,atol=1e-6)
            self.assertGreater(a.refiner.layers[-1].weight.norm(),0)
            self.assertFalse(torch.equal(a.seg.head.weight,self.decoder.head.weight))
            b.load_state_dict(a.state_dict())
            opt_b.load_state_dict(copy.deepcopy(opt_a.state_dict()))
            for m,o in ((a,opt_a),(b,opt_b)):
                t.update(m,o,cache,ix,1,arm)
            for x,y in zip(a.parameters(),b.parameters()):
                self.assertTrue(torch.equal(x,y))
            _, margins = t.validate(b,cache[:3],True)
            self.assertTrue(torch.equal(margins,b(*self.batch[:2])[1]))

    def test_packed_live_tail_and_test_isolation(self):
        net = nn.Module()
        net.backbone, net.seg, net.refiner = Backbone(), Segment(), ar_jf.Refiner()
        net.ef = TemporalEFReadout(384)
        net.ef.full_mass = True
        net.eval().requires_grad_(False)
        heads = {k:t.Output(net.seg,net.refiner).eval() for k in t.ARMS}
        nn.init.constant_(heads['SFinal'].refiner.layers[-1].bias, 4.)
        samples = []
        for n in (15,79,80,128):
            video = torch.rand(n,3,112,112)
            video = torch.cat((video,video[-1:].expand((-n)%16,-1,-1,-1)))
            samples.append(dict(video=video,nframes=n,targets=(1,n-1)))
        with patch.object(net.backbone,'stream_clip',wraps=net.backbone.stream_clip) as spy:
            ef, masks = t.packed(net,heads,samples)
            self.assertEqual(spy.call_count,8)
        for name, head in dict(JR=net,**heads).items():
            single = copy.deepcopy(net)
            single.seg,single.refiner = head.seg,head.refiner
            pred, ref = ar_jm.packed(single,samples)
            self.assertTrue(torch.equal(ref,masks[name]))
            for a,b in zip(pred,ef):
                self.assertTrue(b is None if a is None else torch.equal(a,b))
        mirror,_ = runner.check_and_time(net,heads,samples[-1]['video'][None],True)
        self.assertTrue(mirror['ef_bitwise'])
        with tempfile.TemporaryDirectory() as path:
            for smoke in (True,False):
                with self.assertRaises(ValueError):
                    runner.evaluate(net,heads,None,None,Path(path),'test',{},None,smoke)

    def test_distances_and_decision(self):
        from tools.crmae_figure_atlas import opaque
        gt = torch.zeros(2,112,112,dtype=torch.long)
        gt[:,10,10] = 1
        pred = torch.zeros_like(gt)
        pred[0,13,14] = 1
        dist = {}
        for k, a in [('JR',gt),('SFinal',pred)]:
            dist[k] = {}
            runner.surface_rows([dict(targets=[0,1],mask=gt,patient='toy')],
                                torch.stack([1-a,a],1),k,dist[k],None)
        rows = [dict(case=opaque('toy'),f=i) for i in (0,1)]
        stats = runner.surface_stats(rows,dist,'SFinal')
        self.assertEqual(stats['excluded'],1)
        self.assertEqual(stats['assd']['delta'],5.)
        self.assertEqual(stats['hd95']['candidate'],5.)
        group = dict(all=dict(delta_pp=.03,global_delta_pp=-.02),
                     ED=dict(delta_pp=-.02),ES=dict(delta_pp=-.02))
        arms = {k:dict(seg=group,ef_identical=(i==0),metrics=dict(dice_mean=.9)) for i,k in enumerate(t.ARMS)}
        self.assertEqual(t.decision(arms)['selected'],'SFinal')
        group['ES']['delta_pp']=-.021
        self.assertIsNone(t.decision(arms)['selected'])
