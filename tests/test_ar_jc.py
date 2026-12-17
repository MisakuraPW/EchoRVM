import unittest
import torch

from models.ef_readout import TemporalEFReadout
from research_pipeline import ar_jc as jc, ar_je as je


class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        self.head = TemporalEFReadout(384).eval().requires_grad_(False)
        self.head.regress[-1].weight.normal_(0,.03)

    def test_equivalence(self):
        head = self.head.double()
        for b,steps in [(1,150),(3,21)]:
            for balanced in (True,False):
                for scale in (1.,300.):
                    head.score.weight.normal_(0,scale)
                    pos = jc.positions(head)
                    ref = je.Online(head,True if balanced else 'all')
                    streams = [jc.Stream(head,mode,pos,balanced=balanced)
                               for mode in ('raw','projected','folded')]
                    for i in range(steps):
                        x = torch.randn(b,8,384,dtype=torch.float64)
                        d = x.repeat_interleave(2,dim=1)
                        target = ref.push(d)
                        for s in streams:
                            actual = s.push(d if s.mode=='raw' else x)
                            if i<3:
                                self.assertIsNone(actual)
                            else:
                                torch.testing.assert_close(actual,target,rtol=0,atol=1e-8)

    def test_storage_and_reset(self):
        state = torch.randn(1,384)
        for name,size in zip(('raw','projected','folded'),(100100,7940,3096)):
            s = jc.Stream(self.head,name,jc.positions(self.head))
            inputs = [torch.randn(1,16 if name=='raw' else 8,384) for _ in range(18)]
            first = [s.push(x) for x in inputs[:5]]
            for x in inputs[5:]:
                s.push(x)
                self.assertEqual(s.storage(state),size)
            s.reset()
            self.assertEqual(s.storage(None),0)
            self.assertEqual(s.count,0)
            for y,x in zip(first,inputs):
                torch.testing.assert_close(s.push(x),y,atol=0,rtol=0)

    def test_extremes_and_rejection(self):
        x = jc.Summary(torch.ones(1,64),torch.tensor([[3000.]]))
        y = jc.Summary(torch.zeros(1,64),torch.tensor([[-3000.]]))
        self.assertTrue(torch.equal(jc.merge(x,y).mean,x.mean))
        self.assertIsNone(jc.merge(None,None))
        with self.assertRaises(ValueError):
            jc.positions(TemporalEFReadout(384,temporal_relation=True).eval())
        with self.assertRaises(ValueError):
            jc.positions(self.head.train())

    def test_full_video_summary(self):
        import numpy as np
        from tools.ar_rolling_stats import paired
        a = np.full((2,14),np.nan)
        a[0,0] = 40
        a[1,:] = 60
        a[1,-1] = 74
        results = jc.full_video(dict(JE=a,JOD=a.copy()),[41,60],[70,279],paired)
        self.assertEqual(results['all']['unused_physical_frames'],13)
        self.assertEqual(results['long']['JE']['last_real']['mae'],14)
        self.assertEqual(results['long']['JE']['mean_all']['mae'],1)
        self.assertEqual(results['short']['JE']['first']['bias'],-1)
        self.assertEqual(results['all']['JE']['instant']['mae'],1)
        self.assertEqual(results['all']['paired_mae_delta_lo_hi']['JE_minus_JOD_mean_all'],[0,0,0])
