import unittest
import numpy as np
import torch
from tools.gems_biplane import beats,proxy,summarize,record_predictions


class TestGeometry(unittest.TestCase):
    def test_no_borrowing(self):
        def item(view,v):
            return torch.tensor(44.),50.,view,np.array([[1.,1.],[v,1.]])
        out,ok = record_predictions({1:[item('A2CH',.5),item('A4CH',.5)],
                                     2:[item('A4CH',.9)],3:[item('A2CH',.7)]},
                                    dict(slope=1,intercept=0))
        self.assertEqual(ok,[True,False,False])
        np.testing.assert_allclose(out[:,2],[75,44,44])

    def test_beats(self):
        self.assertIsNone(beats([[1,1,1]]*3,60))
        self.assertIsNone(beats([[1,1,1]]*90,60))
        for fps in (30,60,100):
            a = .10-.03*np.cos(2*np.pi*np.arange(3*fps)/fps)
            pair = beats([[v,1,1] for v in a],fps)
            self.assertAlmostEqual(proxy([pair,pair]),100*(1-(.07/.13)**2),delta=2)

    def test_equal_cases(self):
        values = [np.array([[50,52,52,52],[50,48,48,48]]),np.array([[50,50,50,50]])]
        result = summarize(values,[False,False])
        self.assertEqual(result['direct']['mae'],1)
        self.assertEqual(result['direct'],result['fusion'])
