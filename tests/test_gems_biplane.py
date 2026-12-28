import unittest
import numpy as np
from tools.gems_biplane import beats,proxy,summarize


class TestGeometry(unittest.TestCase):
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
