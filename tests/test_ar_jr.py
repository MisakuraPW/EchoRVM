import unittest

import numpy as np
import torch

from models.ef_readout import TemporalEFReadout
from research_pipeline import ar_je as je, ar_jm as jm
from tools.run_ar_jr import compare,accept


class Tests(unittest.TestCase):
    def test_full_history_bundle_route(self):
        torch.manual_seed(42)
        model = torch.nn.Module()
        model.ef = TemporalEFReadout(384)
        model.eval()
        before = jm.Live(model)
        model.ef.full_mass = True
        s = jm.Live(model)
        self.assertFalse(s.reader.balanced)
        self.assertTrue(before.reader.balanced)
        legacy = je.Online(model.ef,'all')
        for _ in range(2):
            s.reset()
            legacy = je.Online(model.ef,'all')
            for t in range(10):
                x = torch.rand(1,8,384)
                y = s.reader.push(x)
                a = legacy.push(x.repeat_interleave(2,1))
                if t<3:
                    self.assertIsNone(y)
                else:
                    torch.testing.assert_close(a,y,atol=.0001,rtol=0)

    def test_stability_and_last(self):
        lengths = np.array([64,81,128,192])
        labels = np.array([55.,38.,40.,60.])
        base = np.full((4,9),np.nan)
        for j,n in enumerate(lengths):
            base[j,:n//16-3] = labels[j]+np.arange(1,n//16-2)
        y = dict(JM=base,JR=base-.5)
        result = compare(y,labels,lengths)
        self.assertEqual(result['stability']['n'],3)
        self.assertAlmostEqual(result['stability']['JR'],1.)
        self.assertAlmostEqual(result['last_JR_minus_mean_JM'][0],1.125)
        times = dict(JR=dict(all_ms=[71]),JM=dict(all_ms=[70]))
        result['same_masks'] = True
        self.assertTrue(accept(result,times)['candidate'])
        times['JR']['all_ms'] = [76]
        self.assertFalse(accept(result,times)['candidate'])
