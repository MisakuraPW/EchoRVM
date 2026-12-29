import unittest
import torch
from tools.gems_stable import batches,update,rate


class Stable(unittest.TestCase):
    def test_migration_gate(self):
        from tools.gems_stable import eligible
        def entry(ef,dice):
            return dict(ef_mae_pp=dict(mean=ef),dice=dict(mean=dice))
        def gate(ef,dice):
            return eligible(dict(parent=entry(4.62545,.9078),ema=entry(ef,dice)))
        self.assertTrue(gate(4.3,.907))
        self.assertTrue(gate(4.7,.911))
        self.assertFalse(gate(4.3,.905))
        self.assertFalse(gate(4.9,.92))
        self.assertFalse(gate(4.6,.908))

    def test_batch(self):
        a = list(batches(range(162),51))
        self.assertEqual([len(t) for t in a],[15]*8+[14]*3)
        self.assertEqual(sorted(sum(a,[])),list(range(162)))
        self.assertEqual(a,list(batches(range(162),51)))
        self.assertNotEqual(a,list(batches(range(162),52)))
        self.assertAlmostEqual(rate(0,330),1e-5)
        self.assertAlmostEqual(rate(329,330),1e-6)

    def test_ema(self):
        net = torch.nn.Linear(1,1)
        ema = torch.nn.Linear(1,1)
        with torch.no_grad():
            net.weight.fill_(1)
            ema.weight.zero_()
        for _ in range(13):
            update(ema,net)
        self.assertAlmostEqual(float(ema.weight.detach()),.5,places=6)
