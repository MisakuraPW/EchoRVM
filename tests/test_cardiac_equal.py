import unittest
from unittest.mock import patch
import numpy as np
import torch
from torch.nn import functional as F
from tools import cardiac_equal as equal


class EqualTest(unittest.TestCase):
    def test_coefficients(self):
        cases = []
        for n, asd, seg in [(103, True, True), (126, False, True),
                            (78, True, False), (69, False, False)]:
            labels = {'PAH': 1}
            if asd:
                labels['ASD'] = 0
            cases.extend([[dict(cls=labels, masks={0: np.array([[int(seg)]])})]]*n)
        report = equal.audit(cases)
        self.assertEqual(report['n'], 376)
        self.assertAlmostEqual(report['coefficient'], 77/141)
        self.assertAlmostEqual(376*report['coefficient'], 103/3+126/2+78/2+69)

    def test_real_loss_and_gradients(self):
        torch.manual_seed(7)
        model = torch.nn.ModuleDict({k: torch.nn.Linear(4, 1) for k in ('PAH', 'ASD')})
        z = torch.rand(1, 4)
        p = torch.randn(2, 5, 4, 4, requires_grad=True)
        mask = torch.zeros(2, 4, 4, dtype=torch.long)
        mask[0, 0, 0] = 2
        a = 77/141
        for present in (True, False):
            y = mask if present else torch.zeros_like(mask)
            k = 2+int(present)
            case = [dict(cls={'PAH': 1, 'ASD': 0}, ef=[])]
            with patch.object(equal.core, 'trajectory', return_value=(z, None, p, y)):
                old = equal.core.example(model, case, 1, None, True)
                new = equal.core.example(model, case, 1, None, True, pah_weight=a)
            pah = F.softplus(-model['PAH'](z)).squeeze()/.693
            asd = F.softplus(model['ASD'](z)).squeeze()/.693
            seg = 0.
            if present:
                prob = p[0].softmax(0)[2]
                dice = (2*prob[0, 0]+1e-5)/(1+prob.sum()+1e-5)
                seg = (1-dice+.3*F.cross_entropy(p[:1], y[:1]))/.08
            torch.testing.assert_close(old, (pah+asd+seg)/k)
            torch.testing.assert_close(new, pah*a+(asd+seg)/k)
            params = [model['PAH'].weight, model['ASD'].weight, p]
            g0 = torch.autograd.grad(old, params, allow_unused=True)
            g1 = torch.autograd.grad(new, params, allow_unused=True)
            torch.testing.assert_close(g0[0]*(k*a), g1[0])
            torch.testing.assert_close(g0[1], g1[1])
            if present:
                torch.testing.assert_close(g0[2], g1[2])
                self.assertTrue(g1[2][0].abs().sum() > 0)
                self.assertEqual(float(g1[2][1].abs().sum()), 0.)
            else:
                self.assertIsNone(g1[2])

    def test_gate(self):
        old = dict(PAH=dict(auc=.8, bce=.5), ASD=dict(auc=.8))
        new = dict(PAH=dict(auc=.82, bce=.52), ASD=dict(auc=.775))
        self.assertTrue(equal.gate(new, old, .897, .9))
        self.assertFalse(equal.gate(new, old, .896, .9))
        self.assertFalse(equal.gate(old, old, .91, .9))
        self.assertEqual(equal.binary([(1, 0.), (0, -2.)])['acc'], 1.)
