import unittest
from unittest.mock import patch
import torch
from tools import screen_camus_xbasis as xb


class TestBasis(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)

    def test_low_variance_predictive_axes(self):
        s = torch.randn(400,8)
        a = torch.cat([torch.randn(400,40),.55*s],1)
        b = s @ torch.randn(8,48)+.1*torch.randn(400,48)
        states = torch.stack([b,a],1)
        report,basis = xb.screen(states,8)
        self.assertTrue(report['eligible'])
        x = torch.nn.functional.layer_norm(a,(48,))
        z = (x-basis['mean']) @ basis['weight'].T / basis['scale']
        torch.testing.assert_close(z.mean(0),torch.zeros(8),atol=1e-5,rtol=0)
        torch.testing.assert_close(z.square().mean(0),torch.ones(8))
        self.assertEqual(sum(r['n'] for r in report['folds']),400)

    def test_independent_stops(self):
        report,basis = xb.screen(torch.randn(400,2,64))
        self.assertIsNone(basis)
        self.assertFalse(report['eligible'])

    def test_fold_fits_never_see_holdout(self):
        a,b = torch.randn(2,100,16,dtype=torch.float64)
        seen = []
        orig = xb.directions
        def trace(x,y,w):
            seen.append((x,y))
            return orig(x,y,w)
        with patch.object(xb,'directions',trace):
            for scale in [1,2]:
                a[80:] *= scale
                b[80:] *= scale
                xb.fold(a,b,list(range(80)),list(range(80,100)),8)
        torch.testing.assert_close(*seen,rtol=0,atol=0)
