import unittest

import torch

from research_pipeline import ar_innovation as a
from tests import test_ar_roll_ssl as base


class Innovation(unittest.TestCase):
    def setUp(self):
        self.fixture = base.RollingTests()
        self.fixture.setUp()
        self.m = self.fixture.model
        self.m.innovation = a.Correction(24, 4, 16)
        self.stats = {str(i): dict(projection=.8, delta_rms=.01) for i in (5, 6, 7)}

    def test_teacher_cannot_read_hidden_targets_or_future(self):
        data = torch.randn(2, 64, 4)
        sites = torch.tensor([[0, 3], [0, 3]])
        x, r, f, h = a.residual(data, sites, 5)
        self.assertTrue(torch.equal(h[0], torch.tensor([False, True, True, False])))
        changed = data.clone()
        changed[:, 40:48, 1:3] += 10
        changed[:, 48:] *= 0
        y, recent, full, _ = a.residual(changed, sites, 5)
        self.assertFalse(torch.equal(x, y))
        torch.testing.assert_close(r, recent, rtol=0, atol=0)
        torch.testing.assert_close(f, full, rtol=0, atol=0)
        changed[:, :8, 1:3] += 10
        _, recent, full, _ = a.residual(changed, sites, 5)
        torch.testing.assert_close(r, recent, rtol=0, atol=0)
        self.assertGreater((full-f).norm().item(), 0)

    def test_short_items_do_not_get_historical_targets(self):
        invalid = [self.fixture.sample(i) for i in (63, 127)]
        watch = a.Observer(self.m.innovation, self.stats)
        val = a.roll.objective(self.m, invalid, 88, True, observer=watch)
        self.assertIsNone(watch.pooled)
        self.assertEqual(float(watch.means(val)[0]), 0)
        self.assertTrue(torch.equal(val, a.roll.objective(self.m, invalid, 88, True)))

    def test_effective_batch_and_earliest_gradient(self):
        batch = [self.fixture.sample(i) for i in (128, 64, 159, 127)]
        def loss(samples, trace=None):
            watch = a.Observer(self.m.innovation, self.stats)
            pixel = a.roll.objective(self.m, samples, 42, True, trace, observer=watch)
            self.assertTrue(torch.equal(pixel, a.roll.objective(self.m, samples, 42, True)))
            return torch.stack(watch.means(pixel))
        trace = []
        together = loss(batch, trace)
        apart = (loss(batch[:1]) + 3*loss(batch[1:]))/4
        torch.testing.assert_close(together, apart, rtol=2e-5, atol=2e-6)
        self.assertEqual(len(trace), 16)
        for g in torch.autograd.grad(together[0], [trace[0][1], trace[3][1], self.m.innovation.predict.weight]):
            self.assertTrue(g.isfinite().all() and g.norm() > 0)

    def test_visible_budget_and_still_image(self):
        z = a.maps(torch.ones(2, 128, 1, 16, 16))
        with self.assertRaises(ValueError):
            a.residual(z, torch.tensor([[1], [1]]), 4)
        for clip in (5, 6, 7):
            _, short, full, _ = a.residual(z, torch.tensor([[1], [1]]), clip)
            torch.testing.assert_close(short, full)
