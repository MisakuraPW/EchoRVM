import unittest
import torch
from torch import nn

from models.recurrent_delta import phase_weights, TrajectoryWriter, TrajectoryRead
from tools.fit_cr_cycle import fit, score


class PhaseTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(91)

    def test_phase_order_and_static(self):
        area = torch.cos(torch.arange(8)*torch.pi/4)[None]
        good = torch.ones_like(area, dtype=torch.bool)
        weights = phase_weights(area, good)
        self.assertEqual(weights[:, ::2].argmax(2).tolist(), [[0, 1, 2, 3]])
        flipped = phase_weights(area.flip(1), good).flip(1)
        torch.testing.assert_close(weights[:, :, [0,3,2,1]], flipped)
        self.assertEqual(phase_weights(torch.ones_like(area), good).count_nonzero(), 0)
        good[:, 5:] = False
        a = phase_weights(area, good)
        area[:, 5:] = 25
        torch.testing.assert_close(a, phase_weights(area, good))
        self.assertEqual(a[:, 5:].count_nonzero(), 0)

    def test_fit_pairing_no_deployment_masks(self):
        z = torch.randn(400, 2, 10)
        area = (z[..., 3]*.6 + 6).exp()
        axis = fit(z[:300], area[:300])
        report = score(axis, z[300:], area[300:])
        self.assertGreater(report['order'], .95)
        self.assertLess(report['log_contrast_mae'], report['constant_mae']*.25)
        reverse = fit(z[:300].flip(1), area[:300].flip(1))
        torch.testing.assert_close(torch.tensor(axis['weight']), torch.tensor(reverse['weight']))

    def test_temporal_mask_storage_and_gradients(self):
        writer = TrajectoryWriter(384)
        writer.axis[2] = 1.
        valid = torch.ones(2, 24, dtype=torch.bool)
        x = torch.randn(2, 24, 384, requires_grad=True)
        query = torch.randn(2, 9, 384)
        reader = TrajectoryRead(nn.Identity(), 384, trajectory=True)
        rotated = writer(x, 8, None, valid)
        self.assertEqual(rotated.shape, (2, 1, 384))
        mass = rotated.view(2,4,96)[:, :, -1]
        self.assertTrue((mass >= 0).all() and (mass.sum(1) <= 1.0001).all())
        prior = torch.cat((torch.zeros_like(rotated),rotated), 1)
        state = writer(x, 8, None, valid, prior)
        response = reader.response(query, state)
        self.assertTrue(response.isfinite().all())
        (gx, gp, gq) = torch.autograd.grad(response[0].square().mean(), (x, writer.project.weight, reader.query.weight))
        self.assertTrue(all(x.norm() > 0 for x in (gx, gp, gq)))
        self.assertEqual(gx[1].count_nonzero(), 0)
        self.assertEqual(reader.response(query, torch.zeros_like(state)).count_nonzero(), 0)

    def test_duplicate_appearance_reads_no_contrast(self):
        reader = TrajectoryRead(nn.Identity(), 384, trajectory=True)
        bank = torch.zeros(1, 4, 96)
        p = torch.tensor([.25, .125, .125, 0.])
        bank[..., -1] = p
        bank[..., :94] = torch.randn(1,1,94)*p[None,:,None]
        y = reader.response(torch.randn(1, 10, 384), bank.reshape(1, 1, 384))
        self.assertLess(float(y.detach().norm()), 1e-5)
