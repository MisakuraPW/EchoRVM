import unittest
import numpy as np
import torch

from models.forward_temporal_mae import ForwardTemporalMAE
from research_pipeline.ar_visibility import plan
from research_pipeline.mae_execution import active_clip_loss
from tools.audit_ar_visibility import summarize, target_errors


class Visibility(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(991)
        torch.set_num_threads(1)
        self.order = torch.rand(4, 196).argsort(1)

    def test_exact_rotations(self):
        roles = []
        for r in range(4):
            masks = plan(self.order, [64] * 4, r)
            x = ~masks.view(4, 4, 8, 196)
            self.assertTrue(x.sum(-1).eq(19).all())
            self.assertTrue(x.eq(x[:, :, :1]).all())
            seen = x[:, :, 0]
            self.assertTrue(seen.sum(1).gt(0).sum(1).eq(59).all())
            self.assertTrue(seen.sum(1).eq(2).sum(1).eq(8).all())
            if r == 0:
                fixed = seen[:, [1, 3]]
            torch.testing.assert_close(fixed, seen[:, [1, 3]])
            target = self.order[:, :32]
            self.assertFalse(seen[:, 3].gather(1, target).any())
            code = 2 * seen[:, 0].long() + seen[:, 2].long()
            roles.append(code.gather(1, target))
        grid = torch.stack(roles).sort(0).values
        torch.testing.assert_close(grid, torch.arange(4)[:, None, None].expand_as(grid))

    def test_short_windows_and_decoder_path(self):
        model = ForwardTemporalMAE(img_size=112, patch_size=8, local_frames=16, clip_count=4,
            embed_dim=24, depth=2, num_heads=4, decoder_embed_dim=24, decoder_depth=1,
            decoder_num_heads=4, in_chans=1, tubelet_size=2, mask_ratio=.9, core_depth=1,
            memory_mode='global', frame_readout='repeat', reconstruction_recent_frames=64,
            norm_pix_loss=True, research_mask='tube', forward_variant='mid_read', read_after_block=1)
        model.eval().requires_grad_(False)
        samples = [dict(video=torch.rand(n, 1, 112, 112), record_index=i)
                   for i, n in enumerate((16, 32, 48, 64))]
        p = active_clip_loss(model, samples[:-1], 11)
        torch.testing.assert_close(p, active_clip_loss(model, samples[:-1], 11, mask_plan=plan), rtol=0, atol=0)
        mixed = active_clip_loss(model, samples, 11, mask_plan=plan)
        separate = torch.stack([active_clip_loss(model, [s], 11, mask_plan=plan) for s in samples]).mean()
        torch.testing.assert_close(mixed, separate)
        for direct in (True, False):
            model.zero_decoder_history = not direct
            grad = target_errors(model, samples[-1]['video'][None], plan(self.order[:1], [64]), True)
            self.assertEqual(grad['direct_decoder'] > 0, direct)
            self.assertGreater(grad['first'], 0)
            self.assertGreater(grad['encoder'], 0)

    def test_effect_direction(self):
        s = summarize(np.array([[5., 4., 3., 3.]] * 10))
        self.assertEqual(s['far_without_near'][0], 2.)
        self.assertEqual(s['far_with_near'][0], 1.)
        self.assertEqual(s['interaction'][0], -1.)
