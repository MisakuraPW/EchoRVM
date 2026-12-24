from copy import deepcopy
import unittest

import torch

from models.forward_temporal_mae import ForwardTemporalMAE
from models.recurrent_delta import directed, temporal_groups
from research_pipeline.ar_jm import expected_live_bytes
from research_pipeline.mae_execution import active_clip_loss


class Dynamics(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(618)
        torch.set_num_threads(1)
        self.kw = dict(img_size=16, patch_size=8, local_frames=16, clip_count=4,
            embed_dim=64, depth=2, num_heads=4, decoder_embed_dim=24, decoder_depth=1,
            decoder_num_heads=4, in_chans=3, tubelet_size=2, mask_ratio=.5, core_depth=1,
            memory_mode='global', frame_readout='repeat', reconstruction_recent_frames=64,
            norm_pix_loss=True, research_mask='tube', forward_variant='mid_read', read_after_block=1)
        self.old = ForwardTemporalMAE(**self.kw).eval()
        self.model = deepcopy(self.old)
        self.model.enable_dynamics('directed')
        self.x = torch.rand(2, 64, 3, 16, 16)

    def test_direction_and_constant(self):
        z = torch.randn(3, 8, 6, 7)
        valid = torch.ones(3, 8, dtype=torch.bool)
        a = directed(z, valid)
        torch.testing.assert_close(a, -a.transpose(-1, -2))
        torch.testing.assert_close(directed(z.flip(1), valid), -a)
        self.assertGreater(float(a.norm()), 0)
        self.assertEqual(int(directed(z[:, :1].expand_as(z), valid).count_nonzero()), 0)
        valid[:, 6:] = False
        torch.testing.assert_close(directed(z, valid), directed(z[:, :6], valid[:, :6]))

    def test_tube_budget(self):
        x = torch.randn(2, 32, 64)
        mask = torch.zeros(2, 32, dtype=torch.bool)
        mask[:, 1::2] = True
        ok = torch.ones_like(mask)
        ok[:, 28:] = False
        dense, valid = temporal_groups(x, 8, None, ok & ~mask)
        got, actual = temporal_groups(x[:, ::2], 8, mask, ok)
        torch.testing.assert_close(got, dense)
        torch.testing.assert_close(valid, actual)

    def test_warm_start_and_causality(self):
        state = original = None
        for clip in self.x.split(16, 1):
            a = self.old.stream_clip(clip, original)
            b = self.model.stream_clip(clip, state)
            torch.testing.assert_close(a['features'], b['features'], rtol=0, atol=0)
            original, state = a['final_state'], b['final_state']
            torch.testing.assert_close(original, state[:, :1])
            self.assertEqual(state.shape, (2, 2, 64))
        torch.nn.init.normal_(self.model.feature_fusion.output.weight, std=.1)
        b = self.model._unroll(self.x)
        torch.testing.assert_close(self.old._unroll(self.x)['features'][:, :8], b['features'][:, :8])
        changed = self.x.clone()
        changed[0, 32:] = 0
        after = self.model._unroll(changed)
        torch.testing.assert_close(b['features'][:, :16], after['features'][:, :16])
        torch.testing.assert_close(b['features'][1], after['features'][1])
        restored = ForwardTemporalMAE(**self.kw, dynamics='directed')
        restored.load_state_dict(self.model.state_dict(), strict=True)
        torch.testing.assert_close(b['features'], restored.eval()._unroll(self.x)['features'])
        with self.assertRaises(ValueError):
            self.model.enable_dynamics('directed')

    def test_gradient_and_packed_ssl(self):
        writer = self.model.motion_writer
        reader = self.model.feature_fusion
        torch.nn.init.normal_(reader.output.weight, std=.1)
        old = self.model.stream_clip(self.x[:, :16])['final_state']
        current = self.model.stream_clip(self.x[:, 16:32], old)
        loss = current['features'][0, ..., 0].square().mean()
        grads = torch.autograd.grad(loss, (old, writer.project.weight, reader.query.weight, reader.output.weight))
        for g in grads:
            self.assertGreater(float(g.norm()), 0)
        self.assertGreater(float(grads[0][0, 1].norm()), 0)
        self.assertEqual(int(grads[0][1].count_nonzero()), 0)
        self.model.train()
        samples = [dict(video=v, record_index=i) for i, v in enumerate(self.x)]
        objective = active_clip_loss(self.model, samples, 51)
        self.assertTrue(torch.isfinite(objective))
        objective.backward()
        self.assertGreater(float(writer.project.weight.grad.norm()), 0)

    def test_storage_budget(self):
        from types import SimpleNamespace
        self.assertEqual(expected_live_bytes(SimpleNamespace(backbone=self.old)), 7940)
        self.assertEqual(expected_live_bytes(SimpleNamespace(backbone=self.model)), 9476)
