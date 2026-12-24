from copy import deepcopy
from types import SimpleNamespace
import unittest

import torch

from models.forward_temporal_mae import ForwardTemporalMAE
from research_pipeline.ar_bridge import Bridge, Trajectory, discrepancy, nested_view
from research_pipeline.mae_execution import active_clip_loss


class TestBridge(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(45)
        torch.set_num_threads(1)
        self.model = ForwardTemporalMAE(
            img_size=56, patch_size=8, local_frames=16, clip_count=4, embed_dim=24, depth=2,
            num_heads=4, decoder_embed_dim=24, decoder_depth=1, decoder_num_heads=4, in_chans=3,
            tubelet_size=2, mask_ratio=.6, core_depth=1, memory_mode='global', frame_readout='repeat',
            reconstruction_recent_frames=64, norm_pix_loss=True, research_mask='tube',
            forward_variant='mid_read', read_after_block=1)
        train = SimpleNamespace(dataset=SimpleNamespace(epoch=SimpleNamespace(value=0)))
        self.exp = Bridge(self.model, train, None, 'mae', {}, True, False)
        self.exp.teacher = deepcopy(self.model).eval().requires_grad_(False)
        self.exp.seed = 42
        self.exp.calibration = dict(weight=.1)
        self.data = [dict(video=torch.rand(n, 1, 56, 56), record_index=i)
                     for i, n in enumerate((16, 64, 32, 48))]

    def test_nested_coordinates(self):
        order = torch.rand(4, 196).argsort(1)
        indices = (order[:, :19].sort(1).values[:, None, :] + torch.arange(8)[None, :, None] * 196).flatten(1)
        mask, wide, pos = nested_view(order, indices, 8, 38)
        self.assertTrue((~mask).sum(1).eq(304).all())
        self.assertFalse(mask.gather(1, indices).any())
        torch.testing.assert_close(wide.gather(1, pos), indices)

    def test_mixed_lengths_pixel_and_grad(self):
        pixel, spatial, motion = self.exp.components(self.data)
        torch.testing.assert_close(pixel, active_clip_loss(self.model, self.data, 42), atol=0, rtol=0)
        pooled = torch.stack([pixel, spatial, motion])
        separate = torch.stack([torch.stack(self.exp.components([s])) for s in self.data]).mean(0)
        torch.testing.assert_close(pooled, separate)
        (spatial + motion).backward()
        for layer in [self.model.memory, self.model.feature_fusion]:
            self.assertGreater(sum(float(p.grad.norm()) for p in layer.parameters() if p.grad is not None), 0)
        self.assertTrue(all(p.grad is None for p in self.exp.teacher.parameters()))
        self.assertEqual(self.model.state_dict().keys(), self.exp.teacher.state_dict().keys())

    def test_causal_and_independent(self):
        def trace(records):
            observer = Trajectory(self.exp.teacher, len(records))
            steps = []
            def collect(*args):
                observer(*args)
                steps.append((observer.state, observer.totals))
            active_clip_loss(self.model, records, 42, observer=collect)
            return steps
        original = trace(self.data)
        changed = deepcopy(self.data)
        changed[1]['video'][16:] = 0
        new = trace(changed)
        torch.testing.assert_close(original[0], new[0])
        torch.testing.assert_close(original[-1][1][[0, 2, 3]], new[-1][1][[0, 2, 3]])
        self.assertGreater(float((original[-1][1][1] - new[-1][1][1]).norm()), 0)

    def test_previous_clip_receives_temporal_gradient(self):
        x = torch.randn(2, 8 * 19, 24, requires_grad=True)
        y = torch.randn(2, 8 * 38, 24)
        pos = torch.arange(8 * 19)[None, :].expand(2, -1)
        _, _, means = discrepancy(x, y, pos, 8)
        _, temporal, _ = discrepancy(torch.randn_like(x), torch.randn_like(y), pos, 8, means)
        grad = torch.autograd.grad(temporal[0], x)[0]
        self.assertGreater(float(grad[0].norm()), 0)
        self.assertEqual(float(grad[1].norm()), 0)
