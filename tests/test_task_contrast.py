import unittest
from copy import deepcopy

import torch
from torch import nn

from models.forward_temporal_mae import ForwardTemporalMAE
from models.task_contrast import TaskContrast
from research_pipeline.ar_joint import Joint
from research_pipeline.ar_jm import expected_live_bytes


class Contrast(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(371)
        self.opts = dict(img_size=16, patch_size=8, local_frames=16, clip_count=4,
            embed_dim=64, depth=7, num_heads=4, decoder_embed_dim=24, decoder_depth=1,
            decoder_num_heads=4, in_chans=3, tubelet_size=2, mask_ratio=.5, core_depth=1,
            memory_mode='global', frame_readout='repeat', reconstruction_recent_frames=64,
            norm_pix_loss=True, research_mask='tube', forward_variant='mid_read', read_after_block=6)

    def test_decomposition_and_padding(self):
        m = TaskContrast(64)
        nn.init.normal_(m.shape_out.weight)
        nn.init.normal_(m.motion_out.weight)
        x, s = torch.randn(3, 8, 12, 64), torch.randn(3, 1, 64)
        valid = torch.arange(8)[None] < torch.tensor([0, 5, 8])[:, None]
        spatial, temporal = m(x, s, valid)
        torch.testing.assert_close((spatial-x).mean(2), torch.zeros_like(x[:, :, 0]), atol=1e-6, rtol=0)
        torch.testing.assert_close((temporal-x).mean(1), torch.zeros_like(x[:, 0]), atol=3e-6, rtol=0)
        self.assertEqual(float((temporal-x)[~valid].abs().sum().detach()), 0)
        self.assertEqual(float((spatial-x)[~valid].abs().sum().detach()), 0)
        k, v = m(x[1:2, :5], s[1:2])
        torch.testing.assert_close(k, spatial[1:2, :5])
        torch.testing.assert_close(v, temporal[1:2, :5])
        static = x[:, :1].expand_as(x)
        torch.testing.assert_close(m(static, s)[1], static, atol=1e-4, rtol=0)
        uniform = x[:, :, :1].expand_as(x)
        torch.testing.assert_close(m(uniform, s)[0], uniform)

    def test_identity_rng_and_state(self):
        base = ForwardTemporalMAE(**self.opts).eval()
        net = deepcopy(base)
        rng = torch.random.get_rng_state()
        net.enable_task_contrast()
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))
        x = torch.rand(2, 48, 3, 16, 16)
        reference = base._unroll(x, return_local=True)
        out = net._unroll(x, return_local=True)
        for k in ('states', 'features', 'frame_outputs'):
            torch.testing.assert_close(reference[k], out[k], rtol=0, atol=0)
        nn.init.normal_(net.task_contrast.motion_out.weight, std=.1)
        nn.init.normal_(net.task_contrast.shape_out.weight, std=.1)
        adapted = net._unroll(x, return_local=True)
        torch.testing.assert_close(reference['states'], adapted['states'], rtol=0, atol=0)
        for key, n in [('features', 8), ('frame_outputs', 16)]:
            torch.testing.assert_close(reference[key][:, :n], adapted[key][:, :n], rtol=0, atol=0)
            self.assertGreater(float((adapted[key][:, n:] - reference[key][:, n:]).detach().abs().mean()), .001)
        bundle = ForwardTemporalMAE(**self.opts, task_contrast=True).eval()
        bundle.load_state_dict(net.state_dict(), strict=True)
        joint = Joint(bundle, nn.Identity(), nn.Identity())
        self.assertEqual(expected_live_bytes(joint), 7940)
        p, g, states = joint.encode(x, targets=[(1, 35)])
        torch.testing.assert_close(p, adapted['frame_outputs'].mean(2))
        torch.testing.assert_close(g[1, 35], adapted['features'][1, 17])
        torch.testing.assert_close(states[-1][:, 0], adapted['states'][:, -1])
        for mode in ('directed', 'trajectory'):
            with self.assertRaises(ValueError):
                bundle.enable_dynamics(mode)
            with self.assertRaises(ValueError):
                ForwardTemporalMAE(**self.opts, dynamics=mode, task_contrast=True)

    def test_task_gradients_common_memory_and_stream(self):
        model = ForwardTemporalMAE(**self.opts, task_contrast=True).eval()
        reader = model.task_contrast
        nn.init.normal_(reader.motion_out.weight, std=.1)
        nn.init.normal_(reader.shape_out.weight, std=.1)
        x = torch.rand(2, 32, 3, 16, 16)
        prev = model.stream_clip(x[:, :16])['final_state']
        out = model.stream_clip(x[:, 16:], prev)
        batched = model._unroll(x, return_local=True)
        for key, n in [('features', 8), ('frame_outputs', 16)]:
            torch.testing.assert_close(out[key], batched[key][:, n:])
            spatial = key == 'features'
            r, other = ((reader.shape_out, reader.motion_out) if spatial else
                        (reader.motion_out, reader.shape_out))
            loss = out[key][0, 0].square().mean() if spatial else out[key][0, 0].mean(0).square().mean()
            grads = torch.autograd.grad(loss, (r.weight, reader.history.weight, reader.query.weight,
                prev, other.weight), allow_unused=True, retain_graph=True)
            for value in grads[:4]:
                self.assertTrue(torch.isfinite(value).all())
                self.assertGreater(float(value.norm()), 0)
            self.assertEqual(int(grads[3][1].count_nonzero()), 0)
            self.assertIsNone(grads[-1])
