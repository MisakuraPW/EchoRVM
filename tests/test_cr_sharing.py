import unittest

import torch
from torch import nn

from research_pipeline import ar_sharing as s


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Identity() for _ in range(12)])
        self.norm = nn.Identity()
        self.feature_fusion = nn.Identity()

    def stream_clip(self, clip, state):
        x = clip.squeeze(-1).repeat_interleave(196, 1).expand(-1,-1,384)
        for k, block in enumerate(self.blocks):
            x = block(x)
            if k==5 and state is not None:
                x = self.feature_fusion(x + state)
        x = self.norm(x)
        return dict(final_state=x.mean(1, keepdim=True))


class Sharing(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_fit_only_on_development_part(self):
        torch.manual_seed(20)
        x = torch.randn(120, 20)
        y = x[:, 0]+x[:,1]
        score, w, pred = s.ridge(x, y, 100)
        self.assertGreater(score['r2'], .9)
        y[100:] = 100
        _, w2, pred2 = s.ridge(x, y, 100)
        self.assertTrue(torch.equal(w2,w) and torch.equal(pred,pred2))
        self.assertAlmostEqual(s.cka(x,2*x),1)
        self.assertAlmostEqual(s.effective_rank(x[:,:1]),1)

    def test_step_restores_tensors_on_both_paths(self):
        p = nn.Parameter(torch.ones(10))
        original = p.detach().clone()
        result = s.trial([p],[torch.ones_like(p)],lambda:p, rms=.1)
        torch.testing.assert_close(result, torch.full_like(p,.9))
        self.assertTrue(torch.equal(original,p))
        with self.assertRaises(ZeroDivisionError):
            s.trial([p],[torch.ones_like(p)],lambda:1/0)
        self.assertTrue(torch.equal(original,p))

    def test_hook_timing_and_removal(self):
        class Groups(Toy):
            def stream_clip(self, clip, state):
                return super().stream_clip(clip[:,::2], state)
        net = Groups()
        video = torch.arange(128).float().view(1,128,1,1)
        vecs, tokens = s.capture(net,video,torch.tensor([[15,17]]),torch.zeros(1,2,1,dtype=torch.long))
        self.assertEqual(tokens['L6'][0,:,0,0].tolist(), [14,16])
        self.assertEqual(tokens['Read'][0,:,0,0].tolist(), [14,23])
        self.assertEqual(vecs['S'].shape, (1,8,384))
        self.assertFalse(any(m._forward_hooks for m in net.modules()))

    def test_paired_summary(self):
        rows = [dict(source='a', block='Read', cosine=-.3, ef_norm=2,seg_norm=1,ef_to_ef=-.5,
                     ef_to_seg=1.,seg_to_ef=-.7,seg_to_seg=.2)]*4
        result = s.transfer_stats(rows)['a']['Read']
        self.assertEqual(result['ef_to_seg']['negative_fraction'],0.)
        self.assertEqual(result['seg_to_ef']['negative_fraction'],1.)
